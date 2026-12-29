import { advancedShape, type AdvancedLayer } from './advancedLayers';
import { isMathLayer } from './mathLayers';
import { GradflowError, isLayerGroup, isLayerSpec, isNode, isShapeInfo, isTensor, toNumber, type GraphNode, type LayerSpec,
  type Model, type ModelGraph, type Value, type Tensor } from './ir';
import { checkedSize, imageShape } from './tensor';
import { weightLinks, checkWeightLink } from './components';
import { newModel } from './engine';
import type { AstBlock } from './interpreter';

type Input = (name: string, fallback?: Value) => Value;
export type Batches = Tensor | Tensor[];

export function batches(value: Value, id?: string): Batches {
  if (isTensor(value)) return value;
  if (Array.isArray(value) && value.length && value.every(isTensor)) return value;
  throw new GradflowError('Connect a tensor, or a list of tensors for several inputs or outputs.', { blockId: id });
}

export function asArray<T>(value: T | T[]): T[] {
  return Array.isArray(value) ? value : [value];
}

export function inputSize(shape: number[], id?: string) {
  if (!shape.length || shape.length > 5 || (checkedSize(shape, id) > 65536 && !imageShape(shape))) {
    throw new GradflowError('An input needs 1 to 5 dimensions and at most 65,536 values per sample, or up to 65,536 pixels for RGB images.', { blockId: id });
  }
  return shape;
}

export function inferLayer(layer: LayerSpec, shapes: number[][], id?: string): { shape: number[]; params: number } {
  const shape = shapes[0];
  const width = shape.at(-1)!;
  const fail = (message: string): never => { throw new GradflowError(message, { blockId: id }); };
  if (shapes.length !== 1 && !isMathLayer(layer) && !['merge','attention','multihead_attention','masked_attention','masked_mean'].includes(layer.type)) {
    fail('This layer expects one input. Combine branches with Add or Concat first.');
  }
  switch (layer.type) {
    case 'dense':
    case 'linear': return { shape: [...shape.slice(0, -1), layer.units], params: (width + 1) * layer.units };
    case 'flatten': return { shape: [checkedSize(shape, id)], params: 0 };
    case 'reshape':
      if (checkedSize(shape, id) !== checkedSize(layer.shape, id)) {
        fail('Reshape must preserve ' + checkedSize(shape) + ' values per sample.');
      }
      return { shape: [...layer.shape], params: 0 };
    case 'batchnorm': return { shape, params: 2 * width };
    case 'dropout':
    case 'activation': return { shape, params: 0 };
    case 'merge': {
      if (shapes.length !== 2) fail('Connect two branches to a merge block.');
      const axis = layer.axis < 0 ? layer.axis + shape.length : layer.axis;
      const concat = layer.op === 'concat';
      if (concat && (!Number.isInteger(axis) || axis < 0 || axis >= shape.length)) fail('Choose an axis inside the sample shape.');
      const other = shapes[1];
      if (shape.length !== other.length || shape.some((n, i) => (!concat || i !== axis) && n !== other[i])) {
        throw new GradflowError('Cannot ' + layer.op + ' branches [' + shape + '] and [' + other + '].', {
          blockId: id, hint: concat ? 'All dimensions except the selected axis must match.' :
            'Make both shapes equal, or concatenate along the dimension that differs.',
        });
      }
      const result = shape.slice();
      if (concat) result[axis] += other[axis];
      return { shape: result, params: 0 };
    }
    default:
      try { return advancedShape(layer as AdvancedLayer, shapes); }
      catch (e) {
        throw new GradflowError((e as Error).message, { blockId: id, hint: (e as GradflowError).hint });
      }
  }
}

function nodes(value: Value, id: string): GraphNode[] {
  const list = Array.isArray(value) ? value : [value];
  if (!list.length || !list.every(isNode)) {
    throw new GradflowError('Connect a network input or the output of an applied layer.', {
      blockId: id, hint: 'Use Input for the sample shape. Save it in a variable to branch from it.',
    });
  }
  return list;
}

/** Preserve identity across fan-out. Only the reachable subgraph becomes part of the model. */
export function graphModel(inputs: GraphNode[], outputs: GraphNode[], id: string): Model {
  const model = newModel();
  const refs = new Map<GraphNode, number>();
  const parents: number[][] = [];
  const weights: (string | null)[] = [];
  const steps: (number | null)[] = [];
  model.layerIds = [];
  for (const [i, node] of inputs.entries()) {
    if (node.layer || refs.has(node)) throw new GradflowError('Use each original Input once in the inputs slot.', { blockId: id });
    refs.set(node, -i - 1);
  }
  const visit = (node: GraphNode, depth = 0): number => {
    if (refs.has(node)) return refs.get(node)!;
    if (!node.layer) throw new GradflowError('An output uses an input missing from this model.', {
      blockId: id, hint: 'Reuse the same input variable in the model and in the layer blocks.',
    });
    if (depth >= 256) throw new GradflowError('A network can contain up to 256 layers.', { blockId: id });
    const incoming = node.parents.map(p => visit(p, depth + 1));
    const index = model.layers.push(node.layer) - 1;
    model.layerIds!.push(node.blockId);
    weights.push(node.weightGroup ?? null);
    steps.push(node.step ?? null);
    refs.set(node, index);
    parents.push(incoming);
    return index;
  };
  const graph = { inputs: inputs.map(n => n.shape.slice()), parents, outputs: outputs.map(n => visit(n)) };
  model.graph = validateGraph(graph, model.layers, id);
  if (weights.some(Boolean)) model.weightGroups = weights;
  if (steps.some(Boolean)) model.layerSteps = steps;
  const links = weightLinks(model);
  if (links) {
    const sources: number[][][] = Array.from({ length: parents.length });
    refs.forEach((index, node) => {
      if (index >= 0) sources[index] = node.parents.map(parent => parent.shape);
    });
    links.forEach((_, i) => checkWeightLink(links, i, model.layers, sources, model.layerIds?.[i]));
  }
  model.inputShape = graph.inputs[0].slice();
  model.inputDim = checkedSize(model.inputShape);
  model.status = 'draft';
  return model;
}

export function validateGraph(raw: unknown, layers: LayerSpec[], id?: string): ModelGraph {
  const invalid = (msg: string): never => { throw new GradflowError(msg, { blockId: id }); };
  const g = raw as ModelGraph;
  if (!g || typeof g !== 'object' || Object.keys(g).length !== 3 ||
      !Array.isArray(g.inputs) || !Array.isArray(g.parents) || !Array.isArray(g.outputs) ||
      !g.inputs.length || g.inputs.length > 64 || !g.outputs.length || g.outputs.length > 64 ||
      layers.length > 256 || g.parents.length !== layers.length) invalid('Invalid model connections or too many layers.');
  const inputs = g.inputs.map(s => Array.isArray(s) ? inputSize(s, id).slice() : invalid('Invalid model input shape.'));
  const shapes: number[][] = [];
  const parents = g.parents.map((refs, i) => {
    if (!Array.isArray(refs) || !refs.length || refs.length > 4 ||
        !refs.every(n => Number.isInteger(n) && n >= -inputs.length && n < i)) invalid('A layer must use earlier layers or inputs.');
    const incoming = refs.map(n => n < 0 ? inputs[-n - 1] : shapes[n]);
    const inferred = inferLayer(layers[i], incoming, id);
    checkedSize(inferred.shape, id);
    shapes.push(inferred.shape);
    return refs.slice();
  });
  const outputs = g.outputs.slice();
  if (new Set(outputs).size !== outputs.length || !outputs.every(n => Number.isInteger(n) && n >= 0 && n < layers.length)) {
    invalid('Each output must be a distinct applied layer.');
  }
  const used = new Set(outputs);
  for (let i = layers.length - 1; i >= 0; i--) {
    if (!used.has(i)) invalid('All layers must lead to an output.');
    for (const n of parents[i]) used.add(n);
  }
  if (inputs.some((_, i) => !used.has(-i - 1))) invalid('An input has no path to an output. Connect it or remove it.');
  return { inputs, parents, outputs };
}

export function graphValue(block: AstBlock, input: Input): Value {
  const { type, id } = block;
  if (type === 'gradflow_graph_input') {
    const value = input('SHAPE');
    const raw = isShapeInfo(value) ? value.text : value;
    const shape = Array.isArray(raw) ? raw.map(Number) :
      String(raw).trim().replace(/^\[|\]$/g, '').split(/[,×x\s]+/).map(Number);
    return { kind: 'node', parents: [], shape: inputSize(shape, id), blockId: id };
  }
  if (type === 'gradflow_graph_pair') return [input('A'), input('B')];
  if (type === 'gradflow_graph_model') return graphModel(nodes(input('INPUTS'), id), nodes(input('OUTPUTS'), id), id);
  let layer: LayerSpec;
  let parents: GraphNode[];
  if (type === 'gradflow_graph_merge' || type === 'gradflow_graph_concat') {
    const op = type === 'gradflow_graph_concat' ? 'concat' : String(block.fields?.OP ?? 'add');
    if (!['add', 'subtract', 'multiply', 'average', 'concat'].includes(op)) throw new GradflowError('Unknown merge.', { blockId: id });
    layer = { type: 'merge', op: op as Extract<LayerSpec, {type:'merge'}>['op'], axis: op === 'concat' ? toNumber(input('AXIS', -1), id) : -1 };
    parents = [...nodes(input('A'), id), ...nodes(input('B'), id)];
  } else {
    const spec = input('LAYER');
    if (isLayerGroup(spec)) {
      if (type !== 'gradflow_graph_apply') {
        throw new GradflowError('Use Apply layer to connect a component to one input.', { blockId: id });
      }
      let incoming = nodes(input('SOURCE'), id);
      if (incoming.length !== 1) throw new GradflowError('A component uses one input. Merge the branches first.', { blockId: id });
      for (const [i, layer] of spec.layers.entries()) {
        const blockId = spec.layerIds[i] ?? id;
        const { shape } = inferLayer(layer, [incoming[0].shape], blockId);
        checkedSize(shape, blockId);
        incoming = [{ kind: 'node', parents: incoming, shape, layer, blockId, weightGroup: spec.weightGroups[i] ?? undefined }];
      }
      return incoming[0];
    }
    if (!isLayerSpec(spec)) throw new GradflowError('Choose a layer to apply.', { blockId: id });
    layer = spec;
    parents = type === 'gradflow_graph_attention'
      ? ['Q', 'K', 'V'].flatMap(name => nodes(input(name), id)) : nodes(input('SOURCE'), id);
  }
  const { shape } = inferLayer(layer, parents.map(n => n.shape), id);
  checkedSize(shape, id);
  return { kind: 'node', layer, parents, shape, blockId: id };
}
