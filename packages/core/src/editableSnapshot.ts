import { isAdvancedLayer, parseAdvancedLayer } from './advancedLayers';
import { basePlan, blockScalar, makeOp, setArg, shapeBlock, type NetworkNode, type NetworkPlan } from './blueprint';
import { weightLinks } from './components';
import type { FormulaCode } from './formula';
import type { AstBlock } from './interpreter';
import { ACTIVATIONS, GradflowError, isLayerSpec, type LayerSpec, type Model } from './ir';
import { connections } from './nativeNetwork';
import { checkNetwork } from './networkCheck';
import { diagramId, makeNode } from './networkEdit';

/** Reverse the validated, bounded postfix form into the same no-code formula blocks. */
function formulaBlock(code: FormulaCode) {
  const values: AstBlock[] = [];
  for (const token of code) {
    if (typeof token === 'number') values.push(blockScalar(token, diagramId()));
    else if (token === 'x' || token === 'weight') values.push(makeOp('formula_arg', diagramId(), { ARG: token }));
    else if (['add', 'sub', 'mul', 'div', 'min', 'max'].includes(token)) {
      const B = values.pop()!;
      values.push(makeOp('formula_binary', diagramId(), { OP: token }, { A: values.pop()!, B }));
    } else values.push(makeOp('formula_unary', diagramId(), { OP: token }, { A: values.pop()! }));
  }
  return values[0];
}

function layerNode(layer: Exclude<LayerSpec, { type: 'dense' }>, parents: string[]): NetworkNode {
  const spec = isAdvancedLayer(layer) ? parseAdvancedLayer(layer) : layer;
  if (spec.type === 'activation' && !Object.hasOwn(ACTIVATIONS, spec.name)) {
    throw new GradflowError('This activation has no editable block.');
  }
  const type = spec.type === 'activation' ? spec.name :
    spec.type === 'merge' ? (spec.op === 'concat' ? 'graph_concat' : 'graph_merge') : spec.type;
  const node = makeNode(type);
  node.parents = parents;
  const { fields, inputs } = node.op;
  // makeNode owns the block schema. Values are captured constants, never references
  // to the original program's variables, expressions or component definitions.
  const data: Record<string, unknown> = spec;
  for (const key of Object.keys(inputs ?? {})) {
    const raw = data[key.toLowerCase()];
    const value = Array.isArray(raw) ? raw.join(', ') : raw;
    if (typeof value !== 'number' && typeof value !== 'string') {
      throw new GradflowError('Cannot copy the ' + key + ' setting of ' + type + '.');
    }
    node.op = setArg(node.op, key, blockScalar(value, diagramId()));
  }
  for (const key of Object.keys(fields ?? {})) {
    const value = key === 'RETURN' ? (data.returnSequences ? 'sequence' : 'last') : data[key.toLowerCase()];
    if (typeof value !== 'boolean' && typeof value !== 'string') {
      throw new GradflowError('Cannot copy the ' + key + ' field of ' + type + '.');
    }
    fields![key] = value;
  }
  if (spec.type === 'formula_activation') node.op = setArg(node.op, 'FORMULA', formulaBlock(spec.formula));
  return node;
}

/** A new architecture declaration, with no imported optimizer, training code or fitted values.
 * Inputs, fan-out and output order are taken from the concrete model that ran. */
export function editableSnapshot(model: Model): NetworkPlan {
  if (!model.layers.length) throw new GradflowError('Run a network with at least one layer before making a copy.');
  if (!model.graph && !model.inputShape?.length && !model.inputDim) {
    throw new GradflowError('The input shape is unknown. Run the model on a batch before making a copy.');
  }
  if (weightLinks(model)?.some((owner, i) => owner != null && owner !== i)) {
    throw new GradflowError('This model reuses shared weights. Edit the original module in Blocks to keep those connections.');
  }
  const graph = connections(model);
  const plan = basePlan({}, diagramId(), 'Editable copy');
  plan.kind = 'fresh';
  const inputs = graph.inputs.map(shape => {
    const id = diagramId();
    plan.nodes.push({ id, parents: [], op: shapeBlock(id, shape) });
    return id;
  });
  const outputs: string[] = [];
  const ref = (n: number) => {
    const id = n < 0 ? inputs[-n - 1] : outputs[n];
    if (!id) throw new GradflowError('The executed model has an unresolved connection.');
    return id;
  };
  model.layers.forEach((spec, i) => {
    if (!isLayerSpec(spec)) throw new GradflowError('Layer ' + (i + 1) + ' has no editable block.');
    const parents = graph.parents[i].map(ref);
    let node: NetworkNode;
    if (spec.type === 'dense') {
      // The final pre-v2 Dense in a chain was compiled as a linear classifier or regressor.
      const automatic = !model.graph && i === model.layers.length - 1;
      const units = !automatic ? spec.units : model.compile?.loss === 'crossentropy'
        ? model.headClasses?.[0]?.length || model.classNames?.length : 1;
      if (!units || (automatic && !model.compile)) {
        throw new GradflowError('Run the legacy Dense model first to determine its output width.');
      }
      node = layerNode({ type: 'linear', units }, parents);
      if (!automatic && spec.activation !== 'linear') {
        plan.nodes.push(node);
        node = layerNode({ type: 'activation', name: spec.activation }, [node.id]);
      }
    } else node = layerNode(spec, parents);
    plan.nodes.push(node);
    outputs.push(node.id);
  });
  plan.outputs = graph.outputs.map(ref);
  const report = checkNetwork(plan);
  if (report.problems.length) throw new GradflowError(report.problems[0].message);
  return plan;
}
