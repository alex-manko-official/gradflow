import * as tf from '@tensorflow/tfjs-core';
import { pickBlock, WorkspaceRunner, type AstBlock, type WorkspaceState } from './interpreter';
import { GradflowError, isNode, type GraphNode } from './ir';
import { graphModel, inputSize } from './graph';
import { compileModel } from './engine';
import { inspectModel } from './network';
import { disposeNetwork, wireModel } from './nativeNetwork';
import { checkedSize, createTensor } from './tensor';
import { probeModel } from './probe';

/** Read the local settings without running expressions or following calls. */
export function moduleSettings(def: AstBlock) {
  const found = new Map<string, number | undefined>();
  const pending = [def];
  while (pending.length) {
    const block = pending.pop()!;
    if (block.type === 'gradflow_module_setting') {
      const key = String(block.fields?.KEY ?? '').trim();
      const value = pickBlock(block.inputs?.DEFAULT);
      if (key) found.set(key, !value ? 1 : value.type === 'math_number' ? Number(value.fields?.NUM) : undefined);
    }
    if (block.next) pending.push(block.next.block);
    for (const socket of Object.values(block.inputs ?? {})) {
      const child = pickBlock(socket);
      if (child) pending.push(child);
    }
  }
  return found;
}

function dictionary(settings: Record<string, number>): AstBlock {
  const inputs: AstBlock['inputs'] = {};
  Object.entries(settings).forEach(([key, value], i) => {
    inputs['KEY' + i] = { block: { type: 'text', id: 'key_' + i, fields: { TEXT: key } } };
    inputs['VALUE' + i] = { block: { type: 'math_number', id: 'value_' + i, fields: { NUM: value } } };
  });
  return { type: 'gradflow_dict', id: 'settings', inputs };
}

/** One forward pass on fresh weights, without running the user's start stack. */
export async function testModule(
  state: WorkspaceState, name: string, shapes: number[][], width?: number, samples?: number[][],
  settings: Record<string, number> = {},
) {
  if (!Array.isArray(shapes) || !shapes.length || shapes.length > 64 || shapes.some(s => !Array.isArray(s))) {
    throw new GradflowError('Enter one shape per input, for example [[4], [4]].');
  }
  if (samples && (!Array.isArray(samples) || samples.length !== shapes.length)) {
    throw new GradflowError('Enter one flat sample per input.');
  }
  const data = shapes.map((shape, i) => {
    const size = checkedSize(inputSize(shape));
    if (!samples) return new Array<number>(size).fill(0);
    const row = samples[i];
    if (!Array.isArray(row) || row.length !== size || !row.every(Number.isFinite)) {
      throw new GradflowError('Input ' + (i + 1) + ' needs ' + size + ' finite numbers.');
    }
    return row;
  });
  const definitions = (state.blocks?.blocks ?? []).filter(b =>
    b.type === 'gradflow_module_define' || b.type === 'gradflow_component_define');
  const inputs: GraphNode[] = [];
  const runner = new WorkspaceRunner({ variables: state.variables, blocks: { blocks: definitions } }, {
    onValue(id, value) {
      if (isNode(value) && !value.layer && id === 'sample_' + inputs.length) inputs.push(value);
    },
  }, { waitIfPaused: async () => {}, isStopped: () => false });
  const source: AstBlock = {
    id: 'samples', type: 'lists_create_with', extraState: { itemCount: shapes.length },
    inputs: Object.fromEntries(shapes.map((s, i) => ['ADD' + i, { block: {
      id: 'sample_' + i, type: 'gradflow_graph_input',
      inputs: { SHAPE: { block: { id: 'shape_' + i, type: 'text', fields: { TEXT: s.join(',') } } } },
    } }])),
  };
  const result = runner.evalBlock({
    id: 'test', type: 'gradflow_module_call', fields: { NAME: name },
    inputs: { SOURCE: { block: source }, SETTINGS: { block: dictionary(settings) }, ...(width === undefined ? {} : {
      WIDTH: { block: { type: 'math_number', id: 'width', fields: { NUM: width } } },
    }) },
  });
  const outputs = Array.isArray(result) ? result : [result];
  if (!outputs.every(isNode)) throw new GradflowError('A module must return graph connections.');
  // A standalone model requires distinct applied outputs. A visual module
  // may legitimately pass its input through or fan it out to several ports.
  let adapters = 0;
  const terminals = outputs.map((node, i): GraphNode => {
    if (node.layer && outputs.indexOf(node) === i) return node;
    adapters++;
    return { kind: 'node', shape: node.shape, parents: [node], layer: { type: 'op_scale', factor: 1 } };
  });
  const model = graphModel(inputs, terminals, 'test');
  compileModel(model, 'sgd', 0.01, 'mse');
  const { params } = inspectModel(model);
  await tf.ready();
  const native = wireModel(model, 1);
  try {
    const batch = data.map((row, i) => createTensor(row, [1, ...shapes[i]]));
    const probe = probeModel({ ...model, native }, batch, { output: 0, unit: 0 });
    const values = probe.outputs.map(t => Array.from(t.data));
    const gradient = { norm: 0, maximum: 0, nonzero: 0, count: 0 };
    // The probe reuses one weight object for all applications of a tied layer.
    for (const weight of new Set(probe.layers.flatMap(layer => layer.weights))) {
      if (!weight.gradient) continue;
      for (const g of weight.gradient.data) {
        if (!Number.isFinite(g)) throw new GradflowError('This sample produces non-finite gradients.');
        gradient.norm += g * g;
        gradient.maximum = Math.max(gradient.maximum, Math.abs(g));
        if (g !== 0) gradient.nonzero++;
        gradient.count++;
      }
    }
    gradient.norm = Math.sqrt(gradient.norm);
    const activations = probe.layers.slice(0,model.layers.length-adapters).map(layer=>({
      name:layer.name,shape:layer.activation.shape.slice(1),values:Array.from(layer.activation.data.slice(0,8)),
      gradient:layer.weights.some(w=>w.gradient?.data.some(v=>v!==0)),
    }));
    return { activations, outputs: outputs.map(o => o.shape), params: params ?? 0, layers: model.layers.length - adapters, values, gradient };
  } finally {
    disposeNetwork(native);
  }
}
