import * as tf from '@tensorflow/tfjs-core';
import { WorkspaceRunner, type AstBlock, type WorkspaceState } from './interpreter';
import { GradflowError, isNode, type GraphNode } from './ir';
import { asArray, graphModel, inputSize } from './graph';
import { compileModel } from './engine';
import { inspectModel } from './network';
import { disposeNetwork, wireModel } from './nativeNetwork';
import { checkedSize } from './tensor';

/** One forward pass on fresh weights, without running the user's start stack. */
export async function testModule(
  state: WorkspaceState, name: string, shapes: number[][], width?: number, samples?: number[][],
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
    inputs: { SOURCE: { block: source }, ...(width === undefined ? {} : {
      WIDTH: { block: { type: 'math_number', id: 'width', fields: { NUM: width } } },
    }) },
  });
  const outputs = Array.isArray(result) ? result : [result];
  if (!outputs.every(isNode)) throw new GradflowError('A module must return graph connections.');
  const model = graphModel(inputs, outputs, 'test');
  compileModel(model, 'sgd', 0.01, 'mse');
  const { params } = inspectModel(model);
  await tf.ready();
  const native = wireModel(model, 1);
  try {
    const values = tf.tidy(() => {
      const batch = data.map((row, i) => tf.tensor(row, [1, ...shapes[i]]));
      return asArray(native.predict(batch)).map(t => Array.from(t.dataSync()));
    });
    return { outputs: outputs.map(o => o.shape), params: params ?? 0, layers: model.layers.length, values };
  } finally {
    disposeNetwork(native);
  }
}
