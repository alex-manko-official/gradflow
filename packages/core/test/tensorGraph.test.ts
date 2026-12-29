import { beforeAll, expect, it } from 'vitest';
import '@tensorflow/tfjs-backend-cpu';
import * as tf from '@tensorflow/tfjs-core';
import { program } from '../src/advancedExamples';
import { compileModel, disposeModel, installModelWeights, predictHeads } from '../src/engine';
import { graphModel } from '../src/graph';
import { WorkspaceRunner } from '../src/interpreter';
import { isNode, type GraphNode, type Model, type Tensor, type Value } from '../src/ir';
import { restoreModel, serializeModel } from '../src/modelFile';
import { fromNested } from '../src/tensor';
import { evalTensorOp } from '../src/tensorOps';

beforeAll(async () => { await tf.setBackend('cpu'); await tf.ready(); });

function operation(kind: string, inputs: Record<string, Value>, OP?: string) {
  return evalTensorOp({ type: 'gradflow_tensor_' + kind, id: 'tensor_' + kind, fields: { OP } },
    (name, fallback) => inputs[name] ?? fallback);
}

const matrix: GraphNode = { kind: 'node', parents: [], shape: [2,3], blockId: 'data' };
const cases: [string, Record<string, Value>][] = [
  ['flatten', {}], ['reshape', { SHAPE: '-1,2' }], ['transpose', { AXIS: -1, OTHER: 0 }],
  ['unsqueeze', { AXIS: -1 }], ['squeeze', { AXIS: 'all' }], ['get', { INDICES: [-1, 0] }],
  ['select', { AXIS: -1, INDEX: 1 }], ['slice', { AXIS: 1, START: -2, END: 7 }],
  ['sum', { AXIS: 'all' }], ['mean', { AXIS: 1 }], ['min', { AXIS: 0 }], ['max', { AXIS: -1 }],
];

it.each(cases)('computes %s per sample, preserving batch and matching the ordinary tensor result', (op, args) => {
  const baseline = tf.memory().numTensors;
  const samples = [[[1,2,3],[4,5,6]], [[7,8,9],[10,11,12]]];
  const result = operation(op, { TENSOR: matrix, ...args });
  if (!isNode(result)) throw new Error('Expected a graph node.');
  expect(result.blockId).toBe('tensor_' + op);
  const model = compileModel(graphModel([matrix], [result], 'test'), 'sgd', 0.02, 'mse');
  try {
    installModelWeights(model, []);
    const [prediction] = predictHeads(model, fromNested(samples));
    const expected = samples.flatMap(row => {
      const v = operation(op, { TENSOR: fromNested(row), ...args });
      return typeof v === 'number' ? [v] : [...(v as Tensor).data];
    });
    expect(prediction.shape).toEqual([2, ...result.shape]);
    expect([...prediction.data]).toEqual(expected);
  } finally { disposeModel(model); }
  expect(tf.memory().numTensors).toBe(baseline);
});

it('preserves ordered operands, shape inference and branch identity', () => {
  const vector: GraphNode = { ...matrix, shape: [3] };
  expect(operation('dimensions', { TENSOR: matrix })).toEqual([2,3]);
  expect(operation('binary', { A: matrix, B: vector }, 'add')).toMatchObject({
    layer: { type: 'op_binary', op: 'add' }, shape: [2,3],
  });
  expect(operation('binary', { A: 10, B: matrix }, 'sub')).toMatchObject({ layer: { formula: [10, 'x', 'sub'] } });
  expect(operation('binary', { A: matrix, B: 3 }, 'div')).toMatchObject({ layer: { formula: ['x', 3, 'div'] } });
  expect(operation('binary', { A: matrix, B: 0.25 }, 'mul')).toMatchObject({ layer: { type: 'op_scale', factor: 0.25 } });
  expect(operation('dot', { A: vector, B: vector })).toMatchObject({ shape: [1] });
  expect(operation('matmul', { A: matrix, B: vector })).toMatchObject({ shape: [2] });
  expect(operation('stack', { A: matrix, B: matrix, AXIS: -1 })).toMatchObject({ shape: [2,3,2] });
  const merge = operation('concat', { A: matrix, B: matrix, AXIS: -1 }) as GraphNode;
  expect(merge.shape).toEqual([2,6]);
  expect(merge.parents[0]).toBe(matrix);
  expect(merge.parents[1]).toBe(matrix);
});

it('reports unsupported mixes against the source tensor block', () => {
  expect(() => operation('binary', { A: matrix, B: fromNested([1]) })).toThrow(/mix/);
  expect(() => operation('binary', { A: matrix, B: 0 }, 'div')).toThrow(/zero/);
  expect(() => operation('binary', { A: matrix, B: 3 }, 'pow')).toThrow(/Graph arithmetic/);
  expect(() => operation('argmax', { TENSOR: matrix })).toThrow(/data tensor/);
  expect(() => operation('slice', { TENSOR: matrix, STEP: 2 })).toThrow(/step 1/);
  expect(() => operation('dot', { A: matrix, B: matrix })).toThrow(/vectors/);
  expect(() => operation('matmul', { A: matrix, B: matrix })).toThrow(expect.objectContaining({ blockId: 'tensor_matmul' }));
});

it('trains and restores a network assembled directly with ordinary matmul and elementwise blocks', async () => {
  const baseline = tf.memory().numTensors;
  const { op, text, number, get, set, tensor, workspace, train } = program('tensor_graph');
  const state = workspace(
    set('samples', tensor([[-1], [1]])), set('targets', tensor([0,2])),
    set('input', op('graph_input', { SHAPE: number(1) })),
    set('weights', op('graph_apply', {
      LAYER: op('op_parameter', { SHAPE: text('in, 1') }, { NAME: 'W', INIT: 'zeros' }), SOURCE: get('input'),
    })),
    set('result', op('tensor_binary', {
      A: op('tensor_matmul', { A: get('input'), B: get('weights') }), B: number(1),
    }, { OP: 'add' })),
    set('model', op('graph_model', { INPUTS: get('input'), OUTPUTS: get('result') })),
    ...train('mse', 65, 2),
  );
  const runner = new WorkspaceRunner(state, { onError: e => { throw e; } },
    { isStopped: () => false, waitIfPaused: async () => {} });
  let copy: Model | undefined;
  try {
    await runner.run();
    const model = runner.context.globals.get('model') as Model;
    expect(model.layers.map(l => l.type)).toEqual(['op_parameter', 'op_matmul', 'formula_activation']);
    copy = await restoreModel(await serializeModel(model));
    const samples = fromNested([[-1], [1]]);
    const [result] = predictHeads(copy, samples);
    expect(result.data[0]).toBeCloseTo(0, 0);
    expect(result.data[1]).toBeCloseTo(2, 0);
    expect(predictHeads(model, samples)).toEqual([result]);
  } finally {
    if (copy) disposeModel(copy);
    runner.dispose();
  }
  expect(tf.memory().numTensors).toBe(baseline);
});
