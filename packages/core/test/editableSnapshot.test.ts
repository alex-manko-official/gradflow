import { beforeAll, expect, it } from 'vitest';
import '@tensorflow/tfjs-backend-cpu';
import * as tf from '@tensorflow/tfjs-core';
import { readNetworks } from '../src/blueprint';
import { newModel } from '../src/engine';
import { editableSnapshot } from '../src/editableSnapshot';
import { dynamicNetworkExample } from '../src/examples';
import { WorkspaceRunner } from '../src/interpreter';
import type { Model } from '../src/ir';
import { MATH_EXAMPLES } from '../src/mathExamples';
import { checkNetwork } from '../src/networkCheck';
import { writeNetwork } from '../src/networkEdit';

beforeAll(async () => { await tf.setBackend('cpu'); await tf.ready(); });
const controls = { isStopped: () => false, waitIfPaused: async () => {} };

async function copyModel(model: Model) {
  const snapshot = editableSnapshot(model);
  expect(snapshot.kind).toBe('fresh');
  expect(checkNetwork(snapshot).problems).toEqual([]);
  const workspace = writeNetwork({}, snapshot);
  const [declaration] = readNetworks(workspace);
  expect(declaration.locked).toBeUndefined();
  expect(checkNetwork(declaration).problems).toEqual([]);
  const runner = new WorkspaceRunner(workspace, { onError: e => { throw e; } }, controls);
  try {
    await runner.run();
    const result = runner.context.globals.get('model') as Model;
    expect(result.native).toBeUndefined();
    expect(result.compile).toBeNull();
    return result;
  } finally { runner.dispose(); }
}

it('materializes a loop at its observed depth while keeping the dynamic source untouched', async () => {
  const state = dynamicNetworkExample();
  const original = structuredClone(state);
  const runner = new WorkspaceRunner(state, { onInput: async () => 2, onError: e => { throw e; } }, controls);
  try {
    await runner.run();
    const model = runner.context.globals.get('model') as Model;
    const plan = editableSnapshot(model);
    const appended = writeNetwork(state, plan);
    const all = readNetworks(appended);
    expect(all[0].requiresRun).toBe(true);
    expect(all.at(-1)?.locked).toBeUndefined();
    expect(state).toEqual(original);
    const copy = await copyModel(model);
    expect(copy.graph?.inputs).toEqual([model.inputShape]);
    expect(copy.layers).toEqual(model.layers);
  } finally { runner.dispose(); }
});

it.each(MATH_EXAMPLES)('retains the complete $name DAG without fitted weights', async ({ workspace }) => {
  const runner = new WorkspaceRunner(workspace(), { onError: e => { throw e; } }, controls);
  try {
    await runner.run();
    const model = runner.context.globals.get('model') as Model;
    const copy = await copyModel(model);
    expect(copy.graph).toEqual(model.graph);
    expect(copy.layers).toEqual(model.layers);
    expect(copy.layerIds?.some(id => model.layerIds?.includes(id))).toBe(false);
  } finally { runner.dispose(); }
});

it('preserves spatial options, branch order, formulas, sequence modes and output order', async () => {
  const source = newModel();
  source.layers.push(
    { type: 'up2d', method: 'bilinear', scale: 3 },
    { type: 'conv2d', filters: 2, kernel: 1, stride: 1, padding: 'valid', bias: false },
    { type: 'formula_activation', formula: ['x', 'weight', 'mul', 2, 'add', 'sigmoid'] },
    { type: 'merge', op: 'concat', axis: 2 },
    { type: 'reshape', shape: [36, 4] },
    { type: 'gru', units: 7, returnSequences: true },
    { type: 'dropout', rate: 0.4 },
  );
  source.graph = { inputs: [[2,2,1]], parents: [[-1],[0],[1],[2,1],[3],[4],[5]], outputs: [6, 2] };
  const copied = await copyModel(source);
  expect(copied.graph).toEqual(source.graph);
  expect(copied.layers).toEqual(source.layers);
});

it('resolves automatic Dense sizing and keeps an explicit activation on hidden legacy layers', async () => {
  const model = newModel();
  model.inputShape = [3];
  model.compile = { optimizer: 'adam', lr: 0.01, loss: 'crossentropy' };
  model.classNames = ['first', 'second'];
  model.layers.push({ type: 'dense', units: 5, activation: 'relu' }, { type: 'dense', units: 9, activation: 'tanh' });
  const result = await copyModel(model);
  expect(result.layers).toEqual([{ type: 'linear', units: 5 }, { type: 'activation', name: 'relu' }, { type: 'linear', units: 2 }]);
});

it('rejects unknown shapes, unsupported layers and unrepresentable weight sharing', () => {
  const model = newModel();
  expect(() => editableSnapshot(model)).toThrow(/at least one layer/);
  model.layers.push({ type: 'linear', units: 3 }, { type: 'linear', units: 3 });
  expect(() => editableSnapshot(model)).toThrow(/input shape/);
  model.inputDim = 3;
  model.weightGroups = ['same', 'same'];
  expect(() => editableSnapshot(model)).toThrow(/shared weights/);
  delete model.weightGroups;
  model.layers.push({ type: 'unsupported' } as never);
  expect(() => editableSnapshot(model)).toThrow(/no editable block/);
});
