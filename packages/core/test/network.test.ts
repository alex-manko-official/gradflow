import { afterEach, beforeAll, describe, expect, it } from 'vitest';
import '@tensorflow/tfjs-backend-cpu';
import * as tf from '@tensorflow/tfjs-core';
import type { Sequential } from '@tensorflow/tfjs-layers';
import {
  addLayer, compileModel, denseLayer, disposeModel, evaluateAccuracy, evaluateLoss, featuresTensor, labelsTensor,
  newModel, probabilities, regressionValues, reshapeLayer, trainModel,
} from '../src/engine';
import { loadXor } from '../src/datasets';
import { ACTIVATIONS, type LayerSpec, type LossName, type Model, type OptimizerName, type Value } from '../src/ir';
import { fromNested } from '../src/tensor';
import { compileNetwork, inspectModel, newNetworkValue } from '../src/network';
import { networkExpression, networkCompile } from '../src/networkPython';
import type { AstBlock } from '../src/interpreter';

beforeAll(async () => {
  await tf.setBackend('cpu');
  await tf.ready();
});

const xor = loadXor();
const x = featuresTensor(xor);
const y = labelsTensor(xor);
const opts = { batchSize: 4, epochs: 2 };
const linear = (units: number): LayerSpec => ({ type: 'linear', units });
const models = new Set<Model>();
afterEach(() => {
  models.forEach(disposeModel);
  models.clear();
});

function read(values: Record<string, Value>) {
  return (key: string, fallback?: Value) => values[key] ?? fallback;
}

function stack(layers: LayerSpec[], loss: LossName, optimizer: OptimizerName = 'adam') {
  const values = Object.fromEntries(layers.map((layer, i) => ['LAYER' + i, layer]));
  const model = newNetworkValue({ id: 'net', type: 'gradflow_sequential', fields: { COUNT: layers.length } }, read(values));
  const opt = newNetworkValue({ id: 'opt', type: 'gradflow_optimizer_' + optimizer }, read({ LR: 0.02 }));
  const objective = newNetworkValue({ id: 'loss', type: 'gradflow_loss_' + loss }, read({}));
  const compiled = compileNetwork({ id: 'compile', type: 'gradflow_compile_network' }, read({ MODEL: model, OPTIMIZER: opt, LOSS: objective }));
  models.add(compiled);
  return compiled;
}

describe('explicit layers', () => {
  it.each(Object.keys(ACTIVATIONS))('trains through %s as a standalone activation', async name => {
    const activation = newNetworkValue({ id: 'act', type: 'gradflow_' + name }, read({}));
    const model = stack([linear(4), activation as LayerSpec, linear(2)], 'crossentropy');
    const report = await trainModel(model, x, y, opts);
    expect(report.losses.every(Number.isFinite)).toBe(true);
    expect(report.accs.every(Number.isFinite)).toBe(true);
    expect((model.native as Sequential).layers.length).toBe(3);
  });

  it('inspects feature widths and trainable parameters across reshape, flatten and batch norm', async () => {
    const layers: LayerSpec[] = [reshapeLayer([1, 2]), { type: 'flatten' }, linear(4), { type: 'batchnorm' }, linear(2)];
    const model = stack(layers, 'crossentropy', 'adamw');
    expect(inspectModel(model).layers[0].input).toBeNull();
    await trainModel(model, x, y, opts);
    const info = inspectModel(model);
    expect(info.layers.map(l => l.output)).toEqual([[1, 2], [2], [4], [4], [2]]);
    expect(info.layers.map(l => l.params)).toEqual([0, 0, 12, 8, 10]);
    expect(info.params).toBe(30);
    expect(info.params).toBe((model.native as Sequential).trainableWeights.reduce((s, w) => s + w.read().size, 0));
    expect(info.optimizer).toBe('AdamW');
  });

  it('rejects a wrong output width without silently rewriting the user’s network', async () => {
    const model = stack([linear(3)], 'crossentropy');
    await expect(trainModel(model, x, y, { ...opts, blockId: 'train' })).rejects.toMatchObject({ blockId: 'train', message: /needs 2/ });
    expect(model.layers).toEqual([linear(3)]);
    expect(() => stack([linear(3)], 'mse')).toThrow(/needs 1/);
    expect(() => stack([linear(2), { type: 'activation', name: 'sigmoid' }], 'crossentropy')).toThrow(/softmax/);
    expect(() => newNetworkValue({ id: 's', type: 'gradflow_sequential' }, read({ LAYER0: linear(2) }))).toThrow(/slot 2/);
    await expect(trainModel(stack([reshapeLayer([2, 2]), linear(2)], 'crossentropy'), x, y, opts)).rejects.toThrow(/preserve 2/);
  });

  it('keeps auto sizing only for the old compound Dense block', async () => {
    const model = newModel();
    addLayer(model, denseLayer(8, 'relu'));
    compileModel(model, 'adam', 0.01, 'crossentropy', 2);
    await trainModel(model, x, y, opts);
    expect(inspectModel(model).layers[0].output).toEqual([2]);
    addLayer(model, linear(2));
    expect(model.compile).toBeNull();
    expect(model.native).toBeUndefined();
  });

  it.each(['adam', 'adamw', 'sgd', 'rmsprop'] as const)('releases %s state and weights but preserves the inspector', async optimizer => {
    const before = tf.memory().numTensors;
    const model = stack([{ type: 'flatten' }, linear(4), { type: 'batchnorm' }, linear(2)], 'crossentropy', optimizer);
    await trainModel(model, x, y, opts);
    probabilities(model, x);
    evaluateLoss(model, x, y);
    const snapshot = inspectModel(model);
    disposeModel(model);
    expect(model.native).toBeUndefined();
    expect(model.status).toBe('trained');
    expect(inspectModel(model)).toEqual(snapshot);
    expect(tf.memory().numTensors).toBe(before);
  });

  it('disposes unfinished weights after cancellation or an error during training', async () => {
    const before = tf.memory().numTensors;
    const model = stack([linear(2)], 'crossentropy');
    const empty = await trainModel(model, x, y, { ...opts, shouldContinue: () => false });
    expect(empty.epochs).toBe(0);
    expect(model.native).toBeUndefined();
    expect(model.status).toBe('compiled');
    await expect(trainModel(model, x, y, { ...opts, onEpoch: () => { throw new Error('test interruption'); } })).rejects.toThrow(/test interruption/);
    expect(model.native).toBeUndefined();
    expect(tf.memory().numTensors).toBe(before);
  });
});

describe('objectives and inference', () => {
  it('validates binary labels and mismatched evaluation inputs', async () => {
    const model = stack([linear(1)], 'bce');
    await expect(trainModel(model, x, fromNested([0, 1, 2, 0]), opts)).rejects.toThrow(/binary labels/);
    await trainModel(model, x, y, opts);
    expect(() => evaluateAccuracy(model, x, fromNested([1, 0]))).toThrow(/does not match/);
    expect(() => probabilities(model, fromNested([[1]]))).toThrow(/expects 2 features/);
  });
  it.each([
    ['crossentropy', false], ['crossentropy', true], ['bce', false], ['bce', true],
  ] as const)('maps %s outputs to probabilities exactly once (explicit activation: %s)', async (loss, explicit) => {
    const layers: LayerSpec[] = [linear(loss === 'bce' ? 1 : 2)];
    if (explicit) layers.push({ type: 'activation', name: loss === 'bce' ? 'sigmoid' : 'softmax' });
    const model = stack(layers, loss, 'rmsprop');
    const report = await trainModel(model, x, y, opts);
    expect(report.accs.every(Number.isFinite)).toBe(true);
    const probs = probabilities(model, x);
    for (const [a, b] of probs) {
      expect(a).toBeGreaterThanOrEqual(0);
      expect(b).toBeGreaterThanOrEqual(0);
      expect(a + b).toBeCloseTo(1, 5);
    }
    const expected = -probs.reduce((s, row, i) => s + Math.log(row[y.data[i]]), 0) / 4;
    expect(evaluateLoss(model, x, y)).toBeCloseTo(expected, 4);
  });

  it.each(['mse', 'mae', 'huber'] as const)('reports %s in target units, without fictitious accuracy', async loss => {
    const model = stack([linear(1)], loss, 'sgd');
    const target = fromNested([1, -3, 5, 0]);
    const report = await trainModel(model, x, target, opts);
    expect(report.accs.every(Number.isNaN)).toBe(true);
    const predictions = regressionValues(model, x);
    expect(predictions).toHaveLength(4);
    const errors = predictions.map((p, i) => Math.abs(p - target.data[i]));
    const terms = errors.map(e => loss === 'mse' ? e * e : loss === 'mae' ? e : e <= 1 ? e * e / 2 : e - 0.5);
    expect(evaluateLoss(model, x, target)).toBeCloseTo(terms.reduce((s, v) => s + v, 0) / 4, 5);
    expect(() => evaluateAccuracy(model, x, target)).toThrow(/classification/);
    expect(() => probabilities(model, x)).toThrow(/classification/);
  });
});

it('emits PyTorch layers, optimizers and losses with consistent output semantics', () => {
  const literal = (block: AstBlock | null) => String(block?.fields?.NUM ?? 'model');
  const layer = (units: number) => ({
    block: { type: 'gradflow_linear', inputs: { UNITS: { shadow: { type: 'math_number', fields: { NUM: units } } } } },
  });
  const sequence = {
    type: 'gradflow_sequential', inputs: {
      LAYER0: layer(8), LAYER1: { block: { type: 'gradflow_leaky_relu' } }, LAYER2: layer(2),
    },
  } as unknown as AstBlock;
  const py = networkExpression(sequence, literal);
  expect(py).toContain('nn.LazyLinear(8)');
  expect(py).toContain('nn.LeakyReLU()');
  expect(py).toContain('nn.Linear(8, 2)');
  const compile = { type: 'gradflow_compile_network', inputs: {
    OPTIMIZER: { block: { type: 'gradflow_optimizer_adamw' } },
    LOSS: { block: { type: 'gradflow_loss_crossentropy' } },
  } } as unknown as AstBlock;
  expect(networkCompile(compile, literal)).toEqual([
    'optimizer = optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.01)', 'loss_fn = nn.CrossEntropyLoss()',
  ]);
  expect(networkCompile(compile, literal, 'softmax')[1]).toContain('nn.NLLLoss()');
  const reshape = {
    type: 'gradflow_reshape', inputs: { SHAPE: { block: { type: 'text', fields: { TEXT: '2 × 4' } } } },
  } as unknown as AstBlock;
  expect(networkExpression(reshape, literal)).toContain('nn.Unflatten(1, tuple([2,4]))');
});
