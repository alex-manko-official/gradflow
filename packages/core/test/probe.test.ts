import { afterEach, beforeAll, beforeEach, describe, expect, it } from 'vitest';
import '@tensorflow/tfjs-backend-cpu';
import * as tf from '@tensorflow/tfjs-core';
import { addLayer, compileModel, disposeModel, evaluateLoss, newModel, predictHeads, readModelWeights, trainModel } from '../src/engine';
import { type LayerSpec, type LossName, type Model } from '../src/ir';
import { layerData } from '../src/nativeNetwork';
import { probeModel } from '../src/probe';
import { fromNested } from '../src/tensor';
import { serializeModel } from '../src/modelFile';

beforeAll(async () => { await tf.setBackend('cpu'); await tf.ready(); });
let start = 0;
const models = new Set<Model>();
beforeEach(() => { start = tf.memory().numTensors; });
afterEach(() => {
  for (const model of models) disposeModel(model);
  models.clear();
  expect(tf.memory().numTensors).toBe(start);
});

function build(layers: LayerSpec[], loss: LossName = 'mse') {
  const m = newModel();
  models.add(m);
  layers.forEach(l => addLayer(m, l));
  compileModel(m, 'adam', 0.01, loss);
  return m;
}
const dense = (units: number): LayerSpec => ({ type: 'linear', units });
const opts = { epochs: 1, batchSize: 2 };
const x = fromNested([[1], [2]]);
const y = fromNested([3, 5]);

describe('sample probes', () => {
  it('differentiates the loss of just the selected sample, including inside an epoch callback', async () => {
    const m = build([dense(1)]);
    const scores: number[] = [];
    await trainModel(m, x, y, { ...opts, epochs: 2, onEpoch: () => {
      const probe = probeModel(m, x, { sample: 1, targets: y });
      scores.push(probe.loss!);
    } });
    expect(scores).toHaveLength(2);
    const before = tf.memory().numTensors;
    const probe = probeModel(m, x, { sample: 1, targets: y });
    const output = probe.outputs[0].data[0];
    const residual = output - 5;
    expect(probe.loss).toBe(scores[1]);
    expect(probe.loss).toBeCloseTo(residual ** 2, 4);
    expect(probe.inputs[0].shape).toEqual([1, 1]);
    expect(probe.inputs[0].data[0]).toBe(2);
    expect(probe.targets![0].shape).toEqual([1]);
    expect(probe.layers[0].weights.map(w => w.name)).toEqual(['kernel', 'bias']);
    expect(probe.layers[0].weights[0].gradient?.data[0]).toBeCloseTo(4 * residual);
    expect(probe.layers[0].weights[1].gradient?.data[0]).toBeCloseTo(2 * residual);
    expect(tf.memory().numTensors).toBe(before);
  });

  it('shares parameter objects and sums gradient contributions across repeated applications', async () => {
    const m = build([dense(1), dense(1)]);
    m.weightGroups = ['tied', 'tied'];
    await trainModel(m, x, y, opts);
    const probe = probeModel(m, x, { sample: 1 });
    const [a, b] = probe.layers;
    const [w, bias] = a.weights;
    expect(w).toBe(b.weights[0]);
    expect(bias).toBe(b.weights[1]);
    expect(a.activation.data[0]).toBeCloseTo(2 * w.value.data[0] + bias.value.data[0]);
    expect(b.activation.data[0]).toBeCloseTo(a.activation.data[0] * w.value.data[0] + bias.value.data[0]);
    expect(w.gradient!.data[0]).toBeCloseTo(4 * w.value.data[0] + bias.value.data[0]);
    expect(bias.gradient!.data[0]).toBeCloseTo(w.value.data[0] + 1);
  });

  it.each(['crossentropy', 'bce'] as const)('reports normalized %s probabilities and selected-unit gradients', async loss => {
    const m = build([dense(loss === 'bce' ? 1 : 2)], loss);
    const labels = { ...fromNested([0, 1]), classNames: ['red', 'blue'] };
    await trainModel(m, x, labels, opts);
    const probe = probeModel(m, x, { sample: 1, unit: 1 });
    expect(probe.outputs[0].shape).toEqual([1, 2]);
    expect(probe.outputs[0].classNames).toEqual(['red', 'blue']);
    expect(probe.objective).toContain('blue');
    const p = probe.outputs[0].data[1];
    expect(p).toBeCloseTo(predictHeads(m, x)[0].data[3], 6);
    expect(probe.layers[0].weights[0].gradient!.data.at(-1)).toBeCloseTo(2 * p * (1 - p), 5);
    const reversed = { ...fromNested([1, 0]), classNames: ['blue', 'red'] };
    const inspected = probeModel(m, x, { sample: 1, targets: reversed });
    expect(inspected.targets![0].data[0]).toBe(1);
    expect(inspected.loss).toBeCloseTo(-Math.log(p), 5);
  });

  it('preserves BatchNorm statistics and optimizer state with Dropout disabled', async () => {
    const m = build([dense(3), { type: 'batchnorm' }, { type: 'dropout', rate: 0.5 }, dense(1)]);
    await trainModel(m, x, y, opts);
    const baseline = await serializeModel(m);
    const snapshots = await readModelWeights(m);
    const before = tf.memory().numTensors;
    for (let i = 0; i < 6; i++) {
      const probe = probeModel(m, x, { targets: y, gradients: !!(i % 2) });
      expect(probe.layers[1].activation).toEqual(probe.layers[2].activation);
      expect(probe.layers[1].weights.map(w => w.trainable)).toEqual([true, true, false, false]);
      expect(probe.layers.flatMap(layer => layer.weights.map(w => w.name))).toEqual(snapshots.map(w => w.name));
      for (const l of probe.layers) for (const w of l.weights) {
        expect(!!w.gradient).toBe(!!(i % 2) && w.trainable);
        w.value.data.fill(42);
      }
    }
    expect(await serializeModel(m)).toBe(baseline);
    expect(tf.memory().numTensors).toBe(before);
  });

  it('follows independent heads and gives disconnected parameters zero derivatives', async () => {
    const m = build([dense(1), dense(1)]);
    m.graph = { inputs: [[1], [1]], parents: [[-1], [-2]], outputs: [0, 1] };
    const inputs = [x, x], targets = [y, y];
    await trainModel(m, inputs, targets, opts);
    const probe = probeModel(m, inputs, { sample: 1, output: 1 });
    expect(probe.outputs).toHaveLength(2);
    expect(probe.layers[0].weights[0].gradient!.data[0]).toBe(0);
    expect(probe.layers[1].weights[0].gradient!.data[0]).toBe(2);
    const loss = probeModel(m, inputs, { targets });
    const a = fromNested([[1]]), b = fromNested([3]);
    expect(loss.loss).toBeCloseTo(evaluateLoss(m, [a, a], [b, b]), 5);
    expect(() => probeModel(m, inputs, { targets: y })).toThrow(/each model output/);
  });

  it('handles convolutional feature maps and all layer activations', async () => {
    const m = build([{ type: 'conv2d', filters: 2, kernel: 2, stride: 1, padding: 'valid', bias: true },
      { type: 'activation', name: 'relu' }, { type: 'globalavgpool2d' }, dense(1)]);
    const input = fromNested([[[[1], [2], [3]], [[0], [1], [2]], [[3], [4], [5]]]]);
    await trainModel(m, input, fromNested([1]), opts);
    const probe = probeModel(m, input);
    expect(probe.layers[0].activation.shape).toEqual([1, 2, 2, 2]);
    expect(probe.layers[0].weights[0].gradient!.shape).toEqual([2, 2, 1, 2]);
    for (const layer of probe.layers) {
      expect(layer.activation).toEqual(layerData(m, layer.index + 1, '', 'read', input));
    }
  });

  it.each(['rnn', 'lstm', 'gru'] as const)('collects %s recurrent kernel gradients and the full sequence', async type => {
    const m = build([{ type, units: 2, returnSequences: true }, { type: 'flatten' }, dense(1)]);
    const sequence = fromNested([[[1], [2], [3]]]);
    const target = fromNested([1]);
    await trainModel(m, sequence, target, opts);
    const layer = probeModel(m, sequence, { targets: target }).layers[0];
    expect(layer.activation.shape).toEqual([1, 3, 2]);
    const state = layer.weights.find(w => w.name === 'recurrent_kernel')!;
    expect(state.gradient!.shape).toEqual(state.value.shape);
    expect(state.gradient!.data.every(Number.isFinite)).toBe(true);
  });

  it('rejects invalid rows, heads, units, labels and models before allocating gradients', async () => {
    const m = build([dense(1)]);
    expect(() => probeModel(m, x)).toThrow(/Train or load/);
    await trainModel(m, x, y, opts);
    expect(() => probeModel(m, x, { sample: 2 })).toThrow(/sample/);
    expect(() => probeModel(m, x, { unit: 1 })).toThrow(/unit/);
    expect(() => probeModel(m, x, { output: 1 })).toThrow(/output/);
    expect(() => probeModel(m, x, { targets: fromNested([1]) })).toThrow(/same number/);
    expect(() => probeModel(m, fromNested([[1, 1]]))).toThrow(/features/);
  });
});

describe('attention coefficients', () => {
  it('matches the scaled attention matrix with known queries and keys', async () => {
    const m = build([{ type: 'attention' }, { type: 'flatten' }, dense(1)]);
    const input = fromNested([[[1, 0], [0, 1]]]);
    await trainModel(m, input, fromNested([0]), opts);
    const layer = probeModel(m, input).layers[0];
    const scores = layer.attention!;
    expect(scores.shape).toEqual([1, 1, 2, 2]);
    expect(scores.data[0]).toBeCloseTo(1 / (1 + Math.exp(-1 / Math.sqrt(2))), 6);
    // Identity values leave the distribution unchanged.
    expect(scores.data).toEqual(layer.activation.data);
  });

  it('uses the learned projections for multi-head attention with separate input sequences', async () => {
    const m = build([{ type: 'multihead_attention', heads: 2 }, { type: 'flatten' }, dense(1)]);
    m.graph = { inputs: [[2, 2], [3, 2], [3, 1]], parents: [[-1, -2, -3], [0], [1]], outputs: [2] };
    const q = fromNested([[[1, 2], [2, 1]]]);
    const k = fromNested([[[0, 0], [1, 0], [1, 1]]]);
    const v = fromNested([[[1], [2], [3]]]);
    const target = fromNested([0]);
    await trainModel(m, [q, k, v], target, opts);
    const layer = probeModel(m, [q, k, v], { targets: target }).layers[0];
    expect(layer.attention!.shape).toEqual([1, 2, 2, 3]);
    const w = (name: string) => layer.weights.find(weight => weight.name === name)!.value.data;
    const query = w('query_kernel')[0] + 2 * w('query_kernel')[2] + w('query_bias')[0];
    const keys = [0, w('key_kernel')[0], w('key_kernel')[0] + w('key_kernel')[2]];
    const scores = keys.map(key => Math.exp(query * key));
    expect(layer.attention!.data[0]).toBeCloseTo(scores[0] / (scores[0] + scores[1] + scores[2]), 5);
    for (let i = 0; i < 12; i += 3) {
      expect(Array.from(layer.attention!.data.slice(i, i + 3)).reduce((a, b) => a + b)).toBeCloseTo(1);
    }
  });

  it('masks padding, empty queries and future tokens, including a shorter input batch', async () => {
    const m = build([{ type: 'embedding', vocab: 4, dim: 4 },
      { type: 'masked_attention', heads: 2, causal: true }, { type: 'masked_mean' }, dense(1)]);
    m.graph = { inputs: [[3], [3]], parents: [[-1], [0, -2], [1, -2], [2]], outputs: [3] };
    const inputs = [fromNested([[1, 2, 0]]), fromNested([[1, 1, 0]])];
    const target = fromNested([2]);
    await trainModel(m, inputs, target, opts);
    const probe = probeModel(m, [fromNested([[1, 2]]), fromNested([[1, 1]])], { targets: target });
    const scores = probe.layers[1].attention!;
    expect(scores.shape).toEqual([1, 2, 3, 3]);
    for (const start of [0, 9]) {
      expect([...scores.data.slice(start, start + 3)]).toEqual([1, 0, 0]);
      expect(scores.data[start + 3] + scores.data[start + 4]).toBeCloseTo(1);
      expect(scores.data[start + 5]).toBe(0);
      expect([...scores.data.slice(start + 6, start + 9)]).toEqual([0, 0, 0]);
    }
  });
});
