import { afterEach, beforeAll, beforeEach, describe, expect, it } from 'vitest';
import '@tensorflow/tfjs-backend-cpu';
import * as tf from '@tensorflow/tfjs-core';
import type { LayersModel } from '@tensorflow/tfjs-layers';
import { addLayer, compileModel, confusionMatrix, disposeModel, evaluateAccuracy, evaluateLoss, newModel,
  predictHeads, readModelWeights, trainModel } from '../src/engine';
import { type Model, type Tensor, type Value } from '../src/ir';
import { manualValue } from '../src/manual';
import { restoreModel, serializeModel } from '../src/modelFile';
import { probeModel } from '../src/probe';
import { fromNested } from '../src/tensor';
import { configureTraining, trainingValue } from '../src/training';

beforeAll(async () => { await tf.setBackend('cpu'); await tf.ready(); });
let initial: number;
const models = new Set<Model>();
beforeEach(() => { initial = tf.memory().numTensors; });
afterEach(() => {
  models.forEach(disposeModel);
  models.clear();
  expect(tf.memory().numTensors).toBe(initial);
});
function track(model: Model) {
  models.add(model);
  return model;
}
const block = (name: string) => ({ type: 'gradflow_' + name, id: name });
const values = (args: Record<string, Value>) => (key: string, fallback?: Value) => args[key] ?? fallback;
const options = (MODEL: Model, name: string, args: Record<string, Value>) =>
  configureTraining(block('fit_' + name), values({ MODEL, ...args }));
const manual = (MODEL: Model, name: string, args: Record<string, Value> = {}) =>
  manualValue(block(name), values({ MODEL, ...args }));
const mask = (TARGETS: Tensor, MASK: Tensor) =>
  trainingValue(block('mask_targets'), values({ TARGETS, MASK })) as Tensor;
const fit = { epochs: 1, batchSize: 10 };
const native = (model: Model) => model.native as LayersModel;
const iterations = (model: Model) => native(model).optimizer.iterations;

function classifier(binary = false, activated = false) {
  const m = track(newModel());
  addLayer(m, { type: 'linear', units: binary ? 1 : 4 });
  if (activated) addLayer(m, { type: 'activation', name: binary ? 'sigmoid' : 'softmax' });
  return compileModel(m, 'adam', 0.02, binary ? 'bce' : 'crossentropy');
}

describe('class scores on the last axis', () => {
  const x = fromNested([[[1], [2], [3]], [[-2], [1], [2]]]);
  const labels = fromNested([[1, 0, 0], [1, 1, 0]]);
  const y = mask(labels, fromNested([[1, 0, 0], [1, 1, 1]]));
  it.each([false, true])('classifies tokens, ignores padding, and resumes with a partial vocabulary (activation %s)', async activated => {
    const m = classifier(false, activated);
    expect(Array.from(y.data)).toEqual([1, -1, -1, 1, 1, 0]);
    expect(labels.data[1]).toBe(0);
    options(m, 'holdout', { X: x, Y: y });
    const report = await trainModel(m, x, y, fit);
    const [pred] = predictHeads(m, x);
    expect(pred.shape).toEqual([2, 3, 4]);
    expect(pred.classNames?.length).toBe(4);
    let loss = 0, hits = 0;
    y.data.forEach((v, i) => {
      if (v === -1) return;
      const p = pred.data.slice(i * 4, i * 4 + 4);
      loss -= Math.log(p[v]) / 4;
      hits += Number(p.indexOf(Math.max(...p)) === v);
    });
    expect(evaluateAccuracy(m, x, y)).toBe(hits / 4);
    expect(evaluateLoss(m, x, y)).toBeCloseTo(loss, 5);
    expect(report.validationLosses![0]).toBeCloseTo(loss, 5);
    expect(report.validationAccs![0]).toBe(hits / 4);
    expect(confusionMatrix(m, x, y).flat().reduce((a, b) => a + b)).toBe(4);
    const probe = probeModel(m, x, { targets: y });
    expect(probe.outputs[0].classNames?.length).toBe(4);
    expect(probe.loss).toBeCloseTo(-Math.log(pred.data[1]), 5);
    manual(m, 'backward', { X: x, Y: y });
    expect(manual(m, 'batch_loss')).toBeCloseTo(loss, 5);
    const copy = track(await restoreModel(await serializeModel(m)));
    expect(predictHeads(copy, x)).toEqual([pred]);
    await trainModel(copy, x, y, { ...fit, resume: true });
    expect(iterations(copy)).toBe(2);
  });
  it.each([[false, false], [true, false], [true, true]])('classifies pixels (binary %s, activated %s)', async (binary, activated) => {
    const m = classifier(binary, activated);
    const image = fromNested([[[[1], [0]], [[0], [1]]]]);
    const ids = fromNested([[[0, -1], [1, 1]]]);
    await trainModel(m, image, ids, fit);
    const [pred] = predictHeads(m, image);
    const k = binary ? 2 : 4;
    expect(pred.shape).toEqual([1, 2, 2, k]);
    const p = pred.data;
    const loss = -(Math.log(p[0]) + Math.log(p[2 * k + 1]) + Math.log(p[3 * k + 1])) / 3;
    expect(evaluateLoss(m, image, ids)).toBeCloseTo(loss, 5);
    const probe = probeModel(m, image, { targets: ids });
    expect(probe.loss).toBeCloseTo(loss, 5);
    expect(probe.outputs[0]).toEqual(pred);
    expect(probeModel(m, image, { unit: 4 * k - 1 }).layers[0].weights[0].gradient).toBeDefined();
  });
  it('rejects incorrect shapes, labels and masks, and skips fully masked updates', async () => {
    expect(() => mask(y, fromNested([1]))).toThrow(/matching/);
    expect(() => mask(y, fromNested([[0, 0, 1], [1, 1, 2]]))).toThrow(/ignore/);
    const m = classifier();
    await expect(trainModel(m, x, fromNested([[1, 0], [1, 2]]), fit)).rejects.toThrow(/class IDs/);
    await expect(trainModel(m, x, fromNested([[0, 1, 4], [1, 2, 3]]), fit)).rejects.toThrow(/class ID/);
    const partial = fromNested([[-1, -1, -1], [0, 1, 2]]);
    await trainModel(m, x, partial, { epochs: 2, batchSize: 1 });
    expect(iterations(m)).toBe(2);
    const probe = probeModel(m, x, { targets: partial });
    expect(probe.loss).toBe(0);
    expect(probe.layers[0].weights[0].gradient?.data.every(n => n === 0)).toBe(true);
    await expect(trainModel(m, x, fromNested([[-1, -1, -1], [-1, -1, -1]]), fit)).rejects.toThrow(/unmasked/);
  });
  it('accumulates sparse targets with the effective batch denominator, even for an uneven last batch', async () => {
    const m = classifier();
    await trainModel(m, x, y, fit);
    const copy = track(await restoreModel(await serializeModel(m)));
    const full = fromNested([[[1], [2], [3]], [[-2], [1], [2]], [[0], [2], [1]]]);
    const targets = fromNested([[3, -1, -1], [0, 0, 1], [-1, 2, -1]]);
    options(copy, 'gradient', { CLIP: 0, ACCUMULATE: 3 });
    await trainModel(copy, full, targets, { ...fit, resume: true, batchSize: 2 });
    await trainModel(m, full, targets, { ...fit, resume: true });
    expect(iterations(copy)).toBe(2);
    const reference = await readModelWeights(m);
    (await readModelWeights(copy)).forEach((w, i) => w.values.forEach((v, j) => expect(v).toBeCloseTo(reference[i].values[j], 5)));
  });
});

describe('weighted branches and update controls', () => {
  it('trains a weighted sum, disables only the chosen branch and preserves its parameters through AdamW decay', async () => {
    const m = track(newModel());
    m.layers.push({ type: 'linear', units: 3 }, { type: 'linear', units: 1 }, { type: 'linear', units: 2 });
    m.graph = { inputs: [[1]], parents: [[-1], [0], [0]], outputs: [1, 2] };
    compileModel(m, 'adamw', 0.01, 'mse');
    m.compile = { ...m.compile!, headLosses: ['mse', 'crossentropy'] };
    const x = fromNested([[1], [2]]), y = [fromNested([1, 2]), fromNested([1, 0])];
    options(m, 'weight', { INDEX: 1, WEIGHT: 0.25 });
    options(m, 'weight', { INDEX: 2, WEIGHT: 2 });
    await trainModel(m, x, y, fit);
    const [r, p] = predictHeads(m, x);
    const loss = 0.25 * ((r.data[0] - 1) ** 2 + (r.data[1] - 2) ** 2) / 2 - Math.log(p.data[1]) - Math.log(p.data[2]);
    expect(evaluateLoss(m, x, y)).toBeCloseTo(loss, 5);
    manual(m, 'backward', { X: x, Y: y });
    expect(manual(m, 'batch_loss')).toBeCloseTo(loss, 5);
    expect(probeModel(m, x, { targets: y }).loss).toBeCloseTo(0.25 * (r.data[0] - 1) ** 2 - 2 * Math.log(p.data[1]), 5);
    options(m, 'weight', { INDEX: 2, WEIGHT: 0 });
    options(m, 'gradient', { CLIP: 0.5, ACCUMULATE: 2 });
    options(m, 'group', { FIRST: 1, LAST: 1, SCALE: 0 });
    const before = await readModelWeights(m);
    const copy = track(await restoreModel(await serializeModel(m)));
    expect(copy.training).toMatchObject({ clipNorm: 0.5, accumulate: 2, layerRates: [0, 1, 1] });
    expect(copy.compile?.lossWeights).toEqual([0.25, 0]);
    await trainModel(copy, x, y, { ...fit, resume: true, batchSize: 1 });
    const after = await readModelWeights(copy);
    expect(after.slice(0, 2)).toEqual(before.slice(0, 2));
    expect(after.slice(2, 4)).not.toEqual(before.slice(2, 4));
    expect(after.slice(4)).toEqual(before.slice(4));
    expect(iterations(copy)).toBe(2);
    const file = JSON.parse(await serializeModel(copy));
    file.compile.lossWeights = [-1, 2];
    await expect(restoreModel(JSON.stringify(file))).rejects.toThrow(/weights/);
  });
  it('clips one global norm and applies one layer multiplier to the whole optimizer update', async () => {
    const m = track(newModel());
    addLayer(m, { type: 'linear', units: 1 });
    compileModel(m, 'sgd', 1, 'mse');
    const x = fromNested([[1]]), y = fromNested([100]);
    options(m, 'gradient', { CLIP: 2, ACCUMULATE: 1 });
    options(m, 'group', { FIRST: 1, LAST: 1, SCALE: 0.25 });
    const start: number[] = [];
    await trainModel(m, x, y, { ...fit, beforeEpochReport: async (model, epoch) => {
      if (!epoch) start.push(...(await readModelWeights(model)).map(w => w.values[0]));
    } });
    const deltas = (await readModelWeights(m)).map((w, i) => w.values[0] - start[i]);
    expect(Math.hypot(...deltas)).toBeCloseTo(0.5, 5);
    expect(() => options(m, 'gradient', { ACCUMULATE: 0 })).toThrow(/positive/);
    expect(() => options(m, 'weight', { INDEX: 2 })).toThrow(/output/);
    expect(() => options(m, 'group', { FIRST: 0 })).toThrow(/range/);
  });

  it('flushes a short final accumulation window and keeps the update count after a checkpoint', async () => {
    const m = track(newModel());
    addLayer(m, { type: 'linear', units: 1 });
    compileModel(m, 'sgd', 0.1, 'mse');
    const x = fromNested([[1], [1], [1], [1], [1]]), y = fromNested([1, 1, 1, 1, 1]);
    options(m, 'gradient', { CLIP: 0, ACCUMULATE: 3 });
    await trainModel(m, x, y, { epochs: 1, batchSize: 1, beforeEpochReport: (model, epoch) => {
      if (!epoch) tf.tidy(() => {
        for (const w of native(model).trainableWeights) w.write(tf.zerosLike(w.read()));
      });
    } });
    expect(iterations(m)).toBe(2);
    for (const w of await readModelWeights(m)) expect(w.values[0]).toBeCloseTo(0.32, 6);
    const copy = track(await restoreModel(await serializeModel(m)));
    await trainModel(copy, x, y, { resume: true, epochs: 1, batchSize: 1 });
    expect(iterations(copy)).toBe(4);
    for (const w of await readModelWeights(copy)) expect(w.values[0]).toBeCloseTo(0.4352, 6);
  });
});
