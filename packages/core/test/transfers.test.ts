import { afterEach, beforeAll, beforeEach, describe, expect, it } from 'vitest';
import '@tensorflow/tfjs-backend-cpu';
import * as tf from '@tensorflow/tfjs-core';
import type { LayersModel } from '@tensorflow/tfjs-layers';
import { addLayer, compileModel, disposeModel, newModel, readModelWeights, trainModel, weightSlots } from '../src/engine';
import { setFrozen } from '../src/freeze';
import type { Model } from '../src/ir';
import { restoreModel, serializeModel } from '../src/modelFile';
import { fromNested } from '../src/tensor';
import { inspectTransfer, transferWeights } from '../src/transfers';
import { previewFrame, WeightTimeline } from '../src/timeline';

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
const x = fromNested([[1, 2], [2, 1]]), y = fromNested([1, 0]);
const fit = { epochs: 1, batchSize: 2 };
async function make(width: number, insert = false) {
  const model = track(newModel());
  if (insert) addLayer(model, { type: 'activation', name: 'relu' }, 'relu');
  addLayer(model, { type: 'linear', units: width }, 'encoder');
  addLayer(model, { type: 'linear', units: 1 }, 'output');
  compileModel(model, 'adam', 0.01, 'mse');
  await trainModel(model, x, y, fit);
  return model;
}
const native = (m: Model) => m.native as LayersModel;

describe('weight transfer', () => {
  it('recognizes moved blocks from Files, keeps locks and starts a fresh optimizer history on Resume', async () => {
    const source = track(await restoreModel(await serializeModel(await make(3))));
    const target = await make(3, true);
    expect(source.layerIds).toEqual(['encoder', 'output']);
    setFrozen(target, 0, [0]);
    const original = await readModelWeights(target);
    const from = await readModelWeights(source);
    const result = inspectTransfer(source, target);
    expect(result.slots[0]).toMatchObject({ layer: 1, sourceLayer: 0, match: 'block', copied: 5, total: 6 });
    expect(result.copied).toBe(result.total - 1);
    expect(await readModelWeights(target)).toEqual(original);
    expect(transferWeights(source, target)).toEqual(result);
    expect(await readModelWeights(source)).toEqual(from);
    const copied = await readModelWeights(target);
    expect(copied[0].values[0]).toBe(original[0].values[0]);
    expect(copied[0].values.slice(1)).toEqual(from[0].values.slice(1));
    expect(target.history).toBeUndefined();
    expect(native(target).optimizer.iterations).toBe(0);
    const loaded = track(await restoreModel(await serializeModel(target)));
    expect(loaded.frozen).toEqual({ 0: [0] });
    expect(loaded.warmStart).toBe(true);
    let atStart;
    const report = await trainModel(loaded, x, y, { ...fit, resume: true, beforeEpochReport: async (model, epoch) => {
      if (!epoch) atStart = await readModelWeights(model);
    } });
    expect(atStart).toEqual(copied);
    expect((await readModelWeights(loaded))[0].values[0]).toBe(original[0].values[0]);
    expect(report.epochs).toBe(1);
    expect(native(loaded).optimizer.iterations).toBe(1);
    expect(loaded.warmStart).toBeUndefined();
    expect(track(await restoreModel(await serializeModel(loaded))).trainedEpoch).toBe(1);
  });

  it('copies coordinates across width changes and keeps the selected timeline snapshot intact', async () => {
    const source = await make(2);
    tf.tidy(() => { weightSlots(native(source))[0].variable.write(tf.tensor2d([[1, 2], [3, 4]])); });
    const timeline = new WeightTimeline();
    const trace = timeline.finish(await make(3));
    const frame = trace.current!;
    const original = frame.weights[0].values.slice();
    const target = track(previewFrame(trace.model, frame.weights));
    const strict = inspectTransfer(source, target);
    expect(strict.copied).toBe(1);
    expect(strict.slots[0].copied).toBe(0);
    const report = transferWeights(source, target, true);
    expect(report.copied).toBe(9);
    const after = await readModelWeights(target);
    expect(Array.from(after[0].values)).toEqual([1, 2, original[2], 3, 4, original[5]]);
    expect(frame.weights[0].values).toEqual(original);
  });

  it('uses position for old files, skips inserted blocks and rejects empty transfers atomically', async () => {
    const m = await make(2), other = await make(2);
    delete m.layerIds;
    expect(inspectTransfer(m, other).slots.every(s => s.match === 'position')).toBe(true);
    m.layerIds = ['encoder', 'replaced'];
    expect(inspectTransfer(m, other).slots.at(-1)?.copied).toBe(0);
    setFrozen(other, 0, [0, 1, 2, 3]);
    setFrozen(other, 1, [0, 1]);
    const before = native(other);
    expect(() => transferWeights(m, other)).toThrow(/matching/);
    expect(native(other)).toBe(before);
    expect(() => transferWeights(other, other)).toThrow(/separate/);
    const file = JSON.parse(await serializeModel(other));
    file.layerIds = [null];
    await expect(restoreModel(JSON.stringify(file))).rejects.toThrow(/references/);
  });
});
