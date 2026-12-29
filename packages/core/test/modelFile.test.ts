import { afterEach, beforeAll, describe, expect, it } from 'vitest';
import '@tensorflow/tfjs-backend-cpu';
import * as tf from '@tensorflow/tfjs-core';
import {
  addLayer, compileModel, confusionMatrix, denseLayer, disposeModel, evaluateAccuracy, evaluateLoss, featuresTensor, installModelWeights,
  labelsTensor, newModel, probabilities, readModelWeights, regressionValues, trainModel,
} from '../src/engine';
import { loadXor } from '../src/datasets';
import { fromNested } from '../src/tensor';
import { inspectModel } from '../src/network';
import {
  MODEL_FILE_MAX_BYTES, restoreModel, restoreWeights, serializeModel, serializeWeights,
} from '../src/modelFile';
import {
  ACTIVATIONS, type ActivationName, type Dataset, type LayerSpec, type LossName, type Model, type OptimizerName,
} from '../src/ir';

beforeAll(async () => {
  await tf.setBackend('cpu');
  await tf.ready();
});

const live = new Set<Model>();
function track(model: Model) {
  live.add(model);
  return model;
}
afterEach(() => {
  live.forEach(disposeModel);
  live.clear();
});

const data = { ...loadXor(), featureNames: ['длина', 'ширина [см], "x"'], classes: ['нет', 'да'] };
const x = featuresTensor(data);
const y = labelsTensor(data);
const opts = { epochs: 3, batchSize: 4 };
const linear = (units: number): LayerSpec => ({ type: 'linear', units });
const act = (name: ActivationName): LayerSpec => ({ type: 'activation', name });

function make(layers: LayerSpec[], loss: LossName = 'crossentropy', optimizer: OptimizerName = 'adam') {
  const model = track(newModel());
  layers.forEach(l => addLayer(model, l));
  compileModel(model, optimizer, 0.02, loss);
  return model;
}

describe('portable Eidovel models', () => {
  it('reads legacy models and weights and writes Eidovel files', async () => {
    const model = make([linear(2)]);
    await trainModel(model, x, y, opts);
    const legacyModel = JSON.parse(await serializeModel(model));
    const legacyWeights = JSON.parse(await serializeWeights(model));
    legacyModel.format = 'gradflow.model';
    legacyWeights.format = 'gradflow.weights';
    const restored = track(await restoreModel(JSON.stringify(legacyModel)));
    const target = make([linear(2)]);
    await restoreWeights(target, JSON.stringify(legacyWeights));
    expect(probabilities(restored, x)).toEqual(probabilities(model, x));
    expect(probabilities(target, x)).toEqual(probabilities(model, x));
    expect(JSON.parse(await serializeModel(restored)).format).toBe('eidovel.model');
    expect(JSON.parse(await serializeWeights(target)).format).toBe('eidovel.weights');
  });

  it('aligns a second file’s class names with the restored output order for evaluation', async () => {
    const model = make([linear(2)]);
    await trainModel(model, x, y, opts);
    const restored = track(await restoreModel(await serializeModel(model)));
    const reversed = labelsTensor({ ...data, classes: data.classes.slice().reverse(), labels: data.labels.map(i => 1 - i) });
    expect(evaluateAccuracy(restored, x, reversed)).toBe(evaluateAccuracy(model, x, y));
    expect(evaluateLoss(restored, x, reversed)).toBe(evaluateLoss(model, x, y));
    expect(confusionMatrix(restored, x, reversed)).toEqual(confusionMatrix(model, x, y));
    expect(() => evaluateLoss(restored, x, { ...y, classNames: ['unknown', 'да'] })).toThrow(/unknown class/);
  });

  it('round-trips the architecture, all activation types and BatchNorm buffers without retraining', async () => {
    const model = make([
      { type: 'reshape', shape: [1, 2] }, { type: 'flatten' }, linear(5), { type: 'batchnorm' },
      ...Object.keys(ACTIVATIONS).map(key => act(key as ActivationName)),
      { type: 'dropout', rate: 0.25 }, linear(2), act('softmax'),
    ], 'crossentropy', 'adamw');
    await trainModel(model, x, y, opts);
    const predicted = probabilities(model, x);
    const text = await serializeModel(model);
    const file = JSON.parse(text);
    expect(file).toMatchObject({
      format: 'eidovel.model', version: 1, encoding: 'base64-f32le', inputDim: 2,
      featureNames: data.featureNames, classNames: data.classes, layers: model.layers, compile: model.compile,
    });
    expect(file.weights.map((w: { name: string }) => w.name)).toEqual([
      'kernel', 'bias', 'gamma', 'beta', 'moving_mean', 'moving_variance', 'kernel', 'bias',
    ]);
    const result = track(await restoreModel(text));
    expect(result.id).not.toBe(model.id);
    expect(result.status).toBe('trained');
    expect(inspectModel(result)).toEqual(inspectModel(model));
    expect(probabilities(result, x)).toEqual(predicted);
    expect(evaluateLoss(result, x, y)).toEqual(evaluateLoss(model, x, y));
    expect(await serializeModel(result)).toBe(text);
    disposeModel(result);
    expect(probabilities(model, x)).toEqual(predicted);
  });

  it.each([true, false])('keeps BCE inference with explicit Sigmoid = %s', async explicit => {
    const model = make([linear(1), ...(explicit ? [act('sigmoid')] : [])], 'bce', 'rmsprop');
    await trainModel(model, x, y, opts);
    const restored = track(await restoreModel(await serializeModel(model)));
    expect(probabilities(restored, x)).toEqual(probabilities(model, x));
    expect(() => probabilities(restored, { ...x, featureNames: data.featureNames.slice().reverse() })).toThrow(/column order/);
    expect(probabilities(restored, fromNested(data.features))).toEqual(probabilities(model, x));
  });

  it.each(['mse', 'mae', 'huber'] as const)('preserves fractional labels and %s regression outputs', async loss => {
    const ds: Dataset = { ...data, classes: [], labels: [0.125, -1.5, 0.25, 2.75] };
    const labels = labelsTensor(ds);
    expect(labels.dtype).toBe('float32');
    expect(Array.from(labels.data)).toEqual(ds.labels);
    const model = make([linear(1)], loss, 'sgd');
    await trainModel(model, featuresTensor(ds), labels, opts);
    const restored = track(await restoreModel(await serializeModel(model)));
    expect(restored.classNames).toBeUndefined();
    expect(regressionValues(restored, x)).toEqual(regressionValues(model, x));
    expect(evaluateLoss(restored, x, labels)).toEqual(evaluateLoss(model, x, labels));
    const replacement = make([linear(1)], loss);
    await restoreWeights(replacement, await serializeWeights(model));
    expect(regressionValues(replacement, x)).toEqual(regressionValues(model, x));
  });

  it('round-trips legacy Dense with output sizing and tensors spanning multiple base64 chunks', async () => {
    const model = make([denseLayer(120, 'tanh'), denseLayer(128, 'relu'), denseLayer(12, 'relu')]);
    await trainModel(model, x, y, opts);
    const text = await serializeModel(model);
    const restored = track(await restoreModel(text));
    expect(inspectModel(restored).layers.at(-1)?.output).toEqual([2]);
    expect(await serializeModel(restored)).toEqual(text);
    expect(probabilities(restored, x)).toEqual(probabilities(model, x));
  });
});

describe('standalone weights', () => {
  it('installs weights in a compiled or trained model without replacing its object or optimizer settings', async () => {
    const layers: LayerSpec[] = [linear(4), { type: 'batchnorm' }, act('relu'), linear(2)];
    const model = make(layers);
    await trainModel(model, x, y, opts);
    const saved = await serializeWeights(model);
    expect(JSON.parse(saved)).not.toHaveProperty('compile');
    const target = make(layers, 'crossentropy', 'sgd');
    compileModel(target, 'sgd', 0.05, 'crossentropy');
    const baseline = tf.memory().numTensors;
    for (let i = 0; i < 3; i++) {
      expect(await restoreWeights(target, saved)).toBe(target);
      expect(target.compile).toEqual({ optimizer: 'sgd', lr: 0.05, loss: 'crossentropy' });
      expect(target.featureNames).toEqual(data.featureNames);
      expect(target.classNames).toEqual(data.classes);
      expect(probabilities(target, x)).toEqual(probabilities(model, x));
    }
    disposeModel(target);
    expect(tf.memory().numTensors).toBe(baseline);
  });

  it('rejects equal-sized but distinct layers, invalid states, incompatible classes and file kinds', async () => {
    const model = make([linear(4), act('relu'), linear(2)]);
    await trainModel(model, x, y, opts);
    const weights = await serializeWeights(model);
    const other = make([linear(4), act('elu'), linear(2)]);
    await expect(restoreWeights(other, weights)).rejects.toThrow(/activations/);
    await expect(restoreWeights(newModel(), weights)).rejects.toThrow(/Compile/);
    await expect(serializeModel(other, 'save')).rejects.toMatchObject({ blockId: 'save' });
    await expect(restoreModel(weights)).rejects.toThrow(/eidovel.model/);
    await expect(restoreWeights(other, await serializeModel(model))).rejects.toThrow(/eidovel.weights/);
    const file = JSON.parse(weights);
    file.classNames.reverse();
    await expect(restoreWeights(model, JSON.stringify(file))).rejects.toThrow(/Class names/);
    const binary = make([linear(1)], 'bce');
    await trainModel(binary, x, y, opts);
    const scalar = make([linear(1)], 'mse');
    await expect(restoreWeights(scalar, await serializeWeights(binary))).rejects.toThrow(/tasks/);
  });

  it('keeps the previous trained state and cleans up even if the last native weight fails', async () => {
    const model = make([linear(4), { type: 'batchnorm' }, linear(2)]);
    await trainModel(model, x, y, opts);
    const before = probabilities(model, x);
    const native = model.native;
    const baseline = tf.memory().numTensors;
    const weights = await readModelWeights(model);
    weights.at(-1)!.name = 'unexpected';
    expect(() => installModelWeights(model, weights)).toThrow(/does not match/);
    const invalid = JSON.parse(await serializeWeights(model));
    invalid.weights.at(-1).data = '?';
    await expect(restoreWeights(model, JSON.stringify(invalid), 'load')).rejects.toMatchObject({ blockId: 'load' });
    expect(model.native).toBe(native);
    expect(probabilities(model, x)).toEqual(before);
    expect(tf.memory().numTensors).toBe(baseline);
  });
});

describe('model file validation', () => {
  it('rejects unexpected schemas, invalid dimensions, malformed bytes and bad BatchNorm state before allocating TF tensors', async () => {
    const model = make([linear(4), { type: 'batchnorm' }, linear(2)]);
    await trainModel(model, x, y, opts);
    const valid = await serializeModel(model);
    const baseline = tf.memory().numTensors;
    const changes: ((file: ReturnType<typeof JSON.parse>) => void)[] = [
      f => f.version++,
      f => { f.modelTopology = {}; },
      f => { f.layers[0] = { type: 'Lambda', config: {} }; },
      f => { f.layers[1] = { type: 'activation', name: 'constructor' }; },
      f => { f.layers[1] = { type: 'reshape', shape: [1, 3] }; },
      f => { f.layers[0].units = 1.5; },
      f => { f.layers[0].units = 4097; },
      f => { f.layers = Array(257).fill(f.layers[0]); },
      f => { f.inputDim = 65537; },
      f => { f.layers = [linear(4096), linear(4096), linear(2)]; },
      f => { f.layers = [linear(512), { type: 'reshape', shape: [512, 1] }, linear(4096), linear(2)]; },
      f => { f.compile.lr = 0; },
      f => { f.compile.optimizer = 'constructor'; },
      f => { f.compile.loss = 'other'; },
      f => { f.classNames = ['one']; },
      f => { f.featureNames = [0, 1]; },
      f => { f.weights.pop(); },
      f => { f.weights[0].shape.reverse(); },
      f => { f.weights[0].url = 'weights.bin'; },
      f => { f.weights[0].data = f.weights[0].data.slice(1); },
      f => { f.weights[0].data = '!' + f.weights[0].data.slice(1); },
      f => { f.weights[0].data = btoa('\x00\x00\x80\x7f'.repeat(8)); },
      f => { f.weights[5].data = btoa('\x00\x00\x80\xbf'.repeat(4)); },
    ];
    for (const change of changes) {
      const file = JSON.parse(valid);
      change(file);
      await expect(restoreModel(JSON.stringify(file), 'load')).rejects.toMatchObject({ name: 'EidovelError', blockId: 'load' });
    }
    await expect(restoreModel('{')).rejects.toThrow(/JSON/);
    await expect(restoreModel('[[[[[0]]]]]')).rejects.toThrow(/deeply/);
    await expect(restoreModel(' '.repeat(MODEL_FILE_MAX_BYTES + 1))).rejects.toThrow(/32 MiB/);
    expect(tf.memory().numTensors).toBe(baseline);
  });
});
