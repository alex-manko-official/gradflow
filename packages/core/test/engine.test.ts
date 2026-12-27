import { beforeAll, describe, expect, it } from 'vitest';
import '@tensorflow/tfjs-backend-cpu';
import * as tf from '@tensorflow/tfjs-core';
import {
  loadDataset,
  splitDataset,
  loadIris,
  loadXor,
  loadSpiral,
  shuffleDataset,
} from '../src/datasets';
import {
  addLayer,
  compileModel,
  confusionMatrix,
  denseLayer,
  dropoutLayer,
  evaluateAccuracy,
  featuresTensor,
  labelsTensor,
  newModel,
  trainModel,
} from '../src/engine';
import { normalise2D, createTensor, fromNested, sliceRows, shapeText, toNested } from '../src/tensor';

beforeAll(async () => {
  await tf.setBackend('cpu');
  await tf.ready();
});

describe('datasets', () => {
  it('loads Iris with 150 rows, 4 features, 3 balanced classes', () => {
    const iris = loadDataset('Iris');
    expect(iris.features.length).toBe(150);
    expect(iris.featureNames.length).toBe(4);
    expect(iris.classes).toEqual(['setosa', 'versicolor', 'virginica']);
    const counts = [0, 0, 0];
    iris.labels.forEach((l) => counts[l]++);
    expect(counts).toEqual([50, 50, 50]);
  });

  it('loads XOR, Spiral and Blobs', () => {
    expect(loadDataset('XOR').features).toEqual([
      [0, 0],
      [0, 1],
      [1, 0],
      [1, 1],
    ]);
    expect(loadDataset('Spiral').features.length).toBe(150);
    expect(loadDataset('Spiral').classes.length).toBe(3);
    expect(loadDataset('Blobs').features.length).toBe(90);
  });

  it('splits Iris stratified: test and train share all classes', () => {
    const { train, test } = splitDataset(loadIris(), 0.2, () => 0.3);
    expect(test.features.length).toBeGreaterThanOrEqual(3);
    expect(train.features.length + test.features.length).toBe(150);
    expect(new Set(test.labels).size).toBe(3);
    expect(new Set(train.labels).size).toBe(3);
  });

  it('shuffles deterministically with a fixed RNG', () => {
    const a = shuffleDataset(loadXor(), () => 0.5);
    const b = shuffleDataset(loadXor(), () => 0.5);
    expect(a.features).toEqual(b.features);
    expect(a.features.length).toBe(4);
  });
});

describe('tensor helpers', () => {
  it('builds tensors from nested lists and renders shape text', () => {
    const t = fromNested([
      [1, 2],
      [3, 4],
    ]);
    expect(t.shape).toEqual([2, 2]);
    expect(Array.from(t.data)).toEqual([1, 2, 3, 4]);
    expect(toNested(t)).toEqual([
      [1, 2],
      [3, 4],
    ]);
    expect(shapeText(t)).toBe('[2, 2]');
    expect(shapeText(5)).toBe('scalar');
  });

  it('normalises columns to zero mean', () => {
    const t = normalise2D(
      fromNested([
        [1, 10],
        [2, 20],
        [3, 30],
      ]),
    );
    const rows = toNested(t) as number[][];
    const mean = (rows[0][0] + rows[1][0] + rows[2][0]) / 3;
    expect(mean).toBeCloseTo(0, 6);
    expect(rows[2][1]).toBeGreaterThan(rows[0][1]);
  });

  it('slices rows', () => {
    const t = createTensor([1, 2, 3, 4, 5, 6], [3, 2]);
    expect(toNested(sliceRows(t, 1, 3))).toEqual([
      [3, 4],
      [5, 6],
    ]);
  });
});

describe('training', () => {
  it('learns XOR with a hidden layer and reaches 100% accuracy', async () => {
    const xor = loadXor();
    const x = featuresTensor(xor);
    const y = labelsTensor(xor);
    // Random initialisation can land in a bad local minimum (~25% chance with a
    // small net), so allow up to 3 independent restarts — a legitimate training
    // strategy and it keeps the test stable.
    let best: { acc: number; conf: number[][]; loss0: number; lossN: number } | null = null;
    for (let attempt = 0; attempt < 3; attempt++) {
      const model = newModel();
      addLayer(model, denseLayer(16, 'relu'));
      addLayer(model, denseLayer(2, 'linear'));
      compileModel(model, 'adam', 0.03, 'crossentropy', xor.classes.length);
      const report = await trainModel(model, x, y, { epochs: 400, batchSize: 4 });
      expect(report.epochs).toBe(400);
      expect(report.losses.length).toBe(400);
      const acc = evaluateAccuracy(model, x, y);
      const conf = confusionMatrix(model, x, y, 2);
      best = { acc, conf, loss0: report.losses[0], lossN: report.losses[399] };
      if (acc === 1) {
        expect(report.losses[399]).toBeLessThan(report.losses[0]);
        expect(conf).toEqual([
          [2, 0],
          [0, 2],
        ]);
        return;
      }
    }
    expect(best?.acc).toBe(1);
  });

  it('classifies Iris with a small MLP: test accuracy >= 0.9', async () => {
    const iris = loadIris();
    const { train, test } = splitDataset(iris, 0.2, () => 0.5);
    const model = newModel();
    addLayer(model, denseLayer(16, 'relu'));
    addLayer(model, denseLayer(3, 'linear'));
    compileModel(model, 'adam', 0.01, 'crossentropy', 3);
    await trainModel(model, featuresTensor(train), labelsTensor(train), { epochs: 80, batchSize: 8 });
    const testAcc = evaluateAccuracy(model, featuresTensor(test), labelsTensor(test));
    expect(testAcc).toBeGreaterThanOrEqual(0.9);
  });

  it('learns Spiral (non-linear) with two hidden layers', async () => {
    const spiral = loadSpiral();
    const model = newModel();
    addLayer(model, denseLayer(32, 'relu'));
    addLayer(model, denseLayer(32, 'relu'));
    addLayer(model, denseLayer(3, 'linear'));
    compileModel(model, 'adam', 0.01, 'crossentropy', 3);
    await trainModel(model, featuresTensor(spiral), labelsTensor(spiral), { epochs: 250, batchSize: 16 });
    const acc = evaluateAccuracy(model, featuresTensor(spiral), labelsTensor(spiral));
    expect(acc).toBeGreaterThan(0.85);
  });

  it('runs an MSE regression (y = 2x + 1)', async () => {
    const xs = createTensor([0, 1, 2, 3, 4], [5, 1]);
    const ys = createTensor([1, 3, 5, 7, 9], [5, 1]);
    const model = newModel();
    addLayer(model, denseLayer(1, 'linear'));
    compileModel(model, 'sgd', 0.05, 'mse');
    const report = await trainModel(model, xs, ys, { epochs: 400, batchSize: 5 });
    expect(report.losses[399]).toBeLessThan(0.05);
    expect(report.losses[399]).toBeLessThan(report.losses[0]);
  });

  it('stops gracefully when shouldContinue returns false', async () => {
    const xor = loadXor();
    const model = newModel();
    addLayer(model, denseLayer(4, 'relu'));
    compileModel(model, 'adam', 0.05, 'crossentropy', 2);
    let epochs = 0;
    const report = await trainModel(model, featuresTensor(xor), labelsTensor(xor), {
      epochs: 100,
      batchSize: 4,
      shouldContinue: () => ++epochs <= 5,
    });
    expect(report.epochs).toBe(5);
    expect(report.losses.length).toBe(5);
  });

  it('supports Dropout in the middle of a network', async () => {
    const iris = loadIris();
    const model = newModel();
    addLayer(model, denseLayer(16, 'relu'));
    addLayer(model, dropoutLayer(0.1));
    addLayer(model, denseLayer(3, 'linear'));
    compileModel(model, 'adam', 0.01, 'crossentropy', 3);
    const report = await trainModel(model, featuresTensor(iris), labelsTensor(iris), { epochs: 20, batchSize: 16 });
    expect(report.losses.length).toBe(20);
  });

  it('gives friendly errors for uncompiled model and mismatched rows', async () => {
    const xor = loadXor();
    const model = newModel();
    addLayer(model, denseLayer(2, 'relu'));
    await expect(
      trainModel(model, featuresTensor(xor), labelsTensor(xor), { epochs: 1, batchSize: 4 }),
    ).rejects.toThrow(/not compiled/i);

    compileModel(model, 'adam', 0.01, 'crossentropy', 2);
    await expect(
      trainModel(model, featuresTensor(xor), labelsTensor(xor).shape && createTensor([0, 1], [2]), {
        epochs: 1,
        batchSize: 2,
      }),
    ).rejects.toThrow(/does not match/i);
  });
});
