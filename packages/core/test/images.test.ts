import { beforeAll, describe, expect, it } from 'vitest';
import '@tensorflow/tfjs-backend-cpu';
import * as tf from '@tensorflow/tfjs-core';
import { createIntTensor, createTensor } from '../src/tensor';
import { seededRandom, splitDataset } from '../src/datasets';
import { featuresTensor } from '../src/engine';
import { GradflowError, type Tensor, type Value } from '../src/ir';
import { evalImageBlock, imageDataset, imagePython, loadDigits, type ImageHost, type ImageRequest } from '../src/images';
import { imageOp } from '../src/imageOps';
import { IMAGE_EXAMPLES } from '../src/imageExamples';
import { WorkspaceRunner, type AstBlock } from '../src/interpreter';

beforeAll(async () => { await tf.setBackend('cpu'); await tf.ready(); });

const op = (name: string, image: Tensor, args: Record<string, Value> = {}, rng = () => 0) =>
  imageOp(name, (key, fallback) => key === 'IMAGE' || key === 'TENSOR' ? image : args[key] ?? fallback, 'op', {}, rng);

describe('pixels and batches', () => {
  const rgb = createIntTensor([255, 0, 0, 0, 255, 0], [1, 2, 3]);
  const tiny = createTensor([0, 1, 1, 0], [2, 2, 1]);

  it('converts byte RGB to unit pixels, grayscale, and a one-image batch', () => {
    const unit = op('normalize', rgb);
    expect([...unit.data]).toEqual([1, 0, 0, 0, 1, 0]);
    expect(op('normalize', unit)).toEqual(unit);
    expect(op('grayscale', rgb).data).toEqual(Int32Array.from([76, 150]));
    const gray = op('grayscale', unit);
    expect(gray.shape).toEqual([1, 2, 1]);
    expect(gray.data[0]).toBeCloseTo(0.299);
    const batch = op('to_tensor', gray);
    expect(batch.shape).toEqual([1, 1, 2, 1]);
    expect(op('to_tensor', batch)).toEqual(batch);
    expect(op('from_tensor', batch)).toEqual(gray);
  });

  it('uses zero-based indices for image tensors and rejects invalid dimensions or pixels', () => {
    const batch = createTensor([1, 0, 0, 0, 0, 1], [2, 1, 1, 3]);
    expect([...op('from_tensor', batch, { INDEX: 1 }).data]).toEqual([0, 0, 1]);
    expect(() => op('from_tensor', batch, { INDEX: 2 })).toThrow(/index/);
    expect(() => op('resize', rgb, { WIDTH: 1e6 })).toThrow(/exceed/);
    expect(() => op('grayscale', createTensor([0, 0], [1, 1, 2]))).toThrow(/RGB/);
    expect(() => op('normalize', createTensor([-1], [1, 1]))).toThrow(/Image values/);
  });

  it('resizes using pixel centers and keeps the original buffer intact', () => {
    const resized = op('resize', tiny, { WIDTH: 3, HEIGHT: 3 });
    expect(resized.shape).toEqual([3, 3, 1]);
    expect([...resized.data]).toEqual([0, 0.5, 1, 0.5, 0.5, 0.5, 1, 0.5, 0]);
    expect([...tiny.data]).toEqual([0, 1, 1, 0]);
  });

  it('rotates, reflects and crops each sample while keeping its dimensions', () => {
    const rotated = op('rotate', tiny, { DEGREES: 90 });
    expect([...rotated.data].map(Math.round)).toEqual([1, 0, 0, 1]);
    expect([...op('flip', tiny, { PERCENT: 100 }).data]).toEqual([1, 0, 0, 1]);
    expect([...op('crop', tiny, { PERCENT: 50 }).data]).toEqual([0, 0, 0, 0]);
    const two = createTensor([0, 1, 0, 1], [2, 1, 2, 1]);
    const choices = [0.2, 0.8];
    expect([...op('flip', two, {}, () => choices.shift()!).data]).toEqual([1, 0, 0, 1]);
    expect(() => op('crop', tiny, { PERCENT: 0 })).toThrow(GradflowError);
  });

  it('clips brightness and noise to the original range and preserves alpha', () => {
    const rgba = createIntTensor([20, 128, 200, 190], [1, 1, 4]);
    expect([...op('brightness', rgba, { PERCENT: 50 }).data]).toEqual([0, 1, 73, 190]);
    const noisy = op('noise', tiny, { PERCENT: 75 }, seededRandom(12));
    expect([...noisy.data].every(x => x >= 0 && x <= 1)).toBe(true);
    expect([...noisy.data]).not.toEqual([...tiny.data]);
  });
});

describe('image data and requests', () => {
  it('loads the balanced UCI subset and preserves image shapes on split', () => {
    const data = loadDigits();
    expect(data.classes).toEqual([...('0123456789')]);
    for (let i = 0; i < 10; i++) expect(data.labels.filter(y => y === i)).toHaveLength(80);
    expect(data.features.every(row => row.length === 64 && row.every(x => x >= 0 && x <= 1))).toBe(true);
    const { train, test } = splitDataset(data, 0.2, seededRandom(5));
    expect(featuresTensor(train).shape).toEqual([640, 8, 8, 1]);
    expect(featuresTensor(test).shape).toEqual([160, 8, 8, 1]);
  });

  it('normalizes labeled RGB samples and rejects mismatched labels and image sizes', () => {
    const pixel = createIntTensor([0, 0, 255], [1, 1, 3]);
    const group = { label: 'blue', images: [pixel] };
    const other = { label: 'red', images: [createIntTensor([255, 0, 0], [1, 1, 3])] };
    const ds = imageDataset([group, other], 1, 1);
    expect(ds.features).toEqual([[0, 0, 1], [1, 0, 0]]);
    expect(ds.labels).toEqual([0, 1]);
    expect(() => imageDataset([group, group], 1, 1)).toThrow(/distinct/);
    expect(() => imageDataset([group, other], 1, 2)).toThrow(/RGB/);
  });

  it('delegates camera access to the host only when execution reaches that block', async () => {
    const calls: ImageRequest[] = [];
    const image = createIntTensor([255, 0, 0], [1, 1, 3]);
    const host: ImageHost = { onImages: async request => { calls.push(request); return image; } };
    const block = { type: 'gradflow_image_camera', id: 'camera' };
    expect(imagePython(block, () => '')).toEqual('capture_frame()');
    expect(calls).toHaveLength(0);
    expect(await evalImageBlock(block, () => null, host)).toEqual(image);
    expect(calls).toEqual([{ kind: 'camera', blockId: 'camera' }]);
    await expect(evalImageBlock(block, () => null, {})).rejects.toThrow(/Studio/);
  });
});

describe('image examples', () => {
  it.each(IMAGE_EXAMPLES)('runs $name with one CPU epoch, producing an image and a prediction', async ex => {
    const ws = ex.workspace();
    let stmt = ws.blocks?.blocks?.[0];
    while (stmt && stmt.type !== 'gradflow_train') stmt = stmt.next?.block;
    const epochs = stmt?.inputs?.EPOCHS as { block: AstBlock };
    epochs.block.fields = { NUM: 1 };
    const RGB = (red: boolean) => createIntTensor(Array.from({ length: 16 * 16 * 3 },
      (_, i) => i % 3 === (red ? 0 : 2) ? 255 : 0), [16, 16, 3]);
    const errors: string[] = [], visuals: string[] = [], requests: string[] = [];
    const runner = new WorkspaceRunner(ws, {
      onImages: async request => {
        requests.push(request.kind);
        return request.kind === 'dataset' ? imageDataset([
          { label: 'red', images: [RGB(true), RGB(true)] }, { label: 'blue', images: [RGB(false), RGB(false)] },
        ], request.width, request.height) : RGB(true);
      },
      onVisual: chart => visuals.push(chart.kind),
      onError: err => errors.push(err.message),
    }, { isStopped: () => false, waitIfPaused: async () => {} });
    try { await runner.run(); } finally { runner.dispose(); }
    expect(errors).toEqual([]);
    expect(requests).toEqual(ex.id === 'digits-cnn' ? [] : ['dataset', 'image']);
    expect(visuals).toContain('image');
    expect(visuals).toContain('probabilities');
  });
});
