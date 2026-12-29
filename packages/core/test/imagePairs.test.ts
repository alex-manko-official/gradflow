import { beforeAll, describe, expect, it } from 'vitest';
import '@tensorflow/tfjs-backend-cpu';
import * as tf from '@tensorflow/tfjs-core';
import { addLayer, compileModel, disposeModel, evaluateLoss, newModel, predictHeads, trainModel } from '../src/engine';
import { evalImageBlock, imagePython, loadImagePairs, matchImagePairs, type PairRequest } from '../src/images';
import type { Tensor } from '../src/ir';
import { workshopValue } from '../src/workshop';

beforeAll(async () => { await tf.setBackend('cpu'); await tf.ready(); });

const opts: PairRequest = { kind: 'pairs', blockId: 'data', width: 4, height: 2, channels: 'gray', mask: 'binary' };
const file = (name: string, values: number[], width = 2) => ({
  name, width, height: values.length / width,
  data: Uint8ClampedArray.from(values.flatMap(n => n < 0 ? [0, 0, 0, 0] : [n, n, n, 255])),
});
const read = async (item: ReturnType<typeof file>) => item;
const a = file('A.jpeg', [0, 255, 255, 0]), b = file('b.png', [255, 0, 0, 255]);
const first = file('a_mask.png', [0, 1, 255, -1]), second = file('B.PNG', [255, 0, 0, 255]);

describe('segmentation files', () => {
  it('matches by stem and uses one pixel-center sampling grid for both files', async () => {
    const pairs = await loadImagePairs(opts, [a, b], [second, first], read);
    expect(pairs.get('names')).toEqual(['A.jpeg', 'b.png']);
    const x = pairs.get('images') as Tensor, y = pairs.get('masks') as Tensor;
    expect(x.shape).toEqual([2, 2, 4, 1]);
    expect(y.shape).toEqual([2, 2, 4]);
    expect(Array.from(x.data)).toEqual([0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1]);
    expect(Array.from(y.data)).toEqual([0, 0, 1, 1, 1, 1, -1, -1, 1, 1, 0, 0, 0, 0, 1, 1]);
    expect(y.classNames).toHaveLength(2);
    const errors = workshopValue({ type: 'gradflow_pixel_map', id: 'errors', fields: { MODE: 'errors' } },
      (key, fallback) => key === 'DATA' ? x : key === 'LABELS' ? y : fallback) as Tensor;
    expect(errors.data.every(v => v === 0)).toBe(true);
  });

  it('preserves numeric classes without interpolating IDs during downsampling', async () => {
    const image = file('lake.jpg', [0, 5, 6, 8, 4, 99, 1, 241], 4);
    const mask = file('lake-mask.png', [1, 3, 5, 2, 7, 4, 6, 0], 4);
    const pairs = await loadImagePairs({ ...opts, channels: 'rgb', mask: 'ids', width: 2, height: 1 }, [image], [mask], read);
    const x = pairs.get('images') as Tensor, y = pairs.get('masks') as Tensor;
    expect(x.shape).toEqual([1, 1, 2, 3]);
    expect(Array.from(x.data, n => Math.round(n * 255))).toEqual([99, 99, 99, 241, 241, 241]);
    expect(Array.from(y.data)).toEqual([4, 0]);
    expect(y.classNames).toHaveLength(5);
  });

  it('rejects uncertain pairings, file types, malformed or misaligned masks and oversized batches', async () => {
    expect(() => matchImagePairs([a], [second])).toThrow(/matching/);
    expect(() => matchImagePairs([a, b], [second])).toThrow(/Missing/);
    expect(() => matchImagePairs([a, a], [first])).toThrow(/unique/);
    expect(() => matchImagePairs([a], [first, first])).toThrow(/More than one/);
    expect(() => matchImagePairs([a], [a])).toThrow(/lossless/);
    await expect(loadImagePairs(opts, [a], [file('a.png', [0, 1])], read)).rejects.toThrow(/same original/);
    await expect(loadImagePairs(opts, [a], [file('a.png', [-1, -1, -1, -1])], read)).rejects.toThrow(/transparent/);
    const colored = file('a.png', [0, 0, 0, 0]);
    colored.data[0] = 255;
    await expect(loadImagePairs(opts, [a], [colored], read)).rejects.toThrow(/grayscale/);
    await expect(loadImagePairs({ ...opts, width: 512, height: 512 }, [a], [first], read)).rejects.toThrow(/65,536/);
  });

  it('routes through the image host and fits a pixel classifier on the two extracted tensors', async () => {
    const baseline = tf.memory().numTensors;
    const block = { type: 'gradflow_image_pairs', id: 'data' };
    const pairs = await evalImageBlock(block, name => name === 'WIDTH' ? 4 : 2, {
      onImages: async request => {
        expect(request).toEqual(opts);
        return loadImagePairs(opts, [a, b], [second, first], read);
      },
    });
    const data = (MODE: string) => evalImageBlock({ type: 'gradflow_image_pair_data', id: MODE, fields: { MODE } },
      () => pairs, {}) as Tensor;
    const x = data('images'), y = data('masks');
    expect(imagePython(block, () => '')).toContain('nearest');
    await expect(evalImageBlock(block, () => 1, { onImages: async () => new Map() })).rejects.toThrow(/paired images/);
    const model = newModel();
    try {
      addLayer(model, { type: 'linear', units: 2 });
      compileModel(model, 'adam', 0.02, 'crossentropy');
      await trainModel(model, x, y, { batchSize: 1, epochs: 2 });
      expect(predictHeads(model, x)[0].shape).toEqual([2, 2, 4, 2]);
      expect(Number.isFinite(evaluateLoss(model, x, y))).toBe(true);
    } finally { disposeModel(model); }
    expect(tf.memory().numTensors).toBe(baseline);
  });
});
