import { beforeAll, describe, expect, it } from 'vitest';
import '@tensorflow/tfjs-backend-cpu';
import * as tf from '@tensorflow/tfjs-core';
import * as tfl from '@tensorflow/tfjs-layers';
import { addLayer, compileModel, disposeModel, newModel, regressionValues, trainModel } from '../src/engine';
import { restoreModel, restoreWeights, serializeModel, serializeWeights } from '../src/modelFile';
import { createTensor, fromNested } from '../src/tensor';
import { ADVANCED_EXAMPLES } from '../src/advancedExamples';
import { WorkspaceRunner } from '../src/interpreter';
import {
  advancedCost, advancedName, advancedPython, advancedShape, advancedValue, advancedWeights,
  createAdvancedLayer, isAdvancedBlock, isAdvancedLayer, parseAdvancedLayer, type AdvancedLayer,
} from '../src/advancedLayers';

beforeAll(async () => {
  await tf.setBackend('cpu');
  await tf.ready();
});

const cases: { layer: AdvancedLayer; inputs: number[][]; shape: number[] }[] = [
  { layer: { type: 'conv1d', filters: 3, kernel: 2, stride: 2, padding: 'valid', bias: true }, inputs: [[5, 2]], shape: [2, 3] },
  { layer: { type: 'conv2d', filters: 4, kernel: 3, stride: 2, padding: 'same', bias: false }, inputs: [[5, 4, 1]], shape: [3, 2, 4] },
  { layer: { type: 'maxpool1d', size: 2, stride: 2, padding: 'same' }, inputs: [[5, 2]], shape: [3, 2] },
  { layer: { type: 'maxpool2d', size: 2, stride: 2, padding: 'valid' }, inputs: [[4, 4, 2]], shape: [2, 2, 2] },
  { layer: { type: 'avgpool1d', size: 2, stride: 1, padding: 'valid' }, inputs: [[4, 3]], shape: [3, 3] },
  { layer: { type: 'avgpool2d', size: 2, stride: 2, padding: 'same' }, inputs: [[3, 4, 2]], shape: [2, 2, 2] },
  { layer: { type: 'globalavgpool1d' }, inputs: [[4, 3]], shape: [3] },
  { layer: { type: 'globalavgpool2d' }, inputs: [[4, 3, 2]], shape: [2] },
  { layer: { type: 'rnn', units: 3, returnSequences: false }, inputs: [[3, 2]], shape: [3] },
  { layer: { type: 'gru', units: 3, returnSequences: true }, inputs: [[4, 2]], shape: [4, 3] },
  { layer: { type: 'lstm', units: 4, returnSequences: false }, inputs: [[3, 2]], shape: [4] },
  { layer: { type: 'embedding', vocab: 5, dim: 3 }, inputs: [[4]], shape: [4, 3] },
  { layer: { type: 'layernorm' }, inputs: [[5, 3]], shape: [5, 3] },
  { layer: { type: 'positional_encoding' }, inputs: [[4, 5]], shape: [4, 5] },
  { layer: { type: 'attention' }, inputs: [[3, 4]], shape: [3, 4] },
  { layer: { type: 'attention' }, inputs: [[2, 3], [4, 3], [4, 7]], shape: [2, 7] },
  { layer: { type: 'self_attention' }, inputs: [[4, 3]], shape: [4, 3] },
  { layer: { type: 'multihead_attention', heads: 2 }, inputs: [[3, 6]], shape: [3, 6] },
  { layer: { type: 'multihead_attention', heads: 2 }, inputs: [[2, 4], [3, 5], [3, 7]], shape: [2, 4] },
];

function build(layer: AdvancedLayer, shapes: number[][]) {
  const inputs = shapes.map(shape => tfl.input({ shape }));
  const op = createAdvancedLayer(layer);
  const hidden = op.apply(inputs.length === 1 ? inputs[0] : inputs) as tfl.SymbolicTensor;
  const row = hidden.shape.length === 2 ? hidden : tfl.layers.flatten().apply(hidden) as tfl.SymbolicTensor;
  const output = tfl.layers.dense({ units: 1 }).apply(row) as tfl.SymbolicTensor;
  const model = tfl.model({ inputs, outputs: output });
  return { op, hidden, model };
}

describe('advanced layers', () => {
  it.each(ADVANCED_EXAMPLES)('runs $name on the CPU and releases the model', async ({ workspace }) => {
    const baseline = tf.memory().numTensors;
    const printed: string[] = [];
    const errors: string[] = [];
    const runner = new WorkspaceRunner(workspace(), {
      onPrint: line => printed.push(line),
      onError: error => errors.push(error.message),
    }, { isStopped: () => false, waitIfPaused: async () => {} });
    try {
      await runner.run();
      expect(errors).toEqual([]);
      expect(printed.some(s => s.includes('epochs'))).toBe(true);
      expect(printed.at(-1)).not.toMatch(/NaN|Infinity|undefined/);
    } finally { runner.dispose(); }
    expect(tf.memory().numTensors).toBe(baseline);
  });

  it.each(cases)('round-trips model and weights files for $layer.type with $inputs', async ({ layer, inputs }) => {
    const baseline = tf.memory().numTensors;
    const make = () => {
      const m = newModel();
      addLayer(m, layer);
      addLayer(m, { type: 'flatten' });
      addLayer(m, { type: 'linear', units: 1 });
      if (inputs.length === 3) {
        m.graph = { inputs, parents: [[-1, -2, -3], [0], [1]], outputs: [2] };
        m.inputShape = inputs[0];
        m.inputDim = inputs[0].reduce((a, b) => a * b, 1);
      }
      return compileModel(m, 'adam', 0.01, 'mse');
    };
    const model = make();
    const fresh = make();
    const data = inputs.map(dims => {
      const n = dims.reduce((a, b) => a * b, 2);
      return createTensor(Array.from({ length: n }, (_, i) =>
        layer.type === 'embedding' ? i % 5 : Math.sin(i + 1)), [2, ...dims]);
    });
    const x = data.length > 1 ? data : data[0];
    let restored;
    try {
      await trainModel(model, x, fromNested([1, -1]), { epochs: 2, batchSize: 2 });
      const expected = regressionValues(model, x);
      const text = await serializeModel(model);
      restored = await restoreModel(text);
      expect(regressionValues(restored, x)).toEqual(expected);
      expect(await serializeModel(restored)).toBe(text);
      const weights = await serializeWeights(model);
      await restoreWeights(fresh, weights);
      expect(regressionValues(fresh, x)).toEqual(expected);
      expect(await serializeWeights(fresh)).toBe(weights);
    } finally {
      disposeModel(model);
      disposeModel(fresh);
      if (restored) disposeModel(restored);
    }
    expect(tf.memory().numTensors).toBe(baseline);
  });

  it('builds a reusable Unicode vocabulary and encodes rows with padding, truncation and unknown words', () => {
    const texts = ['Я люблю книги!', 'We love books', 'Я люблю музЫку'];
    const words = advancedValue({ type: 'gradflow_tokenize', id: 'w' }, () => texts[2]);
    expect(words).toEqual(['я', 'люблю', 'музыку']);
    const vocab = advancedValue({ type: 'gradflow_vocabulary', id: 'v' }, () => texts);
    expect(advancedValue({ type: 'gradflow_vocab_size', id: 'n' }, () => vocab)).toBe(9);
    const ids = advancedValue({ type: 'gradflow_encode_tokens', id: 'encode' }, key =>
      key === 'VOCABULARY' ? vocab : key === 'TEXTS' ? ['Я ЛЮБЛЮ книги снова', 'hello'] : 3);
    expect(ids).toMatchObject({ kind: 'tensor', dtype: 'int32', shape: [2, 3], data: new Int32Array([2, 3, 4, 1, 0, 0]) });
    expect(() => advancedValue({ type: 'gradflow_vocabulary', id: 'v' }, () => [null])).toThrow(/text/);
  });

  it.each(cases)('trains and restores $layer.type with sample shapes $inputs', async ({ layer, inputs, shape }) => {
    const baseline = tf.memory().numTensors;
    const { op, hidden, model } = build(layer, inputs);
    const copy = build(parseAdvancedLayer(JSON.parse(JSON.stringify(layer))), inputs).model;
    const optimizer = tf.train.adam(0.01);
    const x = inputs.map(dims => {
      const n = dims.reduce((a, b) => a * b, 2);
      return tf.tensor(Array.from({ length: n }, (_, i) => layer.type === 'embedding' ? i % 5 : Math.sin(i + 1)), [2, ...dims]);
    });
    const target = tf.tensor2d([[1], [-1]]);
    const snapshot = () => op.getWeights().map(t => Array.from(t.dataSync()));
    try {
      expect(hidden.shape).toEqual([null, ...shape]);
      expect(advancedShape(layer, inputs)).toEqual({ shape, params: op.countParams() });
      expect(advancedCost(layer, inputs)).toBeGreaterThanOrEqual(0);
      expect(advancedWeights(layer, inputs)).toEqual(op.weights.map(v => ({
        name: v.originalName.split('/').at(-1), shape: v.shape,
      })));
      model.compile({ loss: 'meanSquaredError', optimizer });
      const before = snapshot();
      const history = await model.fit(x, target, { epochs: 2, batchSize: 2, shuffle: false });
      expect(history.history.loss.every(Number.isFinite)).toBe(true);
      if (before.length) expect(snapshot()).not.toEqual(before);
      const predict = (m: tfl.LayersModel) => tf.tidy(() => Array.from((m.predict(x) as tf.Tensor).dataSync()));
      tf.tidy(() => copy.setWeights(model.getWeights().map(w => tf.tensor(w.dataSync(), w.shape))));
      expect(predict(copy)).toEqual(predict(model));
    } finally {
      tf.dispose([...x, target]);
      optimizer.dispose();
      model.dispose();
      copy.dispose();
    }
    expect(tf.memory().numTensors).toBe(baseline);
  });

  it('computes scaled dot-product attention along key positions and uses V for the output', () => {
    const ops = createAdvancedLayer({ type: 'attention' });
    const values = tf.tidy(() => {
      const q = tf.tensor3d([[[0, 0], [1, 0]]]);
      const k = tf.tensor3d([[[Math.SQRT2 * Math.log(3), 0], [0, 0]]]);
      const v = tf.tensor3d([[[8], [0]]]);
      return Array.from((ops.apply([q, k, v]) as tf.Tensor).dataSync());
    });
    expect(values[0]).toBeCloseTo(4);
    expect(values[1]).toBeCloseTo(6);
    ops.dispose();
  });

  it('adds sine and cosine at the correct positions for an odd feature width', () => {
    const layer = createAdvancedLayer({ type: 'positional_encoding' });
    const values = tf.tidy(() => Array.from((layer.apply(tf.zeros([2, 2, 3])) as tf.Tensor).dataSync()));
    expect(values.slice(0, 3)).toEqual([0, 1, 0]);
    expect(values[3]).toBeCloseTo(Math.sin(1));
    expect(values[4]).toBeCloseTo(Math.cos(1));
    expect(values.slice(0, 6)).toEqual(values.slice(6));
    layer.dispose();
  });

  it('rejects fractional and out-of-vocabulary IDs at inference', () => {
    const layer = createAdvancedLayer({ type: 'embedding', vocab: 4, dim: 2 });
    const input = tfl.input({ shape: [2] });
    const model = tfl.model({ inputs: input, outputs: layer.apply(input) as tfl.SymbolicTensor });
    for (const id of [-1, 0.1, 4]) {
      expect(() => tf.tidy(() => model.predict(tf.tensor2d([[0, id]])))).toThrow(/Token ID/);
    }
    model.dispose();
  });

  it('rejects unsupported, invalid or excessively large layers before building tensors', () => {
    expect(() => parseAdvancedLayer({ type: 'multihead_attention', heads: -1 })).toThrow(/heads/);
    expect(() => parseAdvancedLayer({ type: 'layernorm', extra: 'unexpected' })).toThrow(/fields/);
    expect(() => parseAdvancedLayer({ type: 'toString' })).toThrow(/Unknown/);
    expect(() => advancedShape({ type: 'embedding', vocab: 65536, dim: 1024 }, [[2]])).toThrow(/parameters/);
    expect(() => advancedShape({ type: 'multihead_attention', heads: 3 }, [[8, 4]])).toThrow(/divisible/);
    expect(() => advancedShape({ type: 'attention' }, [[4, 3], [2, 3], [3, 5]])).toThrow(/steps/);
    expect(() => advancedShape({ type: 'attention' }, [[4, 3], [2, 5], [2, 3]])).toThrow(/width/);
    expect(() => advancedShape({ type: 'self_attention' }, [[2000, 3]])).toThrow(/scores/);
    expect(() => advancedShape({ type: 'rnn', units: 2, returnSequences: true }, [[3]])).toThrow(/steps/);
    expect(() => advancedShape({ type: 'maxpool1d', size: 8, stride: 1, padding: 'valid' }, [[3, 2]])).toThrow(/larger/);
  });

  it('uses the same block inputs and defaults in the interpreter and Python preview', () => {
    for (const { layer } of cases) {
      const block = { type: 'gradflow_' + layer.type, id: 'advanced' };
      expect(isAdvancedBlock(block.type)).toBe(true);
      const spec = advancedValue(block, (_, fallback) => fallback);
      if (!isAdvancedLayer(spec)) throw new Error('Expected a layer.');
      expect(spec.type).toBe(layer.type);
      expect(advancedName(spec)).toBeTruthy();
      expect(advancedPython(block, () => 'unused')).toBeTruthy();
    }
    const block = { type: 'gradflow_conv2d', id: 'conv', fields: { BIAS: false, PADDING: 'valid' } };
    expect(advancedValue(block, (_, fallback) => fallback)).toMatchObject({ bias: false, padding: 'valid' });
    expect(advancedPython(block, () => 'unused')).toContain('bias=False');
    expect(() => advancedValue(block, () => -1)).toThrow(/filters/);
  });
});
