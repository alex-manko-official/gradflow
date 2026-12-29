import { beforeAll, describe, expect, it } from 'vitest';
import '@tensorflow/tfjs-backend-cpu';
import * as tf from '@tensorflow/tfjs-core';
import type * as tfl from '@tensorflow/tfjs-layers';
import {
  compileModel, disposeModel, evaluateLoss, installModelWeights, newModel, predictHeads, readModelWeights, trainModel,
} from '../src/engine';
import { type Model, type Tensor } from '../src/ir';
import { advancedPython, advancedShape, advancedValue, createAdvancedLayer, parseAdvancedLayer } from '../src/advancedLayers';
import { mathLabels, type MathLayer } from '../src/mathLayers';
import { MATH_EXAMPLES } from '../src/mathExamples';
import { layerData } from '../src/nativeNetwork';
import { probeModel } from '../src/probe';
import { inspectModel } from '../src/network';
import { restoreModel, restoreWeights, serializeModel, serializeWeights } from '../src/modelFile';
import { WorkspaceRunner } from '../src/interpreter';
import { fromNested } from '../src/tensor';

beforeAll(async () => {
  await tf.setBackend('cpu');
  await tf.ready();
});

const apply = (spec: MathLayer, ...x: tf.Tensor[]) => createAdvancedLayer(spec).apply(x) as tf.Tensor;
const values = (x: tf.Tensor) => Array.from(x.dataSync());
function close(a: ArrayLike<number>, b: ArrayLike<number>, digits = 5) {
  expect(a.length).toBe(b.length);
  for (let i = 0; i < a.length; i++) expect(a[i]).toBeCloseTo(b[i], digits);
}

function dense(custom: boolean, trainable = true) {
  const model = newModel();
  model.inputShape = [2];
  model.inputDim = 2;
  const init = { type: 'op_parameter', init: 'zeros', value: 0, seed: 0, trainable: true } as const;
  model.layers.push(...(custom ? [
    { ...init, name: 'W', shape: 'in, 1' }, { ...init, name: 'b', shape: '1', trainable },
    { type: 'op_matmul' }, { type: 'op_binary', op: 'add' },
  ] as const : [{ type: 'linear', units: 1 }] as const));
  model.graph = custom ? { inputs: [[2]], parents: [[-1], [-1], [-1, 0], [2, 1]], outputs: [3] }
    : { inputs: [[2]], parents: [[-1]], outputs: [0] };
  return compileModel(model, 'sgd', 0.02, 'mse');
}

describe('trainable tensor operations', () => {
  it.each(MATH_EXAMPLES)('trains, saves and reloads $name with no leaked weights', async ({ workspace, id }) => {
    const baseline = tf.memory().numTensors;
    const printed: string[] = [];
    const errors: string[] = [];
    const runner = new WorkspaceRunner(workspace(), {
      onPrint: line => printed.push(line), onError: error => errors.push(error.message),
    }, { isStopped: () => false, waitIfPaused: async () => {} });
    let restored: Model | undefined;
    try {
      await runner.run();
      expect(errors).toEqual([]);
      expect(printed.at(-1)).not.toMatch(/NaN|Infinity|undefined/);
      const model = runner.context.globals.get('model') as Model;
      expect(model.status).toBe('trained');
      expect(model.layers.some(layer => layer.type.includes('attention'))).toBe(false);
      const data = runner.context.globals.get('samples') as Tensor | Tensor[];
      const expected = predictHeads(model, data);
      if (id === 'dense-from-scratch') {
        expect(model.layers.map(l => l.type)).toEqual(['op_parameter', 'op_matmul', 'op_parameter', 'op_binary']);
        close(expected[0].data, [-1.5, 0.5, 0.5, 2.5, 0.5, 1.5, -0.5, 1.5, -0.5], 0);
      } else {
        expect(model.layers.some(l => l.type === 'op_masked_softmax')).toBe(true);
        const probe = probeModel(model, data, { gradients: true });
        const map = probe.layers.find(l => l.attention)?.attention;
        expect(map?.shape).toEqual([1, 1, 3, 3]);
        close(map!.data, [1,0,0, 1,0,0, 1,0,0]);
        close(probe.layers.find(l => l.attentionMask)!.attentionMask!.data, [1,0,0, 1,0,0, 1,0,0]);
      }
      const file = await serializeModel(model);
      restored = await restoreModel(file);
      expect(predictHeads(restored, data)).toEqual(expected);
      expect(await serializeModel(restored)).toBe(file);
    } finally {
      if (restored) disposeModel(restored);
      runner.dispose();
    }
    expect(tf.memory().numTensors).toBe(baseline);
  });

  it('matches Dense predictions and SGD updates at equal weights, including bias gradients', async () => {
    const baseline = tf.memory().numTensors;
    const custom = dense(true);
    const builtin = dense(false);
    const fresh = dense(true);
    const x = fromNested([[1, 2], [3, 5], [-2, 1]]);
    const xs = tf.tensor2d(x.data, [3, 2]);
    const ys = tf.tensor2d([[3], [-1], [4]]);
    try {
      for (const model of [builtin, custom]) {
        installModelWeights(model, [
          { layer: 0, name: model === builtin ? 'kernel' : 'W', shape: [2, 1], values: Float32Array.of(1, -0.5) },
          { layer: model === builtin ? 0 : 1, name: model === builtin ? 'bias' : 'b', shape: [1], values: Float32Array.of(0.25) },
        ]);
      }
      expect(predictHeads(custom, x)).toEqual(predictHeads(builtin, x));
      for (const model of [builtin, custom]) {
        await (model.native as tfl.LayersModel).trainOnBatch(xs, ys);
      }
      const after = await readModelWeights(custom);
      const reference = await readModelWeights(builtin);
      expect(after[0].values[0]).not.toBe(1);
      expect(after[1].values[0]).not.toBe(0.25);
      close(after[0].values, reference[0].values);
      close(after[1].values, reference[1].values);
      close(predictHeads(custom, x)[0].data, predictHeads(builtin, x)[0].data);
      expect(layerData(custom, 1, 'W', 'inspect').data).toEqual(after[0].values);
      expect(layerData(custom, 4, 'output', 'inspect', x)).toEqual(predictHeads(custom, x)[0]);
      const weights = await serializeWeights(custom);
      await restoreWeights(fresh, weights);
      expect(predictHeads(fresh, x)).toEqual(predictHeads(custom, x));
    } finally {
      tf.dispose([xs, ys]);
      [custom, builtin, fresh].forEach(disposeModel);
    }
    expect(tf.memory().numTensors).toBe(baseline);
  });

  it('keeps frozen weights out of the optimizer and validates parameter files', async () => {
    const model = dense(true, false);
    const x = fromNested([[1, 2], [4, 2]]);
    try {
      await trainModel(model, x, fromNested([1, 2]), { epochs: 2, batchSize: 2 });
      expect((model.native as tfl.LayersModel).trainableWeights).toHaveLength(1);
      expect(inspectModel(model).params).toBe(2);
      const [w, b] = await readModelWeights(model);
      expect(w.values[0]).not.toBe(0);
      expect(b.values[0]).toBe(0);
      const file = await serializeModel(model);
      const copy = await restoreModel(file);
      try {
        expect((copy.native as tfl.LayersModel).trainableWeights).toHaveLength(1);
        expect(predictHeads(copy, x)).toEqual(predictHeads(model, x));
      } finally { disposeModel(copy); }
      const invalid = JSON.parse(file);
      invalid.layers[0].init = 'arbitrary';
      await expect(restoreModel(JSON.stringify(invalid))).rejects.toThrow(/initializer/);
    } finally { disposeModel(model); }
  });

  it('matches built-in cross-attention predictions and query, key and value gradients', () => {
    tf.tidy(() => {
      const q = tf.tensor3d([1, 2, 3, 0, 0, 2, -1, 3], [2, 2, 2]);
      const k = tf.tensor3d([1, 2, -1, 0, 4, 0, 1, 3, 0, 6, 2, 2], [2, 3, 2]);
      const v = tf.tensor3d([1, 4, -1, 3, 0, 1], [2, 3, 1]);
      const reference = (...args: tf.Tensor[]) => createAdvancedLayer({ type: 'attention' }).apply(args) as tf.Tensor;
      const custom = (q: tf.Tensor, k: tf.Tensor, v: tf.Tensor) => {
        const kt = apply({ type: 'op_permute', order: [1, 0] }, k);
        const logits = apply({ type: 'op_matmul' }, q, kt);
        const scaled = apply({ type: 'op_scale', factor: 1 / Math.sqrt(2) }, logits);
        const scores = apply({ type: 'op_softmax', axis: -1 }, scaled);
        return apply({ type: 'op_matmul' }, scores, v);
      };
      close(values(custom(q, k, v)), values(reference(q, k, v)));
      const gradients = (f: typeof custom) => tf.grads((...args: [tf.Tensor, tf.Tensor, tf.Tensor]) =>
        tf.sum(tf.square(f(...args))))([q, k, v]);
      const expected = gradients(reference);
      gradients(custom).forEach((grad, i) => {
        expect(values(grad).some(n => n !== 0)).toBe(true);
        close(values(grad), values(expected[i]));
      });
    });
  });

  it('uses graph Softmax exactly once in classification, loss and gradient inspection', () => {
    const baseline = tf.memory().numTensors;
    const model = newModel();
    model.layers.push({ type: 'linear', units: 2 }, { type: 'op_softmax', axis: 0 });
    model.graph = { inputs: [[2]], parents: [[-1], [0]], outputs: [1] };
    model.inputShape = [2];
    model.inputDim = 2;
    compileModel(model, 'sgd', 0.02, 'crossentropy');
    model.classNames = ['left', 'right'];
    const x = fromNested([[1, 0]]);
    const y = fromNested([0]);
    try {
      installModelWeights(model, [
        { layer: 0, name: 'kernel', shape: [2, 2], values: Float32Array.of(3, 0, 0, 3) },
        { layer: 0, name: 'bias', shape: [2], values: Float32Array.of(0, 0) },
      ]);
      const p = 1 / (1 + Math.exp(-3));
      close(predictHeads(model, x)[0].data, [p, 1 - p]);
      expect(evaluateLoss(model, x, y)).toBeCloseTo(-Math.log(p), 5);
      const probe = probeModel(model, x, { targets: y });
      close(probe.outputs[0].data, [p, 1 - p]);
      close(probe.layers[0].weights[1].gradient!.data, [p - 1, 1 - p]);
    } finally { disposeModel(model); }
    expect(tf.memory().numTensors).toBe(baseline);
  });

  it('provides seeded initializers, identical rows and zero anchor gradients', () => {
    const baseline = tf.memory().numTensors;
    for (const init of ['uniform', 'normal', 'he', 'xavier', 'ones', 'zeros', 'constant'] as const) {
      const read = () => {
        const layer = createAdvancedLayer({ type: 'op_parameter', shape: 'in, 2', name: 'W', init,
          seed: 42, trainable: true, value: -7 });
        try {
          return tf.tidy(() => {
            const anchor = tf.ones([2, 3]);
            const apply = (a: tf.Tensor) => layer.apply(a) as tf.Tensor;
            const output = values(apply(anchor));
            const grad = tf.grad(a => tf.sum(apply(a)))(anchor);
            close(values(grad), Array(6).fill(0));
            expect(output.every(Number.isFinite)).toBe(true);
            expect(output.slice(0, 6)).toEqual(output.slice(6));
            if (init === 'constant') expect(output[0]).toBe(-7);
            return output;
          });
        } finally { layer.dispose(); }
      };
      expect(read()).toEqual(read());
    }
    expect(tf.memory().numTensors).toBe(baseline);
  });
});

describe('graph math shapes and gradients', () => {
  it('uses the same defaults and closed configurations in Blockly, preview and file loading', () => {
    for (const type of Object.keys(mathLabels)) {
      const block = { type: 'gradflow_' + type, id: 'value' };
      const spec = advancedValue(block, (_, fallback) => fallback);
      expect(parseAdvancedLayer(spec)).toEqual(spec);
      expect(() => parseAdvancedLayer({ ...Object(spec), injected: 'ignored' })).toThrow(/Unexpected fields/);
      expect(advancedPython(block, () => '')).toBeTruthy();
    }
    const p = { type: 'op_parameter', shape: 'in/2, in*2', name: 'W', init: 'he', seed: 1, value: 0, trainable: true } as const;
    expect(advancedShape(p, [[4]])).toEqual({ shape: [2,8], params: 16 });
    expect(() => advancedShape(p, [[3]])).toThrow(/positive whole/);
    expect(() => parseAdvancedLayer({ ...p, shape: 'in+9' })).toThrow(/dimensions/);
    expect(() => parseAdvancedLayer({ ...p, seed: -1 })).toThrow(/seed/);
    expect(() => parseAdvancedLayer({ ...p, name: '../name' })).toThrow(/parameter name/);
    expect(() => parseAdvancedLayer({ ...p, trainable: 'yes' })).toThrow(/trainable/);
    expect(() => parseAdvancedLayer({ type: 'op_permute', order: [0,0] })).toThrow(/once/);
    expect(() => advancedShape({ type: 'op_binary', op: 'add' }, [[4,2], [4]])).toThrow(/broadcast/);
    expect(() => advancedShape({ type: 'op_where' }, [[4,2], [4]])).toThrow(/3 inputs/);
    expect(() => advancedShape({ type: 'op_matmul' }, [[4,2], [4,2]])).toThrow(/inner/);
    expect(() => advancedShape({ type: 'op_slice', axis: 0, start: 1, size: 2 }, [[2]])).toThrow(/outside/);
    expect(() => advancedShape({ type: 'op_expand', axis: 2 }, [[2]])).toThrow(/Axis/);
    expect(() => advancedShape({ type: 'op_broadcast', shape: '1000, in' }, [[100]])).toThrow(/65,536/);
  });

  it('broadcasts only sample axes and sums repeated gradients back into each sample', () => {
    tf.tidy(() => {
      const a = tf.tensor3d([1,2,3,4,5,6,7,8], [2,2,2]);
      const b = tf.tensor2d([[1, 2], [2, 4]]);
      const result = apply({ type: 'op_binary', op: 'divide' }, a, b);
      close(values(result), [1,1,3,2,2.5,1.5,3.5,2]);
      const difference = apply({ type: 'op_binary', op: 'subtract' }, a, b);
      close(values(difference), [0,0,2,2,3,2,5,4]);
      const grad = tf.grad(x => tf.sum(apply({ type: 'op_binary', op: 'multiply' }, a, x)))(b);
      close(values(grad), [4,6,12,14]);
      close(values(tf.grad(x => tf.sum(apply({ type: 'op_broadcast', shape: '3, in' }, x)))(b)), [3,3,3,3]);
      const dot = apply({ type: 'op_matmul' }, b, b);
      expect(dot.shape).toEqual([2, 1]);
      close(values(dot), [5,20]);
      const matrix = tf.reshape(b, [2,2,1]);
      const batch = tf.reshape(a, [2,2,1,2]);
      const multiply = (weights: tf.Tensor) => apply({ type: 'op_matmul' }, batch, weights);
      close(values(multiply(matrix)), [5,11,34,46]);
      close(values(tf.grad(x => tf.sum(multiply(x)))(matrix)), [4,6,12,14]);
    });
  });

  it('selects rows per sample, accumulates repeated indices, and keeps time axes explicit', () => {
    tf.tidy(() => {
      const a = tf.tensor3d([1,2,3,4,5,6, 7,8,9,10,11,12], [2,2,3]);
      const indices = tf.tensor2d([[2,2], [1,0]]);
      const select = (x: tf.Tensor) => apply({ type: 'op_gather', axis: -1 }, x, indices);
      close(values(select(a)), [3,3,6,6,8,7,11,10]);
      close(values(tf.grad(x => tf.sum(select(x)))(a)), [0,0,2,0,0,2, 1,1,0,1,1,0]);
      const split = (x: tf.Tensor, start: number) => apply({ type: 'op_squeeze', axis: 0 },
        apply({ type: 'op_slice', axis: 0, start, size: 1 }, x));
      const stack = (x: tf.Tensor) => apply({ type: 'op_stack', axis: 0 }, split(x, -1), split(x, 0));
      expect(apply({ type: 'op_expand', axis: -1 }, split(a, -1)).shape).toEqual([2,3,1]);
      close(values(stack(a)), [4,5,6,1,2,3, 10,11,12,7,8,9]);
      close(values(tf.grad(x => tf.sum(stack(x)))(a)), Array(12).fill(1));
      expect(() => apply({ type: 'op_gather', axis: 0 }, a, indices)).toThrow(/index/);
    });
  });

  it('keeps masked rows finite, hides future keys and detaches only the requested branch', () => {
    tf.tidy(() => {
      const a = tf.zeros([2,2,2]);
      const mask = tf.tensor2d([[1,1], [0,0]]);
      const attention = (x: tf.Tensor) => apply({ type: 'op_masked_softmax', causal: true }, x, mask);
      close(values(attention(a)), [1,0,0.5,0.5, 0,0,0,0]);
      close(values(tf.grad(x => tf.sum(tf.mul(attention(x), tf.tensor1d([1,0]))))(a)),
        [0,0,0.25,-0.25, 0,0,0,0]);
      const choose = (x: tf.Tensor) => apply({ type: 'op_where' }, mask, x, apply({ type: 'op_stop' }, x));
      close(values(tf.grad(x => tf.sum(choose(x)))(a)), [1,1,1,1,0,0,0,0]);
      close(values(tf.grad(x => tf.sum(apply({ type: 'op_stop' }, x)))(a)), Array(8).fill(0));
      expect(() => apply({ type: 'op_where' }, tf.fill([2,2], 0.1), a, a)).toThrow(/binary/);
    });
  });

  it('supports non-final softmax axes and reductions including singleton outputs', () => {
    tf.tidy(() => {
      const x = tf.tensor3d([1, 3, 2, 4], [1,2,2]);
      const y = apply({ type: 'op_softmax', axis: 0 }, x);
      close(values(y), [0.26894142, 0.26894142, 0.73105858, 0.73105858]);
      const reduced = apply({ type: 'op_reduce', op: 'sum', axis: 0, keep: false }, y);
      close(values(reduced), [1,1]);
      expect(apply({ type: 'op_reduce', op: 'mean', axis: -1, keep: false }, reduced).shape).toEqual([1,1]);
      const gradient = tf.grad(z => tf.sum(apply({ type: 'op_reduce', op: 'max', axis: -1, keep: true }, z)))(x);
      close(values(gradient), [0,1,0,1]);
    });
  });
});
