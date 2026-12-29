import { beforeAll, expect, it } from 'vitest';
import '@tensorflow/tfjs-backend-cpu';
import * as tf from '@tensorflow/tfjs-core';
import type { LayersModel } from '@tensorflow/tfjs-layers';
import { program } from '../src/advancedExamples';
import { buildCompiled, compileModel, disposeModel, newModel, weightSlots } from '../src/engine';
import { WorkspaceRunner, type AstBlock } from '../src/interpreter';
import type { Model } from '../src/ir';

beforeAll(async () => { await tf.setBackend('cpu'); await tf.ready(); });

function close(actual: ArrayLike<number>, expected: ArrayLike<number>, name: string) {
  expect(actual.length, name).toBe(expected.length);
  for (let i = 0; i < expected.length; i++) expect(actual[i], name + '[' + i + ']').toBeCloseTo(expected[i], 5);
}

// Independent, double-precision objectives keep float32 roundoff out of the
// numerical derivative. Perturb each coordinate in turn, including tied weights.
function differences(values: number[], score: (v: number[]) => number) {
  const h = 1e-5;
  return values.map((value, i) => {
    const plus = values.slice(), minus = values.slice();
    plus[i] = value + h;
    minus[i] = value - h;
    return (score(plus) - score(minus)) / (2 * h);
  });
}

async function scannedCell() {
  const { op, text, number, get, set, workspace } = program('bptt');
  const port = (INDEX: number) => op('module_port', {}, { INDEX });
  const parameter = (NAME: string, shape: string, input: number) => op('graph_apply', {
    LAYER: op('op_parameter', { SHAPE: text(shape) }, { NAME, INIT: 'zeros', TRAINABLE: true }),
    SOURCE: port(input),
  });
  const product = (index: number, name: string) => op('tensor_matmul', {
    A: port(index), B: parameter(name, 'in, 2', index),
  });
  const add = (A: AstBlock, B: AstBlock) => op('tensor_binary', { A, B }, { OP: 'add' });
  const fields = { NAME: 'Cell', INPUTS: 2, OUTPUTS: 1, DEFAULT_WIDTH: 2 };
  const cell = op('module_define', {
    RESULT: op('graph_apply', {
      LAYER: op('tanh'), SOURCE: add(add(product(1, 'kernel'), product(2, 'recurrent_kernel')), parameter('bias', '2', 1)),
    }),
  }, fields);
  const state = workspace(
    set('sequence', op('graph_input', { SHAPE: text('3, 2') })),
    set('states', op('module_scan', { SOURCE: get('sequence'), WIDTH: number(2) },
      { NAME: 'Cell', WEIGHTS: 'own', RETURN: 'sequence', DETACH: false })),
    set('model', op('graph_model', { INPUTS: get('sequence'), OUTPUTS: get('states') })),
  );
  state.blocks!.blocks!.push(cell);
  const runner = new WorkspaceRunner(state, { onError: e => { throw e; } },
    { isStopped: () => false, waitIfPaused: async () => {} });
  try {
    await runner.run();
    return runner.context.globals.get('model') as Model;
  } finally { runner.dispose(); }
}

const sequence = [0.2, -0.5, 0.1, 0.3, -0.4, 0.8];
const weights: Record<string, number[]> = {
  kernel: [0.4, -0.3, 0.7, 0.2], recurrent_kernel: [0.25, 0.5, -0.4, 0.3], bias: [0.1, -0.2],
};

function recurrence(x: number[], w: Record<string, number[]>) {
  let state = [0, 0];
  const outputs: number[] = [];
  for (let t = 0; t < 3; t++) {
    state = [0, 1].map(j => Math.tanh(
      x[2*t] * w.kernel[j] + x[2*t+1] * w.kernel[j+2] +
      state[0] * w.recurrent_kernel[j] + state[1] * w.recurrent_kernel[j+2] + w.bias[j],
    ));
    outputs.push(...state);
  }
  return outputs;
}

// Only the final state is supervised. Nonzero gradients at the first input
// therefore require propagation through both recurrent connections.
function lastLoss(x: number[], w: Record<string, number[]>) {
  const y = recurrence(x, w);
  return ((y[4] - 0.2) ** 2 + (y[5] + 0.1) ** 2) / 2;
}

function runCell(model: Model) {
  compileModel(model, 'sgd', 0.05, 'mse');
  const native = buildCompiled(model, 1);
  model.native = native;
  try {
    const vars = weightSlots(native).filter(s => s.variable.trainable);
    expect(vars.map(v => v.name).sort()).toEqual(Object.keys(weights).sort());
    return tf.tidy(() => {
      for (const { variable, name } of vars) variable.write(tf.tensor(weights[name], variable.shape as number[]));
      const trainable = vars.map(v => v.variable.read() as tf.Variable);
      const x = tf.tensor3d(sequence, [1,3,2]);
      const forward = (input: tf.Tensor) => native.apply(input) as tf.Tensor;
      const loss = (input: tf.Tensor) => {
        const last = tf.slice(forward(input), [0,2,0], [1,1,2]);
        return tf.mean(tf.square(tf.sub(last, tf.tensor1d([0.2, -0.1])))) as tf.Scalar;
      };
      const outputs = Array.from(forward(x).dataSync());
      const dx = Array.from(tf.grad(loss)(x).dataSync());
      const { grads } = tf.variableGrads(() => loss(x), trainable);
      const dw: Record<string, number[]> = {}, after: Record<string, number[]> = {};
      vars.forEach(({ name }, i) => { dw[name] = Array.from(grads[trainable[i].name].dataSync()); });
      native.optimizer.minimize(() => loss(x), false, trainable);
      vars.forEach(({ name, variable }) => { after[name] = Array.from(variable.read().dataSync()); });
      return { outputs, dx, dw, after };
    });
  } finally { disposeModel(model); }
}

it('matches a built-in SimpleRNN, full backpropagation through time and one shared SGD update', async () => {
  const baseline = tf.memory().numTensors;
  const builtIn = newModel();
  builtIn.inputShape = [3,2];
  builtIn.inputDim = 6;
  builtIn.layers.push({ type: 'rnn', units: 2, returnSequences: true });
  builtIn.graph = { inputs: [[3,2]], parents: [[-1]], outputs: [0] };
  const actual = runCell(await scannedCell());
  const reference = runCell(builtIn);
  close(actual.outputs, reference.outputs, 'all hidden states');
  close(actual.outputs, recurrence(sequence, weights), 'reference recurrence');
  close(actual.dx, reference.dx, 'input gradients');
  close(actual.dx, differences(sequence, x => lastLoss(x, weights)), 'finite differences for sequence');
  expect(Math.abs(actual.dx[0])).toBeGreaterThan(1e-4);
  for (const [name, values] of Object.entries(weights)) {
    const numeric = differences(values, v => lastLoss(sequence, { ...weights, [name]: v }));
    close(actual.dw[name], reference.dw[name], name + ' gradients');
    close(actual.dw[name], numeric, name + ' finite differences');
    close(actual.after[name], reference.after[name], name + ' SGD');
    close(actual.after[name], values.map((v, i) => v - 0.05 * numeric[i]), name + ' shared update');
  }
  expect(tf.memory().numTensors).toBe(baseline);
});

it.each([false, true])('checks custom attention Q, K, V and trainable scale by central differences (causal %s)', causal => {
  const baseline = tf.memory().numTensors;
  const model = newModel();
  model.inputShape = [2,2];
  model.inputDim = 4;
  model.layers.push(
    { type: 'op_permute', order: [1,0] }, { type: 'op_matmul' },
    { type: 'op_parameter', name: 'scale', trainable: true, shape: '1', init: 'constant', value: 0.7, seed: 0 },
    { type: 'op_binary', op: 'multiply' }, { type: 'op_masked_softmax', causal }, { type: 'op_matmul' },
  );
  model.graph = {
    inputs: [[2,2],[3,2],[3,2],[3]], parents: [[-2],[-1,0],[-1],[1,2],[3,-4],[4,-3]], outputs: [5],
  };
  compileModel(model, 'sgd', 0.05, 'mse');
  const q = [0.5,-0.8, 0.2,0.6], k = [0.7,0.3, -0.5,0.9, 0.4,0.1], v = [0.2,0.6, 1,-0.3, -0.5,0.7];
  const gate = causal ? [1,1,1] : [1,0,1];
  const objective = (query: number[], keys: number[], values: number[], scale: number) => {
    let score = 0;
    for (let row = 0; row < 2; row++) {
      const rowWeights = gate.map((keep, j) => !keep || (causal && j > row) ? 0 :
        Math.exp(scale * (query[2*row]*keys[2*j] + query[2*row+1]*keys[2*j+1])));
      const total = rowWeights.reduce((a,b) => a+b);
      for (let col = 0; col < 2; col++) {
        const mixed = rowWeights.reduce((s,p,j) => s + p*values[2*j+col], 0) / total;
        score += mixed ** 2;
      }
    }
    return score;
  };
  const native: LayersModel = buildCompiled(model, 1);
  model.native = native;
  try {
    tf.tidy(() => {
      const tensors = [q,k,v].map(data => tf.tensor3d(data, [1, data.length/2, 2]));
      const mask = tf.tensor2d(gate, [1,3]);
      const score = (...args: tf.Tensor[]) => tf.sum(tf.square(native.apply([...args, mask]) as tf.Tensor)) as tf.Scalar;
      const { value, grads } = tf.valueAndGrads(score)(tensors);
      expect(value.dataSync()[0]).toBeCloseTo(objective(q,k,v,0.7), 5);
      close(grads[0].dataSync(), differences(q, x => objective(x,k,v,0.7)), 'query');
      close(grads[1].dataSync(), differences(k, x => objective(q,x,v,0.7)), 'key');
      close(grads[2].dataSync(), differences(v, x => objective(q,k,x,0.7)), 'value');
      const scale = native.trainableWeights[0].read() as tf.Variable;
      const derivative = tf.variableGrads(() => score(...tensors), [scale]).grads[scale.name];
      close(derivative.dataSync(), differences([0.7], ([s]) => objective(q,k,v,s)), 'scale');
      expect(Math.abs(derivative.dataSync()[0])).toBeGreaterThan(1e-4);
    });
  } finally { disposeModel(model); }
  expect(tf.memory().numTensors).toBe(baseline);
});
