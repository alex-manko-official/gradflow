import { beforeAll, describe, expect, it } from 'vitest';
import '@tensorflow/tfjs-backend-cpu';
import * as tf from '@tensorflow/tfjs-core';
import { addLayer, compileModel, disposeModel, evaluateLoss, newModel, regressionValues, trainModel } from '../src/engine';
import { advancedShape, createAdvancedLayer } from '../src/advancedLayers';
import { clearManualState, manualState, manualValue, restoreManualState } from '../src/manual';
import { parseFormula, type FormulaCode } from '../src/formula';
import { restoreModel, restoreWeights, serializeModel, serializeWeights } from '../src/modelFile';
import { fromNested } from '../src/tensor';
import type { Model, Tensor, Value } from '../src/ir';
import { MANUAL_EXAMPLES } from '../src/manualExamples';
import { WorkspaceRunner } from '../src/interpreter';
import { workspaceToPython } from '../src/python';

beforeAll(async () => { await tf.setBackend('cpu'); await tf.ready(); });

const op = (type: string, inputs: Record<string, Value>, fields: Record<string, unknown> = {}) =>
  manualValue({ id: type, type: 'gradflow_' + type, fields }, (name, fallback) => inputs[name] ?? fallback);
const formula = (...code: FormulaCode) => ({ kind: 'formula' as const, code });
const loss: FormulaCode = ['pred','target','sub','square',0.5,'mul'];
const parameter = (MODEL: Model, INDEX: number, KEY = 'value') =>
  (op('parameter', { MODEL, INDEX }, { KEY }) as Tensor).data[0];

describe('differentiable formulas and manual learning', () => {
  it.each(MANUAL_EXAMPLES)('runs the complete $name example and releases all tensors', async ({ workspace }) => {
    const baseline = tf.memory().numTensors;
    const printed: string[] = [], errors: string[] = [];
    const runner = new WorkspaceRunner(workspace(), {
      onPrint: line => printed.push(line), onError: error => errors.push(error.message),
    }, { isStopped: () => false, waitIfPaused: async () => {} });
    try {
      await runner.run();
      expect(errors).toEqual([]);
      expect(printed.length).toBeGreaterThanOrEqual(3);
      expect(printed.join(' ')).not.toMatch(/NaN|Infinity|undefined/);
      expect(workspaceToPython(workspace())).not.toMatch(/TODO|unknown block/);
    } finally { runner.dispose(); }
    expect(tf.memory().numTensors).toBe(baseline);
  });
  it('evaluates analytical derivatives and rejects missing, unsafe and oversized expressions', () => {
    const FORMULA = formula('x','square','x','mul');
    expect(op('formula_at', { FORMULA, X: 2 })).toBe(8);
    expect(op('formula_at', { FORMULA, X: 2 }, { MODE:'grad' })).toBe(12);
    const derivative = op('formula_at',{ FORMULA, X: fromNested([1,-3]) }, { MODE:'grad' }) as Tensor;
    expect(Array.from(derivative.data)).toEqual([3,27]);
    for (const bad of [[],['sub'],['x','pred','add'],['__proto__'],['constructor'],[NaN],Array(101).fill('x')]) {
      expect(() => parseFormula(bad,'activation')).toThrow();
    }
    expect(() => parseFormula(['pred','square'],'loss')).toThrow(/target/);
  });
  it('matches exact gradients, custom momentum, state updates and the compiled optimizer', () => {
    const baseline = tf.memory().numTensors;
    const MODEL = newModel();
    addLayer(MODEL, { type: 'linear', units: 1 });
    compileModel(MODEL,'sgd',0.1,'custom',undefined,loss);
    const backward = () => op('backward',{MODEL,X:fromNested([[1],[2]]),Y:fromNested([2,4])});
    const step = () => op('formula_step', {
      MODEL, STATE: formula('state',0.5,'mul','grad','add'),
      UPDATE: formula('weight','state','lr','mul','sub'), LR:0.1,
    });
    try {
      backward();
      expect(op('parameter_count',{MODEL})).toBe(2);
      op('set_parameter',{ MODEL, INDEX:1, VALUE:fromNested([[0]]) });
      op('set_parameter',{ MODEL, INDEX:2, VALUE:fromNested([0]) });
      expect(step).toThrow(/fresh batch/);
      backward();
      expect(op('batch_loss',{MODEL})).toBeCloseTo(5);
      expect(parameter(MODEL,1,'gradient')).toBeCloseTo(-5);
      expect(parameter(MODEL,2,'gradient')).toBeCloseTo(-3);
      expect(() => op('formula_step',{MODEL,UPDATE:formula('grad',0,'div')})).toThrow(/finite/);
      expect(parameter(MODEL,1)).toBe(0);
      step();
      expect(parameter(MODEL,1)).toBeCloseTo(0.5);
      expect(parameter(MODEL,2)).toBeCloseTo(0.3);
      expect(step).toThrow(/fresh batch/);
      backward();
      const grad = parameter(MODEL,1,'gradient');
      step();
      expect(parameter(MODEL,1,'state')).toBeCloseTo(-2.5 + grad);
      expect(parameter(MODEL,1)).toBeCloseTo(0.5 - 0.1 * (grad - 2.5));
      backward();
      const old = parameter(MODEL,1), nextGrad = parameter(MODEL,1,'gradient');
      op('optimizer_step',{MODEL});
      expect(parameter(MODEL,1)).toBeCloseTo(old - 0.1 * nextGrad);
      backward();
      op('zero_grad',{MODEL});
      expect(() => parameter(MODEL,1,'gradient')).toThrow(/gradients/);
    } finally { disposeModel(MODEL); }
    expect(tf.memory().numTensors).toBe(baseline);
  });
  it('trains a formula layer and loss, validates serialized opcodes and restores predictions', async () => {
    const make = () => {
      const m = newModel();
      addLayer(m,{type:'linear',units:3});
      addLayer(m,{type:'formula_activation',formula:['x','x','sigmoid','mul','weight','mul']});
      addLayer(m,{type:'linear',units:1});
      return compileModel(m,'adam',0.01,'custom',undefined,loss);
    };
    const x = fromNested([[1],[2],[3]]), y = fromNested([2,4,6]);
    const baseline = tf.memory().numTensors;
    const model = make(), other = make();
    let restored;
    try {
      await trainModel(model, x, y, { epochs:3, batchSize:3 });
      const expected = regressionValues(model,x);
      expect(evaluateLoss(model,x,y)).toBeCloseTo(expected.reduce((s,n,i)=>s+(n-y.data[i])**2,0)/6);
      const text = await serializeModel(model);
      restored = await restoreModel(text);
      expect(regressionValues(restored,x)).toEqual(expected);
      expect(restored.compile?.customLoss).toEqual(loss);
      await restoreWeights(other,await serializeWeights(model));
      expect(regressionValues(other,x)).toEqual(expected);
      const file = JSON.parse(text);
      file.layers[1].formula = ['constructor'];
      await expect(restoreModel(JSON.stringify(file))).rejects.toThrow();
      const corrupt = JSON.parse(text);
      corrupt.compile.customLoss = ['x'];
      await expect(restoreModel(JSON.stringify(corrupt))).rejects.toThrow();
    } finally {
      disposeModel(model); disposeModel(other); if (restored) disposeModel(restored);
    }
    expect(tf.memory().numTensors).toBe(baseline);
  });
});

it('creates trainable coefficients, applies exact updates and restores optimizer slots without stale gradients', async () => {
  const baseline = tf.memory().numTensors;
  const MODEL = newModel();
  addLayer(MODEL,{type:'formula_activation',formula:['weight','x','mul']});
  compileModel(MODEL,'sgd',0.1,'mse');
  const backward = (m = MODEL) => op('backward',{MODEL:m,X:fromNested([[2]]),Y:fromNested([4])});
  const step = (m = MODEL) => op('formula_step',{MODEL:m,LR:0.1,
    STATE:formula('state','grad','add'), UPDATE:formula('weight','state','lr','mul','sub')});
  try {
    backward();
    expect(parameter(MODEL,1)).toBe(1);
    expect(parameter(MODEL,1,'gradient')).toBe(-8);
    step();
    expect(parameter(MODEL,1)).toBeCloseTo(1.8);
    const saved = manualState(MODEL)!;
    expect(saved.step).toBe(1);
    const restored = await restoreModel(await serializeModel(MODEL));
    try {
      expect(manualState(restored)).toEqual(saved);
      expect(() => step(restored)).toThrow(/fresh batch/);
      backward(restored); step(restored);
      expect(parameter(restored,1)).toBeCloseTo(2.76);
    } finally { disposeModel(restored); }
    clearManualState(MODEL);
    expect(() => restoreManualState(MODEL,{step:0,state:[]})).toThrow();
    expect(() => restoreManualState(MODEL,{step:1,state:[]})).toThrow();
    restoreManualState(MODEL,saved);
    expect(step).toThrow(/fresh batch/);
    backward(); step();
    expect(parameter(MODEL,1)).toBeCloseTo(2.76);
    expect(manualState(MODEL)!.step).toBe(2);
  } finally { disposeModel(MODEL); }
  expect(tf.memory().numTensors).toBe(baseline);
});

describe('masked variable-length sequences', () => {
  it('pads jagged rows to the longest and preserves real zeros using explicit lengths', () => {
    const ROWS = [[0,2,1],[],[3]];
    const lengths = op('sequence_lengths',{ROWS}) as Tensor;
    const mask = op('sequence_mask',{ROWS:lengths}) as Tensor;
    const values = op('pad_sequences',{ROWS}) as Tensor;
    expect(Array.from(lengths.data)).toEqual([3,0,1]);
    expect(Array.from(mask.data)).toEqual([1,1,1,0,0,0,1,0,0]);
    expect(Array.from(values.data)).toEqual([0,2,1,0,0,0,3,0,0]);
    expect(() => op('pad_sequences',{ROWS,WIDTH:2})).toThrow(/width/);
    expect(() => op('sequence_mask',{ROWS:[-1]})).toThrow(/length/);
  });
  it('blocks future inputs, handles all-masked queries, and validates attention shapes', () => {
    const spec = {type:'masked_attention' as const,heads:2,causal:true};
    expect(() => advancedShape(spec,[[3,2],[4]])).toThrow(/mask/);
    expect(advancedShape(spec,[[3,2],[4,2],[4,2],[3,4]]).shape).toEqual([3,2]);
    const layer = createAdvancedLayer(spec);
    const read = (n: number) => tf.tidy(() => {
      const q = tf.tensor3d([1,2,n,n,1,2],[1,3,2]);
      const gate = tf.tensor2d([[1,1,0]]);
      return Array.from((layer.apply([q,gate]) as tf.Tensor).dataSync());
    });
    try {
      const a = read(2), b = read(8);
      expect(a.slice(0,2)).toEqual(b.slice(0,2));
      expect(a.slice(-2).every(x => x === 0)).toBe(true);
    } finally { layer.dispose(); }
  });
  it('trains and restores Q/K/V attention with a separate per-query mask', async () => {
    const baseline = tf.memory().numTensors;
    const m = newModel();
    addLayer(m,{type:'masked_attention',heads:2,causal:false});
    addLayer(m,{type:'flatten'});
    addLayer(m,{type:'linear',units:1});
    m.graph = {
      inputs:[[2,2],[3,2],[3,1],[2,3]],parents:[[-1,-2,-3,-4],[0],[1]],outputs:[2],
    };
    compileModel(m,'adam',0.01,'mse');
    const q = fromNested([[[1,2],[2,1]]]);
    const k = fromNested([[[1,2],[2,1],[1,1]]]);
    const v = fromNested([[[1],[2],[3]]]);
    const mask = fromNested([[[1,0,0],[1,1,0]]]);
    const xs = [q,k,v,mask];
    let restored;
    try {
      await trainModel(m,xs,fromNested([1]),{epochs:2,batchSize:1});
      const prediction = regressionValues(m,xs);
      restored = await restoreModel(await serializeModel(m));
      const modified = fromNested([[[1],[2],[-9]]]);
      expect(regressionValues(restored,[q,k,modified,mask])).toEqual(prediction);
    } finally { disposeModel(m); if (restored) disposeModel(restored); }
    expect(tf.memory().numTensors).toBe(baseline);
  });
  it('keeps predictions invariant to hidden padding, trims new batches and reloads the graph', async () => {
    const baseline = tf.memory().numTensors;
    const m = newModel();
    addLayer(m,{type:'embedding',vocab:4,dim:4});
    addLayer(m,{type:'masked_attention',heads:2,causal:false});
    addLayer(m,{type:'masked_mean'});
    addLayer(m,{type:'linear',units:1});
    m.graph = {inputs:[[3],[3]],parents:[[-1],[0,-2],[1,-2],[2]],outputs:[3]};
    compileModel(m,'adam',0.01,'mse');
    const xs = [fromNested([[1,2,0],[1,0,0]]),fromNested([[1,1,0],[1,0,0]])];
    let restored;
    try {
      await trainModel(m,xs,fromNested([1,2]),{epochs:2,batchSize:2});
      const result = regressionValues(m,xs);
      expect(regressionValues(m,[fromNested([[1,2,3],[1,3,3]]),xs[1]])).toEqual(result);
      const trimmed = [fromNested([[1,2],[1,0]]),fromNested([[1,1],[1,0]])];
      expect(regressionValues(m,trimmed)).toEqual(result);
      restored = await restoreModel(await serializeModel(m));
      expect(regressionValues(restored,trimmed)).toEqual(result);
    } finally { disposeModel(m); if (restored) disposeModel(restored); }
    expect(tf.memory().numTensors).toBe(baseline);
  });
});
