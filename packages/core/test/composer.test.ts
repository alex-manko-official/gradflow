import { beforeAll, expect, it, describe } from 'vitest';
import '@tensorflow/tfjs-backend-cpu';
import * as tf from '@tensorflow/tfjs-core';
import { encoderDecoderExample, EXAMPLES, overfittingExample, residualExample, twoInputsExample } from '../src/examples';
import { type ChartSpec, type WorkspaceState, WorkspaceRunner } from '../src/interpreter';
import { disposeModel, compileModel, newModel, trainModel, predictHeads, addLayer, evaluateLoss, evaluateAccuracy, confusionMatrix } from '../src/engine';
import { type Model, type GraphNode, type Report, type Value, type GradflowError } from '../src/ir';
import { configureTraining, type Schedule, splitThree } from '../src/training';
import { graphModel, graphValue, validateGraph } from '../src/graph';
import { loadIris } from '../src/datasets';
import { inspectModel } from '../src/network';
import { layerData } from '../src/nativeNetwork';
import { fromNested } from '../src/tensor';
import { serializeWeights, serializeModel, restoreWeights, restoreModel } from '../src/modelFile';
import { workspaceToPython } from '../src/python';

beforeAll(async () => { await tf.setBackend('cpu'); await tf.ready(); });

async function run(state: WorkspaceState, check: (data: {
  model: Model; report: Report; globals: Map<string, Value>; charts: ChartSpec[]; files: Map<string,string>;
}) => void | Promise<void>) {
  const count = tf.memory().numTensors;
  const files = new Map<string,string>();
  const charts: ChartSpec[] = [];
  let error: GradflowError | undefined;
  const runner = new WorkspaceRunner(state, {
    onError: e => { error = e; },
    onVisual: chart => charts.push(chart),
    onWriteFile: f => files.set(f.name, f.text),
  }, { isStopped: () => false, waitIfPaused: async () => {} });
  try {
    await runner.run();
    expect(error, error?.message).toBeUndefined();
    const { globals, lastReport } = runner.context;
    await check({ model: globals.get('model') as Model, report: lastReport!, globals, charts, files });
  } finally { runner.dispose(); }
  expect(tf.memory().numTensors).toBe(count);
}

describe('Functional models', () => {
  it('preserves a residual connection and validates every layer before loading a model file', async () => {
    await run(residualExample(), async ({ model, charts }) => {
      expect(model.graph?.parents.at(-1)).toEqual([2, -1]);
      expect(inspectModel(model).layers.at(-1)?.output).toEqual([2]);
      expect(charts.some(c => c.architecture?.layers.at(-1)?.parents[1] === -1)).toBe(true);
      const text = await serializeModel(model);
      const copy = await restoreModel(text);
      const x = fromNested([[0,1],[1,1]]);
      try {
        expect(predictHeads(copy, x)).toEqual(predictHeads(model, x));
        expect(layerData(copy, 2, '', 'act', x).shape).toEqual([2, 12]);
      } finally { disposeModel(copy); }
      const invalid = JSON.parse(text);
      invalid.graph.parents[0][0] = 2;
      await expect(restoreModel(JSON.stringify(invalid), 'load')).rejects.toMatchObject({ blockId: 'load' });
    });
  });
  it('trains two different objectives with shared layers, preserving ordered inputs and outputs after reload', async () => {
    await run(twoInputsExample(), async ({ model, globals }) => {
      const inputs = [fromNested([[0],[1]]), fromNested([[1],[1]])];
      const outputs = predictHeads(model, inputs);
      expect(outputs.map(t => t.shape)).toEqual([[2,1],[2,2]]);
      expect(globals.get('probabilities')).toMatchObject({ shape: [4,2] });
      expect(model.compile?.headLosses).toEqual(['mse', 'crossentropy']);
      expect(typeof globals.get('xor_accuracy')).toBe('number');
      const sums = fromNested([[1],[2]]), xor = fromNested([1,0]);
      const loss = evaluateLoss(model, inputs, [sums, xor]);
      const expected = ((outputs[0].data[0] - 1) ** 2 + (outputs[0].data[1] - 2) ** 2 -
        Math.log(outputs[1].data[1]) - Math.log(outputs[1].data[2])) / 2;
      expect(loss).toBeCloseTo(expected, 4);
      expect(() => evaluateLoss(model, inputs, sums)).toThrow(/each of the 2 outputs/);
      const matrix = confusionMatrix(model, inputs, xor, undefined, 'cm', 1);
      expect(matrix.flat().reduce((a, b) => a + b)).toBe(2);
      expect(evaluateAccuracy(model, inputs, xor, 'acc', 1)).toBe((matrix[0][0] + matrix[1][1]) / 2);
      expect(() => evaluateAccuracy(model, inputs, xor, 'acc', 2)).toThrow(/1 to 2/);
      const copy = await restoreModel(await serializeModel(model));
      try {
        expect(predictHeads(copy, inputs)).toEqual(outputs);
        await restoreWeights(copy, await serializeWeights(model));
        expect(predictHeads(copy, inputs)).toEqual(outputs);
        expect(() => predictHeads(copy, inputs[0])).toThrow(/2 input/);
        const targets = [sums, xor];
        copy.training = { validation: { x: inputs, y: targets } };
        const history = await trainModel(copy, inputs, targets, { epochs: 2, batchSize: 2 });
        expect(history.validationLosses?.at(-1)).toBeCloseTo(evaluateLoss(copy, inputs, targets), 6);
      } finally { disposeModel(copy); }
    });
  });
  it('uses the same encoder memory for the keys and values of a decoder with a different sequence length', async () => {
    await run(encoderDecoderExample(), async ({ model, globals }) => {
      const layer = model.layers.findIndex(l => l.type === 'multihead_attention');
      const [q,k,v] = model.graph!.parents[layer];
      expect(k).toBe(v);
      expect(q).not.toBe(k);
      expect(inspectModel(model).layers[layer].output).toEqual([1, 8]);
      const inputs = [fromNested([[0,1],[0,1]]), fromNested([[0],[1]])];
      expect(layerData(model, layer + 1, '', 'read', inputs).shape).toEqual([2,1,8]);
      expect(Number.isFinite(globals.get('score'))).toBe(true);
      const copy = await restoreModel(await serializeModel(model));
      try { expect(predictHeads(copy, inputs)).toEqual(predictHeads(model, inputs)); }
      finally { disposeModel(copy); }
    });
  });
  it('points to an incompatible merge and rejects disconnected inputs and forward references', () => {
    const node = (size: number) => graphValue({ type: 'gradflow_graph_input', id: 'input' }, () => size) as GraphNode;
    const a = node(2), b = node(3);
    expect(() => graphValue({ type: 'gradflow_graph_merge', id: 'merge' }, key => key === 'A' ? a : b)).toThrow(/branches/);
    const output = graphValue({ type: 'gradflow_graph_apply', id: 'dense' }, key =>
      key === 'SOURCE' ? a : { type: 'linear', units: 1 }) as GraphNode;
    expect(() => graphModel([b], [output], 'model')).toThrow(/missing/);
    expect(() => graphModel([a, b], [output], 'model')).toThrow(/no path/);
    expect(() => validateGraph({ inputs: [[2]], outputs: [0], parents: [[0]] }, [{ type: 'flatten' }])).toThrow(/earlier/);
  });
});

describe('Training policies and inspection', () => {
  it('accepts both Blockly JSON checkboxes and legacy text values', () => {
    for (const restore of [true, false, 'TRUE', 'FALSE']) {
      const model = newModel();
      configureTraining({ type: 'gradflow_fit_stopping', id: 'stop', fields: { RESTORE: restore } },
        (name, fallback) => name === 'MODEL' ? model : fallback!);
      expect(model.training?.stopping?.restore).toBe(restore === true || restore === 'TRUE');
    }
  });
  it('keeps test, validation and training samples separate', () => {
    const ds = loadIris();
    const { train, validation, test } = splitThree({ ...ds, features: ds.features.map((_, i) => [i]) }, 20, 10);
    expect([train, validation, test].map(x => x.features.length)).toEqual([105,30,15]);
    expect(new Set([...train.features, ...validation.features, ...test.features].flat()).size).toBe(150);
  });
  it('saves and restores the best epoch from an independent holdout', async () => {
    await run(overfittingExample(), async ({ report, model, files, charts }) => {
      expect(charts.find(c => c.title.startsWith('split ·'))?.bars?.map(bar => bar.value)).toEqual([104,23,23]);
      expect(report.validationAccs?.length).toBe(report.epochs);
      expect(report.bestEpoch).toBe(report.validationLosses!.indexOf(Math.min(...report.validationLosses!)) + 1);
      const best = await restoreModel(files.get('best_iris.gradflow.model.json')!);
      try {
        const batch = fromNested([[1, 2, 3, 4]]);
        expect(predictHeads(best, batch)).toEqual(predictHeads(model, batch));
      } finally { disposeModel(best); }
    });
  });
  it.each(['step','cosine','exponential','plateau'] as Schedule['kind'][])('applies %s scheduling with automatic validation, early stopping and restoration', async kind => {
    const before = tf.memory().numTensors;
    const model = newModel();
    addLayer(model, { type: 'linear', units: 1 });
    compileModel(model, 'sgd', 0.1, 'mse');
    model.training = { validation: 0.25, stopping: { monitor: 'val_loss', patience: 2, restore: true, delta: 1000 },
      schedule: { kind, factor: 0.5, period: 2, monitor: 'val_loss', minimum: 0.01 } };
    const x = fromNested([[0],[1],[2],[3]]), y = fromNested([0,1,2,3]);
    const weights: number[][] = [];
    try {
      const report = await trainModel(model, x, y, { epochs: 10, batchSize: 4, onEpoch: () => {
        weights.push(Array.from(layerData({ ...model, status:'trained' }, 1, 'weights', 'w').data));
      } });
      expect(report.earlyStopped).toBe(true);
      expect(report.epochs).toBe(3);
      const best = report.validationLosses!.indexOf(Math.min(...report.validationLosses!));
      expect(report.bestEpoch).toBe(best + 1);
      expect(report.validationLosses?.every(Number.isFinite)).toBe(true);
      expect(Array.from(layerData(model, 1, 'weights', 'w').data)).toEqual(weights[best]);
      if (kind === 'step') expect(report.learningRates).toEqual([0.1,0.1,0.05]);
      if (kind === 'exponential') expect(report.learningRates).toEqual([0.1,0.05,0.025]);
      if (kind === 'cosine') expect(report.learningRates?.at(-1)).toBeCloseTo(0.01);
    } finally { disposeModel(model); }
    expect(tf.memory().numTensors).toBe(before);
  });
  it.each(['inside', 'rate'])('runs the %s example and publishes plots', async id => {
    await run(EXAMPLES.find(e => e.id === id)!.workspace(), ({ charts }) => {
      expect(charts.some(chart => chart.kind === (id === 'inside' ? 'heatmap' : 'line'))).toBe(true);
    });
  });
  it('has a Python preview for every built-in example', () => {
    for (const demo of EXAMPLES) {
      expect(workspaceToPython(demo.workspace()), demo.name).not.toMatch(/TODO|no Python preview yet/);
    }
  });
});
