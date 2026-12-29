import { afterEach, beforeAll, beforeEach, describe, expect, it } from 'vitest';
import '@tensorflow/tfjs-backend-cpu';
import * as tf from '@tensorflow/tfjs-core';
import { collectProjectFiles, parseProject, serializeProject, type ProjectFile } from '../src/project';
import { parseDataFile } from '../src/dataFiles';
import { addLayer, compileModel, disposeModel, newModel, regressionValues, trainModel } from '../src/engine';
import { serializeModel, restoreModel, restoreWeights, serializeWeights } from '../src/modelFile';
import { fromNested } from '../src/tensor';
import { validationOrder } from '../src/training';
import { manualState, restoreManualState } from '../src/manual';
import { WorkspaceRunner } from '../src/interpreter';
import { resumeExample } from '../src/examples';
import { workspaceToPython } from '../src/python';
import type { Model, OptimizerName, Value } from '../src/ir';

let before = 0;
const models = new Set<Model>();
function track(model: Model) {
  models.add(model);
  return model;
}
beforeAll(async () => { await tf.setBackend('cpu'); await tf.ready(); });
beforeEach(() => { before = tf.memory().numTensors; });
afterEach(() => {
  models.forEach(disposeModel);
  models.clear();
  expect(tf.memory().numTensors).toBe(before);
});

const x = fromNested([[1]]), y = fromNested([[4]]);
const initial = { epochs: 3, batchSize: 1 };
const continuation = { epochs: 2, batchSize: 1, resume: true };
function create(optimizer: OptimizerName = 'adam') {
  const model = track(newModel());
  addLayer(model, { type: 'linear', units: 1 });
  compileModel(model, optimizer, 0.02, 'mse');
  return model;
}

describe('training snapshots', () => {
  it.each(['sgd', 'adam', 'adamw', 'rmsprop'] as const)('resumes %s from matching parameters, moments and schedule', async optimizer => {
    const model = create(optimizer);
    model.training = { schedule: { kind: 'step', factor: 0.5, period: 2, minimum: 0, monitor: 'loss' } };
    const past = await trainModel(model, x, y, initial);
    const text = await serializeModel(model);
    const restored = track(await restoreModel(text));
    expect(restored.history).toEqual(past);
    expect(restored.trainedEpoch).toBe(3);
    const epochs: number[] = [];
    const result = await trainModel(restored, x, y, { ...continuation, onEpoch: n => epochs.push(n) });
    await trainModel(model, x, y, continuation);
    expect(epochs).toEqual([4, 5]);
    expect(result.losses.slice(0, 3)).toEqual(past.losses);
    expect(result.learningRates).toEqual([0.02, 0.02, 0.01, 0.01, 0.005]);
    expect(regressionValues(restored, x)[0]).toBeCloseTo(regressionValues(model, x)[0], 5);
    expect(JSON.parse(await serializeModel(restored)).trainingState.iterations).toBe(5);
    expect((await trainModel(model, x, y, initial)).epochs).toBe(3);
  });

  it('resumes an intermediate checkpoint at the saved epoch', async () => {
    const model = create();
    model.training = { checkpoint: { name: 'best', monitor: 'loss' } };
    const checkpoints: string[] = [];
    await trainModel(model, x, y, { ...initial, onCheckpoint: async () => {
      checkpoints.push(await serializeModel(model));
    } });
    const first = track(await restoreModel(checkpoints[0]));
    expect(first.trainedEpoch).toBe(1);
    expect(first.history?.epochs).toBe(1);
    expect((await trainModel(first, x, y, continuation)).epochs).toBe(3);
    expect(regressionValues(first, x)[0]).toBeCloseTo(regressionValues(model, x)[0], 5);
  });

  it('can save and resume a fit stopped at an epoch boundary', async () => {
    const model = create();
    let remaining = 1;
    await trainModel(model, x, y, { ...initial, shouldContinue: () => remaining-- > 0 });
    const saved = track(await restoreModel(await serializeModel(model)));
    expect(saved.trainedEpoch).toBe(1);
    expect((await trainModel(saved, x, y, continuation)).epochs).toBe(3);
  });

  it('round-trips manual optimizer state independently of the epoch history', async () => {
    const model = create();
    await trainModel(model, x, y, initial);
    const state = { step: 7, state: [Float32Array.of(0.5), Float32Array.of(-0.3)] };
    restoreManualState(model, state);
    const withHistory = track(await restoreModel(await serializeModel(model)));
    expect(manualState(withHistory)).toEqual(state);
    await trainModel(withHistory, x, y, continuation);
    expect(manualState(withHistory)).toBeUndefined();
    model.history = undefined;
    model.trainedEpoch = undefined;
    const raw = await serializeModel(model);
    const withoutHistory = track(await restoreModel(raw));
    expect(JSON.parse(raw).optimizerStep.iterations).toBe(3);
    expect(manualState(withoutHistory)).toEqual(state);
    expect(await serializeModel(withoutHistory)).toEqual(raw);
  });

  it('keeps the validation partition when resuming with the same input rows', async () => {
    const model = create();
    model.training = { validation: 0.25 };
    const rows = fromNested([[1], [2], [3], [4], [5], [6], [7], [8]]);
    await trainModel(model, rows, rows, initial);
    const order = validationOrder(model.training, 8, true);
    const restored = track(await restoreModel(await serializeModel(model)));
    await trainModel(restored, rows, rows, continuation);
    expect(validationOrder(restored.training!, 8, true)).toEqual(order);
    expect(restored.history?.validationLosses).toHaveLength(5);
  });

  it('retains inference compatibility and rejects resume from legacy or weights-only files', async () => {
    const model = create();
    await trainModel(model, x, y, initial);
    const old = JSON.parse(await serializeModel(model));
    delete old.trainingState;
    const loaded = track(await restoreModel(JSON.stringify(old)));
    expect(regressionValues(loaded, x)).toEqual(regressionValues(model, x));
    await expect(trainModel(loaded, x, y, continuation)).rejects.toThrow(/Resume/);
    await restoreWeights(model, await serializeWeights(model));
    await expect(trainModel(model, x, y, continuation)).rejects.toThrow(/Resume/);
  });

  it('rejects invalid snapshots and incompatible data without leaking tensors', async () => {
    const model = create();
    await trainModel(model, x, y, initial);
    const text = await serializeModel(model);
    for (const invalid of [{ epoch: 5 }, { history: {} }, { slots: [] }, { optimizer: 'sgd' }, { iterations: -5 }]) {
      const file = JSON.parse(text);
      Object.assign(file.trainingState, invalid);
      await expect(restoreModel(JSON.stringify(file))).rejects.toThrow();
    }
    await expect(trainModel(model, fromNested([[1, 2]]), y, continuation)).rejects.toThrow(/features/);
    expect(model.trainedEpoch).toBe(3);
  });
});

describe('portable projects', () => {
  const state = { blocks: { languageVersion: 0, blocks: [] } };
  const upload: ProjectFile = { name: 'class.txt', source: 'upload', text: 'пример' };

  it('upgrades a Gradflow workspace without rewriting IDs, user text or uploaded files', () => {
    const source = {
      format: 'gradflow-project', version: 2, name: 'Gradflow notes',
      state: { blocks: { blocks: [{
        type: 'gradflow_when_clicked', id: 'gradflow_id',
        next: { block: { type: 'gradflow_show', id: 'show', inputs: { VALUE: {
          block: { type: 'text', id: 'text', fields: { TEXT: 'gradflow_show' } },
          shadow: { type: 'gradflow_features', id: 'hidden' },
        } } } },
      }] } },
      files: [{ ...upload, text: 'gradflow_when_clicked' }],
    };
    const project = parseProject(JSON.stringify(source));
    const exported = JSON.parse(serializeProject(project.name, project.state, project.files));
    expect(exported.format).toBe('eidovel-project');
    expect(exported.name).toBe(source.name);
    expect(exported.files).toEqual(source.files);
    const start = exported.state.blocks.blocks[0];
    expect(start.type).toBe('eidovel_when_clicked');
    expect(start.id).toBe('gradflow_id');
    expect(start.next.block.type).toBe('eidovel_show');
    expect(start.next.block.inputs.VALUE.shadow.type).toBe('eidovel_features');
    expect(start.next.block.inputs.VALUE.block.fields.TEXT).toBe('gradflow_show');
  });

  it('keeps the original format for blocks and checks every file before importing', () => {
    expect(parseProject(serializeProject('Blocks', state))).toEqual({
      format: 'eidovel-project', version: 1, name: 'Blocks', state,
    });
    const saved = serializeProject('Data', state, [upload]);
    expect(parseProject(saved)).toMatchObject({ version: 2, files: [upload], state });
    expect(() => serializeProject('Data', state, [upload, upload])).toThrow(/duplicate/);
    expect(() => parseProject(saved.replace('class.txt', '../class.txt'))).toThrow(/filename/);
    expect(() => parseProject(saved.replace('"version":2', '"version":40'))).toThrow(/format/);
    expect(() => parseProject('{"format":"eidovel-project","version":2,"state":{}}')).toThrow();
  });

  it('restores a trained network, vocabulary and fitted data in the same project', async () => {
    const model = create();
    await trainModel(model, x, y, initial);
    const vocab = new Map([['hello', 2], ['day', 3]]);
    const table = parseDataFile('name,n\n"A, B",3\n"1",2\n', 'csv');
    const data = new Map<string, Value>([['my model', model], ['alias', model], ['words', vocab], ['fit on', table]]);
    const files: ProjectFile[] = [upload];
    expect(await collectProjectFiles(data, models, file => files.push(file))).toEqual([]);
    const project = parseProject(serializeProject('Studio', state, files));
    expect(project.files?.map(f => f.name)).toEqual(['class.txt', 'my model.eidovel.model.json', 'words.json', 'fit on.csv']);
    const [, weights, dict, fit] = project.files!;
    expect(parseDataFile(fit.text, 'csv')).toEqual(table);
    expect(parseDataFile(dict.text, 'json')).toEqual(vocab);
    const restored = track(await restoreModel(weights.text));
    expect((await trainModel(restored, x, y, continuation)).epochs).toBe(5);
  });

  it('loads the checkpoint in a block and includes the prior history in the next plot', async () => {
    const state = resumeExample();
    expect(workspaceToPython(state)).toContain('resume_training(');
    const files = new Map<string, string>();
    const errors: string[] = [], progress: string[] = [];
    const runner = new WorkspaceRunner(state, {
      onWriteFile: f => { files.set(f.name, f.text); },
      onReadFile: async ({ name }) => ({ name, text: files.get(name)! }),
      onError: e => errors.push(e.message),
      onProgress: text => progress.push(text),
    }, { isStopped: () => false, waitIfPaused: async () => {} });
    try {
      await runner.run();
      expect(errors).toEqual([]);
      expect(progress.some(s => s.startsWith('epoch 5/10'))).toBe(true);
      expect(runner.context.lastReport?.epochs).toBe(10);
    } finally { runner.dispose(); }
  });
});
