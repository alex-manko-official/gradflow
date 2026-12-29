import { beforeAll, expect, it } from 'vitest';
import '@tensorflow/tfjs-backend-cpu';
import * as tf from '@tensorflow/tfjs-core';
import { WorkspaceRunner } from '../src/interpreter';
import type { Model, Tensor } from '../src/ir';
import { disposeModel } from '../src/engine';
import { MODULE_EXAMPLES } from '../src/moduleExamples';
import { restoreModel, serializeModel } from '../src/modelFile';
import { WeightTimeline, sequenceLayer } from '../src/timeline';
import { probeModel } from '../src/probe';

beforeAll(async () => { await tf.setBackend('cpu'); await tf.ready(); });

it('navigates corresponding operations in each unrolled step without changing the epoch, also after loading', async () => {
  const baseline = tf.memory().numTensors;
  const state = MODULE_EXAMPLES.find(e => e.id === 'custom-rnn')!.workspace();
  const runner = new WorkspaceRunner(state, { onError: e => { throw e; } },
    { isStopped: () => false, waitIfPaused: async () => {} });
  let copy: Model | undefined;
  try {
    await runner.run();
    const model = runner.context.globals.get('model') as Model;
    const x = runner.context.globals.get('samples') as Tensor;
    const saved = await serializeModel(model);
    copy = await restoreModel(saved);
    expect(copy.layerSteps).toEqual(model.layerSteps);
    const invalid = JSON.parse(saved);
    invalid.layerSteps[0] = 257;
    await expect(restoreModel(JSON.stringify(invalid))).rejects.toThrow(/sequence steps/);
    for (const m of [model, copy]) {
      const timeline = new WeightTimeline().finish(m, 'Cell');
      const current = timeline.current;
      const trace = timeline.model;
      expect(new Set(trace.layerSteps)).toEqual(new Set([null, 1, 2, 3]));
      const first = trace.layers.findIndex((op, i) => trace.layerSteps![i] === 1 && op.type === 'linear');
      expect(first).toBeGreaterThan(-1);
      const next = sequenceLayer(trace, first, 2);
      const last = sequenceLayer(trace, next, 3);
      expect(trace.layerSteps![next]).toBe(2);
      expect(trace.layerSteps![last]).toBe(3);
      expect(trace.weightGroups![last]).toBe(trace.weightGroups![first]);
      expect(sequenceLayer(trace, last, 1)).toBe(first);
      expect(sequenceLayer(trace, next, 0)).toBe(next);
      expect(sequenceLayer(trace, next, 999)).toBe(next);
      const probe = probeModel(m, x);
      expect(probe.layers[first].weights[0]).toBe(probe.layers[next].weights[0]);
      const slice = trace.layers.findIndex(op => op.type === 'op_slice');
      const read = (step: number) => probe.layers[sequenceLayer(trace, slice, step)].activation.data[0];
      expect([read(1), read(2), read(3)]).toEqual([0,1,0]);
      expect(timeline.current).toBe(current);
    }
  } finally {
    if (copy) disposeModel(copy);
    runner.dispose();
  }
  expect(tf.memory().numTensors).toBe(baseline);
});
