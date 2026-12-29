import { beforeAll, expect, it } from 'vitest';
import '@tensorflow/tfjs-backend-cpu';
import * as tf from '@tensorflow/tfjs-core';
import { readNetworks } from '../src/blueprint';
import { checkNetwork } from '../src/networkCheck';
import { writeNetwork } from '../src/networkEdit';
import { VISION_EXAMPLES } from '../src/visionExamples';
import { WorkspaceRunner } from '../src/interpreter';
import { type Model, type Tensor } from '../src/ir';
import { WeightTimeline, saveFrame } from '../src/timeline';
import { probeModel } from '../src/probe';
import { serializeModel, restoreModel } from '../src/modelFile';
import { disposeModel, predictHeads, trainModel } from '../src/engine';

beforeAll(async () => { await tf.setBackend('cpu'); await tf.ready(); });

it.each(VISION_EXAMPLES)('$id opens in Network and survives Apply to blocks', ({ id, workspace }) => {
  const state = workspace();
  const plans = readNetworks(state);
  expect(plans).toHaveLength(id === 'architecture-comparison' ? 2 : 1);
  for (const plan of plans) {
    expect(plan.locked).toBeFalsy();
    const check = checkNetwork(plan);
    expect(check.problems).toEqual([]);
    expect(check.params).toBeGreaterThan(0);
    const next = readNetworks(writeNetwork(state, plan)).find(x => x.name === plan.name)!;
    expect(next.locked).toBeFalsy();
    const saved = checkNetwork(next);
    expect(saved.problems).toEqual([]);
    expect(saved.params).toBe(check.params);
  }
});

it.each(VISION_EXAMPLES)('$id trains, probes, saves, edits and resumes on CPU', async ({ id, workspace }) => {
  const baseline = tf.memory().numTensors;
  const timeline = new WeightTimeline();
  const errors: string[] = [];
  const runner = new WorkspaceRunner(workspace(), {
    onInspect: (model, epoch) => { timeline.observe(model, epoch); },
    onError: e => errors.push(e.message),
  }, { isStopped: () => false, waitIfPaused: async () => {} });
  let restored: Model | undefined;
  try {
    await runner.run();
    expect(errors).toEqual([]);
    const vars = runner.context.globals;
    const model = vars.get('model') as Model;
    const trace = timeline.finish(model, id);
    const { inputs, targets } = trace;
    const checkpoint = await serializeModel(model);
    timeline.attach(model, checkpoint);
    expect(model.history?.losses.length).toBeGreaterThan(0);
    expect(model.history?.losses.every(Number.isFinite)).toBe(true);
    const probe = probeModel(model, inputs, { targets, gradients: true });
    expect(Number.isFinite(probe.loss)).toBe(true);
    const grads = probe.layers.flatMap(layer => layer.weights.map(w => w.gradient?.data));
    expect(grads.every(g => !g || g.every(Number.isFinite))).toBe(true);
    expect(grads.some(g => g?.some(v => v !== 0))).toBe(true);
    if (id === 'patch-explorer') expect(vars.get('targets')).toEqual(vars.get('samples'));
    if (id === 'vit-segmentation') expect(probe.outputs[0].shape).toEqual([1, 8, 8, 2]);
    if (id === 'multi-task-vision') expect(probe.outputs.map(t => t.shape)).toEqual([[1, 2], [1, 8, 8, 2]]);
    if (id === 'architecture-comparison') expect((vars.get('CNN') as Model).history?.losses.every(Number.isFinite)).toBe(true);
    if (id === 'masked-autoencoder') {
      expect(probe.outputs[0].shape).toEqual([1, 16, 4]);
      expect((vars.get('targets') as Tensor).lossMask?.reduce((a, b) => a + b, 0)).toBe(12 * 12 * 4);
      expect(inputs[1].shape[1]).toBe(4);
    }
    const frame = trace.current!;
    const edits = structuredClone(frame.weights);
    edits[0].values[0] += 0.01;
    restored = await restoreModel(await saveFrame(trace, frame, edits, { '0': [0] }));
    expect(predictHeads(restored, inputs).every(t => t.data.every(Number.isFinite))).toBe(true);
    await trainModel(restored, inputs, targets!, { epochs: 1, batchSize: inputs[0].shape[0], resume: true });
    expect(restored.history?.losses.every(Number.isFinite)).toBe(true);
  } finally {
    if (restored) disposeModel(restored);
    runner.dispose();
  }
  expect(tf.memory().numTensors).toBe(baseline);
}, 90000);
