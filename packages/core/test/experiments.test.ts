import { beforeAll, expect, it } from 'vitest';
import '@tensorflow/tfjs-backend-cpu';
import * as tf from '@tensorflow/tfjs-core';
import { sweepGrid, sweepParameters, experimentWorkspace, runCandidate, type Experiment } from '../src/experiments';
import { VISION_EXAMPLES } from '../src/visionExamples';
import { readNetworks } from '../src/blueprint';
import { checkNetwork, opKey } from '../src/networkCheck';
import { restoreModel } from '../src/modelFile';
import { disposeModel } from '../src/engine';
import { validationOrder } from '../src/training';

beforeAll(async () => { await tf.setBackend('cpu'); await tf.ready(); });
const mini = () => VISION_EXAMPLES.find(e => e.id === 'mini-vit')!.workspace();

it('crosses dimensions and training settings without modifying the source', () => {
  const state = mini();
  const options = sweepParameters(state);
  const patch = options.find(o => o.label === 'Patch size')!.id;
  const lr = options.find(o => o.label.startsWith('Learning rate'))!.id;
  const heads = options.find(o => o.label.startsWith('heads'))!.id;
  const grid = sweepGrid([{ id: patch, values: [2, 4, 4] }, { id: heads, values: [1, 2] }, { id: lr, values: [0.001, 0.0003] }]);
  expect(grid).toHaveLength(8);
  for (const point of grid) {
    const next = experimentWorkspace(state, point);
    const plan = readNetworks(next)[0];
    const report = checkNetwork(plan);
    expect(report.problems).toEqual([]);
    const positions = plan.nodes.find(n => opKey(n) === 'learned_position_2d')!;
    expect(report.details.get(positions.id)?.shape).toEqual([(8 / point[patch]) ** 2 + 1, 8]);
  }
  expect(state).toEqual(mini());
  expect(() => experimentWorkspace(state, { [patch]: 3 })).toThrow();
  expect(() => sweepGrid([{ id: heads, values: [2] }, { id: heads, values: [4] }])).toThrow();
  expect(() => sweepGrid([{ id: heads, values: Array.from({ length: 33 }, (_, i) => i) }])).toThrow();
  expect(() => sweepGrid([{ id: 'a', values: [NaN] }])).toThrow();
  expect(validationOrder({}, 100, false, 42)).toEqual(validationOrder({}, 100, false, 42));
});

it('collects independent snapshots, reports, matrices and timing, then releases the candidate', async () => {
  const baseline = tf.memory().numTensors;
  const state = mini();
  const patch = sweepParameters(state).find(o => o.label === 'Patch size')!.id;
  const epochs = sweepParameters(state).find(o => o.label === 'Epochs · train')!.id;
  const rows: Experiment[] = [];
  const controller = new AbortController();
  const options = {
    title: 'ViT', state: experimentWorkspace(state, { [patch]: 4, [epochs]: 4 }),
    files: [], signal: controller.signal, progress: () => {}, publish: (e: Experiment) => rows.push(e),
    splitSeed: 11, settings: { patch: 4 },
  };
  await runCandidate(options);
  expect(rows).toHaveLength(1);
  expect(rows[0].report.losses).toHaveLength(4);
  expect(rows[0].elapsed).toBeGreaterThan(0);
  expect(rows[0].matrix?.flat().reduce((a,b)=>a+b,0)).toBe(16);
  const restored = await restoreModel(rows[0].checkpoint);
  expect(restored.history?.losses).toEqual(rows[0].report.losses);
  disposeModel(restored);
  controller.abort();
  await runCandidate(options);
  expect(rows).toHaveLength(1);
  expect(tf.memory().numTensors).toBe(baseline);
}, 30000);
