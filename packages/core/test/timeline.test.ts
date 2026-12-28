import { afterEach, beforeAll, beforeEach, describe, expect, it } from 'vitest';
import '@tensorflow/tfjs-backend-cpu';
import * as tf from '@tensorflow/tfjs-core';
import type { LayersModel } from '@tensorflow/tfjs-layers';
import {
  addLayer, compileModel, disposeModel, newModel, probabilities, readModelWeights, regressionValues, trainModel, weightSlots,
} from '../src/engine';
import { type Model } from '../src/ir';
import { fromNested } from '../src/tensor';
import { restoreModel, serializeModel } from '../src/modelFile';
import { manualState } from '../src/manual';
import { MANUAL_EXAMPLES } from '../src/manualExamples';
import { WorkspaceRunner } from '../src/interpreter';
import { previewFrame, saveFrame, WeightTimeline, type WeightFrame } from '../src/timeline';

beforeAll(async () => { await tf.setBackend('cpu'); await tf.ready(); });
const owned = new Set<Model>();
let baseline = 0;
beforeEach(() => { baseline = tf.memory().numTensors; });
afterEach(() => {
  for (const model of owned) disposeModel(model);
  owned.clear();
  expect(tf.memory().numTensors).toBe(baseline);
});
function track(model: Model) { owned.add(model); return model; }
function make() {
  const model = track(newModel());
  addLayer(model, { type: 'linear', units: 1 });
  return compileModel(model, 'adam', 0.02, 'mse');
}
const x = fromNested([[1, 2]]), y = fromNested([3]);
const inspect = (timeline: WeightTimeline, end: number) => (model: Model, epoch: number) => {
  timeline.observe(model, { kind:'epoch', epoch, end, inputs:x, targets:y });
};
const scalars = (frame: WeightFrame) => frame.weights.flatMap(w => Array.from(w.values));

describe('weight timeline', () => {
  it('keeps independent frame copies and resumes the final copy with one edited and frozen scalar', async () => {
    const timeline = new WeightTimeline();
    const m = make();
    await trainModel(m,x,y,{epochs:3,batchSize:1,beforeEpochReport:inspect(timeline,3)});
    const trace = timeline.finish(m,'regressor');
    const original = await serializeModel(m);
    timeline.attach(m, original);
    expect(trace.frames.map(f=>f.epoch)).toEqual([0,1,2,3]);
    expect(trace.current?.epoch).toBe(3);
    expect(trace.model.native).toBeUndefined();
    expect(trace.frames[0].loss).toBeUndefined();
    expect(trace.frames[3].loss).toBeCloseTo(m.history!.losses[2]);
    const current = trace.current!;
    const before = scalars(current);
    const edited = structuredClone(current.weights);
    edited[0].values[1] = -2.5;
    const mask = {'0':[1]};
    const saved = await saveFrame(trace,current,edited,mask);
    edited[0].values[1] = 100;
    mask['0'].length = 0;
    expect(scalars(current)).toEqual(before);
    expect(trace.checkpoint).toBe(original);
    expect((await readModelWeights(m))[0].values[1]).toBe(before[1]);
    expect(JSON.parse(saved).trainingState).toEqual(JSON.parse(original).trainingState);
    const copy = track(await restoreModel(saved));
    const weights = await readModelWeights(copy);
    expect(weights.flatMap(v=>Array.from(v.values))).toEqual([before[0],-2.5,before[2]]);
    expect(copy.frozen).toEqual({'0':[1]});
    const result = await trainModel(copy,x,y,{epochs:2,batchSize:1,resume:true});
    expect(result.epochs).toBe(5);
    expect(result.losses.slice(0,3)).toEqual(m.history!.losses);
    const after = await readModelWeights(copy);
    expect(after[0].values[1]).toBe(-2.5);
    expect(after[0].values[0]).not.toBe(before[0]);
    expect(JSON.parse(await serializeModel(copy)).trainingState.iterations).toBe(5);
    const opened = await timeline.open(saved,'edited.gradflow.model.json');
    expect(opened.model.frozen).toEqual({'0':[1]});
    expect(await timeline.open(saved,'edited.gradflow.model.json')).toBe(opened);
    expect(timeline.error).toBe('');
  });

  it('restores the effective early-stopped epoch and never reuses unrelated optimizer moments for historical frames', async () => {
    const timeline = new WeightTimeline();
    const m = make();
    m.training = {
      validation: { x, y:fromNested([-3]) },
      stopping: {monitor:'val_loss', patience:2, delta:0, restore:true},
    };
    const report = await trainModel(m,x,y,{epochs:8,batchSize:1,beforeEpochReport(model, epoch) {
      if (!epoch) tf.tidy(() => {
        for (const { variable } of weightSlots(model.native as LayersModel)) variable.write(tf.zerosLike(variable.read()));
      });
      inspect(timeline,8)(model,epoch);
    }});
    expect(report.earlyStopped).toBe(true);
    expect(report.epochs).toBe(3);
    expect(m.trainedEpoch).toBe(1);
    const trace = timeline.finish(m);
    timeline.attach(m,await serializeModel(m));
    expect(trace.current?.epoch).toBe(1);
    expect(trace.frames.map(f=>f.epoch)).toEqual([0,1,2,3]);
    const best = trace.current!;
    const original = track(await restoreModel(await saveFrame(trace,best,best.weights,undefined)));
    expect(original.trainedEpoch).toBe(1);
    const older = trace.frames.find(f=>f.epoch===2)!;
    const historical = track(await restoreModel(await saveFrame(trace,older,older.weights,undefined)));
    expect(historical.history).toBeUndefined();
    expect(historical.trainedEpoch).toBeUndefined();
    expect((await readModelWeights(historical)).flatMap(w=>Array.from(w.values))).toEqual(scalars(older));
    expect(regressionValues(historical,x)).not.toEqual(regressionValues(original,x));
    original.training = undefined;
    const resumed = await trainModel(original,x,y,{epochs:1,batchSize:1,resume:true});
    expect(resumed.epochs).toBe(2);
    expect(resumed.losses[0]).toBe(report.losses[0]);
    expect(JSON.parse(await serializeModel(original)).trainingState.iterations).toBe(2);
  });

  it('bounds sampled frames and input rows and evicts old traces without changing the source model', async () => {
    const timeline = new WeightTimeline(5 * 12, 5);
    const m = make();
    const rows = fromNested(Array.from({length:80},()=>[1,2]));
    const targets = fromNested(Array.from({length:80},()=>3));
    await trainModel(m,rows,targets,{epochs:24,batchSize:80,beforeEpochReport(model,epoch) {
      timeline.observe(model,{kind:'epoch',epoch,end:24,inputs:rows,targets});
    }});
    const trace = timeline.finish(m);
    expect(trace.frameBytes).toBe(12);
    expect(trace.stride).toBeGreaterThan(1);
    expect(trace.frames[0].epoch).toBe(0);
    expect(trace.current?.epoch).toBe(24);
    expect(trace.frames.length).toBeLessThanOrEqual(5);
    expect(trace.inputs[0].shape).toEqual([64,2]);
    expect(trace.targets?.[0].shape).toEqual([64]);
    rows.data[0] = 11;
    expect(trace.inputs[0].data[0]).toBe(1);
    const text = await serializeModel(m);
    for(let i=0;i<10;i++) await timeline.open(text,'snapshot-'+i);
    const bytes = timeline.traces.reduce((total,t)=>total+t.frameBytes*t.frames.length,0);
    expect(bytes).toBeLessThanOrEqual(timeline.budget);
    expect(timeline.traces).not.toContain(trace);
    expect(timeline.traces[0].name).toBe('snapshot-9');
    expect(timeline.error).toBe('');
  });

  it('records manual steps once per update and keeps custom optimizer slots when saving the latest frame', async () => {
    const timeline = new WeightTimeline(1024 * 1024, 8);
    const errors: string[] = [];
    const runner = new WorkspaceRunner(MANUAL_EXAMPLES[0].workspace(),{
      onInspect:(model,event)=>{ timeline.observe(model,event); },
      onError:error=>errors.push(error.message),
    },{isStopped:()=>false,waitIfPaused:async()=>{}});
    try {
      await runner.run();
      expect(errors).toEqual([]);
      const model = runner.context.globals.get('model') as Model;
      const trace = timeline.finish(model,'manual');
      timeline.attach(model,await serializeModel(model));
      expect(trace.kind).toBe('step');
      expect(trace.step).toBe(40);
      expect(trace.current?.epoch).toBe(40);
      expect(trace.frames[0].epoch).toBe(0);
      expect(trace.frames.length).toBeLessThanOrEqual(8);
      expect(trace.inputs[0].shape).toEqual([5,1]);
      const frame = trace.current!;
      const saved = await saveFrame(trace,frame,frame.weights,{'0':[0]});
      const restored = track(await restoreModel(saved));
      expect(restored.frozen).toEqual({'0':[0]});
      expect(manualState(restored)).toEqual(manualState(model));
      expect(manualState(restored)?.step).toBe(40);
    } finally { runner.dispose(); }
  });

  it.each([true,false])('initializes an inspection-only network at epoch zero (compiled: %s)', compiled => {
    const model = track(newModel());
    addLayer(model,{type:'linear',units:3});
    if (compiled) compileModel(model,'adam',0.001,'crossentropy');
    const timeline = new WeightTimeline();
    const trace = timeline.finish(model,'untrained');
    expect(trace.frames).toHaveLength(0);
    timeline.initialize(trace,[2]);
    expect(trace.frames).toHaveLength(1);
    expect(trace.current?.epoch).toBe(0);
    expect(trace.current?.weights[0].shape).toEqual([2,3]);
    expect(trace.model.compile?.loss).toBe('crossentropy');
    expect(trace.model.native).toBeUndefined();
    expect(model.native).toBeUndefined();
    expect(model.status).toBe(compiled?'compiled':'draft');
    const view = track(previewFrame(trace.model,trace.current!.weights));
    const row = probabilities(view,x)[0];
    expect(row.length).toBe(3);
    expect(row.reduce((sum,n)=>sum+n,0)).toBeCloseTo(1);
  });
});
