import { afterEach, beforeAll, beforeEach, describe, expect, it } from 'vitest';
import '@tensorflow/tfjs-backend-cpu';
import * as tf from '@tensorflow/tfjs-core';
import { addLayer, compileModel, disposeModel, newModel, trainModel } from '../src/engine';
import { setFrozen } from '../src/freeze';
import { WorkspaceRunner } from '../src/interpreter';
import { MANUAL_EXAMPLES } from '../src/manualExamples';
import { restoreModel, serializeModel } from '../src/modelFile';
import { createTensor, fromNested } from '../src/tensor';
import { saveFrame, WeightTimeline, type WeightTrace } from '../src/timeline';
import { packTimeline, unpackTimeline } from '../src/timelineArchive';

beforeAll(async () => { await tf.setBackend('cpu'); await tf.ready(); });
let baseline = 0;
beforeEach(() => { baseline = tf.memory().numTensors; });
afterEach(() => { expect(tf.memory().numTensors).toBe(baseline); });
const inputs = fromNested([[1,0],[0,1],[0,1]]);
const targets = createTensor([0,1,1],[3],'int32');
async function traceData() {
  const m = newModel(), history = new WeightTimeline(4096,6);
  addLayer(m,{type:'linear',units:2});
  compileModel(m,'adam',0.01,'crossentropy');
  setFrozen(m,0,[1]);
  try {
    await trainModel(m,inputs,targets,{epochs:10,batchSize:3,beforeEpochReport(model,epoch) {
      history.observe(model,{kind:'epoch',epoch,end:10,inputs,targets});
    }});
    const trace = history.finish(m,'Example · тест');
    history.attach(m,await serializeModel(m));
    return trace;
  } finally { disposeModel(m); }
}

describe('portable history archive', () => {
  it('round-trips sampled frames, exact checkpoint, metrics, masks and typed sample rows', async () => {
    const trace = await traceData();
    const text = packTimeline(trace);
    const copy = await unpackTimeline(text);
    expect(copy.name).toBe(trace.name);
    expect(copy.checkpoint).toBe(trace.checkpoint);
    expect(copy.model.frozen).toEqual({'0':[1]});
    expect(copy.model.native).toBeUndefined();
    expect(copy.frames).toEqual(trace.frames);
    expect(copy.stride).toBe(trace.stride);
    expect(copy.inputs).toEqual(trace.inputs);
    expect(copy.targets).toEqual(trace.targets);
    expect(copy.current).toBe(copy.frames.at(-1));
    expect(packTimeline(copy)).toBe(text);
    const legacy = JSON.parse(text);
    legacy.format = 'gradflow.history';
    legacy.checkpoint = legacy.checkpoint.replace('eidovel.model', 'gradflow.model');
    expect((await unpackTimeline(JSON.stringify(legacy))).frames).toEqual(trace.frames);
    const m = await restoreModel(await saveFrame(copy,copy.current!,copy.current!.weights,copy.model.frozen));
    try {
      const report = await trainModel(m,inputs,targets,{epochs:1,batchSize:3,resume:true});
      expect(report.epochs).toBe(11);
    } finally { disposeModel(m); }
  });

  it('preserves a step trace without any stored sample rows', async () => {
    const history = new WeightTimeline();
    const runner = new WorkspaceRunner(MANUAL_EXAMPLES[0].workspace(),{
      onInspect:(model,event)=>{ history.observe(model,event); },
    },{isStopped:()=>false,waitIfPaused:async()=>{}});
    try {
      await runner.run();
      const model = [...runner.models][0];
      const trace = history.finish(model);
      history.attach(model,await serializeModel(model));
      const copy = await unpackTimeline(packTimeline({...trace, inputs:[], targets:undefined}));
      expect(copy.kind).toBe('step');
      expect(copy.step).toBe(40);
      expect(copy.frames).toEqual(trace.frames);
      expect(copy.inputs).toEqual([]);
      expect(copy.targets).toBeUndefined();
      expect(JSON.parse(copy.checkpoint!).customStep.step).toBe(40);
    } finally { runner.dispose(); }
  });

  it('rejects malformed or oversized archives and releases each temporary model', async () => {
    const text = packTimeline(await traceData());
    const masked = await unpackTimeline(JSON.stringify({...JSON.parse(text),
      targets:[{dtype:'int32',shape:[3],data:'/////wAAAAAAAAAA'}]}));
    expect(Array.from(masked.targets![0].data)).toEqual([-1,0,0]);
    const corrupt = [
      { version:2 }, { name:null }, { checkpoint:'{}' }, { current:0 }, { stride:0 },
      { frames: Array(1002).fill(null) }, { inputs:[{dtype:'float32',shape:[64,65536],data:''}] },
      { inputs:[{dtype:'int32',shape:[2,3],data:'A'.repeat(32)}] },
      { targets:[{dtype:'int32',shape:[3],data:'/v///wAAAAAAAAAA'}] }, // −2 is not the ignored label
      { inputs:[{dtype:'float32',shape:[3,2],data:'A'.repeat(31)+'!'}] },
    ];
    for (const fields of corrupt) {
      await expect(unpackTimeline(JSON.stringify({...JSON.parse(text),...fields}))).rejects.toThrow();
      expect(tf.memory().numTensors).toBe(baseline);
    }
    const raw = JSON.parse(text);
    const bytes = new Uint8Array(24);
    new DataView(bytes.buffer).setFloat32(0,Number.NaN,true);
    raw.frames[0].data = btoa(String.fromCharCode(...bytes));
    await expect(unpackTimeline(JSON.stringify(raw))).rejects.toThrow(/non-finite/);
    await expect(unpackTimeline('[[[[[{}]]]]]')).rejects.toThrow(/depth/);
  });

  it('caps raw historical weights and total sample size before serializing', async () => {
    const trace: WeightTrace = await traceData();
    const frame = structuredClone(trace.current!);
    frame.weights[0].values = new Float32Array(65536);
    trace.current = frame;
    trace.frames = Array(193).fill(frame);
    expect(() => packTimeline(trace)).toThrow(/48 MiB/);
    trace.frames = [frame];
    trace.inputs = [createTensor(new Float32Array(524288),[64,8192])];
    expect(() => packTimeline(trace)).toThrow(/2 MiB/);
  });
});
