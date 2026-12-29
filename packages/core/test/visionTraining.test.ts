import { afterEach, beforeAll, beforeEach, describe, expect, it } from 'vitest';
import '@tensorflow/tfjs-backend-cpu';
import * as tf from '@tensorflow/tfjs-core';
import type { LayersModel } from '@tensorflow/tfjs-layers';
import { addLayer, compileModel, disposeModel, evaluateAccuracy, evaluateLoss, newModel, predictHeads,
  readModelWeights, trainModel } from '../src/engine';
import type { Model, Tensor, Value } from '../src/ir';
import { configureTraining, scheduledRate, trainingValue } from '../src/training';
import { concatRows, fromNested, sliceRows } from '../src/tensor';
import { restoreModel, serializeModel } from '../src/modelFile';
import { probeModel } from '../src/probe';
import { WeightTimeline } from '../src/timeline';
import { packTimeline, unpackTimeline } from '../src/timelineArchive';

const models: Model[] = [];
const track = (model:Model) => {models.push(model);return model;};
const args = (obj: Record<string, Value>) => (k:string, d?:Value) => obj[k] ?? d;
const control = (model:Model, type:string, values:Record<string,Value>, mode?:string) =>
  configureTraining({id:type,type:'gradflow_fit_'+type,fields:{MODE:mode}},args({MODEL:model,...values}));
const masked = (TARGETS:Tensor,MASK:Tensor) => trainingValue({type:'gradflow_mask_numeric',id:'mask'},args({TARGETS,MASK})) as Tensor;
const x = fromNested([[1],[2]]);
const y = fromNested([1,0]);
const options = {epochs:1,batchSize:2};
let start = 0;
beforeAll(async()=>{ await tf.setBackend('cpu');await tf.ready(); });
beforeEach(()=>{start=tf.memory().numTensors;});
afterEach(()=>{
  models.splice(0).forEach(disposeModel);
  expect(tf.memory().numTensors).toBe(start);
});

describe('masked patch reconstruction',()=>{
  it.each(['mse','mae'] as const)('normalizes %s on visible target elements and preserves masks in history',async loss=>{
    const model = track(newModel());
    model.layers.push({type:'linear',units:2});
    model.graph={inputs:[[2,1]],parents:[[-1]],outputs:[0]};
    compileModel(model,'adam',0.001,loss);
    const features=fromNested([[[1],[2]], [[3],[4]]]);
    const labels=fromNested([[[-1,0],[100,101]], [[-2,-1],[0.2,0.3]]]);
    const target=masked(labels,fromNested([[1,0],[0,0]]));
    const selected=[1,1,0,0,0,0,0,0];
    expect([...target.lossMask!]).toEqual(selected);
    expect(target.data[0]).toBe(-1);
    expect(labels.lossMask).toBeUndefined();
    const slices=concatRows([sliceRows(target,0,1),sliceRows(target,1,2)]);
    expect([...slices.lossMask!]).toEqual(selected);
    const timeline=new WeightTimeline();
    control(model,'holdout',{X:features,Y:target});
    const report=await trainModel(model,features,target,{epochs:2,batchSize:1,
      beforeEpochReport(m,epoch){timeline.observe(m,{kind:'epoch',epoch,end:2,inputs:features,targets:target});}});
    expect((model.native as LayersModel).optimizer.iterations).toBe(2);
    const p=predictHeads(model,features)[0].data;
    const err=(a:number)=>loss==='mae'?Math.abs(a):a*a;
    const expected=(err(p[0]+1)+err(p[1]))/2;
    expect(evaluateLoss(model,features,target)).toBeCloseTo(expected,5);
    expect(report.validationLosses?.at(-1)).toBeCloseTo(expected,5);
    expect(probeModel(model,features,{sample:0,targets:target}).loss).toBeCloseTo(expected,5);
    const empty=probeModel(model,features,{sample:1,targets:target});
    expect(empty.loss).toBe(0);
    expect([...empty.layers[0].weights[0].gradient!.data]).toEqual([0,0]);
    const trace=timeline.finish(model);
    timeline.attach(model,await serializeModel(model));
    const copy=await unpackTimeline(packTimeline(trace));
    expect(copy.targets![0].lossMask).toEqual(target.lossMask);
  });
  it('rejects invalid masks, entirely hidden targets and classification losses',async()=>{
    expect(()=>masked(x,fromNested([1]))).toThrow(/axes/);
    expect(()=>masked(x,fromNested([1,2]))).toThrow(/ignore/);
    const model=track(newModel());
    addLayer(model,{type:'linear',units:1});
    compileModel(model,'adam',0.01,'mse');
    await expect(trainModel(model,x,masked(y,fromNested([0,0])),options)).rejects.toThrow(/unmasked/);
    compileModel(model,'adam',0.01,'bce');
    await expect(trainModel(model,x,masked(y,y),options)).rejects.toThrow(/numeric target mask/);
  });
});

describe('regularization and scheduled updates',()=>{
  it.each(['crossentropy','bce'] as const)('smooths %s without changing accuracy labels',async loss=>{
    const model=track(newModel());
    addLayer(model,{type:'linear',units:loss==='bce'?1:2});
    compileModel(model,'adam',0.002,loss);
    control(model,'smoothing',{AMOUNT:0.2});
    await trainModel(model,x,y,options);
    const p=predictHeads(model,x)[0].data;
    const expected=-(0.1*Math.log(p[0])+0.9*Math.log(p[1])+0.9*Math.log(p[2])+0.1*Math.log(p[3]))/2;
    expect(evaluateLoss(model,x,y)).toBeCloseTo(expected,5);
    expect(evaluateAccuracy(model,x,y)).toBe((Number(p[1]>p[0])+Number(p[2]>=p[3]))/2);
    const copy=track(await restoreModel(await serializeModel(model)));
    expect(copy.training?.labelSmoothing).toBe(0.2);
    expect(evaluateLoss(copy,x,y)).toBeCloseTo(expected,5);
    expect(()=>control(model,'smoothing',{AMOUNT:1})).toThrow(/smoothing/);
  });
  it.each(['adamw','sgd'] as const)('decays %s once per accumulated update with group overrides',async optimizer=>{
    const model=track(newModel());
    addLayer(model,{type:'linear',units:1});
    addLayer(model,{type:'linear',units:1});
    compileModel(model,optimizer,0.1,'mse');
    control(model,'decay',{DECAY:0.5});
    control(model,'group_decay',{FIRST:2,LAST:2,DECAY:0});
    control(model,'group',{FIRST:1,LAST:1,SCALE:0.5});
    control(model,'gradient',{ACCUMULATE:2,CLIP:0});
    const zero=fromNested([[0],[0]]);
    await trainModel(model,zero,zero,{epochs:1,batchSize:1,beforeEpochReport(m,i){
      if(!i)tf.tidy(()=>{for(const l of (m.native as LayersModel).trainableWeights)
        l.write(l.shape.length===2?tf.ones([1,1]):tf.zeros([1]));});
    }});
    const weights=await readModelWeights(model);
    expect(weights[0].values[0]).toBeCloseTo(0.975,6);
    expect(weights[2].values[0]).toBe(1);
    const copy=track(await restoreModel(await serializeModel(model)));
    expect(copy.training).toMatchObject({weightDecay:0.5,layerDecay:[null,0]});
    await trainModel(copy,zero,zero,{...options,resume:true});
    expect((await readModelWeights(copy))[0].values[0]).toBeCloseTo(0.975**2,6);
  });
  it('resumes through warmup and sequential stages without resetting rates',async()=>{
    const model=track(newModel());
    addLayer(model,{type:'linear',units:1});
    compileModel(model,'sgd',0.1,'mse');
    control(model,'warmup',{EPOCHS:3},'linear');
    control(model,'stage',{EPOCHS:2,FACTOR:0.5},'linear');
    control(model,'stage',{EPOCHS:2,FACTOR:0},'cosine');
    await trainModel(model,x,y,{epochs:4,batchSize:2});
    const text=await serializeModel(model),copy=track(await restoreModel(text));
    expect(copy.training).toEqual(model.training);
    const report=await trainModel(copy,x,y,{epochs:4,batchSize:2,resume:true});
    [1/3,2/3,1,0.75,0.5,0.25,0,0].forEach((ratio,i)=>expect(report.learningRates![i]).toBeCloseTo(0.1*ratio,7));
    const bad=JSON.parse(text);
    bad.trainingState.stages[0].mode='bogus';
    await expect(restoreModel(JSON.stringify(bad))).rejects.toThrow(/stage/);
  });
  it('warms up before a regular schedule and validates OneCycle',async()=>{
    const model=track(newModel());
    addLayer(model,{type:'linear',units:1});
    compileModel(model,'sgd',0.1,'mse');
    control(model,'warmup',{EPOCHS:3},'cosine');
    control(model,'step',{PERIOD:2,FACTOR:0.1});
    expect(scheduledRate(model.training!,1,0)).toBeCloseTo(0.25);
    expect(scheduledRate(model.training!,1,4)).toBe(1);
    expect(scheduledRate(model.training!,1,5)).toBe(0.1);
    expect(()=>control(model,'onecycle',{PERIOD:5})).toThrow(/warmup/);
    control(model,'reset',{});
    expect(()=>control(model,'onecycle',{PERIOD:2})).toThrow(/3 epochs/);
    control(model,'onecycle',{PERIOD:5,PERCENT:50});
    await trainModel(model,x,y,{epochs:2,batchSize:2});
    const copy=track(await restoreModel(await serializeModel(model)));
    const report=await trainModel(copy,x,y,{epochs:3,batchSize:2,resume:true});
    expect(report.learningRates![0]).toBeCloseTo(0.004);
    expect(report.learningRates![2]).toBe(0.1);
    expect(report.learningRates![4]).toBeCloseTo(0.1/250000,9);
  });
});
