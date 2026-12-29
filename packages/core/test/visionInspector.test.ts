import { beforeAll, expect, it } from 'vitest';
import '@tensorflow/tfjs-backend-cpu';
import * as tf from '@tensorflow/tfjs-core';
import { addLayer, compileModel, disposeModel, newModel, trainModel, readModelWeights, predictHeads } from '../src/engine';
import { createTensor, fromNested } from '../src/tensor';
import { attentionOverlay, attentionRollout, imageGrid, muteHead, previewPatch, probeModel } from '../src/probe';
import type { Model } from '../src/ir';
import { previewFrame } from '../src/timeline';

beforeAll(async()=>{await tf.setBackend('cpu');await tf.ready();});
const x=createTensor(Array.from({length:32},(_,i)=>(i%16)/16),[2,4,4,1]);
async function train(model:Model){
  compileModel(model,'adam',0.001,'mse');
  await trainModel(model,x,fromNested([0,1]),{epochs:1,batchSize:2});
}
const sum=(values:Float32Array)=>values.reduce((a,b)=>a+b,0);

it('tracks CLS separately and differentiates the selected output with respect to the original pixels',async()=>{
  const baseline=tf.memory().numTensors;
  const m=newModel();
  let copy:Model|undefined;
  try{
    addLayer(m,{type:'patchify',ph:2,pw:2,sx:0,sy:0,edge:'strict',order:'columns',layout:'flat'});
    addLayer(m,{type:'cls_token'});
    addLayer(m,{type:'learned_position_2d',rows:2,cols:2,prefix:1});
    addLayer(m,{type:'multihead_attention',heads:2});
    addLayer(m,{type:'multihead_attention',heads:2});
    addLayer(m,{type:'select_token',index:0});
    addLayer(m,{type:'linear',units:1});
    await train(m);
    const p=probeModel(m,x,{imageGradient:0});
    const grid=imageGrid(m,p,4)!;
    expect(grid.cells).toEqual([-1,0,1,2,3]);
    expect(grid.boxes[1]).toEqual({x:0,y:2,width:2,height:2});
    const map=attentionOverlay(m,p,4,grid,0,0);
    expect(sum(map)).toBeCloseTo(1);
    expect([...map]).toEqual(Array.from(p.layers[4].attention!.data.slice(0,5)));
    const rollout=attentionRollout(m,p,grid,0);
    expect(rollout.steps).toBe(2);
    expect(sum(rollout.values)).toBeCloseTo(1);
    const image=p.inputs[0];
    const hidden=previewPatch(image,grid,0,'hide',1,0,1);
    expect(Array.from(hidden.data.slice(0,2))).toEqual([0,0]);
    const replacement=previewPatch(image,grid,0,'replace',1,0,1);
    expect(replacement.data[0]).toBe(image.data[8]);
    expect(image.data[1]).toBe(1/16);
    const value=(delta:number)=>{
      const data=image.data.slice();
      data[1]+=delta;
      return predictHeads(m,createTensor(data,[...image.shape]))[0].data[0];
    };
    expect(p.inputGradient?.shape).toEqual(image.shape);
    expect(p.inputGradient!.data[1]).toBeCloseTo((value(.001)-value(-.001))/.002,3);
    const weights=await readModelWeights(m);
    const muted=muteHead(m,weights,4,0,2);
    expect(muted.find(w=>w.layer===4&&w.name==='value_kernel')?.values.slice(0,2)).toEqual(new Float32Array(2));
    copy=previewFrame(m,muted);
    expect(probeModel(copy,x).outputs[0].data.every(Number.isFinite)).toBe(true);
    expect(await readModelWeights(m)).toEqual(weights);
    expect(probeModel(m,x).outputs).toEqual(p.outputs);
  }finally{if(copy)disposeModel(copy);disposeModel(m);}
  expect(tf.memory().numTensors).toBe(baseline);
});

it('projects local windows back onto the correct shifted query without a global score matrix',async()=>{
  const baseline=tf.memory().numTensors;
  const m=newModel();
  try{
    addLayer(m,{type:'window_attention',ph:2,pw:2,heads:1,shift:0});
    addLayer(m,{type:'window_attention',ph:2,pw:2,heads:1,shift:1});
    addLayer(m,{type:'globalavgpool2d'});
    addLayer(m,{type:'linear',units:1});
    await train(m);
    const p=probeModel(m,x,{imageGradient:0});
    const grid=imageGrid(m,p,1)!;
    expect(p.layers[1].windowAttention?.shape).toEqual([4,1,4,4]);
    const corner=attentionOverlay(m,p,1,grid,0,0);
    expect(corner[0]).toBeCloseTo(1);
    expect(sum(corner)).toBeCloseTo(1);
    const middle=attentionOverlay(m,p,1,grid,0,5);
    expect(Array.from(middle.keys()).filter(i=>middle[i])).toEqual([5,6,9,10]);
    const rollout=attentionRollout(m,p,grid,0);
    expect(rollout.steps).toBe(2);
    expect(sum(rollout.values)).toBeCloseTo(1);
    expect(p.inputGradient?.data.every(Number.isFinite)).toBe(true);
  }finally{disposeModel(m);}
  expect(tf.memory().numTensors).toBe(baseline);
});
