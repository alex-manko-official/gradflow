import { beforeAll, expect, it } from 'vitest';
import '@tensorflow/tfjs-backend-cpu';
import * as tf from '@tensorflow/tfjs-core';
import { addLayer, compileModel, disposeModel, newModel, predictHeads, trainModel } from '../src/engine';
import { restoreModel, serializeModel } from '../src/modelFile';
import { createTensor, fromNested } from '../src/tensor';
import { type Model } from '../src/ir';
import { saveFrame, WeightTimeline } from '../src/timeline';
import { probeModel } from '../src/probe';
import { WorkspaceRunner } from '../src/interpreter';
import { MATH_EXAMPLES } from '../src/mathExamples';
import { MODULE_EXAMPLES } from '../src/moduleExamples';
import { WORKSHOP_EXAMPLES } from '../src/workshopExamples';
import { type SpatialLayer } from '../src/spatialLayers';

beforeAll(async()=>{await tf.setBackend('cpu');await tf.ready();});
const examples=[...MATH_EXAMPLES,...MODULE_EXAMPLES,...WORKSHOP_EXAMPLES];
it.each(examples)('trains, probes, edits, saves and resumes $name',async({workspace,id})=>{
  const baseline=tf.memory().numTensors;
  const timeline=new WeightTimeline();
  const errors:string[]=[];
  const runner=new WorkspaceRunner(workspace(),{
    onInspect:(m,e)=>{timeline.observe(m,e);},
    onError:e=>errors.push(e.message),
  },{isStopped:()=>false,waitIfPaused:async()=>{}});
  let restored:Model|undefined;
  try{
    await runner.run();
    expect(errors).toEqual([]);
    const m=runner.context.globals.get('model') as Model;
    const trace=timeline.finish(m,id);
    const original=await serializeModel(m);
    timeline.attach(m,original);
    const {inputs,targets}=trace;
    expect(targets?.length).toBeGreaterThan(0);
    expect(m.history?.losses.every(Number.isFinite)).toBe(true);
    const probe=probeModel(m,inputs,{targets,gradients:true});
    expect(Number.isFinite(probe.loss)).toBe(true);
    expect(probe.layers.some(l=>l.weights.some(w=>w.gradient?.data.some(x=>x!==0)))).toBe(true);
    expect(await serializeModel(m)).toEqual(original);
    if(id==='mini-transformer'){
      expect(probe.outputs[0].shape).toEqual([1,6,7]);
      expect(runner.context.globals.get('generated')).toMatch(/^a[abc]*$/);
    }
    if(id==='mini-unet')expect(probe.outputs[0].shape).toEqual([1,8,8,2]);
    if(id==='multi-task')expect(probe.outputs.map(t=>t.shape)).toEqual([[1,1],[1,2]]);
    const frame=trace.current!;
    const edited=structuredClone(frame.weights);
    edited[0].values[0]+=0.01;
    restored=await restoreModel(await saveFrame(trace,frame,edited,{'0':[0]}));
    expect(restored.frozen).toEqual({'0':[0]});
    expect(predictHeads(restored,inputs).every(t=>t.data.every(Number.isFinite))).toBe(true);
    await trainModel(restored,inputs,targets!,{epochs:1,batchSize:inputs[0].shape[0],resume:true});
  }finally{
    if(restored)disposeModel(restored);
    runner.dispose();
  }
  expect(tf.memory().numTensors).toBe(baseline);
},45000);

const spatial:SpatialLayer[]=[
  {type:'up2d',scale:2,method:'nearest'}, {type:'resize2d',height:5,width:7,method:'bilinear'},
  {type:'crop2d',amount:1},{type:'pad2d',amount:1},{type:'transpose_conv2d',filters:4,kernel:2,stride:2},
  {type:'grouped_conv2d',filters:4,kernel:3,groups:2},{type:'depthwise_conv2d',multiplier:2,kernel:3},
  {type:'dilated_conv2d',filters:3,kernel:3,dilation:2},
];
it.each(spatial)('backpropagates across $type and reloads it',async layer=>{
  const baseline=tf.memory().numTensors;
  const m=newModel();
  addLayer(m,{type:'conv2d',kernel:1,stride:1,bias:true,padding:'same',filters:2});
  addLayer(m,layer);
  addLayer(m,{type:'globalavgpool2d'});
  addLayer(m,{type:'linear',units:1});
  compileModel(m,'adam',0.01,'mse');
  const data=createTensor(Array.from({length:64},(_,i)=>Math.sin(i)),[2,4,4,2]);
  let fresh:Model|undefined;
  try{
    await trainModel(m,data,fromNested([0,1]),{epochs:2,batchSize:2});
    fresh=await restoreModel(await serializeModel(m));
    expect(predictHeads(fresh,data)).toEqual(predictHeads(m,data));
  }finally{if(fresh)disposeModel(fresh);disposeModel(m);}
  expect(tf.memory().numTensors).toBe(baseline);
});
