import { beforeAll, expect, it } from 'vitest';
import '@tensorflow/tfjs-backend-cpu';
import * as tf from '@tensorflow/tfjs-core';
import { advancedValue, advancedPython, advancedShape, createAdvancedLayer, parseAdvancedLayer } from '../src/advancedLayers';
import { visionLabels, tokenLabels, type VisionLayer, type WindowAttention, windowAttentionMap } from '../src/spatialLayers';
import { workshopValue } from '../src/workshop';
import { createTensor, fromNested } from '../src/tensor';
import { addLayer, compileModel, disposeModel, newModel, predictHeads, trainModel } from '../src/engine';
import { serializeModel, restoreModel } from '../src/modelFile';
import { inspectTransfer, transferWeights } from '../src/transfers';
import { readModelWeights, installModelWeights } from '../src/engine';
import { probeModel } from '../src/probe';
import type { Model, Tensor, Value } from '../src/ir';

beforeAll(async()=>{ await tf.setBackend('cpu');await tf.ready(); });
const values=(t:tf.Tensor)=>Array.from(t.dataSync());
const apply=(spec:VisionLayer,x:tf.Tensor)=>createAdvancedLayer(spec).apply(x) as tf.Tensor;
const patch={ph:2,pw:2,sy:0,sx:0,order:'rows',edge:'strict'} as const;

it('uses the same closed defaults in Blockly, graph checks, model files and Python previews',()=>{
  for(const type of [...Object.keys(visionLabels),...Object.keys(tokenLabels)]){
    const block={type:'gradflow_'+type,id:'test'};
    const spec=advancedValue(block,(_,fallback)=>fallback);
    expect(parseAdvancedLayer(spec)).toEqual(spec);
    expect(()=>parseAdvancedLayer({...Object(spec),unknown:1})).toThrow(/Unexpected/);
    expect(advancedPython(block,()=>'' )).toContain('gf.'+type);
  }
  expect(()=>parseAdvancedLayer({type:'patchify',...patch,ph:0,layout:'flat'})).toThrow(/ph/);
  expect(()=>parseAdvancedLayer({type:'patchify',...patch,layout:'wrong'})).toThrow(/layout/);
  expect(()=>advancedShape({type:'patchify',...patch,layout:'flat'},[[3,3,1]])).toThrow(/Pad/);
  expect(()=>advancedShape({type:'window_attention',ph:2,pw:2,heads:3,shift:0},[[4,4,8]])).toThrow(/head/);
  expect(()=>advancedShape({type:'window_attention',ph:2,pw:2,heads:1,shift:2},[[4,4,8]])).toThrow(/shift/);
  expect(()=>advancedShape({type:'rope_2d',rows:4,cols:5,prefix:1},[[20,8]])).toThrow(/prefix/);
});

it('reads row-major pixels per patch, keeping channels together and independent samples separate',()=>{
  tf.tidy(()=>{
    const x=tf.reshape(tf.range(0,32),[2,2,4,2]);
    const y=apply({type:'patchify',...patch,layout:'flat'},x);
    expect(y.shape).toEqual([2,2,8]);
    expect(values(y).slice(0,8)).toEqual([0,1,2,3,8,9,10,11]);
    expect(values(apply({type:'unpatchify',...patch,combine:'mean',height:2,width:4},y))).toEqual(values(x));
    const data=createTensor(values(x),x.shape);
    const read=(name:string,inputs:Record<string,Value>)=>workshopValue({id:'i',type:'gradflow_'+name},(k,d)=>inputs[k]??d) as Tensor;
    const tokens=read('image_patches',{DATA:data});
    expect(Array.from(tokens.data)).toEqual(values(y));
    expect(read('image_unpatches',{DATA:tokens,HEIGHT:2,WIDTH:4})).toEqual(data);
  });
});

it.each(['rows','columns'] as const)('inverts overlapping padded pixels in %s order including derivatives',order=>{
  tf.tidy(()=>{
    const x=tf.reshape(tf.range(1,31),[2,3,5,1]);
    const options={...patch,pw:3,sy:1,sx:2,edge:'pad',order} as const;
    const restore=(input:tf.Tensor)=>apply({type:'unpatchify',...options,height:3,width:5,combine:'mean'},
      apply({type:'patchify',...options,layout:'pixels'},input));
    expect(values(restore(x))).toEqual(values(x));
    expect(values(tf.grad(t=>tf.sum(restore(t)))(x))).toEqual(new Array(30).fill(1));
    const padded={...options,sy:2};
    const patches=apply({type:'patchify',...padded,layout:'flat'},x);
    const sum=apply({type:'unpatchify',...padded,height:3,width:5,combine:'sum'},patches);
    expect(values(sum)).toEqual(values(x).map((v,i)=>i%5===2?v*2:v));
    expect(values(apply({type:'unpatchify',...padded,height:3,width:5,combine:'mean'},patches))).toEqual(values(x));
  });
});

it('reverses rectangular windows, patch merging, flattened grids and cyclic shifts',()=>{
  tf.tidy(()=>{
    const size={ph:2,pw:3};
    const x=tf.reshape(tf.range(0,96),[2,2,6,4]);
    const checks:[VisionLayer,VisionLayer][]=[
      [{type:'window_partition',...size},{type:'window_reverse',...size,height:2,width:6}],
      [{type:'patch_merge',...size},{type:'patch_expand',...size}],
      [{type:'grid_to_tokens'},{type:'tokens_to_grid',rows:2,cols:6}],
      [{type:'shift_windows',dx:7,dy:-3},{type:'shift_windows',dx:-7,dy:3}],
    ];
    for(const [a,b] of checks){
      const f=(t:tf.Tensor)=>apply(b,apply(a,t));
      expect(values(f(x))).toEqual(values(x));
      expect(values(tf.grad(t=>tf.sum(f(t)))(x))).toEqual(new Array(96).fill(1));
    }
  });
});

it('preserves prefix tokens, rotates query pairs without rescaling and retains gradients',()=>{
  tf.tidy(()=>{
    const t=tf.reshape(tf.range(1,29),[1,7,4]);
    for(const type of ['rope_2d','sinusoidal_2d'] as const){
      const f=(x:tf.Tensor)=>apply({type,rows:2,cols:3,prefix:1},x);
      expect(values(f(t)).slice(0,4)).toEqual(values(t).slice(0,4));
      expect(values(tf.grad(x=>tf.sum(f(x)))(t)).every(Number.isFinite)).toBe(true);
      if(type==='rope_2d'){
        const before=values(tf.sum(tf.square(t),2));
        values(tf.sum(tf.square(f(t)),2)).forEach((n,i)=>expect(n).toBeCloseTo(before[i],2));
      }
    }
  });
});

it('keeps masked indices, permutations and inverse IDs consistent between reporters and layers',()=>{
  const read=(MODE:string)=>workshopValue({id:'i',type:'gradflow_patch_mask',fields:{MODE}},
    (k,d)=>({COUNT:8,KEEP:3,BATCH:2,SEED:11}[k]??d)) as Tensor;
  const ids=read('shuffle'), inverse=read('restore'), retained=read('visible'), mask=read('mask');
  expect(ids.shape).toEqual([2,8]);
  for(let i=0;i<16;i++){
    const row=i>=8?8:0,idx=row+ids.data[i];
    expect(inverse.data[idx]).toBe(i-row);
    expect(mask.data[idx]).toBe(Number(i-row>=3));
  }
  tf.tidy(()=>{
    const x=tf.reshape(tf.range(0,8),[1,8,1]);
    const chosen=apply({type:'visible_tokens',keep:3,seed:11},x);
    expect(values(chosen)).toEqual(Array.from(retained.data.slice(0,3)));
    const shuffled=apply({type:'shuffle_tokens',seed:11},x);
    expect(values(apply({type:'restore_order',seed:11},shuffled))).toEqual(values(x));
    const layer=createAdvancedLayer({type:'restore_tokens',count:8,seed:11});
    try{
      const restored=layer.apply(chosen) as tf.Tensor;
      for(const i of retained.data.slice(0,3))expect(values(restored)[i]).toBe(i);
    }finally{layer.dispose();}
  });
});

it('excludes wrapping edges from local attention and keeps score tensors proportional to the window area',()=>{
  const l:WindowAttention={type:'window_attention',ph:2,pw:2,heads:2,shift:1};
  tf.tidy(()=>{
    const x=tf.zeros([2,4,6,4]);
    const weights=[...Array.from({length:4},()=>[tf.eye(4),tf.zeros([4])]).flat(),tf.zeros([9,2])];
    const dist=windowAttentionMap(x,l,weights);
    expect(dist.shape).toEqual([12,2,4,4]);
    expect(values(dist).slice(0,4)).toEqual([0.25,0.25,0.25,0.25]);
    expect(values(dist).slice(5*32,5*32+4)).toEqual([1,0,0,0]);
    expect(values(tf.sum(dist,3)).every(n=>Math.abs(n-1)<1e-5)).toBe(true);
  });
});

it('trains a shifted window transformer, inspects all trainable tensors and restores it without leaks',async()=>{
  const baseline=tf.memory().numTensors;
  const model=newModel();
  const layers:VisionLayer[]=[
    {type:'window_attention',ph:2,pw:2,heads:2,shift:1},{type:'grid_to_tokens'},
    {type:'cls_token'},{type:'learned_position_2d',rows:4,cols:4,prefix:1},{type:'rope_2d',rows:4,cols:4,prefix:1},
    {type:'pool_tokens',pool:'attention'},
  ];
  addLayer(model,{type:'conv2d',kernel:1,filters:4,padding:'same',stride:1,bias:true});
  for(const l of layers)addLayer(model,l);
  addLayer(model,{type:'linear',units:1});
  compileModel(model,'adam',0.001,'mse');
  const data=createTensor(Array.from({length:32},(_,i)=>Math.sin(i)),[2,4,4,1]);
  const labels=fromNested([0,1]);
  let restored:Model|undefined;
  try{
    await trainModel(model,data,labels,{epochs:2,batchSize:2});
    const probe=probeModel(model,[data],{targets:[labels],gradients:true});
    expect(probe.layers[1].weights).toHaveLength(9);
    for(const layer of probe.layers)for(const w of layer.weights)expect(w.gradient?.data.every(Number.isFinite)).toBe(true);
    restored=await restoreModel(await serializeModel(model));
    expect(predictHeads(restored,data)).toEqual(predictHeads(model,data));
    await trainModel(restored,data,labels,{epochs:1,batchSize:2,resume:true});
  }finally{if(restored)disposeModel(restored);disposeModel(model);}
  expect(tf.memory().numTensors).toBe(baseline);
},30000);

it('interpolates only spatial positions when transferring to a rectangular grid',async()=>{
  const models:Model[]=[];
  async function makeGrid(rows:number,cols:number,prefix:number){
    const model=newModel();models.push(model);
    addLayer(model,{type:'learned_position_2d',rows,cols,prefix});
    addLayer(model,{type:'pool_tokens',pool:'mean'});
    addLayer(model,{type:'linear',units:1});
    compileModel(model,'adam',0.001,'mse');
    const count=rows*cols+prefix;
    await trainModel(model,createTensor(new Float32Array(count*2),[2,count,1]),fromNested([0,1]),{epochs:1,batchSize:2});
    return model;
  }
  try{
    const source=await makeGrid(2,2,1),target=await makeGrid(2,3,2);
    const weights=await readModelWeights(source);
    weights[0].values.set([100,0,10,20,30]);
    installModelWeights(source,weights);
    const before=(await readModelWeights(target))[0].values[1];
    expect(inspectTransfer(source,target).slots[0].copied).toBe(0);
    expect(transferWeights(source,target,true).slots[0].copied).toBe(7);
    expect(Array.from((await readModelWeights(target))[0].values)).toEqual([100,before,0,5,10,20,25,30]);
  }finally{models.forEach(disposeModel);}
});
