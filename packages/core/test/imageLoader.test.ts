import { beforeAll, describe, expect, it } from 'vitest';
import '@tensorflow/tfjs-backend-cpu';
import * as tf from '@tensorflow/tfjs-core';
import { createIntTensor, createTensor } from '../src/tensor';
import { createImageLoader, imageLoader, imagePartitions, type LoaderRequest, type TransformPlan,
  augmentations, augmentImage, pairedAugment, mixBatch, validateLoader } from '../src/images';
import { program } from '../src/advancedExamples';
import { WorkspaceRunner } from '../src/interpreter';
import { addLayer, compileModel, disposeModel, newModel, trainModel } from '../src/engine';
import { restoreModel, serializeModel } from '../src/modelFile';
import { workspaceToPython } from '../src/python';
import { seededRandom } from '../src/datasets';
import type { Tensor, Value, Model } from '../src/ir';
import type { LayersModel } from '@tensorflow/tfjs-layers';

beforeAll(async()=>{ await tf.setBackend('cpu');await tf.ready(); });
const request:LoaderRequest={kind:'loader',width:2,height:2,blockId:'images',batch:3,cache:32,seed:42,shuffle:true,validation:20,test:10};
const colors=Array.from({length:10},(_,i)=>createIntTensor(
  Array.from({length:12},(_,p)=>p%3===i%2?(150+i):0),[2,2,3]));
const rows=(log:number[]=[])=>colors.map((image,i)=>({label:i%2,read:async()=>{log.push(i);return image;}}));
const names=['red','green'];
const pipeline:TransformPlan={steps:[{kind:'cutout',amount:100}],mixing:{kind:'mixup',amount:30}};

describe('local images in batches',()=>{
  it('reserves one image per class, keeps splits disjoint, and never augments validation or test',async()=>{
    const split=imagePartitions(rows().map(r=>r.label),request);
    expect(split).toEqual(imagePartitions(rows().map(r=>r.label),request));
    expect(new Set([...split.train,...split.test,...split.validation]).size).toBe(10);
    expect(new Set(split.train.map(i=>i%2)).size).toBe(2);
    const reads:number[]=[];
    const handle=createImageLoader(request,names,rows(reads),pipeline);
    const loader=imageLoader(handle,'images');
    expect(reads).toEqual([]);
    expect(loader.counts).toEqual({train:7,validation:2,test:1});
    expect(loader.batches('train')).toBe(3);
    const batch=await loader.read('train',0,0);
    expect(reads.length).toBe(3);
    expect(batch.images.data.every(x=>x===0)).toBe(true);
    expect(await loader.read('train',0,0)).toEqual(batch);
    expect(reads.length).toBe(3);
    expect((await loader.read('train',2,0)).images.shape).toEqual([1,2,2,3]);
    const validation=await loader.read('validation',0,0);
    expect(validation.images.data.some(x=>x>0)).toBe(true);
    expect(validation).toEqual(await loader.read('validation',0,7));
    expect((await loader.read('test',0,0)).images.data.some(x=>x>0)).toBe(true);
    await expect(loader.read('train',3,0)).rejects.toThrow(/batch/);
    expect(()=>imageLoader(new Map(handle),'missing')).toThrow(/live/);
  });
  it('enforces the cache bound and reproduces epoch-dependent order',async()=>{
    const config={...request,cache:1};
    const log:number[]=[];
    const loader=imageLoader(createImageLoader(config,names,rows(log),{steps:[]}), 'loader');
    const first=await loader.read('train',0,0);
    expect(await loader.read('train',0,0)).toEqual(first);
    expect(log).toHaveLength(6);
    expect((await loader.read('train',0,1)).images.data).not.toEqual(first.images.data);
    expect(()=>validateLoader({...config,validation:95})).toThrow(/percentages/);
    expect(()=>validateLoader({...config,batch:1000000})).toThrow();
    expect(()=>imagePartitions([0,1],request)).toThrow(/more images/);
  });
  it('trains and resumes one optimizer with partial windows, streamed validation and untouched test data',async()=>{
    const memory=tf.memory().numTensors;
    const visited:number[]=[];
    const loader=imageLoader(createImageLoader(request,names,rows(visited),{steps:[],mixing:{kind:'cutmix',amount:25}}),'loader');
    const heldout=imagePartitions(rows().map(r=>r.label),request).test[0];
    const first=await loader.read('train',0,0,true);
    const model=newModel();
    let copy:Model|undefined;
    try{
      addLayer(model,{type:'flatten'});addLayer(model,{type:'linear',units:2});
      compileModel(model,'adamw',0.01,'crossentropy');
      model.training={accumulate:2,clipNorm:1,labelSmoothing:0.02};
      const opts={epochs:2,batchSize:loader.batchSize,imageLoader:loader};
      const report=await trainModel(model,first.images,first.labels,opts);
      expect(visited).toHaveLength(9);
      expect(visited.includes(heldout)).toBe(false);
      expect(report.validationLosses).toHaveLength(2);
      expect(report.validationLosses!.every(Number.isFinite)).toBe(true);
      expect((model.native as LayersModel).optimizer.iterations).toBe(4);
      copy=await restoreModel(await serializeModel(model));
      await trainModel(copy,first.images,first.labels,{...opts,resume:true});
      expect((copy.native as LayersModel).optimizer.iterations).toBe(8);
      expect(copy.history?.epochs).toBe(4);
    }finally{
      disposeModel(model);
      if(copy)disposeModel(copy);
    }
    expect(tf.memory().numTensors).toBe(memory);
  });
  it('connects Blockly loader, split, transform and fitting blocks in a whole program',async()=>{
    const {op,set,get,number,print,sequential,train,workspace,dense}=program('photos');
    const ws=workspace(
      set('data',op('image_loader',{WIDTH:number(2),HEIGHT:number(2),BATCH:number(3)})),
      print(op('image_loader_count',{LOADER:get('data')})),
      set('batch',op('image_loader_batch',{LOADER:get('data'),INDEX:number(0)})),
      set('pixels',op('image_loader_field',{DATA:get('batch')},{KEY:'images'})),
      sequential(op('flatten'),dense(2)),
      train('crossentropy',1,3)[0],
      op('train_loader',{MODEL:get('model'),LOADER:get('data'),EPOCHS:number(2)}),
    );
    expect(workspaceToPython(ws)).toContain('fit_loader(');
    const output:string[]=[],errors:string[]=[];
    const runner=new WorkspaceRunner(ws,{
      onImages:async r=>{
        if(r.kind!=='loader')throw new Error('wrong request');
        return createImageLoader(r,names,rows(),{steps:[]});
      },
      onPrint:t=>output.push(t),onError:e=>errors.push(e.message),
    },{isStopped:()=>false,waitIfPaused:async()=>{}});
    try{await runner.run();}finally{runner.dispose();}
    expect(errors).toEqual([]);
    expect(output[0]).toBe('4');
    expect(output.some(s=>s.includes('trained 2 epochs'))).toBe(true);
  });
});

describe('image transforms',()=>{
  it('applies identical coordinates to images and masks and leaves source pixels intact',()=>{
    const images=createTensor([0,1,1,0,1,0],[1,2,3,1]);
    const masks=createIntTensor([0,1,1,0,1,0],[1,2,3]);
    const source=new Map<string,Value>([['images',images],['masks',masks]]);
    for(const kind of ['flip','vertical','rotate','crop','aspect'] as const){
      const transformed=pairedAugment(source,{kind,amount:75},'augmentation',seededRandom(17));
      const x=transformed.get('images') as Tensor,y=transformed.get('masks') as Tensor;
      expect([...x.data]).toEqual([...y.data].map(v=>Math.max(v,0)));
    }
    expect([...images.data]).toEqual([0,1,1,0,1,0]);
  });
  it('keeps transforms finite, reproducible and shape preserving',()=>{
    for(const kind of Object.keys(augmentations) as Array<keyof typeof augmentations>){
      const image=augmentImage(colors[0],{kind,amount:40},'image',seededRandom(3));
      expect(image.shape).toEqual(colors[0].shape);
      expect(image.data.every(Number.isFinite)).toBe(true);
      expect(image).toEqual(augmentImage(colors[0],{kind,amount:40},'image',seededRandom(3)));
    }
  });
  it.each(['cutmix','mixup'] as const)('uses the exact fraction of mixed pixels for %s targets',kind=>{
    const images=createTensor([0,0,0,0,0,0,1,1,1,1,1,1],[2,2,3,1]);
    const y=createTensor([1,0,0,1],[2,2]);
    const batch=mixBatch(images,y,{kind,amount:33},'mix',seededRandom(159));
    const average=[...batch.images.data.slice(0,6)].reduce((a,b)=>a+b)/6;
    expect(batch.labels.data[1]).toBeCloseTo(average,5);
    expect(batch.labels.data[2]).toBeCloseTo(average,5);
    expect([...y.data]).toEqual([1,0,0,1]);
  });
});

it('trains a 224 × 224 RGB patch classifier in small batches and reopens its checkpoint',async()=>{
  const large={...request,width:224,height:224,batch:1,validation:0,test:0};
  expect(()=>validateLoader({...large,batch:28})).toThrow(/27 or less/);
  const rows=[0,1].map(label=>({label,read:async()=>createIntTensor(
    new Int32Array(224*224*3).fill(label*127),[224,224,3])}));
  const loader=imageLoader(createImageLoader(large,names,rows,{steps:[]}),'photos');
  const first=await loader.read('train',0,0,true);
  const model=newModel();
  let copy:Model|undefined;
  try{
    addLayer(model,{type:'patchify',ph:16,pw:16,sx:0,sy:0,order:'rows',edge:'strict',layout:'flat'});
    addLayer(model,{type:'linear',units:4});
    addLayer(model,{type:'multihead_attention',heads:2});
    addLayer(model,{type:'globalavgpool1d'});
    addLayer(model,{type:'linear',units:2});
    compileModel(model,'adam',0.001,'crossentropy');
    const history=await trainModel(model,first.images,first.labels,{epochs:1,batchSize:1,imageLoader:loader});
    expect(history.losses.every(Number.isFinite)).toBe(true);
    copy=await restoreModel(await serializeModel(model));
    expect(copy.inputShape).toEqual([224,224,3]);
  }finally{disposeModel(model);if(copy)disposeModel(copy);}
},30000);
