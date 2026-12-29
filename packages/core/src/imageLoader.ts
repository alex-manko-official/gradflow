import { seededRandom } from './datasets';
import { GradflowError, isDictionary, type Dictionary, type Tensor, type Value } from './ir';
import { MAX_IMAGE_PIXELS, MAX_TENSOR_VALUES, checkedSize, createTensor, createIntTensor } from './tensor';
import { imageOp } from './imageOps';
import { augmentImage, mixBatch, type AugmentStep, type BatchMix } from './augmentation';

export interface LoaderRequest {
  kind:'loader'; blockId:string; width:number; height:number; batch:number; seed:number;
  validation:number; test:number; shuffle:boolean; cache:number;
}
export interface TransformPlan {
  steps: AugmentStep[];
  mixing?:BatchMix;
}
export const partitions=['train','validation','test'] as const;
export type Partition=typeof partitions[number];
export interface ImageRow {
  label:number;
  /** Called on demand. The original File stays in the browser. */
  read:()=>Promise<Tensor>;
}
export interface LoaderBatch { images:Tensor; labels:Tensor; distributions:Tensor; }
export interface ImageLoader {
  classes:string[];
  batchSize:number;
  counts:Record<Partition,number>;
  batches:(part:Partition)=>number;
  read:(part:Partition,index:number,epoch:number,preview?:boolean)=>Promise<LoaderBatch>;
}

const live=new WeakMap<Dictionary, ImageLoader>();
function check(ok:unknown,msg:string,blockId:string):asserts ok {
  if(!ok)throw new GradflowError(msg,{blockId});
}
function shuffle<T>(values:T[],random:()=>number) {
  for(let i=values.length-1;i>0;i--){
    const j=Math.floor(random()*(i+1));
    [values[i],values[j]]=[values[j],values[i]];
  }
  return values;
}

export function validateLoader(r:LoaderRequest){
  const {width,height,batch,seed,validation,test,cache,blockId:id}=r;
  check(Number.isSafeInteger(seed)&&seed>=0&&seed<=0xffffffff,'Use a seed from 0 to 4,294,967,295.',id);
  check(Number.isSafeInteger(cache)&&cache>=0&&cache<=2048,'Cache 0 to 2,048 images.',id);
  check(validation>=0&&test>=0&&validation+test<100,'Validation and test percentages must be nonnegative and total under 100.',id);
  check(checkedSize([height,width],id)<=MAX_IMAGE_PIXELS,'Use up to 65,536 pixels per RGB image.',id);
  const max=Math.floor(MAX_TENSOR_VALUES/(height*width*3));
  check(batch<=max,'At this resolution choose a batch size of '+max+' or less.',id);
  checkedSize([batch,height,width,3],id);
}

/** Stable seeded split, reserving at least one member of each class for training. */
export function imagePartitions(labels:number[],r:LoaderRequest) {
  validateLoader(r);
  const {validation,test,seed,blockId:id}=r;
  const random=seededRandom(seed), seen=new Set<number>();
  const train:number[]=[], pool:number[]=[];
  for(const i of shuffle(labels.map((_,i)=>i),random)){
    (seen.has(labels[i])?pool:train).push(i);
    seen.add(labels[i]);
  }
  const size=(p:number)=>p?Math.max(1,Math.round(labels.length*p/100)):0;
  const v=size(validation),t=size(test);
  check(v+t<=pool.length,'Add more images or reduce holdout percentages. Training needs one image per class.',id);
  const ids={train:[...train,...pool.slice(v+t)].sort((a,b)=>a-b),validation:pool.slice(0,v),test:pool.slice(v,v+t)};
  return ids;
}

/** Only metadata is printable/exportable. Callbacks and selected local files are
 * owned by a live dictionary handle and are released when the run releases it. */
export function createImageLoader(request:LoaderRequest, names:string[], rows:ImageRow[], pipeline:TransformPlan):Dictionary {
  const {width,height,blockId:id,batch,seed}=request;
  const classes=names.map(s=>s.trim());
  check(classes.length>=2&&classes.length<=4096&&new Set(classes).size===classes.length&&classes.every(Boolean),
    'Choose at least two distinct, non-empty class names.',id);
  check(rows.length<=100000&&new Set(rows.map(r=>r.label)).size===classes.length&&
    rows.every(r=>Number.isSafeInteger(r.label)&&r.label>=0&&r.label<classes.length),'Include images in every class.',id);
  check(pipeline.steps.length<=24,'Use up to 24 transform steps.',id);
  const standard=pipeline.steps.findIndex(s=>s.kind==='standardize');
  check(standard<0||standard===pipeline.steps.length-1,'Standardize channels must be the final step.',id);
  const split=imagePartitions(rows.map(r=>r.label),request);
  checkedSize([batch,classes.length],id);
  const counts={train:split.train.length,validation:split.validation.length,test:split.test.length};
  const batches=(part:Partition)=>Math.ceil(counts[part]/batch);
  const span=height*width*3;
  const cacheLimit=Math.min(request.cache,Math.floor(8*1024*1024/(span*4)));
  const cache=new Map<number, Tensor>();
  const get=async (i:number)=>{
    const prior=cache.get(i);
    if(prior){cache.delete(i);cache.set(i,prior);return prior;}
    const source=await rows[i].read();
    check(source.shape.join()=== [height,width,3].join(),'An image was decoded at the wrong size.',id);
    const normalized=imageOp('normalize',()=>source,id);
    if(cacheLimit>0){
      if(cache.size>=cacheLimit)cache.delete(cache.keys().next().value!);
      cache.set(i,normalized);
    }
    return normalized;
  };
  let shuffled:number[]=[], previous=-1;
  async function read(part:Partition,index:number,epoch:number,preview=false):Promise<LoaderBatch>{
    check(partitions.includes(part)&&Number.isSafeInteger(index)&&index>=0&&index<batches(part),
      'Choose a batch in '+part+', starting from zero. There are '+batches(part)+' batches.',id);
    check(Number.isSafeInteger(epoch)&&epoch>=0,'Choose an epoch starting from 0.',id);
    const train=part==='train'&&!preview;
    let ids=split[part];
    if(train&&request.shuffle){
      if(previous!==epoch){
        shuffled=shuffle(ids.slice(),seededRandom(seed+Math.imul(epoch+1,0x9e3779b1)));
        previous=epoch;
      }
      ids=shuffled;
    }
    const selected=ids.slice(batch*index,batch*(index+1));
    const n=selected.length;
    const px=new Float32Array(span*n), soft=new Float32Array(n*classes.length);
    const labels=selected.map(i=>rows[i].label);
    const random=seededRandom(seed^Math.imul(epoch+1,0x85ebca6b)^Math.imul(index+1,0xc2b2ae35));
    for(const [b,key] of selected.entries()){
      let image=await get(key);
      for(const step of pipeline.steps)if(train||step.kind==='standardize')image=augmentImage(image,step,id,random);
      px.set(image.data,b*span);
      soft[b*classes.length+labels[b]]=1;
    }
    const images=createTensor(px,[n,height,width,3]);
    const distributions=createTensor(soft,[n,classes.length]);
    const mixed=train&&pipeline.mixing?mixBatch(images,distributions,pipeline.mixing,id,random):undefined;
    return {images:mixed?.images??images, distributions:mixed?.labels??distributions,
      labels:{...createIntTensor(labels,[n]),classNames:classes.slice()}};
  }
  const handle=new Map<string,Value>([['classes',classes.slice()],['batchSize',batch],['seed',seed],['cache',cacheLimit],
    ...partitions.map(k=>[k,counts[k]] as [string,number])]);
  live.set(handle,{classes,batchSize:batch,counts,batches,read});
  return handle;
}

export function imageLoader(value:Value,id:string): ImageLoader {
  const loader=isDictionary(value)&&live.get(value);
  check(loader,'Connect a live image loader. Select the local files again after opening a project.',id);
  return loader;
}
