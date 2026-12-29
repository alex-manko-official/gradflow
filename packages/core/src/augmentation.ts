import { GradflowError, isTensor, type Tensor, type Dictionary, type Value } from './ir';
import { checkedSize, createTensor } from './tensor';
import { imageOp } from './imageOps';
import { pairedTensor } from './imagePairs';

export const augmentations = {
  flip: 'Horizontal flip', vertical: 'Vertical flip', rotate: 'Rotation', crop: 'Random crop', aspect: 'Aspect ratio',
  jitter: 'Color jitter', contrast: 'Contrast', blur: 'Gaussian blur', cutout: 'Cutout', erasing: 'Random erasing',
  brightness: 'Brightness', noise: 'Pixel noise', standardize: 'Standardize channels',
} as const;
export type Augmentation = keyof typeof augmentations;
export type AugmentStep = {kind: Augmentation; amount: number};
export interface BatchMix { kind:'mixup'|'cutmix'; amount:number; }
export const spatialAugmentations: Augmentation[]=['flip','vertical','rotate','crop','aspect'];

function ensure(ok:unknown, message:string, blockId:string):asserts ok {
  if(!ok) throw new GradflowError(message,{blockId});
}
const unit = (v:number)=>Math.max(0, Math.min(v,1));

/** Map once per pixel, applying the identical nearest-neighbor map to a class mask.
 * The mask is never interpolated or converted to a color range. */
function warp(image:Tensor, mask:Tensor|undefined, op:AugmentStep, random:()=>number) {
  const shape=image.shape;
  const [h,w,c]=shape.slice(-3);
  const batch=shape.length===4?shape[0]:1;
  const out=image.data.slice(), classes=mask?.data.slice();
  const fraction=op.amount/100;
  for(let b=0;b<batch;b++) {
    const flip=op.kind==='flip' && random()<fraction;
    const vertical=op.kind==='vertical' && random()<fraction;
    const theta=op.kind==='rotate'?(2*random()-1)*op.amount*Math.PI/180:0;
    const sin=Math.sin(theta),cos=Math.cos(theta);
    const aspect=op.kind==='aspect'?Math.pow(1+fraction,2*random()-1):1;
    const keep=op.kind==='crop'?fraction:1;
    const sw=Math.min(w,Math.max(1,Math.round(w*keep*aspect)));
    const sh=Math.min(h,Math.max(1,Math.round(h*keep/aspect)));
    const left=sw===w?0:Math.floor(random()*(w-sw+1));
    const top=sh===h?0:Math.floor(random()*(h-sh+1));
    for(let y=0;y<h;y++)for(let x=0;x<w;x++){
      const dx=((flip?w-x-1:x)+0.5)/w-0.5, dy=((vertical?h-y-1:y)+0.5)/h-0.5;
      const u=Math.floor(left+(dx*cos+0.5)*sw +dy*sh*sin);
      const v=Math.floor(top+(dy*cos+0.5)*sh -dx*sw*sin);
      const dst=(b*h+y)*w+x,src=(b*h+v)*w+u;
      const valid=u>=0&&v>=0&&u<w&&v<h;
      for(let k=0;k<c;k++)out[dst*c+k]=valid?image.data[src*c+k]:0;
      if(classes&&mask)classes[dst]=valid?mask.data[src]:-1;
    }
  }
  return {image:{...image,data:out},mask:mask&&classes?{...mask,data:classes}:undefined};
}

function validate(step:AugmentStep,id:string){
  const max=step.kind==='rotate'?180:100;
  ensure(Object.hasOwn(augmentations,step.kind)&&Number.isFinite(step.amount)&&step.amount>=0&&step.amount<=max,
    'Choose an augmentation strength between 0 and '+max+'.',id);
  if(step.kind==='crop')ensure(step.amount>0,'Choose a positive crop percentage to keep.',id);
}

export function pairedAugment(value:Value, step:AugmentStep, id:string, random=Math.random):Dictionary {
  validate(step,id);
  ensure(spatialAugmentations.includes(step.kind),'Use a spatial transformation for paired data.',id);
  const x=pairedTensor(value,'images',id),y=pairedTensor(value,'masks',id);
  const {image,mask}=warp(x,y,step,random);
  return new Map(value as Dictionary).set('images',image).set('masks',mask!);
}

/** Apply a step to [H,W,C] or [N,H,W,C]. Float values are scaled to [0,1] before
 * augmentation. Standardization is an explicit final preprocessing step. */
export function augmentImage(value:Value,step:AugmentStep,id='',random=Math.random):Tensor {
  validate(step,id);
  const read=(key:string,d?:Value)=>key==='IMAGE'?value:key==='PERCENT'?step.amount:d??null;
  if(step.kind==='brightness'||step.kind==='noise')return imageOp(step.kind,read,id,{},random);
  const x=imageOp('normalize',read,id);
  if(spatialAugmentations.includes(step.kind))return warp(x,undefined,step,random).image;
  const [h,w,c]=x.shape.slice(-3);
  const count=x.shape.length===4?x.shape[0]:1, size=h*w*c;
  const out=Float32Array.from(x.data);
  const val=step.amount/100;
  for(let b=0;b<count;b++){
    const offset=b*size;
    if(step.kind==='erasing'||step.kind==='cutout'){
      if(!val)continue;
      const aspect=step.kind==='erasing'?Math.pow(3,2*random()-1):1;
      const target=val*w*h;
      const width=Math.min(w,Math.max(1,Math.round(Math.sqrt(target*aspect))));
      const height=Math.min(h,Math.max(1,Math.round(target/width)));
      const top=Math.floor(random()*(h-height+1)),left=Math.floor(random()*(w-width+1));
      for(let y=top;y<top+height;y++)for(let i=0;i<width*c;i++)
        out[offset+(y*w+left)*c+i]=step.kind==='erasing'?random():0;
      continue;
    }
    if(step.kind==='blur'){
      if(!val)continue;
      // Separable, edge-clamped Gaussian filter. Standard deviation is 0–2 px.
      const sigma=Math.max(val*2,0.01),r=Math.ceil(3*sigma);
      const weights=Array.from({length:2*r+1},(_,i)=>Math.exp(-((i-r)**2)/(2*sigma*sigma)));
      const total=weights.reduce((a,b)=>a+b,0);
      const tmp=new Float32Array(size);
      for(let axis=0;axis<2;axis++)for(let y=0;y<h;y++)for(let u=0;u<w;u++)for(let k=0;k<c;k++){
        let sum=0;
        for(let i=-r;i<=r;i++){
          const sx=axis?u:Math.min(w-1,Math.max(0,u+i)),sy=axis?Math.min(h-1,Math.max(0,y+i)):y;
          const p=(sy*w+sx)*c+k;
          sum+=weights[i+r]*(axis?tmp[p]:x.data[offset+p]);
        }
        const idx=(y*w+u)*c+k;
        if(axis)out[offset+idx]=sum/total;else tmp[idx]=sum/total;
      }
      continue;
    }
    const gain=1+(2*random()-1)*val;
    for(let k=0;k<c;k++){
      let total=0,squares=0;
      for(let i=offset+k;i<offset+size;i+=c){
        const p=x.data[i];total+=p;squares+=p*p;
      }
      const mean=total/(h*w),sd=Math.sqrt(Math.max(0,squares/(h*w)-mean*mean)+1e-6);
      const delta=step.kind==='jitter'?(2*random()-1)*val:0;
      for(let i=offset+k;i<offset+size;i+=c){
        const z=x.data[i]-mean;
        out[i]=step.kind==='standardize'?z/sd:unit(z*gain+mean+delta);
      }
    }
  }
  return {...x,data:out};
}

/** Mix training images and their class distributions together. CutMix always
 * uses the realized rectangle area, including rounding at tiny resolutions. */
export function mixBatch(images:Tensor,labels:Tensor,mix:BatchMix,id='',random=Math.random){
  ensure(isTensor(images)&&images.shape.length===4&&isTensor(labels)&&labels.shape.length===2&&
    images.shape[0]===labels.shape[0],'Use [batch, height, width, channels] images and one distribution per row.',id);
  ensure(['mixup','cutmix'].includes(mix.kind)&&Number.isFinite(mix.amount)&&mix.amount>=0&&mix.amount<=100,
    'Choose a mix percentage between 0 and 100.',id);
  const [n,h,w,c]=images.shape, classes=labels.shape[1];
  checkedSize(images.shape,id);checkedSize(labels.shape,id);
  const px=Float32Array.from(images.data),y=Float32Array.from(labels.data);
  const span=h*w*c;
  if(n>1&&mix.amount){
    const shift=1+Math.floor(random()*(n-1));
    for(let b=0;b<n;b++){
      const other=(b+shift)%n;
      let fraction=mix.amount/100;
      if(mix.kind==='cutmix'){
        const width=Math.max(1,Math.round(w*Math.sqrt(fraction))),height=Math.max(1,Math.round(h*Math.sqrt(fraction)));
        const top=Math.floor(random()*(h-height+1)),left=Math.floor(random()*(w-width+1));
        for(let r=top;r<top+height;r++){
          const from=other*span+(r*w+left)*c;
          px.set(images.data.subarray(from,from+width*c),b*span+(r*w+left)*c);
        }
        fraction=width*height/(w*h);
      }else for(let k=0;k<span;k++)
        px[b*span+k]=(1-fraction)*images.data[b*span+k]+fraction*images.data[other*span+k];
      for(let k=0;k<classes;k++) y[b*classes+k]=(1-fraction)*labels.data[b*classes+k]+fraction*labels.data[other*classes+k];
    }
  }
  return {images:createTensor(px,[...images.shape]),labels:createTensor(y,[...labels.shape])};
}
