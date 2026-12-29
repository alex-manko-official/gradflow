/** Shared patch indexing for plain data, differentiable layers and Studio overlays. */
import { GradflowError } from './ir';
import { checkedSize } from './tensor';

export type PatchSize = { ph:number; pw:number }
export type PatchOptions = PatchSize & {
  sy:number; sx:number;
  edge:'strict'|'crop'|'pad';
  order:'rows'|'columns';
}

/** Padding and cropping take place on the bottom and right edges only. */
export function patchGeometry(h:number,w:number,o:PatchOptions) {
  const {ph,pw,edge,order}=o, sy=o.sy||ph, sx=o.sx||pw;
  if(sy>ph || sx>pw)throw new GradflowError('Use a step no larger than the patch so every pixel is covered.');
  const count=(length:number,size:number,step:number)=>{
    if(edge==='pad')return 1+Math.ceil(Math.max(0,length-size)/step);
    if(length<size)throw new GradflowError('This patch is larger than the image. Choose Pad or a smaller patch.');
    if(edge==='strict'&&(length-size)%step)throw new GradflowError('Patches do not tile this image. Choose Pad, Crop or a different size and step.');
    return 1+Math.floor((length-size)/step);
  };
  const rows=count(h,ph,sy), cols=count(w,pw,sx);
  const patches=rows*cols, area=ph*pw;
  checkedSize([patches,area]);
  const top=(t:number)=>(order==='rows'?Math.floor(t/cols):t%rows)*sy;
  const left=(t:number)=>(order==='rows'?t%cols:Math.floor(t/rows))*sx;
  const pixel=(t:number,j:number)=>{
    const y=top(t)+Math.floor(j/pw), x=left(t)+j%pw;
    return y<h && x<w ? y*w+x : h*w;
  };
  return {rows,cols,patches,area,sy,sx,top,left,pixel};
}

/** One Fisher–Yates permutation and its inverse per sample. The first keep
 * indices are the only tokens passed to the encoder in masked autoencoders. */
export function tokenPermutation(count:number,batch:number,keep:number,seed:number){
  const n=checkedSize([batch,count]);
  const shuffle=new Int32Array(n),restore=new Int32Array(n),mask=new Int32Array(n);
  for(let b=0;b<batch;b++){
    const start=b*count;
    for(let i=0;i<count;i++)shuffle[start+i]=i;
    for(let i=count-1;i>0;i--){
      seed=(Math.imul(seed,1664525)+1013904223)>>>0;
      const j=start+Math.floor((seed/4294967296)*(i+1)), k=start+i;
      const old=shuffle[k];shuffle[k]=shuffle[j];shuffle[j]=old;
    }
    for(let i=0;i<count;i++){
      const target=start+shuffle[start+i];
      restore[target]=i;
      mask[target]=Number(i>=keep);
    }
  }
  return {shuffle,restore,mask};
}
