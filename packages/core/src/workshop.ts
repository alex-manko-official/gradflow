import { child } from './blueprint';
import type { AstBlock } from './interpreter';
import { EidovelError, isTensor, isDictionary, isModel, toNumber, type Dictionary, type Value } from './ir';
import { createTensor, checkedSize } from './tensor';
import { patchGeometry, tokenPermutation } from './patches';
import { predictHeads } from './engine';

export const workshopDefaults: Record<string,Record<string,number|string>> = {
  patch_mask:{COUNT:16,BATCH:1,KEEP:4,SEED:42}, image_patches:{PH:2,PW:2}, image_unpatches:{PH:2,PW:2,HEIGHT:8,WIDTH:8},
  shape_pairs:{COUNT:12,SIZE:8,SEED:7}, pixel_map:{INDEX:1},
  move_pixels:{TURNS:1,DX:0,DY:0}, text_dictionary:{}, language_batch:{LENGTH:6},
  generate_text:{PROMPT:'a',STEPS:12,TEMPERATURE:0,TOP_K:5,TOP_P:1}, decode_text:{INDEX:1},
};
export const isWorkshopBlock=(type:string)=>type.startsWith('eidovel_')&&Object.hasOwn(workshopDefaults,type.slice('eidovel_'.length));
type Input = (name:string, fallback?:Value)=>Value;
const reserved = ['<pad>','<unk>','<bos>','<eos>'];

export function workshopValue(block:AstBlock,input:Input):Value {
  const type=block.type.slice('eidovel_'.length);
  const mode=block.fields?.MODE;
  const defaults=workshopDefaults[type];
  const value=(k:string)=>input(k,defaults[k]);
  const num=(k:string)=>toNumber(value(k),block.id,k.toLowerCase());
  function check(ok:unknown,message:string):asserts ok {
    if(!ok)throw new EidovelError(message,{blockId:block.id});
  }
  function integer(k:string,min:number,max:number) {
    const n=num(k);
    check(Number.isInteger(n)&&n>=min&&n<=max,'Choose a whole '+k.toLowerCase()+' between '+min+' and '+max+'.');
    return n;
  }
  if(type==='patch_mask'){
    const count=integer('COUNT',2,65536),batch=integer('BATCH',1,65536),keep=integer('KEEP',1,count-1);
    const {shuffle,restore,mask}=tokenPermutation(count,batch,keep,integer('SEED',0,2147483647));
    if(mode==='restore'||mode==='mask'||mode==='shuffle'){
      return createTensor(mode==='restore'?restore:mode==='mask'?mask:shuffle,[batch,count],'int32');
    }
    const start=mode==='hidden'?keep:0, length=mode==='hidden'?count-keep:keep;
    const picked=new Int32Array(batch*length);
    for(let b=0;b<batch;b++)picked.set(shuffle.subarray(b*count+start,b*count+start+length),b*length);
    return createTensor(picked,[batch,length],'int32');
  }
  if(type==='image_patches'||type==='image_unpatches'){
    const x=input('DATA'), split=type==='image_patches';
    check(isTensor(x)&&x.shape.length===(split?4:3),split?'Use images [batch, height, width, channels].':'Use patches [batch, tokens, pixels].');
    const ph=integer('PH',1,512),pw=integer('PW',1,512);
    const [batch]=x.shape, h=split?x.shape[1]:integer('HEIGHT',1,1024), w=split?x.shape[2]:integer('WIDTH',1,1024);
    const {patches,area,pixel}=patchGeometry(h,w,{ph,pw,sy:0,sx:0,edge:'strict',order:'rows'});
    const channels=split?x.shape[3]:x.shape[2]/area;
    check(split||(x.shape[1]===patches&&Number.isInteger(channels)),'Patch count and values must match the requested grid and patch dimensions.');
    const shape=split?[batch,patches,area*channels]:[batch,h,w,channels];
    const data=new Float32Array(checkedSize(shape,block.id));
    for(let b=0;b<batch;b++)for(let t=0;t<patches;t++)for(let j=0;j<area;j++){
      const i=((b*patches+t)*area+j)*channels,p=(b*h*w+pixel(t,j))*channels;
      for(let c=0;c<channels;c++)data[(split?i:p)+c]=x.data[(split?p:i)+c];
    }
    return createTensor(data,shape,x.dtype);
  }
  if(type==='shape_pairs'){
    const count=integer('COUNT',1,512), size=integer('SIZE',6,128), labels=mode==='labels';
    let seed=integer('SEED',0,2147483647);
    const rand=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296);
    const data=new Float32Array(checkedSize([count,size,size],block.id));
    for(let i=0;i<count;i++){
      const side=Math.floor(size*(0.43+0.23*rand()));
      const cx=Math.floor(rand()*(size-side+1)), cy=Math.floor(rand()*(size-side+1));
      for(let y=0;y<size;y++)for(let x=0;x<size;x++){
        const dx=x-cx,dy=y-cy;
        const inside=i%2===0? dx>=0&&dy>=0&&dx<side&&dy<side :
          Math.hypot(dx-(side-1)/2,dy-(side-1)/2)<=side/2;
        const noise=rand()*0.16;
        data[(i*size+y)*size+x]=labels?Number(inside):(inside?0.8:0)+noise;
      }
    }
    return labels?createTensor(data,[count,size,size],'int32'):createTensor(data,[count,size,size,1]);
  }
  if(type==='move_pixels'||type==='pixel_map'){
    const x=input('DATA');
    check(isTensor(x)&&(x.shape.length===3||x.shape.length===4),'Use images [batch, height, width, channels] or masks [batch, height, width].');
    const [n,h,w,c=1]=x.shape;
    if(type==='move_pixels'){
      const turns=integer('TURNS',0,3),dx=integer('DX',-w,w),dy=integer('DY',-h,h);
      const data=new Float32Array(x.data.length), rows=turns%2?w:h, cols=turns%2?h:w;
      for(let b=0;b<n;b++)for(let y=0;y<h;y++)for(let i=0;i<w;i++){
        const u=[i,h-1-y,w-1-i,y][turns]+dx,v=[y,i,h-1-y,w-1-i][turns]+dy;
        if(v<0||v>=rows||u<0||u>=cols)continue;
        const start=((b*h+y)*w+i)*c;
        data.set(x.data.subarray(start,start+c),((b*rows+v)*cols+u)*c);
      }
      return createTensor(data,[n,rows,cols,...x.shape.slice(3)],x.dtype);
    }
    const idx=integer('INDEX',1,n)-1;
    const labels=mode==='errors'?input('LABELS'):undefined;
    if(labels!==undefined)check(isTensor(labels)&&String(labels.shape)===String([n,h,w]),'Use the matching [batch, height, width] labels.');
    const result=new Float32Array(h*w);
    for(let i=0;i<result.length;i++){
      const p=(idx*h*w+i)*c;
      let best=0;
      for(let k=1;k<c;k++)if(x.data[p+k]>x.data[p+best])best=k;
      const v=c===1?x.data[p]:best;
      const expected=isTensor(labels)?labels.data[idx*h*w+i]:undefined;
      result[i]=expected===undefined?v:Number(expected!==-1&&Math.round(v)!==expected);
    }
    return createTensor(result,[h,w]);
  }
  function rows(){
    const texts=input('TEXTS');
    const strings=Array.isArray(texts)?texts:[texts];
    check(strings.length>0&&strings.length<=65536&&strings.every(t=>typeof t==='string'),'Connect text or a list of training strings.');
    const samples=strings as string[];
    check(samples.reduce((s,t)=>s+t.length,0)<=500000,'Use up to 500,000 characters.');
    return samples;
  }
  if(type==='text_dictionary'){
    const dict:Dictionary=new Map(reserved.map((token,i)=>[token,i]));
    for(const text of rows())for(const ch of text)if(!dict.has(ch)){
      check(dict.size<65536,'Reduce the number of distinct characters.');
      dict.set(ch,dict.size);
    }
    return dict;
  }
  const dict=input('VOCABULARY');
  check(isDictionary(dict)&&reserved.every((s,i)=>dict.get(s)===i)&&dict.size<=65536,'Use a character dictionary with pad, unknown, start and end tokens.');
  const chars:string[]=[];
  for(const [ch,i] of dict){
    check(typeof i==='number'&&Number.isInteger(i)&&i>=0&&i<dict.size&&chars[i]===undefined,'Use unique token IDs from 0 to vocabulary size minus one.');
    chars[i]=ch;
  }
  const encode=(s:string)=>[2,...Array.from(s,c=>Number(dict.get(c)??1))];
  if(type==='language_batch'){
    const width=integer('LENGTH',1,4096);
    const strings=rows();
    const batches=strings.map(encode);
    const count=batches.reduce((n,b)=>n+Math.ceil(b.length/width),0);
    const shape=[count,width], data=new Int32Array(checkedSize(shape,block.id));
    if(mode==='targets')data.fill(-1);
    let offset=0;
    for(const seq of batches){
      for(let j=0;j<seq.length;j++)data[offset+j]=mode==='mask'?1:mode==='targets'?(seq[j+1]??3):seq[j];
      offset+=Math.ceil(seq.length/width)*width;
    }
    return createTensor(data,shape,'int32');
  }
  if(type==='decode_text'){
    const ids=input('DATA');
    check(isTensor(ids)&&ids.shape.length===2,'Use token IDs with shape [batch, time].');
    const width=ids.shape[1],start=(integer('INDEX',1,ids.shape[0])-1)*width;
    let text='';
    for(const id of ids.data.subarray(start,start+width)){
      if(id===3)break;
      if(id>0&&id!==2)text+=chars[id]??'�';
    }
    return text;
  }
  const model=input('MODEL'),prompt=value('PROMPT');
  check(isModel(model)&&typeof prompt==='string'&&prompt.length<=65536,'Connect a trained language model and a short prompt.');
  check((model.compile?.headLosses?.[0]??model.compile?.loss)==='crossentropy',
    'Generate characters with a cross-entropy output over the dictionary.');
  const shapes=model.graph?.inputs??[model.inputShape??[]];
  const width=shapes[0][0];
  check(width>=1&&shapes.length<=2&&shapes.every(s=>s.length===1&&s[0]===width)&&width<=4096,
    'Use a fixed token window and optionally a padding mask of the same length.');
  const ids=encode(prompt);
  const steps=integer('STEPS',1,256),temp=num('TEMPERATURE'),k=integer('TOP_K',0,65536),p=num('TOP_P');
  check(temp>=0&&temp<=100&&p>0&&p<=1,'Temperature must be 0–100 and top p must be above 0 and at most 1.');
  check(steps*width*dict.size<=32000000,'Use fewer generated steps or a shorter context.');
  let result=prompt;
  for(let i=0;i<steps;i++){
    const window=ids.slice(-width),length=window.length;
    const tokens=new Int32Array(width);
    tokens.set(window);
    const batch=createTensor(tokens,[1,width],'int32');
    const mask=createTensor(new Int32Array(width).fill(1,0,length),[1,width]);
    const [out]=predictHeads(model,shapes.length===1?batch:[batch,mask],block.id);
    check(String(out.shape)===String([1,width,dict.size]),'Predict one score per character at each position. Check the output width and dictionary.');
    const start=(length-1)*dict.size;
    const options=Array.from(out.data.subarray(start,start+dict.size),(prob,id)=>({prob,id}))
      .filter(o=>o.id>=3).sort((a,b)=>b.prob-a.prob);
    let token=options[0].id;
    if(temp>0){
      const pool=options.slice(0,k||options.length);
      check(pool[0].prob>0,'The model gave no probability to an available character.');
      const weights=pool.map(o=>Math.pow(o.prob/pool[0].prob,1/temp));
      const limit=p*weights.reduce((a,b)=>a+b,0);
      let total=0,end=0;
      while(total<limit&&end<weights.length)total+=weights[end++];
      let pick=Math.random()*total;
      for(let j=0;j<end;j++)if((pick-=weights[j])<=0){token=pool[j].id;break;}
    }
    if(token===3)break;
    ids.push(token);
    result+=chars[token];
  }
  return result;
}

export function workshopPython(b:AstBlock,expr:(b:AstBlock|null)=>string){
  if(!isWorkshopBlock(b.type))return;
  const type=b.type.slice('eidovel_'.length);
  const params=Object.entries(b.inputs??{}).map(([k])=>k.toLowerCase()+'='+expr(child(b,k)??null));
  if(b.fields?.MODE)params.push('mode='+JSON.stringify(b.fields.MODE));
  return 'gf.'+type+'('+params.join(', ')+')';
}
