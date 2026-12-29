/** Layer schemas are also the source of the Blockly and Network controls. */
import * as tf from '@tensorflow/tfjs-core';
import { GradflowError } from './ir';
import { checkedSize } from './tensor';

export const transforms = {
  op_unary: {label:'Element function',fields:{FUNCTION:['square','sqrt','exp','log','sin','cos','abs','power','clip','negate','reciprocal','tanh','sigmoid','erf']},inputs:{POWER:2,MIN:-1,MAX:1}},
  op_norm: {label:'Normalize',fields:{NORM:['l2','l1','logsoftmax','standardize']},inputs:{AXIS:-1}},
  op_statistics: {label:'Statistics',fields:{STAT:['variance','std','l1','l2']},inputs:{AXIS:-1}},
  op_axis: {label:'Transform axis',fields:{ACTION:['reverse','roll','split','merge','repeat','tile','part','unstack','move']},inputs:{AXIS:0,COUNT:2,INDEX:0}},
  op_split_heads: {label:'Split heads',fields:{},inputs:{HEADS:2}},
  op_merge_heads: {label:'Merge heads',fields:{},inputs:{}},
  op_gain: {label:'Layer scale',fields:{},inputs:{VALUE:0.1}},
  op_drop_path: {label:'Drop path',fields:{DROP:['path','token','head','attention']},inputs:{RATE:0.1}},
  op_similarity: {label:'Similarity',fields:{METRIC:['dot','scaled','cosine','distance','additive']},inputs:{}},
  op_pattern: {label:'Attention mask',fields:{PATTERN:['causal','local','block','random']},inputs:{SIZE:2,RATE:0.1,SEED:1}},
} as const;

export type TransformType = keyof typeof transforms;
type Entry<K extends TransformType> = typeof transforms[K];
type Transform = { [K in TransformType]: {type:K}
  & {[P in keyof Entry<K>['inputs'] & string as Lowercase<P>]:number}
  & {[P in keyof Entry<K>['fields'] & string as Lowercase<P>]: Entry<K>['fields'][P] extends readonly (infer S)[] ? S : never}
}[TransformType];
export type {Transform};
export const transformLabels = Object.fromEntries(Object.entries(transforms).map(([k,v])=>[k,v.label])) as Record<TransformType,string>;
export function isTransformType(type:string):type is TransformType {return Object.hasOwn(transforms,type);}
export function isTransform(x:{type:string}):x is Transform {return isTransformType(x.type);}

function check(cond:unknown,reason:string):asserts cond {
  if(!cond) throw new GradflowError(reason);
}
export function readTransform(type:TransformType, fields:Record<string,unknown>|undefined, input:(key:string,d:number)=>number) {
  const spec:Record<string,unknown> = {type};
  const schema=transforms[type];
  for(const [k,def] of Object.entries(schema.inputs)) spec[k.toLowerCase()]=input(k,def);
  for(const [k,options] of Object.entries(schema.fields)) spec[k.toLowerCase()]=fields?.[k]??options[0];
  return spec;
}
export function validateTransform(layer:Transform) {
  const schema=transforms[layer.type];
  const raw:Record<string,unknown>=layer;
  const result=readTransform(layer.type,Object.fromEntries(Object.entries(schema.fields).map(([k,options])=>{
    const v=raw[k.toLowerCase()];
    check(typeof v==='string' && (options as readonly string[]).includes(v),'Choose a valid '+k.toLowerCase()+'.');
    return [k,v];
  })),key=>{
    const v=raw[key.toLowerCase()];
    check(typeof v==='number' && Number.isFinite(Math.fround(v)),'Invalid '+key.toLowerCase()+' for '+schema.label+'.');
    if(['HEADS','SIZE','COUNT'].includes(key))check(Number.isInteger(v)&&v>0&&v<=65536,'Choose a positive whole '+key.toLowerCase()+' up to 65,536.');
    if(['INDEX','SEED','AXIS'].includes(key))check(Number.isSafeInteger(v)&&Math.abs(v)<=2147483647,'Use a whole '+key.toLowerCase()+'.');
    if(key==='RATE')check(v>=0&&v<1,'Choose a dropout rate from 0 up to, but excluding, 1.');
    return v;
  });
  if(layer.type==='op_unary'&&layer.function==='clip') check(layer.max>=layer.min,'Maximum must be at least minimum.');
  return result as Transform;
}

export function axisIndices(l:Extract<Transform,{type:'op_axis'}>,size:number):number[] {
  const n=l.count, index=l.index;
  const part=l.action==='part', one=l.action==='unstack';
  if(part)check(size%n===0,'Parts must divide the axis evenly.');
  const length=part?size/n:one?1:['repeat','tile'].includes(l.action)?size*n:size;
  check(length<=65536,'Too many values on this axis.');
  if(part||one)check(index>=0&&index<(part?n:size),'Choose a valid part or slice, starting at zero.');
  return Array.from({length},(_,i)=>{
    switch(l.action){
      case 'reverse':return size-i-1;
      case 'roll':return ((i-index)%size+size)%size;
      case 'repeat':return Math.floor(i/n);
      case 'tile':return i%size;
      default:return index*length+i;
    }
  });
}
function moved(rank:number,ax:number,index:number) {
  check(index>=0 && index<rank,'Choose a destination axis inside the sample.');
  const order=Array.from({length:rank},(_,i)=>i);
  order.splice(index,0,order.splice(ax,1)[0]);
  return order;
}
export function transformLayout(l:Transform,a:number[],b:number[]|undefined,ax:number){
  let shape=a.slice();
  const width=a.at(-1)!;
  let cost=0;
  const weights:{name:string;shape:number[]}[]=[];
  switch(l.type){
    case 'op_axis': {
      const n=a[ax];
      if(l.action==='split'){
        check(n%l.count===0,'Choose a factor that divides '+n+' evenly.');
        shape.splice(ax,1,n/l.count,l.count);
      }else if(l.action==='merge'){
        check(ax+l.count<=a.length,'Choose adjacent axes to merge.');
        shape.splice(ax,l.count,checkedSize(a.slice(ax,ax+l.count)));
      }else if(l.action==='move')shape=moved(a.length,ax,l.index).map(i=>a[i]);
      else{
        shape[ax]=axisIndices(l,n).length;
        if(l.action==='unstack'&&a.length>1)shape.splice(ax,1);
      }
      break;
    }
    case 'op_split_heads':
      check(a.length===2 && width%l.heads===0,'Split heads expects [tokens, width]. Choose a head count that divides '+width+'.');
      shape=[l.heads,a[0],width/l.heads];break;
    case 'op_merge_heads':
      check(a.length===3,'Merge heads expects [heads, tokens, features].');
      shape=[a[1],a[0]*a[2]];break;
    case 'op_statistics':shape[ax]=1;break;
    case 'op_pattern':check(a.length>=2,'Apply an attention mask to a score matrix.');break;
    case 'op_similarity':
      check(b&&a.length>=2&&String(a.slice(0,-2))===String(b.slice(0,-2))&&b.length===a.length&&b.at(-1)===width,
        'Use queries and keys with matching head and feature dimensions.');
      shape=[...a.slice(0,-1),b.at(-2)!];
      cost=checkedSize(shape)*width;
      check(cost<=(l.metric==='additive'?4194304:50000000),'Use fewer tokens or a smaller projection.');
      break;
    case 'op_gain':weights.push({name:'scale',shape:[width]});break;
    case 'op_drop_path':
      check(l.drop!=='token'||a.length>=2,'Token dropout needs tokens and features.');
      check(l.drop!=='head'||a.length>=3,'Head dropout needs separate heads.');
  }
  return {shape,cost,weights,params:l.type==='op_gain'?width:0};
}

const sumSquares=(x:tf.Tensor,axis:number)=>tf.sum(tf.square(x),axis,true);
const norm=(x:tf.Tensor)=>tf.div(x,tf.sqrt(tf.maximum(sumSquares(x,-1),1e-12)));
export function applyTransform(l:Transform,x:tf.Tensor,y:tf.Tensor,axis:number,shape:number[],training:boolean,gain?:tf.Tensor):tf.Tensor{
  switch(l.type){
    case 'op_gain':return tf.mul(x,gain!);
    case 'op_split_heads':return tf.transpose(tf.reshape(x,[x.shape[0],x.shape[1]!,l.heads,shape[3]]),[0,2,1,3]);
    case 'op_merge_heads':return tf.reshape(tf.transpose(x,[0,2,1,3]),shape);
    case 'op_drop_path':{
      if(!training||!l.rate)return x;
      const noise=x.shape.map((n,i)=>i===0||l.drop==='attention'||(l.drop!=='path'&&i===1)?n:1);
      return tf.mul(x,tf.div(tf.cast(tf.greaterEqual(tf.randomUniform(noise),l.rate),'float32'),1-l.rate));
    }
    case 'op_axis':{
      if(l.action==='move')return tf.transpose(x,[0,...moved(x.rank-1,axis-1,l.index).map(i=>i+1)]);
      if(l.action==='merge'||l.action==='split')return tf.reshape(x,shape);
      const n=x.shape[axis]!, indices=axisIndices(l,n);
      const rows=checkedSize(x.shape.slice(0,axis));
      const flat=tf.reshape(x,[rows,n,-1]);
      return tf.reshape(tf.gather(flat,tf.tensor1d(indices,'int32'),1),shape);
    }
    case 'op_statistics':
      if(l.stat==='l1')return tf.sum(tf.abs(x),axis,true);
      if(l.stat==='l2')return tf.sqrt(sumSquares(x,axis));
      const variance=tf.moments(x,axis,true).variance;
      return l.stat==='variance'?variance:tf.sqrt(variance);
    case 'op_norm':{
      if(l.norm==='standardize'){
        const {mean,variance}=tf.moments(x,axis,true);
        return tf.div(tf.sub(x,mean),tf.sqrt(tf.add(variance,1e-5)));
      }
      if(l.norm==='logsoftmax')return tf.sub(x,tf.logSumExp(x,axis,true));
      const divisor=l.norm==='l1'?tf.sum(tf.abs(x),axis,true):tf.sqrt(tf.maximum(sumSquares(x,axis),1e-12));
      return tf.div(x,tf.maximum(divisor,1e-12));
    }
    case 'op_unary':
      if(l.function==='power')return tf.pow(x,l.power);
      if(l.function==='clip')return tf.clipByValue(x,l.min,l.max);
      return ({square:tf.square,sqrt:tf.sqrt,exp:tf.exp,log:tf.log,sin:tf.sin,cos:tf.cos,abs:tf.abs,
        negate:tf.neg,reciprocal:tf.reciprocal,tanh:tf.tanh,sigmoid:tf.sigmoid,erf:tf.erf})[l.function](x);
    case 'op_similarity':{
      if(l.metric==='additive'){
        checkedSize([...shape,x.shape.at(-1)!]);
        return tf.sum(tf.tanh(tf.add(tf.expandDims(x,-2),tf.expandDims(y,-3))),-1);
      }
      const dot=(a:tf.Tensor,b:tf.Tensor)=>tf.matMul(a,b,false,true);
      if(l.metric==='cosine')return dot(norm(x),norm(y));
      const z=dot(x,y);
      if(l.metric==='scaled')return tf.mul(z,1/Math.sqrt(x.shape.at(-1)!));
      if(l.metric==='distance'){
        const lengths=tf.add(sumSquares(x,-1),tf.expandDims(tf.sum(tf.square(y),-1),-2));
        return tf.neg(tf.sqrt(tf.maximum(tf.sub(lengths,tf.mul(z,2)),1e-12)));
      }
      return z;
    }
    case 'op_pattern':{
      const [rows,cols]=shape.slice(-2);
      let seed=l.seed;
      const mask=Float32Array.from({length:rows*cols},(_,i)=>{
        const row=Math.floor(i/cols),col=i%cols;
        seed=(Math.imul(seed,1664525)+1013904223)>>>0;
        return Number(l.pattern==='causal'?col<=row:l.pattern==='block'?Math.floor(row/l.size)===Math.floor(col/l.size):
          l.pattern==='local'?Math.abs(col-row)<=l.size:row===col||seed/4294967296>=l.rate);
      });
      return tf.add(tf.zeros(shape),tf.tensor2d(mask,[rows,cols]));
    }
  }
}
