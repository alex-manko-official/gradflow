/** Channels-last image transformations and trainable positional offsets. */
import * as tf from '@tensorflow/tfjs-core';
import * as tfl from '@tensorflow/tfjs-layers';
import { EidovelError, toNumber, type Value } from './ir';
import type { AstBlock } from './interpreter';
import { isVisionLayer, visionLabels, tokenLabels, visionDefaults, visionFields, visionRanges, visionLayout,
  applyVisionLayer, type VisionLayer } from './visionLayers';
export { visionLabels, tokenLabels, windowAttentionMap, type WindowAttention, type PositionGrid, type VisionLayer } from './visionLayers';
export { patchGeometry, tokenPermutation, type PatchOptions } from './patches';

export const spatialLabels = {
  ...visionLabels,...tokenLabels,
  up2d:'UpSampling2D', resize2d:'Resize', crop2d:'Crop', pad2d:'Padding',
  transpose_conv2d:'ConvTranspose2D', depthwise_conv2d:'DepthwiseConv2D',
  grouped_conv2d:'Grouped Conv2D', dilated_conv2d:'Dilated Conv2D', learned_position:'Learned positions',
} as const;
type ResizeMode = 'nearest' | 'bilinear';
export type SpatialLayer = VisionLayer
  | {type:'up2d'; scale:number; method:ResizeMode}
  | {type:'resize2d'; height:number; width:number; method:ResizeMode}
  | {type:'crop2d'|'pad2d'; amount:number}
  | {type:'transpose_conv2d'; filters:number; kernel:number; stride:number}
  | {type:'depthwise_conv2d'; kernel:number; multiplier:number}
  | {type:'grouped_conv2d'; filters:number; kernel:number; groups:number}
  | {type:'dilated_conv2d'; filters:number; kernel:number; dilation:number}
  | {type:'learned_position'};

function check(v:unknown,msg:string):asserts v {
  if(!v)throw new EidovelError(msg);
}
export function isSpatialLayer(v:unknown):v is SpatialLayer {
  return typeof v==='object' && v!==null && 'type' in v && typeof v.type==='string' && Object.hasOwn(spatialLabels,v.type);
}

export const spatialFieldOptions: Partial<Record<SpatialLayer['type'],Record<string,string[]>>> = {
  ...visionFields, up2d:{METHOD:['nearest','bilinear']}, resize2d:{METHOD:['nearest','bilinear']},
};
export const spatialDefaults: Record<SpatialLayer['type'], Record<string,number>> = {
  ...visionDefaults,
  up2d:{SCALE:2},resize2d:{HEIGHT:16,WIDTH:16},crop2d:{AMOUNT:1},pad2d:{AMOUNT:1},
  transpose_conv2d:{FILTERS:4,KERNEL:2,STRIDE:2},depthwise_conv2d:{KERNEL:3,MULTIPLIER:1},
  grouped_conv2d:{FILTERS:8,KERNEL:3,GROUPS:2},dilated_conv2d:{FILTERS:8,KERNEL:3,DILATION:2},learned_position:{},
};

export function parseSpatialLayer(raw:unknown):SpatialLayer {
  check(isSpatialLayer(raw),'Unknown spatial transformation.');
  const spec:Record<string,unknown>={type:raw.type};
  for(const k of Object.keys(spatialDefaults[raw.type])){
    const key=k.toLowerCase(), n=(raw as Record<string,unknown>)[key];
    const max=k==='FILTERS'?4096:k==='WIDTH'||k==='HEIGHT'||k==='AMOUNT'?512:k==='GROUPS'?128:32;
    const [low,high]=visionRanges[k]??[1,max];
    check(typeof n==='number'&&Number.isInteger(n)&&n>=low&&n<=high,spatialLabels[raw.type]+' needs '+key+' between '+low+' and '+high+'.');
    spec[key]=n;
  }
  for(const [name,choices] of Object.entries(spatialFieldOptions[raw.type]??{})){
    const key=name.toLowerCase(),value=(raw as Record<string,unknown>)[key];
    check(typeof value==='string'&&choices.includes(value),'Choose a valid '+key+' for '+spatialLabels[raw.type]+'.');
    spec[key]=value;
  }
  check(Object.keys(spec).length===Object.keys(raw).length&&Object.keys(spec).every(k=>Object.hasOwn(raw,k)),'Unexpected spatial settings.');
  return spec as SpatialLayer;
}

export function spatialValue(block:AstBlock,input:(key:string,fallback?:Value)=>Value):SpatialLayer{
  const type=block.type.slice('eidovel_'.length) as SpatialLayer['type'];
  const spec:Record<string,unknown>={type};
  for(const [k,v] of Object.entries(spatialDefaults[type]))spec[k.toLowerCase()]=toNumber(input(k,v),block.id);
  for(const [name,choices] of Object.entries(spatialFieldOptions[type]??{}))spec[name.toLowerCase()]=block.fields?.[name]??choices[0];
  return parseSpatialLayer(spec);
}

export function spatialLayout(l:SpatialLayer,inputs:number[][]) {
  check(inputs.length===1,spatialLabels[l.type]+' expects one input.');
  if(isVisionLayer(l))return visionLayout(l,inputs[0]);
  const shape=inputs[0].slice();
  const weights:{name:string;shape:number[]}[]=[];
  const add=(name:string,...shape:number[])=>weights.push({name,shape});
  let cost=0;
  if(l.type==='learned_position'){
    check(shape.length===2,'Learned positions expect [steps, features]. Add an embedding first.');
    add('positions',...shape);
  }else{
    check(shape.length===3,spatialLabels[l.type]+' expects [height, width, channels].');
    const [h,w,c]=shape;
    switch(l.type){
      case 'up2d': shape[0]*=l.scale;shape[1]*=l.scale; break;
      case 'resize2d': shape[0]=l.height;shape[1]=l.width;break;
      case 'crop2d':case 'pad2d':{
        const change=(l.type==='crop2d'?-2:2)*l.amount;
        shape[0]+=change;shape[1]+=change;
        check(shape[0]>0&&shape[1]>0,'Crop removes every pixel. Reduce the border width.');break;
      }
      case 'transpose_conv2d':
        shape[0]*=l.stride;shape[1]*=l.stride;shape[2]=l.filters;
        add('kernel',l.kernel,l.kernel,l.filters,c);add('bias',l.filters);break;
      case 'depthwise_conv2d':
        shape[2]=c*l.multiplier;
        add('depthwise_kernel',l.kernel,l.kernel,c,l.multiplier);add('bias',shape[2]);break;
      case 'grouped_conv2d':
        check(c%l.groups===0 && l.filters%l.groups===0,'The number of groups must divide the input and output channel counts.');
        shape[2]=l.filters;
        add('kernel',l.kernel,l.kernel,c/l.groups,l.filters);add('bias',l.filters);break;
      case 'dilated_conv2d':{
        const side=(l.kernel-1)*l.dilation+1;
        check(side*side*c*l.filters<=4_194_304,'Reduce kernel size, dilation or channel count.');
        shape[2]=l.filters;
        add('kernel',l.kernel,l.kernel,c,l.filters);add('bias',l.filters);
        cost=h*w*c*l.filters*side*side;break;
      }
    }
    if(l.type==='resize2d')check(h*l.width*c<=1_000_000 && w*l.height*c<=1_000_000,'Resize the image in smaller steps.');
  }
  const product=(s:number[])=>s.reduce((a,b)=>a*b,1);
  const params=weights.reduce((a,w)=>a+product(w.shape),0);
  check(product(shape)<=1_000_000 && params<=5_000_000,'Reduce spatial dimensions or filter count.');
  if(!cost && 'kernel' in l)cost=product(weights[0].shape)*inputs[0][0]*inputs[0][1];
  check(cost<=200_000_000,'Reduce convolution cost per sample.');
  return {shape,weights,params,cost};
}

// Separable resize keeps a gradient path for rectangular images on CPU and WebGL.
function resizeAxis(x:tf.Tensor,axis:1|2,size:number,method:ResizeMode){
  const scale=x.shape[axis]!/size;
  const mapped=Array.from({length:size},(_,i)=>Math.min(x.shape[axis]!-1,Math.max(0,(i+0.5)*scale-0.5)));
  const at=(indices:number[])=>tf.gather(x,tf.tensor1d(indices,'int32'),axis);
  if(method==='nearest')return at(mapped.map(Math.round));
  const a=at(mapped.map(Math.floor)),b=at(mapped.map(Math.ceil));
  const mix=tf.tensor(mapped.map(v=>v-Math.floor(v)),axis===1?[1,size,1,1]:[1,1,size,1]);
  return tf.add(a,tf.mul(tf.sub(b,a),mix));
}

class Spatial extends tfl.layers.Layer {
  static className='EidovelSpatial';
  constructor(private spec:SpatialLayer){super({});}
  private layout(raw:tfl.Shape|tfl.Shape[]){
    const s=(Array.isArray(raw[0])?raw[0]:raw) as tfl.Shape;
    return {...spatialLayout(this.spec,[s.slice(1) as number[]]), batch:s[0]};
  }
  override computeOutputShape(raw:tfl.Shape|tfl.Shape[]):tfl.Shape{
    const {shape,batch}=this.layout(raw);return [batch,...shape];
  }
  override build(raw:tfl.Shape|tfl.Shape[]){
    for(const w of this.layout(raw).weights){
      const init=(w.name==='bias'||w.name.endsWith('_bias'))?tfl.initializers.zeros():
        ['positions','tokens','mask_token'].includes(w.name)&&isVisionLayer(this.spec)?
          tfl.initializers.randomNormal({mean:0,stddev:0.02}):tfl.initializers.glorotUniform({});
      this.addWeight(w.name,w.shape,'float32',init);
    }
    this.built=true;
  }
  override call(inputs:tf.Tensor|tf.Tensor[]):tf.Tensor{
    const x=(Array.isArray(inputs)?inputs[0]:inputs) as tf.Tensor4D, l=this.spec;
    return tf.tidy(()=>{
      if(isVisionLayer(l))return applyVisionLayer(x,l,this.weights.map(w=>w.read()));
      if(l.type==='learned_position')return tf.add(x,this.weights[0].read());
      const [n,h,w,c]=x.shape;
      if(l.type==='up2d'||l.type==='resize2d'){
        const [a,b]=spatialLayout(l,[[h,w,c]]).shape;
        return resizeAxis(resizeAxis(x,1,a,l.method),2,b,l.method);
      }
      if(l.type==='pad2d')return tf.pad(x,[[0,0],[l.amount,l.amount],[l.amount,l.amount],[0,0]]);
      if(l.type==='crop2d')return tf.slice(x,[0,l.amount,l.amount,0],[n,h-2*l.amount,w-2*l.amount,c]);
      const kernel=this.weights[0].read() as tf.Tensor4D,bias=this.weights[1].read();
      if(l.type==='grouped_conv2d'){
        const filters=tf.split(kernel,l.groups,3);
        const parts=tf.split(x,l.groups,3).map((z,i)=>tf.conv2d(z as tf.Tensor4D,filters[i] as tf.Tensor4D,1,'same'));
        return tf.add(tf.concat(parts,3),bias);
      }
      if(l.type==='dilated_conv2d'){
        // Spacing the taps explicitly also supports backpropagation without a dilated gradient kernel.
        const k=l.kernel,d=l.dilation,side=(k-1)*d+1;
        // Gather a single zero tap at gaps. Even a 1×1 kernel with a high
        // dilation stays within the checked side × side allocation.
        const taps=tf.pad(tf.reshape(kernel,[k*k,c,l.filters]),[[0,1],[0,0],[0,0]]);
        const indices=Int32Array.from({length:side*side},(_,i)=>{
          const y=Math.floor(i/side),x=i%side;
          return x%d||y%d?k*k:(y*k+x)/d;
        });
        const filter=tf.reshape(tf.gather(taps,tf.tensor1d(indices,'int32')),[side,side,c,l.filters]) as tf.Tensor4D;
        return tf.add(tf.conv2d(x,filter,1,'same'),bias);
      }
      throw new EidovelError('Use a supported image operation.');
    });
  }
}

export function createSpatialLayer(l:SpatialLayer):tfl.layers.Layer{
  if(l.type==='transpose_conv2d')return tfl.layers.conv2dTranspose({filters:l.filters,kernelSize:l.kernel,strides:l.stride,padding:'same'});
  if(l.type==='depthwise_conv2d')return tfl.layers.depthwiseConv2d({kernelSize:l.kernel,depthMultiplier:l.multiplier,padding:'same'});
  return new Spatial(l);
}

export function spatialPython(block:AstBlock,expr:(b:AstBlock|null)=>string){
  const type=block.type.slice('eidovel_'.length) as SpatialLayer['type'];
  const args=Object.entries(spatialDefaults[type]).map(([key,fallback])=>{
    const slot=block.inputs?.[key] as {block?:AstBlock;shadow?:AstBlock};
    const v=slot?.block??slot?.shadow;
    return key.toLowerCase()+'='+(v?expr(v):fallback);
  });
  for(const [key,options] of Object.entries(spatialFieldOptions[type]??{}))
    args.push((key==='METHOD'?'mode':key.toLowerCase())+'='+JSON.stringify(block.fields?.[key]??options[0]));
  return 'gf.'+type+'('+args.join(', ')+')';
}
