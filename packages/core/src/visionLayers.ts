/** Channels last, row-major patches, sample shapes without the batch axis. */
import * as tf from '@tensorflow/tfjs-core';
import { GradflowError } from './ir';
import { checkedSize } from './tensor';
import { patchGeometry, tokenPermutation, type PatchOptions, type PatchSize } from './patches';

export const visionLabels = {
  patchify:'Patchify', unpatchify:'Unpatchify', grid_to_tokens:'Grid to tokens', tokens_to_grid:'Tokens to grid',
  window_partition:'Window partition', window_reverse:'Window reverse', shift_windows:'Shift windows',
  window_attention:'Window attention', patch_merge:'Patch merging', patch_expand:'Patch expanding',
} as const;
export const tokenLabels = {
  cls_token:'CLS token', learnable_tokens:'Insert learned tokens', select_token:'Select token',
  remove_tokens:'Remove tokens', pool_tokens:'Pool tokens', mask_tokens:'Mask tokens', visible_tokens:'Visible tokens',
  restore_tokens:'Restore with mask tokens', shuffle_tokens:'Shuffle tokens', restore_order:'Restore order',
  learned_position_2d:'Learned positions 2D', sinusoidal_2d:'Sinusoidal positions 2D',
  rope:'RoPE', rope_2d:'RoPE 2D', relative_bias:'Relative position bias',
} as const;

export type WindowAttention = PatchSize & {type:'window_attention';heads:number;shift:number}
export type PositionGrid = {rows:number;cols:number;prefix:number}
export type VisionLayer =
  | {type:'patchify';layout:'flat'|'pixels'} & PatchOptions
  | {type:'unpatchify';height:number;width:number;combine:'mean'|'sum'} & PatchOptions
  | {type:'grid_to_tokens'} | {type:'cls_token'} | {type:'rope'}
  | {type:'tokens_to_grid';rows:number;cols:number}
  | {type:'window_partition'} & PatchSize | {type:'patch_merge'} & PatchSize | {type:'patch_expand'} & PatchSize
  | {type:'window_reverse';height:number;width:number} & PatchSize
  | {type:'shift_windows';dx:number;dy:number}
  | WindowAttention
  | {type:'learnable_tokens'|'remove_tokens';count:number;index:number}
  | {type:'select_token';index:number}
  | {type:'pool_tokens';pool:'mean'|'max'|'sum'|'attention'}
  | {type:'visible_tokens'|'mask_tokens';keep:number;seed:number}
  | {type:'restore_tokens';count:number;seed:number}
  | {type:'shuffle_tokens'|'restore_order';seed:number}
  | {type:'learned_position_2d'} & PositionGrid | {type:'sinusoidal_2d'} & PositionGrid
  | {type:'rope_2d'} & PositionGrid | {type:'relative_bias'} & PositionGrid;

export function isVisionLayer(x:{type:string}):x is VisionLayer{
  return Object.hasOwn(visionLabels,x.type)||Object.hasOwn(tokenLabels,x.type);
}
const patch={PH:2,PW:2}, grid={ROWS:4,COLS:4}, positions={...grid,PREFIX:0};
export const visionDefaults:Record<VisionLayer['type'],Record<string,number>>={
  patchify:{...patch,SY:0,SX:0}, unpatchify:{...patch,SY:0,SX:0,HEIGHT:8,WIDTH:8},
  grid_to_tokens:{}, tokens_to_grid:grid, window_partition:patch, window_reverse:{...patch,HEIGHT:4,WIDTH:4},
  shift_windows:{DY:1,DX:1},window_attention:{...patch,HEADS:2,SHIFT:0},patch_merge:patch,patch_expand:patch,
  cls_token:{},learnable_tokens:{COUNT:1,INDEX:0},select_token:{INDEX:0},remove_tokens:{COUNT:1,INDEX:0},
  pool_tokens:{},mask_tokens:{KEEP:4,SEED:42},visible_tokens:{KEEP:4,SEED:42},restore_tokens:{COUNT:16,SEED:42},
  shuffle_tokens:{SEED:42},restore_order:{SEED:42},learned_position_2d:positions,sinusoidal_2d:positions,
  rope:{},rope_2d:positions,relative_bias:positions,
};
const patchFields={EDGE:['strict','crop','pad'],ORDER:['rows','columns']};
export const visionFields:Partial<Record<VisionLayer['type'],Record<string,string[]>>>={
  patchify:{...patchFields,LAYOUT:['flat','pixels']}, unpatchify:{...patchFields,COMBINE:['mean','sum']},
  pool_tokens:{POOL:['mean','max','sum','attention']},
};
export const visionRanges:Record<string,[number,number]>={
  PH:[1,512],PW:[1,512],SY:[0,512],SX:[0,512],ROWS:[1,1024],COLS:[1,1024],PREFIX:[0,65535],
  HEADS:[1,128],SHIFT:[0,511],DY:[-65536,65536],DX:[-65536,65536],
  COUNT:[1,65536],KEEP:[1,65536],INDEX:[-65536,65536],SEED:[0,2147483647],
};
function check(ok:unknown,message:string):asserts ok {
  if(!ok)throw new GradflowError(message);
}
function insertion(index:number,total:number,insert=false){
  const n=total+Number(insert);
  const position=index<0?index+n:index;
  check(position>=0&&position<n,'Token index is outside the sequence. Start at 0 or count back from −1.');
  return position;
}
function offsets(rows:number,cols:number,prefix=0){return (rows*2-1)*(cols*2-1)+(prefix?3:0);}
function assertGrid(h:number,w:number,size:PatchSize){
  check(h%size.ph===0&&w%size.pw===0,'Window dimensions must divide the grid. Pad the input or choose a smaller window.');
}

/** Used for static checks, model loading, training and the weight inspector. */
export function visionLayout(l:VisionLayer,a:number[]){
  const [h,w,c]=a;
  const tokens=()=>check(a.length===2,'Use [tokens, features]. Connect a patch embedding or a sequence first.');
  const image=()=>check(a.length===3,'Use [height, width, channels]. Add Tokens to grid to restore the spatial layout.');
  let shape=a.slice(),cost=0;
  const weights:{name:string;shape:number[]}[]=[];
  const weight=(name:string,...dims:number[])=>weights.push({name,shape:dims});
  check(checkedSize(a)<=1_000_000,'Reduce the dimensions of the input.');
  switch(l.type){
    case 'patchify':{
      image();
      const p=patchGeometry(h,w,l);
      shape=l.layout==='flat'?[p.patches,p.area*c]:[p.patches,l.ph,l.pw,c];
      break;
    }
    case 'unpatchify':{
      const p=patchGeometry(l.height,l.width,l);
      const features=a.length===2?w/p.area:a[3];
      check(h===p.patches&&(a.length===2&&Number.isInteger(features)||a.length===4&&w===l.ph&&c===l.pw),
        'Expected '+p.patches+' patches containing '+p.area+' pixels each. Remove special tokens and project to patch pixels first.');
      shape=[l.height,l.width,features];break;
    }
    case 'grid_to_tokens':image();shape=[h*w,c];break;
    case 'tokens_to_grid':
      tokens();check(h===l.rows*l.cols,'Rows × columns must match the token count. Remove any prefix tokens first.');
      shape=[l.rows,l.cols,w];break;
    case 'shift_windows':image();break;
    case 'patch_merge':case 'window_partition':case 'window_attention':{
      image();assertGrid(h,w,l);
      const n=h*w, area=l.ph*l.pw;
      if(l.type==='patch_merge')shape=[h/l.ph,w/l.pw,c*area];
      else if(l.type==='window_partition')shape=[n/area,area,c];
      else{
        check(c%l.heads===0,'Use a head count that divides the number of channels.');
        check(l.shift<Math.min(l.ph,l.pw),'Window shift must be smaller than the window sides.');
        check(n*area*l.heads<=1_000_000,'Window attention needs too many scores. Use smaller windows or fewer heads.');
        for(const name of ['query','key','value','output']){
          weight(name+'_kernel',c,c);weight(name+'_bias',c);
        }
        weight('relative_bias',offsets(l.ph,l.pw),l.heads);
        cost=n*c*(4*c+2*area);
        check(cost<=200_000_000,'Use fewer channels or smaller windows.');
      }
      break;
    }
    case 'patch_expand':
      image();check(c%(l.ph*l.pw)===0,'Use a channel count divisible by the expansion area.');
      shape=[h*l.ph,w*l.pw,c/(l.ph*l.pw)];break;
    case 'window_reverse':
      check(a.length===3&&h*w===l.height*l.width&&w===l.ph*l.pw,
        'Use [windows, window area, channels] with the same window and grid dimensions as Window partition.');
      assertGrid(l.height,l.width,l);shape=[l.height,l.width,c];break;
    case 'cls_token':case 'learnable_tokens':{
      tokens();const count=l.type==='cls_token'?1:l.count;
      if(l.type==='learnable_tokens')insertion(l.index,h,true);
      weight('tokens',count,w);shape=[h+count,w];break;
    }
    case 'select_token':
      tokens();insertion(l.index,h);shape=[w];break;
    case 'remove_tokens':
      tokens();check(l.count<h&&insertion(l.index,h)+l.count<=h,'Remove a valid range and keep at least one token.');
      shape=[h-l.count,w];break;
    case 'pool_tokens':
      tokens();shape=[w];if(l.pool==='attention')weight('query',w,1);break;
    case 'mask_tokens':case 'visible_tokens':
      tokens();check(l.keep<h,'Keep at least one token and hide at least one token.');
      if(l.type==='visible_tokens')shape=[l.keep,w];break;
    case 'restore_tokens':
      tokens();check(l.count>h,'Set the original token count above the number of visible tokens.');
      shape=[l.count,w];weight('mask_token',1,w);break;
    case 'shuffle_tokens':case 'restore_order':tokens();break;
    case 'rope':
      tokens(); check(w%2===0,'RoPE needs an even feature width.');break;
    case 'learned_position_2d':case 'sinusoidal_2d':case 'rope_2d':
      tokens();check(h===l.rows*l.cols+l.prefix,'Match tokens to rows × columns plus the prefix (1 for CLS).');
      if(l.type==='learned_position_2d')weight('positions',h,w);
      else check(w%4===0,'Divide features into even pairs for both axes. Choose a multiple of 4.');
      break;
    case 'relative_bias':{
      const n=l.rows*l.cols+l.prefix;
      check((a.length===2||a.length===3)&&a.at(-2)===n&&a.at(-1)===n,'Connect square attention scores with optional heads, before Softmax. Match grid and prefix to their size.');
      weight('relative_bias',offsets(l.rows,l.cols,l.prefix),a.length===3?h:1);break;
    }
  }
  const params=weights.reduce((sum,w)=>sum+checkedSize(w.shape),0);
  check(checkedSize(shape)<=1_000_000&&params<=5_000_000,'Reduce the number of tokens, channels or heads.');
  return {shape,weights,params,cost};
}

/** A pair of exact, differentiable inverses. No gather on the common path. */
function partition(x:tf.Tensor,ph:number,pw:number){
  const [b,h,w,c]=x.shape,rows=h/ph,cols=w/pw;
  const data=tf.reshape(x,[b*rows,ph,cols,pw*c]);
  return tf.reshape(tf.transpose(data,[0,2,1,3]),[b*rows*cols,ph*pw,c]);
}
function reverse(x:tf.Tensor,ph:number,pw:number,h:number,w:number){
  const rows=h/ph,cols=w/pw;
  const data=tf.reshape(x,[-1,cols,ph,x.shape.at(-1)!*pw]);
  return tf.reshape(tf.transpose(data,[0,2,1,3]),[-1,h,w,x.shape.at(-1)!]);
}
function shift(x:tf.Tensor,dy:number,dx:number){
  for(const [axis,distance] of [[1,dy],[2,dx]]){
    const len=x.shape[axis]!, n=((distance%len)+len)%len;
    if(n===0)continue;
    const [a,b]=tf.split(x,[len-n,n],axis);
    x=tf.concat([b,a],axis);
  }
  return x;
}
function patchLayer(x:tf.Tensor,l:Extract<VisionLayer,{type:'patchify'|'unpatchify'}>,out:number[]){
  const split=l.type==='patchify';
  const [batch,h,w,c]=split?x.shape:out;
  const {ph,pw}=l;
  const p=patchGeometry(h,w,l);
  if(p.sy===ph&&p.sx===pw&&l.order==='rows'&&h%ph===0&&w%pw===0){
    return split?tf.reshape(partition(x,ph,pw),out):reverse(tf.reshape(x,[-1,p.area,c]),ph,pw,h,w);
  }
  // h*w is the sentinel that receives padded pixels. It is dropped after folding.
  const length=p.patches*p.area;
  const indices=Int32Array.from({length},(_,i)=>p.pixel(Math.floor(i/p.area),i%p.area));
  const ids=tf.tensor1d(indices,'int32');
  if(split){
    const flat=tf.pad(tf.reshape(x,[batch,h*w,c]),[[0,0],[0,1],[0,0]]);
    return tf.reshape(tf.gather(flat,ids,1),out);
  }
  const pixels=tf.transpose(tf.reshape(x,[batch,length,c]),[1,0,2]);
  const sums=tf.unsortedSegmentSum(pixels,ids,h*w+1);
  const merged=tf.transpose(tf.slice(sums,[0,0,0],[h*w,batch,c]),[1,0,2]);
  if(l.combine==='sum')return tf.reshape(merged,out);
  const counts=new Float32Array(h*w+1);
  for(const pixel of indices)counts[pixel]++;
  return tf.reshape(tf.div(merged,tf.maximum(1,tf.tensor(counts.subarray(0,h*w),[1,h*w,1]))),out);
}

/** Relative offsets for regular tokens. Prefix interactions have their own
 * (prefix→patch, patch→prefix, prefix→prefix) entries, outside the grid. */
function relativeBias(rows:number,cols:number,prefix:number,table:tf.Tensor){
  const n=rows*cols+prefix,k=(rows*2-1)*(cols*2-1);
  const ids=Int32Array.from({length:n*n},(_,i)=>{
    const from=Math.floor(i/n)-prefix,to=i%n-prefix;
    if(from<0)return to<0?k+2:k;
    if(to<0)return k+1;
    const dy=Math.floor(from/cols)-Math.floor(to/cols),dx=from%cols-to%cols;
    return (dy+rows-1)*(cols*2-1)+(dx+cols-1);
  });
  const result=tf.gather(table,tf.tensor1d(ids,'int32'));
  return tf.reshape(tf.transpose(result,[1,0]),[-1,n,n]);
}

function applyPositions(x:tf.Tensor,l:Extract<VisionLayer,{type:'rope_2d'|'sinusoidal_2d'|'rope'}>){
  const [batch,steps,width]=x.shape;
  const one=l.type==='rope',prefix=one?0:l.prefix,features=one?width:width/2;
  const sine=new Float32Array(steps*width/2),cosine=new Float32Array(steps*width/2);
  for(let i=0;i<steps;i++){
    const t=i-prefix;
    for(let d=0;d<width;d+=2){
      const offset=(i*width+d)/2;
      if(t<0){cosine[offset]=Number(l.type!=='sinusoidal_2d');continue;}
      const pos=one?t:d<features?Math.floor(t/l.cols):t%l.cols;
      const phase=pos/Math.pow(10000,(d%features)/features);
      sine[offset]=Math.sin(phase);cosine[offset]=Math.cos(phase);
    }
  }
  const sin=tf.tensor2d(sine,[steps,width/2]),cos=tf.tensor2d(cosine,[steps,width/2]);
  if(l.type==='sinusoidal_2d')return tf.add(x,tf.reshape(tf.stack([sin,cos],-1),[steps,width]));
  const [a,b]=tf.unstack(tf.reshape(x,[batch,steps,width/2,2]),3);
  const even=tf.sub(tf.mul(a,cos),tf.mul(b,sin)),odd=tf.add(tf.mul(a,sin),tf.mul(b,cos));
  return tf.reshape(tf.stack([even,odd],-1),x.shape);
}

/** Shift by a negative offset, excluding cyclic wraparound. We split into
 * actual windows, so there is never a full (H*W)^2 score matrix. */
function localAttention(x:tf.Tensor,l:WindowAttention,weights:tf.Tensor[],scoresOnly:boolean){
  const [b,h,w,c]=x.shape as number[];
  const {ph,pw,heads}=l,area=ph*pw,groups=h*w/area,depth=c/heads;
  const dy=h===ph?0:l.shift,dx=w===pw?0:l.shift;
  checkedSize([b,groups,heads,area,area]);
  const windows=partition(shift(x,-dy,-dx),ph,pw);
  function project(t:tf.Tensor,i:number){
    const flat=tf.matMul(tf.reshape(t,[-1,c]),weights[i]);
    return tf.add(flat,weights[i+1]);
  }
  function split(i:number){
    const v=tf.reshape(project(windows,i),[-1,area,heads,depth]);
    return tf.reshape(tf.transpose(v,[0,2,1,3]),[-1,area,depth]);
  }
  const scores=tf.mul(tf.matMul(split(0),split(2),false,true),1/Math.sqrt(depth));
  let logits=tf.add(tf.reshape(scores,[-1,heads,area,area]),relativeBias(ph,pw,0,weights[8]));
  if(dx||dy){
    const mask=new Float32Array(groups*area*area);
    for(let g=0;g<groups;g++){
      const top=Math.floor(g/(w/pw))*ph+dy, left=(g%(w/pw))*pw+dx;
      const region=(i:number)=>Number(top+Math.floor(i/pw)>=h)*2+Number(left+i%pw>=w);
      for(let q=0;q<area;q++)for(let k=0;k<area;k++){
        if(region(q)!==region(k))mask[(g*area+q)*area+k]=-1e30;
      }
    }
    const grid=tf.reshape(logits,[b,groups,heads,area*area]);
    logits=tf.reshape(tf.add(grid,tf.tensor(mask,[1,groups,1,area*area])),logits.shape);
  }
  const attention=tf.softmax(logits,-1);
  if(scoresOnly)return attention;
  const mixed=tf.matMul(tf.reshape(attention,[-1,area,area]),split(4));
  const merged=tf.transpose(tf.reshape(mixed,[-1,heads,area,depth]),[0,2,1,3]);
  const restored=reverse(tf.reshape(project(merged,6),[-1,area,c]),ph,pw,h,w);
  return shift(restored,dy,dx);
}

/** Return local attention distributions for the probe, [batch * windows, heads, area, area]. */
export function windowAttentionMap(x:tf.Tensor,l:WindowAttention,weights:tf.Tensor[]){
  return tf.tidy(()=>localAttention(x,l,weights,true));
}

function splice(x:tf.Tensor,index:number,count:number,insert?:tf.Tensor){
  const [b,n,d]=x.shape, blocks:tf.Tensor[]=[];
  if(index)blocks.push(tf.slice(x,[0,0,0],[b,index,d]));
  if(insert)blocks.push(insert);
  if(index+count<n)blocks.push(tf.slice(x,[0,index+count,0],[b,n-index-count,d]));
  return blocks.length===1?blocks[0]:tf.concat(blocks,1);
}

export function applyVisionLayer(x:tf.Tensor,l:VisionLayer,weights:tf.Tensor[]):tf.Tensor {
  const shape=visionLayout(l,x.shape.slice(1)).shape;
  const [b,h,w,c]=x.shape, out=[b,...shape];
  checkedSize(out);
  switch(l.type){
    case 'patchify':case 'unpatchify':return patchLayer(x,l,out);
    case 'grid_to_tokens':case 'tokens_to_grid':return tf.reshape(x,out);
    case 'window_partition':case 'patch_merge':return tf.reshape(partition(x,l.ph,l.pw),out);
    case 'window_reverse':case 'patch_expand':return reverse(tf.reshape(x,[-1,l.ph*l.pw,shape[2]]),l.ph,l.pw,shape[0],shape[1]);
    case 'shift_windows':return shift(x,l.dy,l.dx);
    case 'window_attention':return localAttention(x,l,weights,false);
    case 'learned_position_2d':return tf.add(x,weights[0]);
    case 'rope':case 'rope_2d':case 'sinusoidal_2d':return applyPositions(x,l);
    case 'relative_bias':return tf.add(x,relativeBias(l.rows,l.cols,l.prefix,weights[0]));
    case 'learnable_tokens':case 'cls_token':{
      const index=l.type==='cls_token'?0:insertion(l.index,h,true);
      const tokens=tf.add(tf.zeros([b,weights[0].shape[0],w]),weights[0]);
      return splice(x,index,0,tokens);
    }
    case 'select_token':return tf.reshape(tf.slice(x,[0,insertion(l.index,h),0],[b,1,w]),out);
    case 'remove_tokens':return splice(x,insertion(l.index,h),l.count);
    case 'pool_tokens':{
      if(l.pool==='mean')return tf.mean(x,1);
      if(l.pool==='sum')return tf.sum(x,1);
      if(l.pool==='max')return tf.max(x,1);
      const scores=tf.reshape(tf.matMul(tf.reshape(x,[-1,w]),weights[0]),[b,h]);
      return tf.sum(tf.mul(x,tf.reshape(tf.softmax(scores),[b,h,1])),1);
    }
    case 'visible_tokens':case 'mask_tokens':case 'shuffle_tokens':case 'restore_order':case 'restore_tokens':{
      const n=l.type==='restore_tokens'?l.count:h,keep='keep' in l?l.keep:h;
      // The layer uses a fixed seed so permutation and inverse never depend on
      // batch order. For independent masks per sample use Patch mask IDs + Gather.
      const {mask,shuffle,restore}=tokenPermutation(n,1,keep,l.seed);
      if(l.type==='mask_tokens')return tf.mul(x,tf.sub(1,tf.tensor(mask,[1,n,1],'float32')));
      if(l.type==='restore_tokens'){
        const padding=tf.add(tf.zeros([b,n-h,w]),weights[0]);
        x=tf.concat([x,padding],1);
      }
      const ids=l.type==='visible_tokens'?shuffle.slice(0,keep):l.type==='shuffle_tokens'?shuffle:restore;
      return tf.gather(x,tf.tensor1d(ids,'int32'),1);
    }
  }
}
