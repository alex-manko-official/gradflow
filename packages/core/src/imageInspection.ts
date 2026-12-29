/** Pure geometry for image probes. A box marks an input patch or the
 * normalized position of a feature cell, not a CNN receptive field. */
import { connections } from './nativeNetwork';
import { patchGeometry, tokenPermutation } from './patches';
import type { ModelProbe } from './probe';
import type { Model, Tensor } from './ir';
import type { ModelWeight } from './engine';
import type { WindowAttention } from './visionLayers';
import { weightLinks } from './components';

type Box={x:number;y:number;width:number;height:number};
const range=(n:number)=>Array.from({length:n},(_,i)=>i);
export interface ImageGrid {
  rows:number;
  cols:number;
  boxes:Box[];
  /** A negative index marks a special token outside the image. */
  cells:number[];
  tokens:number[];
  exact:boolean;
  ancestors:number[];
}

function ancestorsOf(model:Model,index:number,input:number){
  const graph=connections(model), reachable=new Set<number>([-input-1]);
  const seen=new Set<number>();
  const visit=(i:number)=>{
    if(reachable.has(i))return true;
    if(i<0||seen.has(i))return false;
    seen.add(i);
    let hit=false;
    for(const n of graph.parents[i])if(visit(n))hit=true;
    if(hit)reachable.add(i);
    return hit;
  };
  if(!visit(index))return [];
  return [...reachable].filter(i=>i>=0).sort((a,b)=>a-b);
}

export function imageGrid(model:Model,probe:ModelProbe,index:number,input=0):ImageGrid|undefined{
  const image=probe.inputs[input];
  if(image?.shape.length!==4||!probe.layers[index])return;
  const [,height,width]=image.shape, graph=connections(model);
  const ancestors=ancestorsOf(model,index,input);
  if(!ancestors.length)return;
  const node=probe.layers[index], spec=model.layers[index];
  const channels=node.activation.shape.length===4&&!node.attention;
  const count=node.attention?.shape[3]??(channels?node.activation.shape[1]*node.activation.shape[2]:node.activation.shape[1]);
  const source=(id:number)=>id<0?probe.inputs[-id-1]:probe.layers[id].activation;
  let rows=0,cols=0,prefix=0,exact=false,boxes:Box[]|undefined;
  let cells:number[]|undefined;
  for(const i of ancestors){
    const l=model.layers[i],parents=graph.parents[i],before=source(parents[0]).shape;
    const after=probe.layers[i].activation.shape;
    if(l.type==='patchify'){
      const [,h,w]=before;
      const g=patchGeometry(h,w,l);
      rows=g.rows;cols=g.cols;
      exact=parents[0]===-input-1;
      const row=(n:number)=>Math.floor(n*height/h),col=(n:number)=>Math.floor(n*width/w);
      boxes=range(g.patches).map(t=>{
        const y=row(g.top(t)),x=col(g.left(t));
        return {x,y,width:Math.max(1,Math.min(width,col(g.left(t)+l.pw))-x),
          height:Math.max(1,Math.min(height,row(g.top(t)+l.ph))-y)};
      });
      cells=range(g.patches);prefix=0;
    }else if(l.type==='grid_to_tokens'||l.type==='patch_merge'){
      rows=l.type==='grid_to_tokens'?before[1]:after[1];
      cols=l.type==='grid_to_tokens'?before[2]:after[2];
      exact=l.type==='patch_merge'&&parents[0]===-input-1;
      cells=range(rows*cols);prefix=0;boxes=undefined;
    }else if(l.type==='reshape'&&after.length===6&&before.length===4&&after[1]*after[2]===before[1]&&after[3]*after[4]===before[2]){
      // Explicit Split → Permute → Merge, as in ViT from scratch.
      rows=after[1];cols=after[3];cells=range(rows*cols);prefix=0;boxes=undefined;
    }else if(l.type==='op_permute'&&before.length===6&&l.order.join()==='0,2,1,3,4'&&rows===after[1]&&cols===after[2]){
      exact=graph.parents[parents[0]]?.[0]===-input-1;
    }else if(l.type==='learned_position_2d'||l.type==='rope_2d'||l.type==='sinusoidal_2d'||l.type==='relative_bias'){
      if(l.rows!==rows||l.cols!==cols){boxes=undefined;exact=false;}
      rows=l.rows;cols=l.cols;prefix=l.prefix;
      cells=[...Array(prefix).fill(-1),...range(rows*cols)];
    }else if(cells&&l.type==='cls_token'){
      cells.unshift(-1);prefix++;
    }else if(cells&&l.type==='learnable_tokens'){
      const p=l.index<0?cells.length+1+l.index:l.index;
      cells.splice(p,0,...Array(l.count).fill(-1));
    }else if(cells&&l.type==='remove_tokens'){
      cells.splice(l.index,l.count);
    }else if(cells&&l.type==='op_gather'&&l.axis===0&&before.length===3&&before[1]===cells.length){
      const ids=source(parents[1]).data;
      cells=Array.from(ids,k=>cells![k]??-1);
    }else if(cells&&(l.type==='visible_tokens'||l.type==='shuffle_tokens'||l.type==='restore_order')){
      const perm=tokenPermutation(cells.length,1,1,l.seed);
      const ids=l.type==='restore_order'?perm.restore:perm.shuffle;
      cells=Array.from(ids.slice(0,after[1]),k=>cells![k]);
    }else if(cells&&l.type==='restore_tokens'){
      cells=range(l.count);
    }else if(cells&&l.type==='merge'&&l.op==='concat'&&(l.axis===0||l.axis===-2)&&after.length===3){
      const first=model.layers[parents[0]];
      if(first?.type==='op_parameter')cells=[...Array(before[1]).fill(-1),...cells];
    }
  }
  if(channels&&spec.type!=='window_partition'&&spec.type!=='patchify'&&spec.type!=='op_split_heads'
    &&(node.windowAttention||!cells||node.activation.shape[1]===rows&&node.activation.shape[2]===cols)){
    const [,r,c]=node.activation.shape;
    if(rows!==r||cols!==c){boxes=undefined;exact=false;}
    rows=r;cols=c;prefix=0;cells=range(rows*cols);
  }
  if(!rows||!cols||!cells||rows*cols>65536)return;
  if(count!==cells.length&&!node.windowAttention&&node.attention)return;
  if(!boxes){
    const row=(n:number)=>Math.floor(n*height/rows),col=(n:number)=>Math.floor(n*width/cols);
    boxes=range(rows*cols).map(i=>{
      const r=Math.floor(i/cols),c=i%cols;
      return {x:col(c),y:row(r),width:Math.max(1,col(c+1)-col(c)),height:Math.max(1,row(r+1)-row(r))};
    });
  }
  const tokens=Array(rows*cols).fill(-1);
  cells.forEach((v,i)=>{if(v>=0&&v<tokens.length)tokens[v]=i;});
  return {rows,cols,boxes,cells,tokens,exact,ancestors};
}

function windowIndex(spec:WindowAttention,grid:ImageGrid,row:number){
  const {ph,pw,shift}=spec,{rows,cols}=grid;
  const dy=rows===ph?0:shift,dx=cols===pw?0:shift;
  const y=(Math.floor(row/cols)+rows-dy)%rows,x=(row%cols+cols-dx)%cols;
  const top=Math.floor(y/ph)*ph,left=Math.floor(x/pw)*pw;
  const window=(top/ph)*(cols/pw)+left/pw, query=(y%ph)*pw+x%pw;
  const token=(k:number)=>((top+Math.floor(k/pw)+dy)%rows)*cols+(left+k%pw+dx)%cols;
  return {window,query,token};
}

/** Access a single local matrix or stream a single row onto the full token
 * domain. Never allocate a full global matrix for window attention. */
export function attentionSlice(model:Model,probe:ModelProbe,index:number,grid:ImageGrid,head:number,row:number){
  const layer=probe.layers[index],spec=model.layers[index],matrix=layer.windowAttention??layer.attention;
  if(!matrix)return;
  const [,heads,queries,keys]=matrix.shape;
  if(head>=heads||row>=grid.cells.length||row<0)return;
  const local=spec.type==='window_attention'?windowIndex(spec,grid,row):undefined;
  const query=local?.query??row,window=local?.window??0;
  if(query>=queries||window>=matrix.shape[0])return;
  const base=(window*heads+head)*keys*queries;
  const data=matrix.data.subarray(base,base+keys*queries);
  const token=local?.token??((k:number)=>k);
  return {heads,queries,keys,query,window,token,data,row:data.subarray(keys*query,keys*(query+1))};
}

export function attentionOverlay(model:Model,probe:ModelProbe,index:number,grid:ImageGrid,head:number,row:number){
  const line=attentionSlice(model,probe,index,grid,head,row);
  const out=new Float32Array(grid.cells.length);
  if(line)line.row.forEach((v,k)=>out[line.token(k)]=v);
  return out;
}

/** Approximate rollout: mean over heads, equal residual, then normalize each
 * query row. Only multiply compatible ancestor distributions. */
export function attentionRollout(model:Model,probe:ModelProbe,grid:ImageGrid,row:number){
  const n=grid.cells.length;
  let values=new Float32Array(n);values[row]=1;
  let steps=0;
  for(let i=grid.ancestors.length-1;i>=0;i--){
    const index=grid.ancestors[i],node=probe.layers[index],a=node.windowAttention??node.attention;
    if(!a)continue;
    if(node.windowAttention){
      if(node.activation.shape[1]!==grid.rows||node.activation.shape[2]!==grid.cols||n!==grid.rows*grid.cols)break;
    }else if(a.shape[2]!==n||a.shape[3]!==n)break;
    const next=new Float32Array(n),heads=a.shape[1];
    for(let q=0;q<n;q++){
      if(!values[q])continue;
      let total=1;
      for(let h=0;h<heads;h++){
        const line=attentionSlice(model,probe,index,grid,h,q);
        if(!line)continue;
        for(const score of line.row)total+=score/heads;
      }
      const scale=values[q]/total;
      next[q]+=scale;
      for(let h=0;h<heads;h++){
        const line=attentionSlice(model,probe,index,grid,h,q);
        if(!line)continue;
        line.row.forEach((p,k)=>{next[line.token(k)]+=p*scale/heads;});
      }
    }
    values=next;steps++;
  }
  return {values,steps};
}

export type PatchEdit='hide'|'replace'|'shuffle'|'brightness'|'noise';
export function previewPatch(image:Tensor,grid:ImageGrid,cell:number,action:PatchEdit,other:number,amount:number,seed:number){
  const [,,width,channels]=image.shape;
  const data=Float32Array.from(image.data);
  const source=action==='shuffle'?tokenPermutation(grid.boxes.length,1,1,seed).shuffle:undefined;
  for(const id of source?range(grid.boxes.length):[cell]){
    const box=grid.boxes[id],from=grid.boxes[source?.[id]??other]??box;
    for(let y=0;y<box.height;y++)for(let x=0;x<box.width;x++){
      const target=((box.y+y)*width+box.x+x)*channels;
      const sy=from.y+Math.floor(y*from.height/box.height),sx=from.x+Math.floor(x*from.width/box.width);
      for(let c=0;c<channels;c++){
        const pos=target+c;
        seed=(Math.imul(seed,1664525)+1013904223)>>>0;
        data[pos]=action==='hide'?0:action==='replace'||action==='shuffle'?image.data[(sy*width+sx)*channels+c]:
          Math.max(0,Math.min(1,data[pos]+amount*(action==='noise'?seed/2147483648-1:1)));
      }
    }
  }
  return {...image,data,dtype:'float32' as const};
}

/** Silence one value projection in an isolated frame, including its bias. */
export function muteHead(model:Model,weights:ModelWeight[],layer:number,head:number,heads:number){
  const owner=weightLinks(model)?.[layer]??layer;
  return weights.map(w=>{
    if(w.layer!==owner||!['value_kernel','value_bias'].includes(w.name.split('/').at(-1)!))return w;
    const width=w.shape.at(-1)!;
    return {...w,values:w.values.map((v,i)=>Math.floor(i%width*heads/width)===head?0:v)};
  });
}
