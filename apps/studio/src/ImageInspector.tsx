import { useMemo, useRef, useEffect, useState } from 'react';
import { attentionSlice, attentionOverlay, attentionRollout, previewPatch, muteHead,
  previewFrame, probeModel, disposeModel, type ImageGrid, type PatchEdit, type ModelProbe,
  type ModelWeight, type Model, type Tensor } from '@gradflow/core';
import { Heat, Measure, Slider, bounds, clamp, fmt, percentage, useIndex } from './lensShared';
import './imageInspector.css';

type PictureProps = {
  title:string; image:Tensor; grid:ImageGrid; cell?:number;
  pick?:(n:number)=>void; values?:Float32Array; pixels?:boolean; lines?:boolean; peak?:number;
};

/** Rasterize the original sample at its own resolution. Draw the grid as
 * vectors so thin edges remain legible on a tiny 8×8 Digits image. */
function Picture({title,image,grid,cell,pick,values,pixels,lines,peak}:PictureProps){
  const [,height,width,channels]=image.shape;
  const canvas=useRef<HTMLCanvasElement>(null);
  const [hover,point]=useState<number>();
  const active=hover??cell;
  const current=active===undefined?undefined:grid.boxes[active];
  useEffect(()=>{
    const ctx=canvas.current?.getContext('2d');
    if(!ctx)return;
    const rgba=ctx.createImageData(width,height),{lo,hi}=bounds(image.data);
    const big=lo<0||hi>1;
    const normalize=(v:number)=>255*(big?(v-lo)/(hi-lo||1):v);
    const max=peak|| (values?bounds(values).max:1);
    const heat=values&&!pixels?new Float32Array(width*height):values;
    if(values&&!pixels&&heat){
      // Max pooling preserves thin regions touched by overlapping patches.
      grid.boxes.forEach((box,i)=>{
        const score=values[i];
        if(!score)return;
        for(let y=box.y;y<box.y+box.height;y++)for(let x=box.x;x<box.x+box.width;x++){
          const j=y*width+x;
          if(Math.abs(score)>Math.abs(heat[j]))heat[j]=score;
        }
      });
    }
    for(let i=0;i<height*width;i++){
      const v=heat?.[i]??0, alpha=Math.min(1,Math.abs(v)/max)*.84;
      const tint=v<0?[176,55,43]:[244,162,39];
      for(let c=0;c<3;c++){
        const channel=normalize(image.data[i*channels+(channels<3?0:c)]);
        rgba.data[i*4+c]=channel*(1-alpha)*(values?.length ? .77 : 1)+alpha*tint[c];
      }
      rgba.data[i*4+3]=255;
    }
    ctx.putImageData(rgba,0,0);
  },[image,width,height,channels,grid,values,pixels,peak]);
  function at(e:React.PointerEvent<SVGSVGElement>){
    const r=e.currentTarget.getBoundingClientRect();
    const x=(e.clientX-r.left)*width/r.width,y=(e.clientY-r.top)*height/r.height;
    let selected:number|undefined,best=Infinity;
    grid.boxes.forEach((b,i)=>{
      if(x<b.x||x>=b.x+b.width||y<b.y||y>=b.y+b.height)return;
      const dist=(x-b.x-b.width/2)**2+(y-b.y-b.height/2)**2;
      if(best>dist){best=dist;selected=i;}
    });
    return selected;
  }
  return <figure className="image-lens-picture">
    <figcaption>{title}</figcaption>
    <div style={{aspectRatio:width+'/'+height,maxWidth:'min(100%, '+240*width/height+'px)'}}>
      <canvas ref={canvas} width={width} height={height} aria-hidden="true"/>
      <svg viewBox={'0 0 '+width+' '+height} preserveAspectRatio="none" aria-label={title} role="img"
        onPointerMove={pick?e=>point(at(e)):undefined} onPointerLeave={()=>point(undefined)}
        onPointerDown={pick?e=>{const i=at(e);if(i!==undefined)pick(i);}:undefined}>
        {lines&&grid.boxes.length<=1024&&grid.boxes.map((box,i)=>
          <rect key={i} {...box} fill="none" stroke="#f8f5ef88" strokeWidth="1" vectorEffect="non-scaling-stroke"/>)}
        {current&&<rect {...current} fill="#f3bd4928" stroke="#edb34d" strokeWidth="2.5" vectorEffect="non-scaling-stroke"/>}
      </svg>
    </div>
    {grid&&hover!=null&&<span>Patch {hover+1}{values&&!pixels?' · '+fmt(values[hover]):''}</span>}
  </figure>;
}

type Props={
  model:Model; weights:ModelWeight[]; probe:ModelProbe; layer:number; input:number; gradient:boolean;
  onLayer:(i:number)=>void; output:number;
};
const modes=['Patches','Tokens','Attention','Heads','Rollout','Features','Gradients'] as const;
type Mode=typeof modes[number];
type Action=PatchEdit|'mute'|'none';
const actions:Record<Action,string>={none:'Original',hide:'Hide patch',replace:'Replace patch',shuffle:'Shuffle patches',
  brightness:'Change brightness',noise:'Add noise',mute:'Disable head'};

function changedPrediction(props:Props,grid:ImageGrid,action:Action,cell:number,other:number,amount:number,seed:number,head:number,heads:number){
  const {model,weights,probe,layer,input}=props;
  let network:Model|undefined;
  try{
    const single=probe.inputs.slice(),spec=model.layers[layer];
    const hide=action==='mute',product=hide&&(spec.type==='op_matmul'||spec.type==='attention');
    if(action==='none')return;
    if(!hide)single[input]=previewPatch(single[input],grid,cell,action,other,amount,seed);
    network=previewFrame(model,hide&&!product?muteHead(model,weights,layer,head,heads):weights);
    const result=probeModel(network,single,{gradients:false,muteProduct:product?{layer,head}:undefined});
    return {image:single[input],outputs:result.outputs};
  }catch(e){return {error:(e as Error).message};}
  finally{if(network)disposeModel(network);}
}

function Prediction({before,after}:{before:Tensor;after:Tensor}){
  if(before.classNames&&before.shape.length===2){
    const names=before.classNames;
    const order=Array.from(before.data.keys()).sort((a,b)=>Math.max(before.data[b],after.data[b])-Math.max(before.data[a],after.data[a])).slice(0,6);
    return <div className="image-lens-prediction">
      {order.map(i=><div key={i}><b>{names[i]??i}</b><s>{percentage(before.data[i])}</s>
        <span><i style={{width:100*before.data[i]+'%'}}/><i style={{width:100*after.data[i]+'%'}}/></span>
        <strong>{percentage(after.data[i])}</strong></div>)}
    </div>;
  }
  let at=0,sum=0;
  const delta=(i:number)=>Math.abs(after.data[i]-before.data[i]);
  for(let i=0;i<before.data.length;i++){sum+=delta(i);if(delta(i)>delta(at))at=i;}
  return <div className="lens-measures">
    <Measure label="Mean absolute change" value={sum/before.data.length}/>
    <Measure label="Most changed unit" value={at+1}/>
    <Measure label="Before" value={before.data[at]}/><Measure label="After" value={after.data[at]}/>
  </div>;
}

function featureSlice(probe:ModelProbe,layer:number,grid:ImageGrid,head:number){
  const {activation:x,attention}=probe.layers[layer], [,n,w,d]=x.shape;
  if(x.shape.length===3&&n===grid.cells.length)return {data:x.data,width:w};
  if(x.shape.length===4&&attention&&w===grid.cells.length&&head<n)
    return {data:x.data.subarray(head*w*d,(head+1)*w*d),width:d};
  if(x.shape.length===4&&!attention&&n===grid.rows&&w===grid.cols)return {data:x.data,width:d};
  return undefined;
}

function patchData(x:Tensor,box:ImageGrid['boxes'][number]){
  const [,,width,c]=x.shape;
  const pixels=new Float32Array(box.width*box.height*c);
  for(let y=0;y<box.height;y++){
    const offset=((box.y+y)*width+box.x)*c;
    pixels.set(x.data.subarray(offset,offset+box.width*c),y*box.width*c);
  }
  return pixels;
}

export default function ImageInspector(props:Props&{grid:ImageGrid}){
  const {model,probe,layer,input,grid,gradient,onLayer,output}=props;
  const image=probe.inputs[input],node=probe.layers[layer],spec=model.layers[layer];
  const dist=node.attention??node.windowAttention,heads=dist?.shape[1]??1;
  const matches=!!dist&&(!!node.windowAttention||dist.shape[2]===grid.cells.length&&dist.shape[3]===grid.cells.length);
  const [head,setHead]=useIndex(heads);
  const feature=useMemo(()=>featureSlice(probe,layer,grid,head),[probe,layer,grid,head]);
  const [channel,setChannel]=useIndex(feature?.width??1);
  const [row,setRow]=useIndex(grid.cells.length),[extra,chooseExtra]=useIndex(grid.boxes.length,1);
  const [focus,setFocus]=useIndex(grid.boxes.length);
  const [preview,setPreview]=useState<number>();
  const [action,experiment]=useState<Action>('none');
  const [amount,adjust]=useState(.35);
  const [seed,resample]=useState(7);
  const [chosen,switchMode]=useState<Mode>();
  const available=modes.filter(m=>m==='Gradients'?!!probe.inputGradient:
    m==='Features'||m==='Tokens'?!!feature:m==='Heads'?matches&&heads>1:m==='Patches'||matches);
  const mode=chosen&&available.includes(chosen)?chosen:gradient&&probe.inputGradient?'Gradients':matches?'Attention':
    feature&&spec.type!=='patchify'?'Features':'Patches';
  const query=grid.cells[row],cell=query>=0?query:focus;
  const pick=(k:number)=>{setFocus(k);if(grid.tokens[k]>=0)setRow(grid.tokens[k]);};
  const box=grid.boxes[cell];
  const line=matches?attentionSlice(model,probe,layer,grid,head,row):undefined;
  const scores=useMemo(()=>mode==='Rollout'?attentionRollout(model,probe,grid,row):
    matches?{values:attentionOverlay(model,probe,layer,grid,head,row),steps:1}:undefined,[mode,model,probe,grid,row,head,matches,layer]);
  const pixels=useMemo(()=>patchData(image,box),[image,box]);
  const map=useMemo(()=>{
    if(mode==='Gradients'&&probe.inputGradient){
      const dx=probe.inputGradient.data,channels=image.shape[3];
      const out=new Float32Array(image.shape[1]*image.shape[2]);
      dx.forEach((v,i)=>out[Math.floor(i/channels)]+=Math.abs(v));return out;
    }
    if(mode==='Features'&&feature)return Float32Array.from(grid.tokens,t=>t<0?0:feature.data[t*feature.width+channel]);
    if((mode==='Rollout'||mode==='Attention')&&scores)return Float32Array.from(grid.tokens,t=>t<0?0:scores.values[t]);
  },[mode,probe,image,grid,channel,feature?.data,feature?.width,scores]);
  const changed=useMemo(()=>changedPrediction(props,grid,action,cell,extra,amount,seed,head,heads),
    [model,probe,layer,input,props.weights,grid,action,cell,extra,amount,seed,head,heads]);
  const firstSpecial=grid.cells.findIndex(k=>k===-1);
  const label=firstSpecial===0&&grid.ancestors.some(i=>model.layers[i].type==='cls_token')?'CLS':'Prefix';
  const windows=!!node.windowAttention;
  const compare=mode==='Heads',attention=mode==='Attention'||compare||mode==='Rollout';
  const comparison=useMemo(()=>{
    if(!compare)return;
    const start=Math.floor(head/8)*8;
    const group=Array.from({length:Math.min(8,heads-start)},(_,i)=>{
      const h=start+i,weights=attentionOverlay(model,probe,layer,grid,h,row);
      return {head:h,map:Float32Array.from(grid.tokens,k=>weights[k]??0)};
    });
    let peak=0;
    for(const entry of group)for(const weight of entry.map)peak=Math.max(peak,weight);
    return {group,peak};
  },[compare,head,heads,model,probe,layer,grid,row]);
  const all=probe.layers.filter(l=>l.attention||l.windowAttention);
  const featureIndex=grid.tokens[cell];
  const [,,width,channels]=image.shape;
  const grad=mode==='Gradients';
  return <section className="layer-lens image-inspector" aria-label="Image inspector">
    <div className="lens-summary">
      <b>Image inspector</b><span>{image.shape[1]} × {width} · {grid.rows} × {grid.cols} {grid.exact?'patches':'grid'}</span>
      {all.length>0&&<select aria-label="Attention layer" value={matches?layer:-1} onChange={e=>onLayer(+e.target.value)}>
        {!matches&&<option value={-1} disabled>Attention layers…</option>}
        {all.map(item=><option key={item.index} value={item.index}>{item.index+1} · {item.name}</option>)}
      </select>}
    </div>
    <div className="image-lens-tabs">
      {available.map(m=><button type="button" key={m} aria-pressed={mode===m} onClick={()=>switchMode(m)}>{m}</button>)}
    </div>
    <div className="lens-controls">
      {(attention||!!node.attention&&node.activation.shape.length===4)&&mode!=='Rollout'&&<Slider label="Head" size={heads} set={setHead} value={head}/>}
      {attention&&<Slider label="Query" size={grid.cells.length} set={setRow} value={row}/>}
      {!attention&&<Slider label="Patch" size={grid.boxes.length} set={pick} value={cell}/>}
      {mode==='Features'&&feature&&<Slider label="Feature" size={feature.width} value={channel} set={setChannel}/>}
    </div>
    {attention&&firstSpecial>=0&&<div className="image-lens-tabs">
      <button type="button" onClick={()=>setRow(firstSpecial)} aria-pressed={query<0}>{label} attention</button>
      {query>=0&&<span>Query patch {query+1}</span>}
      {scores&&<span>Weight to {label} {percentage(scores.values[firstSpecial])}</span>}
    </div>}
    <div className="image-lens-grid">
      <Picture title={grid.exact?'Input patches':'Image · grid positions'} image={image} grid={grid} pick={pick}
        cell={preview??(query<0&&attention?undefined:cell)} lines/>
      {map&&<Picture title={grad?'Pixel sensitivity':mode==='Features'?'Feature '+(channel+1):
        mode==='Rollout'?'Attention rollout':'Attention · head '+(head+1)} image={image} grid={grid}
        values={map} pixels={grad} pick={pick}/>}
      {mode==='Patches'&&<Heat label={'Patch '+(cell+1)+' · pixels × channels'} rows={box.height}
        cols={box.width*channels} data={pixels}/>}
      {mode==='Tokens'&&feature&&<Heat label="Tokens ↓ · features →" rows={grid.cells.length} cols={feature.width}
        data={feature.data} onPick={k=>setRow(Math.floor(k/feature.width))}
        onPreview={k=>setPreview(k===undefined?undefined:grid.cells[Math.floor(k/feature.width)])}
        region={{x:0,y:row,width:feature.width,height:1}}/>}
      {comparison&&<div className="image-lens-heads">
        {comparison.group.map(({head:h,map})=><button key={h} type="button" aria-pressed={h===head} onClick={()=>setHead(h)}>
          <Picture title={'Head '+(h+1)} image={image} grid={grid} values={map} peak={comparison.peak}/>
        </button>)}
      </div>}
    </div>
    {mode==='Attention'&&line&&<Heat label={(windows?'Window '+(line.window+1)+' · ':'')+'Queries ↓ · keys →'}
      rows={line.queries} cols={line.keys} data={line.data} probability
      onPick={i=>{setRow(line.token(Math.floor(i/line.keys)));chooseExtra(grid.cells[line.token(i%line.keys)]);}}
      onPreview={i=>setPreview(i===undefined?undefined:grid.cells[line.token(i%line.keys)])}
      region={{x:0,y:line.query,width:line.keys,height:1}}/>}
    {mode==='Patches'&&<Heat label="Input vector" short rows={1} cols={pixels.length} data={pixels}/>}
    {feature&&(mode==='Patches'||mode==='Tokens')&&<Heat label={'Layer '+(layer+1)+' · token '+(row+1)}
      short rows={1} cols={feature.width} data={feature.data.subarray(row*feature.width,(row+1)*feature.width)}/>}
    <div className="lens-measures">
      <Measure label="Patch" value={cell+1}/>
      <Measure label="Origin (x, y)" value={box.x+', '+box.y}/>
      <Measure label="Token" value={featureIndex>=0?featureIndex+1:'Hidden'}/>
      {mode==='Features'&&map&&<Measure label="Feature value" value={map[cell]} tint/>}
      {attention&&scores&&featureIndex>=0&&<Measure label={'To patch '+(cell+1)} value={percentage(scores.values[featureIndex])}/>}
      {grad&&map&&<Measure label="Peak sensitivity" value={bounds(map).hi}/>}
    </div>
    <p className="lens-note">
      {grad?'Absolute input gradient summed across channels for '+probe.objective+'. Select an output or the sample loss under Differentiate.':
       attention?(mode==='Rollout'?'Approximation over '+scores?.steps+' compatible layers using the head mean and an equal residual path. ':'')+
         'Select a patch to change the query. Attention describes mixing weights and does not establish importance for the prediction.':
       'Select a patch or move the slider. Replay history to compare the same location across epochs.'}
      {comparison&&' All visible heads use the same color scale.'}
      {!grid.exact&&' Grid cells indicate relative positions, not exact receptive fields.'}
    </p>
    <div className="image-lens-experiment">
      <label>Try a change <select aria-label="Image experiment" value={action} onChange={e=>experiment(e.currentTarget.value as Action)}>
        {(Object.keys(actions) as Action[]).filter(k=>k!=='mute'||matches).map(v=><option key={v} value={v}>{actions[v]}</option>)}
      </select></label>
      {action==='replace'&&<Slider label="Source patch" size={grid.boxes.length} value={extra} set={chooseExtra}/>}
      {action==='mute'&&!attention&&<Slider label="Disabled head" size={heads} value={head} set={setHead}/>}
      {(action==='noise'||action==='brightness')&&<label>Amount <input aria-label="Amount" type="range"
        min={action==='noise'?0:-1} max={1} step={.05} value={amount} onChange={e=>adjust(+e.target.value)}/></label>}
      {(action==='shuffle'||action==='noise')&&<button type="button" onClick={()=>resample(seed+1)}>Resample</button>}
      {action!=='none'&&<button type="button" onClick={()=>experiment('none')}>Reset</button>}
    </div>
    {changed?.error&&<div className="lab-error" role="alert">{changed.error}</div>}
    {changed?.image&&changed.outputs&&<>
      <div className="image-lens-grid">
        {action!=='mute'&&<Picture title="Changed input" image={changed.image} grid={grid} pick={pick}/>}
        <Prediction before={probe.outputs[output]} after={changed.outputs[output]}/>
      </div>
      <p className="lens-note">Output {output+1} · Before and after {action==='mute'?'disabling head '+(head+1)+' (shared projections affect all uses)':'editing a copy of the input'}. The saved sample and weights stay unchanged.</p>
    </>}
  </section>;
}
