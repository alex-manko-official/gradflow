import { useState, useMemo, useEffect } from 'react';
import { type ModelWeight, type ModelProbe, type WeightFrame, type WeightTrace, type Tensor, type Model,
  type ProbeWeight, type LayerSpec, weightLinks, probeModel, previewFrame, disposeModel, saveFrame,
  imageGrid, visionLabels, tokenLabels,
  connections, layerName, createTensor, setFrozen, checkedSize, sequenceLayer } from '@gradflow/core';
import type { LabMode } from './NetworkWorkbench';
import NeuronMap from './NeuronMap';
import ParameterGrid from './ParameterGrid';
import LayerLens from './LayerLens';
import ImageInspector from './ImageInspector';
import TransferPanel from './TransferPanel';
import type { StudioFile } from './fileLibrary';

type Props={ trace:WeightTrace; mode:LabMode; show:(mode:LabMode)=>void; busy:boolean;
  files:StudioFile[]; onDirty:(value:boolean)=>void; save:(text:string, trace:WeightTrace, custom?:Tensor[],transfer?:boolean)=>Promise<void> };
type Draft={weights:ModelWeight[]; frozen:Model['frozen']};
function fmt(n?:number) {
  return n==null||!Number.isFinite(n)?'—':Math.abs(n)<0.0001 && n!==0?n.toExponential(3):String(+n.toPrecision(6));
}
function summary(t:Tensor) {
  return Array.from(t.data.slice(0,8)).map(n=>fmt(n)).join('  ')+(t.data.length>8?' …':'');
}
function dense(spec:LayerSpec) {return spec.type==='linear'||spec.type==='dense';}
function evaluate(model:Model, weights:ModelWeight[], inputs:Tensor[], row:number, targets:Tensor[]|undefined, output:number, unit:number|undefined,imageGradient?:number) {
  let network:Model|undefined;
  try {
    network=previewFrame(model,weights);
    const opts={sample:row, targets,output,unit,imageGradient};
    try {return {probe:probeModel(network,inputs,opts),warning:''};}
    catch(e){
      if(imageGradient!==undefined){
        try{return {probe:probeModel(network,inputs,{...opts,imageGradient:undefined}),warning:'Pixel gradients unavailable. '+(e as Error).message};}catch{/* use inference below */}
      }
      return {probe:probeModel(network,inputs,{...opts,gradients:false}),warning:(e as Error).message};
    }
  } catch(e){return {probe:undefined,warning:(e as Error).message};}
  finally{if(network)disposeModel(network);}
}
function rawText(ts:Tensor[]) {
  return ts.map(t=>Array.from(t.data.slice(0,t.data.length/t.shape[0]),n=>String(n)).join(', '));
}

export default function TraceLab({trace,mode,show,busy,onDirty,save,files}:Props){
  const {model,frames}=trace;
  const graph=connections(model);
  const [picked,pick]=useState<WeightFrame>();
  const [playing,play]=useState(false);
  const [speed,pace]=useState(1);
  const [row,sample]=useState(0);
  const [custom,useCustom]=useState<Tensor[]>();
  const [inputFields,fields]=useState<string[]>();
  const [layer,selectLayer]=useState(()=>Math.max(0,trace.current?.weights[0]?.layer??0));
  const [step,filterStep]=useState(0);
  const steps=useMemo(()=>[...new Set((model.layerSteps??[]).filter((s):s is number=>s!=null))].sort((a,b)=>a-b),[model]);
  const stepIndex=steps.indexOf(step);
  const [tensor,selectTensor]=useState(0);
  const [cell,selectCell]=useState(0);
  const [draft,edit]=useState<Draft>();
  const [saving,setSaving]=useState(false);
  const [transfer,openTransfer]=useState(false);
  const [error,warn]=useState('');
  const [objective,setObjective]=useState(-1);
  const [unit,setUnit]=useState<number>();
  const [before,remember]=useState<string>();
  const frame=picked && frames.includes(picked)?picked:trace.current!;
  const pos=frames.indexOf(frame);
  const weights=draft?.weights??frame.weights;
  const frozen=draft?draft.frozen:model.frozen;
  const inputs=useMemo(()=>custom??(trace.inputs.length?trace.inputs:graph.inputs.map(s=>createTensor(new Float32Array(checkedSize(s)),[1,...s]))),[custom,trace.inputs,model]);
  const targets=custom || objective>=0 ? undefined : trace.targets;
  const [rows]=inputs[0].shape;
  const index=Math.min(row,rows-1);
  const output=Math.max(0,objective);
  const [inspector,openInspector]=useState<boolean>();
  const [picture,pickPicture]=useState<number>();
  const imageIds=inputs.flatMap((t,i)=>t.shape.length===4&&[1,3,4].includes(t.shape[3])?[i]:[]);
  const image=picture!==undefined&&imageIds.includes(picture)?picture:imageIds[0];
  const canInspect=mode==='activations'||mode==='gradients';
  const imageGradient=canInspect?image:undefined;
  const {probe,warning}=useMemo(()=>evaluate(model,weights,inputs,index,targets,output,unit,imageGradient),
    [model,weights,inputs,index,targets,output,unit,imageGradient]);
  const links=weightLinks(model);
  const spec=model.layers[layer];
  const owner=links?.[layer]??layer;
  const local=weights.filter(w=>w.layer===owner);
  const w=local[tensor];
  const slot=weights.indexOf(w);
  const active=probe?.layers[layer];
  const gradients=active?.weights.map(item=>item.gradient?.data as Float32Array|undefined)??[];
  const g=gradients[tensor];
  const source=(i:number)=>i<0?probe?.inputs[-i-1]:probe?.layers[i].activation;
  const incoming=graph.parents[layer].map(source).filter((t):t is Tensor=>!!t);
  const predictions=probe?.outputs.map(summary).join('  /  ');
  const go=(i:number,s=0,j=0)=>{
    if(step)filterStep(model.layerSteps?.[i]??0);
    selectLayer(i);selectTensor(s);selectCell(j);warn('');
  };
  const goToStep=(next:number)=>{
    const target=sequenceLayer(model,layer,next);
    const sameWeights=target===layer || (links?.[target]!=null && links[target]===owner);
    go(target,sameWeights?tensor:0,sameWeights?cell:0);
    filterStep(next);
  };
  const seek=(i:number)=>{pick(frames[i]);play(false);warn('');};
  const blocked=busy||saving||playing;
  const gradientMode=mode==='gradients';
  const gradient=gradientMode?g:undefined;
  useEffect(()=>{
    if(!playing)return;
    const id=window.setTimeout(()=>{
      if(pos>=frames.length-1)play(false);
      else pick(frames[pos+1]);
    },450/speed);
    return ()=>window.clearTimeout(id);
  },[playing,frame,pos,speed,frames]);
  const change=(next:Draft)=>{
    if(!draft)remember(predictions);
    warn('');edit(next);onDirty(true);
  };
  const cancel=()=>{edit(undefined);remember(undefined);onDirty(false);warn('');};
  const write=(value:number)=>{
    if(!w||!Number.isFinite(Math.fround(value)))return warn('Enter a finite number.');
    const next=weights.slice();
    next[slot]={...w,values:w.values.slice()};
    next[slot].values[cell]=value;
    change({weights:next,frozen});
  };
  const freeze=(wholeNeuron:boolean,flag:boolean)=>{
    if(!w)return;
    try{
      const meta={...model,frozen};
      if(wholeNeuron && dense(spec)){
        const width=local[0].shape.at(-1)!;
        const col=cell%width;
        setFrozen(meta,weights.indexOf(local[0]),Array.from({length:local[0].values.length/width},(_,i)=>i*width+col),flag);
        if(local[1])setFrozen(meta,weights.indexOf(local[1]),[col],flag);
      }else setFrozen(meta,slot,[cell],flag);
      change({weights,frozen:meta.frozen});
    }catch(e){warn((e as Error).message);}
  };
  const commit=async()=>{
    setSaving(true);warn('');
    try{await save(await saveFrame(trace,frame,weights,frozen),trace,custom);}
    catch(e){warn((e as Error).message);}
    finally{setSaving(false);}
  };
  const testInput=()=>{
    try {
      const next=inputFields!.map((str,i)=>{
        const shape=graph.inputs[i], size=checkedSize(shape);
        const values=str.replace(/[\[\]]/g,' ').trim().split(/[,\s]+/).filter(Boolean).map(Number);
        if(values.length!==size||values.some(n=>!Number.isFinite(Math.fround(n))))
          throw new Error('Input '+(i+1)+' needs '+size+' finite values.');
        return createTensor(values,[1,...shape]);
      });
      useCustom(next);fields(undefined);setUnit(undefined);setObjective(0);sample(0);remember(undefined);warn('');
    }catch(e){warn((e as Error).message);}
  };
  const handleSample=(v:number)=>{sample(v);useCustom(undefined);setObjective(-1);setUnit(undefined);remember(undefined);fields(undefined);};
  const selectedNode=dense(spec)&&w?cell%local[0].shape.at(-1)!:undefined;
  const isLocked=(id:number,offset:number)=>!!frozen?.[id]?.includes(offset);
  const neuronLocked=useMemo(()=>{
    if(selectedNode===undefined||!frozen)return false;
    const cols=local[0].shape.at(-1)!;
    const set=new Set(frozen[weights.indexOf(local[0])]);
    for(let i=selectedNode;i<local[0].values.length;i+=cols)if(!set.has(i))return false;
    return !local[1]||isLocked(weights.indexOf(local[1]),selectedNode);
  },[selectedNode,layer,frozen,weights]);
  const lockedCount=Object.values(frozen??{}).reduce((a,b)=>a+b.length,0);
  const time=trace.kind==='epoch'?'Epoch':'Step';
  const atCurrent=trace.current===frame;
  const matrix=mode==='weights';
  const lens=mode==='activations'||(gradientMode&&!dense(spec));
  const spatial=useMemo(()=>canInspect&&probe&&image!==undefined?imageGrid(model,probe,layer,image):undefined,
    [canInspect,model,probe,layer,image]);
  const imageView=!!spatial&&(inspector??(gradientMode||!!active?.attention||Object.hasOwn(visionLabels,spec.type)||Object.hasOwn(tokenLabels,spec.type)));
  return <>
    <div className="lab-runline">
      {!!trace.inputs.length&&<select aria-label="Sample" value={custom?-1:index} onChange={e=>handleSample(+e.target.value)}>
        {custom&&<option value={-1} disabled>Custom input</option>}
        {Array.from({length:trace.inputs[0].shape[0]},(_,i)=><option key={i} value={i}>Sample {i+1}</option>)}
      </select>}
      <button onClick={()=>fields(inputFields?undefined:rawText(probe?.inputs??inputs))}>{inputFields?'Close':'Edit input'}</button>
      {canInspect&&imageIds.length>1&&<select aria-label="Image input" value={image} onChange={e=>pickPicture(+e.target.value)}>
        {imageIds.map(i=><option key={i} value={i}>Input {i+1}</option>)}
      </select>}
      {spatial&&<button type="button" aria-pressed={imageView} onClick={()=>openInspector(!imageView)}>Image inspector</button>}
      {probe&&<div className="lab-prediction" aria-live="polite">
        <b>Prediction</b> {before&&before!==predictions&&<s>{before}</s>} <strong>{predictions}</strong>
      </div>}
      <div className="lab-buttons">
        {matrix&&<button disabled={blocked||!weights.length} onClick={()=>openTransfer(true)}>Transfer weights</button>}
        {draft&&<button disabled={saving} onClick={cancel}>Discard edits</button>}
        <button className="lab-commit" disabled={blocked||!weights.length} onClick={commit}>{saving?'Saving…':'Save copy'}</button>
      </div>
    </div>
    {transfer&&<TransferPanel model={model} weights={weights} frozen={frozen} files={files} title={trace.name+' · '+time+' '+frame.epoch}
      save={text=>save(text,trace,custom,true)} close={()=>openTransfer(false)}/>}
    {inputFields&&<div className="lab-inputs">{inputFields.map((v,i)=><label key={i}>Input {i+1} · [{graph.inputs[i].join(' × ')}]
      <textarea rows={2} value={v} onChange={e=>fields(inputFields.map((s,k)=>k===i?e.target.value:s))}/></label>)}
      <button onClick={testInput}>Predict</button></div>}
    {(error||warning)&&<div className="lab-error" role="alert">{error||warning}</div>}
    <div className="lab-center">
      <aside className="lab-properties">
        {steps.length>0&&<div className="lab-step">
          <strong>Sequence step</strong>
          <div>
            <button aria-label="Previous sequence step" disabled={stepIndex<=0} onClick={()=>goToStep(steps[stepIndex-1])}>‹</button>
            <select aria-label="Sequence step" value={step} onChange={e=>goToStep(+e.target.value)}>
              <option value={0}>All steps</option>
              {steps.map(n=><option key={n} value={n}>Step {n}</option>)}
            </select>
            <button aria-label="Next sequence step" disabled={stepIndex===steps.length-1} onClick={()=>goToStep(steps[stepIndex+1])}>›</button>
          </div>
        </div>}
        <label>Layer<select value={layer} aria-label="Inspect layer" onChange={e=>go(+e.target.value)}>
          {model.layers.map((l,i)=>!step || model.layerSteps?.[i]===step ? <option key={i} value={i}>
            {i+1} · {layerName(l)}{!step && model.layerSteps?.[i]?' · step '+model.layerSteps[i]:''}
          </option>:null)}
        </select></label>
        {w && owner!==layer&&<p>Shares parameters with layer {owner+1}.</p>}
        {w && !!step && gradientMode && !!model.weightGroups?.[layer]&&<p>Shared gradients include contributions from all connected steps.</p>}
        {active&&<p className="lab-readout">[{active.activation.shape.slice(1).join(' × ')}] · {summary(active.activation)}</p>}
        {w?<><label>Parameter<select aria-label="Parameter tensor" value={tensor} onChange={e=>go(layer,+e.target.value)}>
          {local.map((k,i)=><option key={i} value={i}>{k.name} [{k.shape.join(' × ')}]</option>)}
        </select></label>
        <div className="lab-parameter">
          <label>Element <input aria-label="Element index" type="number" min={1} max={w.values.length} value={cell+1}
            onChange={e=>selectCell(Math.max(0,Math.min(w.values.length-1,Math.trunc(+e.target.value)-1)))}/></label>
          <div className="lab-meta">{w.shape.map((n,i)=>1+Math.floor(cell/w.shape.slice(i+1).reduce((a,b)=>a*b,1))%n).join(' × ')} · {w.name}</div>
          <dl>
            <dt>Value</dt><dd>{fmt(w.values[cell])}</dd>
            <dt>Gradient</dt><dd>{fmt(g?.[cell])}</dd>
            {dense(spec)&&!tensor && incoming[0]&&<>
              <dt>Input</dt><dd>{fmt(incoming[0].data[Math.floor(cell/w.shape[1])])}</dd>
              <dt>Input × weight</dt><dd>{fmt(incoming[0].data[Math.floor(cell/w.shape[1])]*w.values[cell])}</dd>
            </>}
            {selectedNode!==undefined&&active&&<><dt>Neuron {selectedNode+1}</dt><dd>{fmt(active.activation.data[selectedNode])}</dd></>}
          </dl>
          {active?.weights[tensor]?.trainable===false?<p>{spec.type==='op_parameter'?'Frozen parameter':'Running statistic'} · read only</p>:<>
            <form key={layer+'_'+tensor+'_'+cell+'_'+w.values[cell]+'_'+frame.epoch} onSubmit={e=>{e.preventDefault();write(+new FormData(e.currentTarget).get('scalar')!);}}>
              <input aria-label="Parameter value" required name="scalar" disabled={blocked} type="number" step="any" defaultValue={String(+w.values[cell].toPrecision(9))}/>
              <button disabled={blocked}>Apply</button>
            </form>
            <label className="lab-check"><input type="checkbox" disabled={blocked} checked={isLocked(slot,cell)}
              onChange={e=>freeze(false,e.target.checked)}/>Freeze value</label>
            {selectedNode!==undefined&&<label className="lab-check" title="Incoming weights and bias">
              <input type="checkbox" disabled={blocked} checked={neuronLocked} onChange={e=>freeze(true,e.target.checked)}/>
              Freeze neuron {selectedNode+1}</label>}
            <button disabled={blocked||w.values[cell]===frame.weights[slot].values[cell]} onClick={()=>write(frame.weights[slot].values[cell])}>Reset value</button>
          </>}
        </div></>:<p>This layer has no parameters. Choose another layer to edit weights.</p>}
        {lockedCount>0&&<p>{lockedCount.toLocaleString()} frozen · <button disabled={blocked} onClick={()=>change({weights,frozen:undefined})}>Unfreeze all</button></p>}
        <label>Differentiate<select aria-label="Gradient objective" value={targets?-1:output} onChange={e=>{setObjective(+e.target.value);setUnit(undefined);}}>
          {trace.targets&&!custom&&<option value={-1}>Sample loss</option>}
          {graph.outputs.map((_,i)=><option key={i} value={i}>Output {i+1}</option>)}
        </select></label>
        {!targets&&probe&&<label>Unit (blank for top value)<input type="number" min={1} max={probe.outputs[output].data.length}
          value={unit==null?'':unit+1} onChange={e=>setUnit(e.target.value?Math.max(0,Math.min(probe.outputs[output].data.length-1,Math.trunc(+e.target.value)-1)):undefined)}/></label>}
        {probe&&<p>{probe.objective}{probe.loss!==undefined?' · '+fmt(probe.loss):''}</p>}
        {!atCurrent&&<p>Historical copies keep the displayed weights. Resume uses the final checkpoint.</p>}
        {draft&&atCurrent&&trace.checkpoint&&<p>Save copy keeps the checkpoint's optimizer state and original metrics. Use Load model to train with the edits.</p>}
      </aside>
      <div className="lab-scene">
        {imageView&&probe&&spatial?<ImageInspector key={layer+'-'+mode+'-'+image} model={model} weights={weights} probe={probe}
          layer={layer} input={image} output={output} onLayer={go} gradient={gradientMode} grid={spatial}/>:
          matrix?<>{w?<ParameterGrid weight={w} gradient={g} index={cell} showGradient={false} onSelect={selectCell} frozen={frozen?.[slot]}/>:<div className="lab-placeholder">Select a layer with weights.</div>}</>:
          lens && probe?<LayerLens key={layer} layer={spec} inputs={incoming} output={active?.activation} weights={local} gradients={gradients}
            selectedWeight={{slot:tensor,index:cell}}
            attention={active?.attention} attentionMask={active?.attentionMask} attentionCausal={active?.attentionCausal}
            onWeight={(s,i)=>go(layer,s,i)} mode={gradientMode?'gradients':'activations'}/>:
          probe?<NeuronMap model={model} weights={weights} probe={probe} gradient={gradientMode} layer={layer} slot={tensor} cell={cell}
            choose={go} onLens={()=>show('activations')}/>:<div className="lab-placeholder">Edit the sample or open Weights to inspect the stored values.</div>}
        {gradientMode && w && <ParameterGrid weight={w} gradient={gradient} index={cell} showGradient={true} onSelect={selectCell} frozen={frozen?.[slot]}/>}
      </div>
    </div>
    <div className="lab-time">
      <div className="lab-time-buttons">
        <button title="Previous snapshot" disabled={!!draft||saving||pos===0} onClick={()=>seek(pos-1)}>‹</button>
        <button aria-label={playing?'Pause replay':'Play history'} title={playing?'Pause replay':'Play history'}
          disabled={!!draft||saving||frames.length<2} onClick={()=>{if(!playing&&pos===frames.length-1)pick(frames[0]);play(!playing);}}>{playing?'Ⅱ':'▶'}</button>
        <button title="Next snapshot" disabled={!!draft||saving||pos===frames.length-1} onClick={()=>seek(pos+1)}>›</button>
      </div>
      <strong>{time} {frame.epoch} / {frames.at(-1)!.epoch}</strong>
      <input aria-label="Training history" type="range" min={0} max={frames.length-1} value={pos}
        disabled={!!draft||saving||frames.length<2} onChange={e=>seek(+e.target.value)}/>
      <select aria-label="Replay speed" value={speed} onChange={e=>pace(+e.target.value)}>{[0.5,1,2,4,8].map(x=><option key={x} value={x}>{x}×</option>)}</select>
      <button title="Follow the active checkpoint" aria-pressed={!picked} disabled={!!draft||saving} onClick={()=>{pick(undefined);play(false);}}>{busy?'Live':'Latest'}</button>
      <span>{frame.loss!=null?'Loss '+fmt(frame.loss):time+' '+frame.epoch}{trace.stride>1?' · stride '+trace.stride:''}</span>
    </div>
  </>;
}
