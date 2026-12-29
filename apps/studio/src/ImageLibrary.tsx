import { useEffect, useMemo, useRef, useState } from 'react';
import { augmentImage, augmentations, createImageLoader, imagePartitions, mixBatch, seededRandom, createTensor,
  type Augmentation, type AugmentStep, type BatchMix, type Dictionary, type LoaderRequest, type Tensor, type TransformPlan } from '@eidovel/core';
import { readStudioStorage } from './storage';
import './imageLibrary.css';

type Group={name:string;files:File[]};
type Props={
  request: LoaderRequest;
  decode:(file:File,size:{width:number;height:number})=>Promise<{image:Tensor}>;
  accept?:(loader:Dictionary)=>void;
  back?:()=>void;
};
type Setup={seed:number;batch:number;validation:number;test:number;cache:number;shuffle:boolean};
const empty=():Group[]=>[{name:'Class A',files:[]},{name:'Class B',files:[]}];
// File objects never enter project JSON or localStorage. They are reused only
// after the user confirms the current selection in the run prompt.
let selection:Group[]|undefined;
let remembered:{config:Setup;pipeline:TransformPlan}|undefined;
const prefsKey='eidovel:image-pipeline:v1';
const defaults:Record<Augmentation,number>={flip:50,vertical:50,crop:85,rotate:15,aspect:20,jitter:15,contrast:20,
  blur:40,cutout:20,erasing:20,standardize:0,brightness:15,noise:5};
const options=Object.keys(augmentations) as Augmentation[];
const suffix=(step:AugmentStep)=>step.kind==='rotate'?'°':'%';
const amountLabel=(step:AugmentStep)=>step.kind==='crop'?'Keep':step.kind==='flip'||step.kind==='vertical'?'Chance':'Strength';
function preferences(){
  if(remembered)return remembered;
  try{
    const p=JSON.parse(readStudioStorage(prefsKey)??'null');
    if(p&&typeof p.config?.shuffle==='boolean'&&['seed','batch','validation','test','cache'].every(k=>Number.isFinite(p.config[k]))&&
      Array.isArray(p.pipeline?.steps)&&p.pipeline.steps.length<=24&&p.pipeline.steps.every((s:AugmentStep)=>options.includes(s.kind)&&Number.isFinite(s.amount))&&
      (!p.pipeline.mixing||(['mixup','cutmix'].includes(p.pipeline.mixing.kind)&&Number.isFinite(p.pipeline.mixing.amount)))) {
      return p as NonNullable<typeof remembered>;
    }
  }catch{ /* Disabled or corrupt local storage must not block opening files. */ }
}

function Photo({file}:{file:File}){
  const [url,set]=useState('');
  useEffect(()=>{
    const source=URL.createObjectURL(file);
    set(source);
    return ()=>URL.revokeObjectURL(source);
  },[file]);
  return url?<img src={url} alt={file.name}/>:null;
}
function Tile({image}:{image:Tensor}){
  const ref=useRef<HTMLCanvasElement>(null);
  const [h,w]=image.shape.slice(-3);
  useEffect(()=>{
    const ctx=ref.current?.getContext('2d');
    if(!ctx)return;
    const frame=ctx.createImageData(w,h);
    const raw=image.dtype==='int32';
    const signed=!raw&&image.data.some(x=>x<0||x>1);
    for(let i=0;i<w*h;i++){
      for(let k=0;k<3;k++){
        const v=image.data[i*3+k];
        frame.data[4*i+k]=raw?v:signed?(0.5+v/6)*255:v*255;
      }
      frame.data[4*i+3]=255;
    }
    ctx.putImageData(frame,0,0);
  },[image,h,w]);
  return <canvas ref={ref} width={w} height={h}/>;
}

function Pipeline({plan,set,first,second,request,decode}:{
  plan:TransformPlan;set:(p:TransformPlan)=>void;first?:File;second?:File;request:LoaderRequest;decode:Props['decode'];
}){
  const [tiles,preview]=useState<Tensor[]>([]);
  const [error,warn]=useState('');
  const [sample,roll]=useState(0);
  const [next,choose]=useState<Augmentation>('flip');
  const {steps,mixing}=plan;
  const {width,height,seed}=request;
  useEffect(()=>{
    let live=true;
    warn('');
    const create=async()=>{
      if(!first){preview([]);return;}
      const image=(await decode(first,{width,height})).image;
      const random=seededRandom(seed+sample);
      const result=[image];
      for(const s of steps)result.push(augmentImage(result.at(-1)!,s,'preview',random));
      if(second&&mixing){
        const alt=(await decode(second,{width,height})).image;
        const process=(t:Tensor)=>t.dtype==='int32'?createTensor(Float32Array.from(t.data,v=>v/255),[height,width,3]):t;
        const a=process(result.at(-1)!);
        const b=process(steps.reduce((t,s)=>augmentImage(t,s,'preview',random),alt));
        const values=new Float32Array(a.data.length*2);
        values.set(a.data);values.set(b.data,a.data.length);
        const mixed=mixBatch(createTensor(values,[2,height,width,3]),createTensor([1,0,0,1],[2,2]),mixing,'preview',random);
        result.push(createTensor(mixed.images.data.slice(0,a.data.length),[height,width,3]));
      }
      if(live)preview(result);
    };
    void create().catch(e=>{if(live)warn((e as Error).message);});
    return ()=>{live=false;};
  },[first,second,steps,mixing,width,height,sample,seed,decode]);
  const change=(list:AugmentStep[])=>set({...plan,steps:list});
  const move=(i:number,j:number)=>{
    const list=steps.slice();
    list.splice(j,0,list.splice(i,1)[0]);change(list);
  };
  return <div className="loader-flow">
    <div className="loader-stage">
      {tiles[0]&&<Tile image={tiles[0]}/>}
      <div><b>Resize · {width} × {height}</b><p>RGB · normalize to 0–1</p>
        <button className="link-btn" disabled={!first} onClick={()=>roll(sample+1)}>Resample preview</button>
      </div>
    </div>
    {steps.map((s,i)=><div className="loader-stage" key={i}>
      {tiles[i+1]&&<Tile image={tiles[i+1]}/>}
      <div><b>{augmentations[s.kind]}</b>
        {s.kind!=='standardize'&&<label>{amountLabel(s)}
          <input type="range" min={s.kind==='crop'?1:0} max={s.kind==='rotate'?180:100} value={s.amount}
            onChange={e=>change(steps.map((step,j)=>j===i?{...step,amount:Number(e.target.value)}:step))}/>
          {s.amount}{suffix(s)}</label>}
        <div className="image-actions">
          <button className="link-btn" disabled={!i} aria-label={'Move up '+augmentations[s.kind]} onClick={()=>move(i,i-1)}>↑</button>
          <button className="link-btn" disabled={i===steps.length-1} aria-label={'Move down '+augmentations[s.kind]} onClick={()=>move(i,i+1)}>↓</button>
          <button className="link-btn" onClick={()=>change(steps.filter((_,j)=>i!==j))}>Remove</button>
        </div>
      </div>
    </div>)}
    <div className="image-actions">
      <select aria-label="Transformation" value={next} onChange={e=>choose(e.target.value as Augmentation)}>
        {options.map(k=><option key={k} value={k}>{augmentations[k]}</option>)}
      </select>
      <button className="tool-btn" disabled={steps.length>=24||(next==='standardize'&&steps.some(s=>s.kind===next))} onClick={()=>{
        const list=steps.slice();
        list.splice(steps.at(-1)?.kind==='standardize'?steps.length-1:steps.length,0,{kind:next,amount:defaults[next]});change(list);
      }}>+ Step</button>
    </div>
    <div className="loader-stage">
      {mixing&&tiles[steps.length+1]&&<Tile image={tiles[steps.length+1]}/>}
      <div><label>Mix training batch
        <select value={mixing?.kind??''} onChange={e=>set({steps,mixing:e.target.value?
          {kind:e.target.value as BatchMix['kind'],amount:25}:undefined})}>
          <option value="">Off</option><option value="mixup">MixUp</option><option value="cutmix">CutMix</option>
        </select></label>
        {mixing&&<label>Fraction
          <input type="range" min="0" max="100" value={mixing.amount} onChange={e=>set({steps,mixing:{...mixing,amount:Number(e.target.value)}})}/>
          {mixing.amount}%</label>}
      </div>
    </div>
    {error&&<p role="alert">{error}</p>}
    <p>Random steps and mixing run on training batches only. Standardization, if used, comes last and applies to all splits.</p>
  </div>;
}

export default function ImageLibrary({request,accept,back,decode}:Props){
  const init=useMemo(preferences,[]);
  const [groups,edit]=useState<Group[]>(()=>selection??empty());
  const [plan,transform]=useState<TransformPlan>(init?.pipeline??{steps:[]});
  const [config,update]=useState<Setup>(()=>{
    const {seed,batch,validation,test,cache,shuffle}=request;
    return accept?{seed,batch,validation,test,cache,shuffle}:init?.config??{seed,batch,validation,test,cache,shuffle};
  });
  const settings=useMemo(()=>({...request,...config}),[request,config]);
  const [filter,show]=useState(-1),[page,move]=useState(0),[focus,select]=useState<File>();
  const [view,visit]=useState<'Files'|'Pipeline'|'Split'>('Files');
  const [warning,warn]=useState('');
  const ref=useRef<HTMLInputElement>(null),folder=useRef<HTMLInputElement|null>(null),target=useRef(0);
  const rows=useMemo(()=>groups.flatMap((g,label)=>g.files.map(file=>({file,label}))),[groups]);
  const filtered=filter===-1?rows:rows.filter(r=>r.label===filter);
  const pages=Math.max(1,Math.ceil(filtered.length/12)),current=Math.min(page,pages-1);
  const tile=rows.find(r=>r.file===focus)??filtered[0]??rows[0];
  const [dimensions,resize]=useState('');
  const chosen=tile?.file;
  useEffect(()=>{
    resize('');
    if(!chosen)return;
    let active=true;
    void createImageBitmap(chosen).then(b=>{if(active)resize(b.width+' × '+b.height);b.close();},
      ()=>{if(active)resize('Unreadable file');});
    return ()=>{active=false;};
  },[chosen]);
  const split=useMemo(()=>{
    if(!rows.length)return;
    try{return imagePartitions(rows.map(r=>r.label),settings);}
    catch(e){return (e as Error).message;}
  },[rows,settings]);
  const nameError=groups.some(g=>!g.name.trim())||new Set(groups.map(g=>g.name.trim())).size!==groups.length;
  const reason=nameError?'Choose distinct class names.':typeof split==='string'?split:undefined;
  const add=(files:File[],index?:number)=>{
    warn('');
    const next=groups.map(g=>({...g,files:g.files.slice()}));
    let added=0;
    for(const file of files){
      if(!/\.(png|jpe?g)$/i.test(file.name))continue;
      let group=index===undefined?undefined:next[index];
      if(!group){
        const parts=file.webkitRelativePath.split('/');
        const name=parts.at(-2);
        if(!name||parts.length<3){warn('Choose a folder with a subfolder per class.');return;}
        group=next.find(g=>g.name===name);
        if(!group){group={name,files:[]};next.push(group);}
      }
      group.files.push(file);added++;
    }
    if(!added){warn('Choose PNG or JPEG files.');return;}
    if(added+rows.length>100000){warn('Choose up to 100,000 files.');return;}
    const valid=index===undefined?next.filter(g=>g.files.length):next;
    if(valid.length===1)valid.push({name:valid[0].name==='Class B'?'Class A':'Class B',files:[]});
    edit(valid);show(-1);move(0);
  };
  const submit=()=>{
    try{
      const names=groups.map(g=>g.name);
      const {width,height}=request;
      const loader=createImageLoader(settings,names,rows.map(({file,label})=>({label,read:async()=>
        (await decode(file,{width,height})).image})),plan);
      selection=groups;
      remembered={config,pipeline:plan};
      try{localStorage.setItem(prefsKey,JSON.stringify(remembered));}catch{/* session state is available */}
      if(accept)accept(loader);else back?.();
    }catch(e){warn((e as Error).message);}
  };
  return <div className="loader-library">
    <div className="image-actions loader-tabs">
      {(['Files','Pipeline','Split'] as const).map(key=><button key={key} type="button" aria-pressed={view===key}
        onClick={()=>{visit(key);warn('');}}>{key}</button>)}
    </div>
    {view==='Files'?<>
      <input hidden ref={ref} type="file" accept=".jpg,.jpeg,.png" multiple aria-label="Add loader images"
        onChange={e=>{add(Array.from(e.target.files??[]),target.current);e.target.value='';}}/>
      <input hidden ref={el=>{el?.setAttribute('webkitdirectory','');folder.current=el;}} type="file" multiple aria-label="Add class folders"
        onChange={e=>{add(Array.from(e.target.files??[]));e.target.value='';}}/>
      <div className="image-actions">
        <button className="tool-btn" type="button" onClick={()=>folder.current?.click()}>Import class folders</button>
        <button type="button" className="link-btn" onClick={()=>edit([...groups,{name:'Class '+(groups.length+1),files:[]}])}>+ Class</button>
      </div>
      <div className="loader-groups">{groups.map((g,i)=><div className="loader-group" key={i}
        onDragOver={e=>e.preventDefault()} onDrop={e=>{e.preventDefault();add(Array.from(e.dataTransfer.files),i);}}>
        <input aria-label={'Class '+(i+1)} value={g.name} onChange={e=>edit(groups.map((v,j)=>i===j?{...v,name:e.target.value}:v))}/>
        <span>{g.files.length}</span>
        <button type="button" className="small-btn" aria-label={'Add images to '+g.name} onClick={()=>{target.current=i;ref.current?.click();}}>+ Images</button>
        <button className="link-btn" type="button" disabled={groups.length<=2} aria-label={'Remove '+g.name} onClick={()=>{
          edit(groups.filter((_,j)=>i!==j));show(-1);}}>×</button>
        <i style={{width:100*g.files.length/Math.max(1,rows.length)+'%'}}/>
      </div>)}</div>
      {!!rows.length&&<>
        <div className="image-actions">
          <select aria-label="Filter images" value={filter} onChange={e=>{show(Number(e.target.value));select(undefined);move(0);}}>
            <option value="-1">All classes</option>
            {groups.map((g,i)=><option key={i} value={i}>{g.name}</option>)}
          </select>
          {pages>1&&<>
            <button type="button" className="link-btn" disabled={!current} onClick={()=>move(current-1)}>‹</button>
            {current+1} / {pages}
            <button type="button" className="link-btn" disabled={current===pages-1} onClick={()=>move(current+1)}>›</button>
          </>}
        </div>
        <div className="loader-grid">{filtered.slice(12*current,12*(current+1)).map(({file,label},i)=>
          <button key={i} title={file.name} aria-pressed={file===chosen} onClick={()=>select(file)}>
            <Photo file={file}/><span>{groups[label].name}</span>
          </button>)}</div>
        {tile&&<><p><strong>{tile.file.name}</strong> · {dimensions}</p>
          <div className="image-actions">
            <select aria-label="Change image label" value={tile.label} onChange={e=>edit(groups.map((g,i)=>({...g,
              files:tile.label===i?g.files.filter(f=>f!==tile.file):Number(e.target.value)===i?[...g.files,tile.file]:g.files})))}>
              {groups.map((g,i)=><option key={i} value={i}>{g.name}</option>)}
            </select>
            <button className="link-btn" onClick={()=>{edit(groups.map(g=>({...g,files:g.files.filter(f=>f!==tile.file)})));select(undefined);}}>Remove image</button>
          </div></>}
      </>}
      <p>Drop images on a class or import a folder with one subfolder per class. Files stay in this tab.</p>
    </>:view==='Pipeline'?<Pipeline plan={plan} set={transform} first={chosen} second={rows.find(r=>r.label!==tile?.label)?.file} request={settings} decode={decode}/>:<>
      <div className="loader-settings">
        {([['batch','Batch size'],['cache','Cached images'],['validation','Validation %'],['test','Test %'],['seed','Random seed']] as const).map(([k,label])=>
          <label key={k}>{label}<input type="number" min={k==='batch'?1:0} step="1" value={config[k]} onChange={e=>update({...config,[k]:Number(e.target.value)})}/></label>)}
        <label>Shuffle each epoch<input type="checkbox" checked={config.shuffle} onChange={e=>update({...config,shuffle:e.target.checked})}/></label>
      </div>
      {accept&&<button className="link-btn" disabled={!init} onClick={()=>init&&update(init.config)}>Use saved split settings</button>}
      <p>The seed fixes the split and training order. One sample of every class stays in training. The decoded cache is capped at 8 MiB.</p>
    </>}
    {split&&typeof split!=='string'&&<div className="loader-counts">
      <span>Train <b>{split.train.length}</b></span><span>Validation <b>{split.validation.length}</b></span><span>Test <b>{split.test.length}</b></span>
    </div>}
    {(reason||warning)&&<p role="alert">{warning||reason}</p>}
    <div className="image-actions">
      <button type="button" className="run-btn" disabled={!!reason||groups.some(g=>!g.files.length)} onClick={submit}>{accept?'Use loader':'Save selection'}</button>
      <span>{rows.length} images · {request.width} × {request.height}</span>
      {!!rows.length&&<button className="link-btn" onClick={()=>{selection=undefined;edit(empty());select(undefined);show(-1);warn('');}}>Clear images</button>}
    </div>
    {!accept&&<p>Open the Image loader block to use this selection. Only pipeline and split settings persist after refresh.</p>}
  </div>;
}
