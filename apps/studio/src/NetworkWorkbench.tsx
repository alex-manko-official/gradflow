import { createPortal } from 'react-dom';
import { useEffect, useRef, useState, type ComponentProps } from 'react';
import { type WeightTimeline, type WeightTrace, type ProgramFile, type Tensor, saveFrame, packTimeline, unpackTimeline, HISTORY_FILE_MAX_BYTES } from '@eidovel/core';
import NetworkEditor from './NetworkEditor';
import TraceLab from './TraceLab';
import type { StudioFile } from './fileLibrary';
import './networkLab.css';

const modes={architecture:'Architecture',neurons:'Neurons',weights:'Weights',activations:'Activations',gradients:'Gradients'};
type Mode=keyof typeof modes;
export type LabMode=Exclude<Mode,'architecture'>;
interface Props extends ComponentProps<typeof NetworkEditor> {
  timeline:WeightTimeline;
  dirty:boolean;
  files:StudioFile[];
  put:(file:ProgramFile,source:StudioFile['source'])=>StudioFile;
}

export default function NetworkWorkbench({navigation, ...props}: Props & {navigation: HTMLDivElement | null}){
  const [mode,show]=useState<Mode>('architecture');
  const [separate, setSeparate] = useState(true);
  useEffect(() => {
    const toolbar = navigation?.parentElement;
    if (!toolbar) return;
    const measure = () => setSeparate(toolbar.clientWidth < 830);
    const observer = new ResizeObserver(measure);
    observer.observe(toolbar);
    measure();
    return () => observer.disconnect();
  }, [navigation]);
  const tabs = <nav className="network-views" aria-label="Network views">
      {Object.entries(modes).map(([id,title])=><button type="button" key={id}
        disabled={props.dirty && (mode==='architecture'||id==='architecture') && id!==mode}
        onClick={()=>show(id as Mode)} aria-pressed={mode===id}>{title}</button>)}
    </nav>;
  return <section className="network-hub">
    {navigation && !separate ? createPortal(tabs, navigation) : tabs}
    {mode==='architecture'?<NetworkEditor {...props}/>:<Browser {...props} mode={mode} show={show}/>}
  </section>;
}

function Browser({timeline,files,put,busy,dirty,onDirty,mode,show}:Props & {mode:LabMode;show:(mode:Mode)=>void}) {
  const [selected,choose]=useState('');
  const [error,warn]=useState('');
  const [message,notify]=useState('');
  const [pending,wait]=useState(false);
  const [archives,expand]=useState(false);
  const [includeRows,include]=useState(true);
  const picker=useRef<HTMLInputElement>(null);
  const [dims,setDims]=useState('2');
  const [,refresh]=useState(0);
  const active=useRef(timeline);
  active.current=timeline;
  const trace=timeline.traces.find(t=>t.id===selected)??timeline.traces[0];
  const models=files.filter(f=>f.kind==='model');
  const download=async()=>{
    const frame=trace?.current;
    if(!frame)return;
    warn('');wait(true);
    try {
      const checkpoint=trace.checkpoint??await saveFrame(trace,frame,frame.weights,trace.model.frozen);
      const text=packTimeline({...trace,checkpoint,inputs:includeRows?trace.inputs:[],targets:includeRows?trace.targets:undefined});
      const url=URL.createObjectURL(new Blob([text],{type:'application/json'}));
      const link=document.createElement('a');
      link.href=url;
      link.download=(trace.name.replace(/[^\w-]/g,'-')||'network')+'.eidovel.history.json';
      link.click();window.setTimeout(()=>URL.revokeObjectURL(url),2000);
      expand(false);
    }catch(e){warn((e as Error).message);}
    finally{wait(false);}
  };
  const upload=async(file:File)=>{
    warn('');wait(true);notify('');
    try{
      if(file.size>HISTORY_FILE_MAX_BYTES)throw new Error('Choose a history file up to 112 MiB.');
      const recording=await unpackTimeline(await file.text());
      if(active.current!==timeline)return;
      timeline.addArchive(recording);choose(recording.id);expand(false);
      notify('Opened '+recording.frames.length+' snapshots from '+file.name);
    }catch(e){warn((e as Error).message);}
    finally{wait(false);}
  };
  useEffect(()=>{
    warn('');notify('');choose('');wait(false);
  },[timeline]);
  useEffect(()=>{
    if(!dirty)return;
    const prevent=(e:BeforeUnloadEvent)=>{e.preventDefault();e.returnValue=true;};
    window.addEventListener('beforeunload',prevent);
    return ()=>window.removeEventListener('beforeunload',prevent);
  },[dirty]);
  const open=async(id:string)=>{
    notify('');warn('');
    if(!id.startsWith('file/')){choose(id);return;}
    const file=models.find(f=>f.name===id.slice(5));
    if(!file)return;
    wait(true);
    try {
      const t=await timeline.open(file.text,file.name);
      if(active.current===timeline)choose(t.id);
    }catch(e){warn((e as Error).message);}
    finally{wait(false);}
  };
  const save=async(text:string,t:WeightTrace,custom?:Tensor[],transfer=false)=>{
    let n=1;
    const stem=t.name.replace(/\.(?:eidovel|gradflow)\.model\.json$/i,'').replace(/[^a-zA-Z0-9_-]+/g,'-').slice(0,56)||'model';
    const name=()=>stem+(transfer?'-transfer-':'-edit-')+n+'.eidovel.model.json';
    while(files.some(f=>f.name===name()))n++;
    const file=put({name:name(),text},'result');
    const saved=await timeline.open(text,file.name);
    saved.inputs=custom??t.inputs;saved.targets=custom?undefined:t.targets;
    onDirty(false);choose(saved.id);notify('Saved '+file.name+' in Files. '+(transfer?'Load model and Resume to train.':'Use + Read block to load it in your program.'));
  };
  return <div className="lab">
    <div className="lab-picker">
      <select aria-label="Inspect model" value={trace?.id??''} disabled={pending||dirty} onChange={e=>void open(e.target.value)}>
        {!trace&&<option value="">Open model…</option>}
        {timeline.traces.map(t=><option key={t.id} value={t.id}>{t.name}</option>)}
        {!!models.length&&<optgroup label="Files">{models.map(f=><option key={f.name} disabled={busy} value={'file/'+f.name}>{f.name}</option>)}</optgroup>}
      </select>
      {message?<button className="lab-saved" onClick={()=>notify('')}>{message} ×</button>:
        <span>{busy?'Recording this run…':dirty?'Previewing edits · Save copy to keep them':trace?.source?'Saved model':trace?.frames.length?trace.frames.length+' snapshots · this run':'Explore the parameters of a network'}</span>}
      <button className="lab-archive" aria-expanded={archives} onClick={()=>expand(!archives)}>History</button>
    </div>
    {archives&&<div className="lab-inputs">
      <button disabled={pending||busy||dirty} onClick={()=>picker.current?.click()}>Open history</button>
      <input ref={picker} type="file" accept=".json" hidden aria-label="Open training history" onChange={e=>{
        const file=e.target.files?.[0];e.target.value='';if(file)void upload(file);
      }}/>
      {trace?.current&&<>
        <button disabled={pending||busy||dirty} onClick={download}>Save history</button>
        {!!trace.inputs.length&&<label><input type="checkbox" checked={includeRows} onChange={e=>include(e.target.checked)}/> Include sample inputs and targets</label>}
      </>}
      <small>Keep snapshots across runs in a separate .eidovel.history.json file.</small>
    </div>}
    {(error||timeline.error)&&<p role="alert" className="lab-error">{error||timeline.error}</p>}
    {!trace?.current?<div className="lab-empty">
      <div className="net-start">
        <h2>{pending?'Opening model…':busy?'Waiting for the first weights…':trace?'Initialize weights':'Explore a network'}</h2>
        {trace&&!busy?<><p>Initialize a separate model without training. You can edit its weights and test your own inputs.</p>
          {!trace.model.graph&&<label>Sample shape <input aria-label="Sample shape" value={dims} onChange={e=>setDims(e.target.value)}/></label>}
          <div><button onClick={()=>{try{
            timeline.initialize(trace,dims.trim().split(/[, ×x]+/).map(Number));warn('');refresh(n=>n+1);
          }catch(e){warn((e as Error).message);}}}>Initialize</button></div>
        </>:<><p>Run a program that builds or trains a model. Try XOR to follow individual connections, or Digits CNN to explore filters. You can also open a saved model above.</p>
          <div><button onClick={()=>show('architecture')}>View architecture</button></div></>}
      </div>
    </div>:<TraceLab key={trace.id} trace={trace} mode={mode} show={show} busy={busy||pending} files={models} onDirty={onDirty} save={save}/>}
  </div>;
}
