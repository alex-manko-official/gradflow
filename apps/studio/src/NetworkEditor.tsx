import { Boxes, Plus, ScanLine, Split, ListPlus, Undo2 } from 'lucide-react';
import { FormulaStudio } from './FormulaStudio';
import { ArchitectureView } from './ArchitectureView';
import { canExpand,expandOperation,groupLayers,unfoldModule,axisNames } from '@gradflow/core';
import { AxisEditor, Budget, LinkedSizes, Replacement, SizeEditor } from './ArchitectureTools';
import { useEffect, useMemo, useState } from 'react';
import ModuleProperties from './ModuleProperties';
import ModuleLibrary, { ModuleTest } from './ModuleLibrary';
import type { StudioFile } from './fileLibrary';
import { spatialFieldOptions,visionLabels,tokenLabels, transforms, isTransformType, mathLabels, spatialLabels, editableSnapshot, extractModule, modulePlan, updateModule,
  selectionPorts, sampleDefinition, portRole, literal, type WeightTimeline, type ProgramFile, ACTIVATIONS, autoSource, blockScalar, child, checkNetwork, copyExpression, diagramId, inputNode,
  insertNode, makeNode, makeOp, nodeName, observedNetwork, opKey, ports, removeNode, setArg, starterNetwork, writeNetwork,
  type NetworkPlan, type NetworkNode, type WorkspaceState, type ChartSpec } from '@gradflow/core';
import { NetworkCanvas, networkColor, shapeText, tens } from './NetworkCanvas';
import './networkEditor.css';

const sections: [string,Record<string,string>][]=[
  ['Structure',{graph_input:'Input',linear:'Dense',graph_merge:'Add branches',graph_concat:'Concat',flatten:'Flatten',reshape:'Reshape',dropout:'Dropout',batchnorm:'BatchNorm'}],
  ['Activations',ACTIVATIONS],
  ['Parameters & math',mathLabels],
  ['Patches & windows',visionLabels],
  ['Tokens & positions',tokenLabels],
  ['Resize & convolution',Object.fromEntries(Object.entries(spatialLabels).filter(([id])=>!Object.hasOwn(visionLabels,id)&&!Object.hasOwn(tokenLabels,id)))],
  ['Convolution',{conv2d:'Conv2D',maxpool2d:'MaxPool2D',avgpool2d:'AvgPool2D',globalavgpool2d:'GlobalAvgPool2D',conv1d:'Conv1D',maxpool1d:'MaxPool1D',avgpool1d:'AvgPool1D',globalavgpool1d:'GlobalAvgPool1D'}],
  ['Sequences',{embedding:'Embedding',rnn:'RNN',lstm:'LSTM',gru:'GRU',positional_encoding:'Positional encoding',layernorm:'LayerNorm'}],
  ['Attention',{attention:'Attention',self_attention:'SelfAttention',multihead_attention:'MultiHeadAttention',masked_attention:'Masked attention',masked_mean:'Masked mean'}],
];

const args:Record<string,string>={
  PH:'Patch height',PW:'Patch width',SY:'Row step · 0 auto',SX:'Column step · 0 auto',ROWS:'Grid rows',COLS:'Grid columns',
  PREFIX:'Prefix tokens',DY:'Row shift',DX:'Column shift',SHIFT:'Window shift',KEEP:'Visible tokens',
  COUNT:'Count',INDEX:'Index',MIN:'Minimum',MAX:'Maximum',POWER:'Power',
  HEIGHT:'Height',SCALE:'Scale',GROUPS:'Groups',DILATION:'Dilation',AMOUNT:'Border',MULTIPLIER:'Multiplier',
  ORDER:'Axis order',VALUE:'Constant',SEED:'Seed',START:'Start',FACTOR:'Factor',TIMES:'Repeats',
  UNITS:'Units',SHAPE:'Sample shape',WIDTH:'Width',AXIS:'Axis',RATE:'Dropout rate',FILTERS:'Filters',
  KERNEL:'Kernel size',STRIDE:'Stride',SIZE:'Size',HEADS:'Heads',VOCAB:'Vocabulary',DIM:'Vector size',
};
const fieldOptions:Record<string,string[]>={
  METHOD:['nearest','bilinear'],INIT:['xavier','he','zeros','ones','constant','uniform','normal'],
  OP:['add','subtract','average','multiply'],PADDING:['valid','same'],RETURN:['last','sequence'],WEIGHTS:['own','shared'],
};
function transformFields(key:string):Record<string,readonly string[]>{
  return isTransformType(key)?transforms[key].fields:spatialFieldOptions[key as keyof typeof spatialFieldOptions]??{};
}
interface Props {
  state:WorkspaceState;
  timeline:WeightTimeline;
  put:(file:ProgramFile,source:StudioFile['source'])=>StudioFile;
  plans:NetworkPlan[];
  snapshots:ChartSpec[];
  busy:boolean;
  onApply:(state:WorkspaceState)=>void;
  onDirty:(dirty:boolean)=>void;
  goTo:(id?:string)=>void;
}
function moduleCallCount(state:WorkspaceState,name:string){
  const pending=[...state.blocks?.blocks??[]];
  let uses=0;
  while(pending.length){
    const block=pending.pop()!;
    if(['gradflow_module_call','gradflow_module_scan','gradflow_module_repeat'].includes(block.type)&&
      String(block.fields?.NAME).trim()===name)uses++;
    if(block.next)pending.push(block.next.block);
    for(const k of Object.keys(block.inputs??{})){
      const sub=child(block,k);
      if(sub)pending.push(sub);
    }
  }
  return uses;
}

export default function NetworkEditor({state,timeline,put,plans,snapshots,busy,onApply,onDirty,goTo}:Props){
  const observed=useMemo(()=>snapshots.map((c,i)=>observedNetwork(c,i,state)),[snapshots,state]);
  const all=[...plans,...observed];
  const [tool,setTool]=useState('');
  const [picked,pick]=useState('');
  const [edits,record]=useState<NetworkPlan[]>([]);
  const [selected,select]=useState('');
  const [focusId,focus]=useState<{id:string}>();
  const [link,setLink]=useState('');
  const [notice,notify]=useState('');
  const [branch,toggleBranch]=useState(false);
  const [search,query]=useState('');
  const [mobileTools,showTools]=useState(false);
  const [probe,inspectSample]=useState<ReturnType<typeof sampleDefinition>>();
  const [library,showLibrary]=useState(false);
  const [marked,mark]=useState<string[]>([]);
  const [name,rename]=useState('');
  const [offer,suggest]=useState('');
  const [batch,showBatch]=useState(false);
  const [path,navigate]=useState<NetworkPlan[]>([]);
  const inner=path.at(-1);
  const plan=edits.at(-1) ?? inner ?? all.find(p=>p.id===picked) ?? plans.find(p=>!p.locked) ?? observed[0] ?? plans[0];
  const dirty=edits.length>0;
  const disabled=busy||!!plan?.locked;
  const check=useMemo(()=>plan?checkNetwork(plan):undefined,[plan]);
  const node=plan?.nodes.find(n=>n.id===selected);
  const detail=check?.details.get(selected);
  const inputs=plan?.nodes.filter(inputNode)??[];
  const grouped=plan?.nodes.some(n=>opKey(n)==='component'||opKey(n).startsWith('module_'));
  const output=plan?.outputs.indexOf(selected)??-1;
  const issue=plan?.locked ? undefined : check?.problems.find(p=>p.node===selected)??check?.problems[0];
  const choose=(id:string)=>{select(id);focus({id});};
  const reset=()=>{
    mark([]);rename('');suggest('');onDirty(false);record([]);select('');setLink('');notify('');toggleBranch(false);
  };
  const change=(p:NetworkPlan)=>{
    suggest('');record(prev=>[...prev.slice(-39),p]); onDirty(true); notify(''); setLink('');
  };
  const modify=(n:NetworkNode)=>{
    // Sequential has no slot for an explicit sample shape. Preserve that
    // choice by writing an Input block if the user overrides the inferred one.
    const kind=plan.kind==='chain' && inputNode(n)?'graph':plan.kind;
    change({...plan,kind,nodes:plan.nodes.map(item=>item.id===n.id?n:item)});
  };
  function add(type:string,component?:string,at?:string){
    const from = type==='graph_input'?undefined:at || selected || plan.outputs.at(-1) || plan.nodes.at(-1)?.id;
    const created=makeNode(type,from,component);
    if(type==='module_call'&&component){
      const def=plan.modules?.get(component);
      if(!def)return;
      const count=Math.min(64,Number(def.fields?.INPUTS??1));
      const names=String(def.fields?.LABELS??'').split(',');
      created.portNames=Array.from({length:count},(_,i)=>names[i]?.trim()||'In '+(i+1));
      created.parents=created.portNames.map((_,i)=>i===0?from??'':'');
      created.op=setArg(created.op,'WIDTH',blockScalar(Number(def.fields?.DEFAULT_WIDTH??0),diagramId()));
    }else if (component) {
      const w=Number(plan.components.get(component)?.fields?.DEFAULT_WIDTH ?? 8);
      created.op=setArg(created.op,'WIDTH',blockScalar(w,diagramId()));
    }
    let p=insertNode(plan,created,branch);
    if(type==='module_call'&&Number(plan.modules?.get(component!)?.fields?.OUTPUTS)>1)
      p=insertNode(p,makeNode('module_output',created.id));
    change(p);choose(created.id);toggleBranch(false);showTools(false);
  }
  function connect(from:string,to:string,pin:number) {
    if (disabled) return;
    const target=plan.nodes.find(n=>n.id===to);
    if (!target || !plan.nodes.some(n=>n.id===from)) return;
    const candidate={...target,parents:target.parents.map((id,i)=>pin===i?from:id)};
    const next={...plan,nodes:plan.nodes.map(n=>n.id===to?candidate:n)};
    setLink('');
    if(checkNetwork(next).problems.some(p=>p.message.includes('cycle'))){
      notify('This would form a cycle. Use a recurrent layer for state.');return;
    }
    change(next); select(to);
  }
  function save() {
    try {
      const next=inner?updateModule(state,plan):writeNetwork(state,plan);
      onApply(next);
      if(inner)navigate([]);else pick(plan.id);
      reset();notify(inner?'Updated all uses of '+plan.name:'Applied to Blocks');
    }catch(e){notify((e as Error).message);}
  }
  function create(preset:string){
    const p=starterNetwork(state,preset);
    reset();change(p);choose(p.nodes[0].id);
  }
  useEffect(()=>{
    if (!dirty) return;
    const protect=(e:BeforeUnloadEvent)=>{e.preventDefault();e.returnValue=true;};
    window.addEventListener('beforeunload',protect);
    return ()=>window.removeEventListener('beforeunload',protect);
  },[dirty]);
  const openDefinition=(name:string,call?:NetworkNode)=>{
    try{
      const data=call?.parents.map(id=>check?.details.get(id)?.shape);
      const shapes=data?.every((s):s is number[]=>!!s)?data:undefined;
      const width=call?Number(literal(child(call.op,'WIDTH'),plan))||shapes?.[0]?.at(-1):undefined;
      const count=Math.min(64,Number(plan?.modules?.get(name)?.fields?.INPUTS??2));
      const sample=call&&opKey(call)==='module_scan'&&shapes?[shapes[0].slice(1),
        ...Array.from({length:count-1},(_,i)=>child(call.op,'STATE')?shapes[i+1]:[width??8])]:shapes;
      const next=modulePlan(state,name,sample,width);
      if(call&&!inner)pick(plan.id);
      reset();navigate([...path,next]);
    }catch(e){
      const def=state.blocks?.blocks?.find(b=>b.type==='gradflow_module_define'&&b.fields?.NAME===name);
      if(def)goTo(def.id);else notify((e as Error).message);
    }
  };
  const dialog=library&&<ModuleLibrary state={state} timeline={timeline} put={put} onApply={onApply}
    onOpen={name=>openDefinition(name)} onClose={()=>showLibrary(false)}/>;
  if(!plan || !check) return <div className="network-editor empty">
    <div className="net-start">
      <div className="net-sketch" aria-hidden="true"><i/><i/><i/></div>
      <h2>Build a network</h2>
      <p>Start with a connected model and its training blocks, or wire your own layers from a blank input.</p>
      <div>{['XOR','Iris','Spiral','Blobs','None'].map(k=><button key={k} disabled={busy} onClick={()=>create(k)}>{k==='None'?'Blank graph':k}</button>)}</div>
      <p>Models built by loops, functions or loaded files appear here after you run the program.</p>
      <button disabled={busy} onClick={()=>showLibrary(true)}><Boxes size={16}/>Modules</button> {dialog}
      <button onClick={()=>goTo()}>Back to Blocks</button>
    </div>
  </div>;
  // A classifier can end in a separate activation. Follow it back to its
  // Dense layer and match its position to the correct targets and loss.
  const head=plan.outputs.findIndex(id=>{
    const last=plan.nodes.find(n=>n.id===id);
    return id===selected || (last && Object.hasOwn(ACTIVATIONS,opKey(last)) && last.parents[0]===selected);
  });
  const source=autoSource(plan,false,Math.max(0,inputs.findIndex(n=>n.id===selected)));
  const target=head>=0?autoSource(plan,true,head):inputs.length===1?source:undefined;
  function pinSelector(n: NetworkNode,i:number,text:string) {
    return <label key={text}>{text}
      <select aria-label={'Source '+text} disabled={disabled} value={n.parents[i]||''} onChange={e=>connect(e.target.value,n.id,i)}>
        <option value="" disabled>Connect…</option>
        {plan.nodes.filter(other=>other.id!==n.id).map(other=><option key={other.id} value={other.id}>
          {other.caption || (inputNode(other)?'Input '+(inputs.indexOf(other)+1):'L'+(check!.order.filter(item=>!inputNode(item)).indexOf(other)+1)+' · '+nodeName(other))}
        </option>)}
      </select>
    </label>;
  }
  function argument(n: NetworkNode,k:string) {
    const value=child(n.op,k);
    if (!value && !(k==='SHAPE' && inputNode(n))) return null;
    const auto=!!value?.type.startsWith('gradflow_auto_');
    const isText=k==='SHAPE'||k==='ORDER';
    const editable=!value || ['math_number','text'].includes(value.type);
    const option= inputNode(n)?source:k==='UNITS'&&opKey(n)==='linear'?target:undefined;
    const loss=plan.losses?.[head] ?? plan.losses?.[0];
    const mode=head<0?'hidden':loss==='bce'?'binary':loss==='crossentropy'?'classes':loss?'regression':'output';
    const set=(v:string|number)=>modify({...n,relative:n.relative===k?undefined:n.relative,op:setArg(n.op,k,blockScalar(v,diagramId()))});
    return <div className="net-argument" key={k}><span>{args[k]}</span>
      {editable?<input type={isText?'text':'number'} aria-label={args[k]} step={k==='RATE'?0.05:1}
        value={String(value?.fields?.NUM ?? value?.fields?.TEXT ?? '')} disabled={disabled}
        onChange={e=>set(isText?e.target.value:Number(e.target.value))}/>:
        <span className="net-expr">{auto?'Auto':value?.type==='gradflow_module_width'?'Width':value?.type==='gradflow_dimension'?String(value.fields?.NAME):'Blocks'}</span>}
      {!disabled&&!isText&&(editable||value?.type==='gradflow_dimension')&&<button title="Link size" aria-label={'Link '+args[k]} className="net-inline" onClick={()=>setTool('size:'+k)}>ƒ</button>}
      {!disabled&&['UNITS','FILTERS','DIM'].includes(k)&&n.parents.length===1&&(editable||n.relative===k)&&
        <select className="net-sizing" aria-label="Relative width" value={n.relative===k?String(value?.fields?.MODE):'fixed'}
          onChange={e=>{
            if(e.target.value==='fixed')set(detail?.shape?.at(-1)??8);
            else modify({...n,relative:k,op:setArg(n.op,k,makeOp('auto_size',diagramId(),{MODE:e.target.value}))});
          }}>
          <option value="fixed">Fixed</option><option value="features">Match input</option>
          <option value="half">Half input</option><option value="double">Double input</option>
        </select>}
      {!disabled && inner && (k==='UNITS'||k==='FILTERS') && (editable?
        <button className="net-inline" onClick={()=>modify({...n,relative:undefined,op:setArg(n.op,k,makeOp('module_width',diagramId()))})}>Width</button>:
        value?.type==='gradflow_module_width'?<button className="net-inline" onClick={()=>set(plan.moduleWidth??8)}>Fixed</button>:null)}
      {!disabled && option && editable && <button className="net-inline" onClick={()=>modify({...n,op:setArg(n.op,k,
        makeOp(inputNode(n)?'auto_shape':'auto_size',diagramId(),inputNode(n)?{}:{MODE:mode},{DATA:copyExpression(option)}))})}>Auto</button>}
      {!disabled && auto && <button className="net-inline" onClick={()=>set(k==='SHAPE'?(detail?.shape??[2]).join(', '):detail?.shape?.at(-1)??8)}>Manual</button>}
    </div>;
  }
  const filters=search.toLowerCase().trim().split(/\s+/);
  const libraryButton=(type:string,label:string,component?:string)=>
    <button key={type+'_'+(component??'')} draggable disabled={disabled} className="net-add" aria-label={'Add '+label}
      onDragStart={e=>e.dataTransfer.setData('application/gradflow-layer',JSON.stringify([type,component]))}
      onClick={()=>add(type,component)}><i style={{background:networkColor(type)}}/>{label}<span>+</span></button>;
  const chosen=marked.filter(id=>plan.nodes.some(n=>n.id===id));
  const toggle=(id:string)=>mark(list=>list.includes(id)?list.filter(k=>k!==id):[...list,id]);
  const selection=chosen.length?selectionPorts(plan,chosen):null;
  const createModule=()=>{
    try{
      const next=extractModule(state,plan,chosen,name);
      onApply(next);pick(plan.id);reset();notify('Created '+name.trim());
    }catch(e){notify((e as Error).message);}
  };
  const dims=detail?.shape??[];
  const axes=node?axisNames(node,dims):[];
  const sourceShape=check.details.get(offer)?.shape;
  const maybeCopy=()=>{
    try{
      const slot=snapshots[observed.indexOf(plan)]?.slot;
      const trace=timeline.traces.find(t=>slot==='architecture:'+t.model.id);
      if(!trace)throw new Error('Run the program to capture a model first.');
      const next=editableSnapshot(trace.model);
      reset();change({...next,modules:plan.modules,components:plan.components});choose(next.nodes[0].id);
    }catch(e){notify((e as Error).message);}
  };
  const isCall=node&&['module_call','module_repeat','module_scan'].includes(opKey(node));
  const mismatch=issue&&plan.nodes.find(n=>n.id===issue.node&&opKey(n)==='graph_merge');
  const branches=mismatch?.parents.map(id=>check.details.get(id)?.shape);
  const projectable=branches?.length===2&&branches[0]&&branches[1]&&
    String(branches[0].slice(0,-1))===String(branches[1].slice(0,-1))&&branches[0].at(-1)!==branches[1].at(-1);
  function project(which:number){
    if(!mismatch||!branches||!projectable)return;
    const units=branches[1-which]!.at(-1)!;
    const added=makeNode('linear',mismatch.parents[which]);
    added.op=setArg(added.op,'UNITS',blockScalar(units,diagramId()));
    const next={...mismatch,parents:mismatch.parents.map((id,i)=>i===which?added.id:id)};
    change({...plan,nodes:[...plan.nodes.map(n=>n.id===next.id?next:n),added]});choose(added.id);
  }
  const definition=isCall?plan.modules?.get(String(node.op.fields?.NAME).trim()):undefined;
  const selectOutput=(index:number)=>{
    if(!node)return;
    const existing=plan.nodes.find(n=>opKey(n)==='module_output'&&n.parents[0]===node.id&&Number(n.op.fields?.INDEX)===index);
    if(existing){choose(existing.id);return;}
    const added=makeNode('module_output',node.id);
    added.op.fields={INDEX:index};
    const hasSelector=plan.nodes.some(n=>n.parents.includes(node.id)&&opKey(n)==='module_output');
    change(insertNode(plan,added,hasSelector));choose(added.id);
  };
  const uses=inner?moduleCallCount(state,inner.name):0;
  return <section className={'network-editor'+(mobileTools?' tools-open':'')} aria-label="Network editor">
    {dialog}
    {tool==='view'&&<ArchitectureView plan={plan} state={state} close={()=>setTool('')} apply={next=>{
      change(next);choose(next.nodes[0].id);mark([]);setTool('');
    }}/>}
    {tool==='formula'&&<FormulaStudio initial={node&&opKey(node)==='formula_activation'?child(node.op,'FORMULA')??undefined:undefined}
      close={()=>setTool('')} done={formula=>{
        if(node&&opKey(node)==='formula_activation')modify({...node,op:setArg(node.op,'FORMULA',formula)});
        else{
          const created=makeNode('formula_activation',selected||plan.outputs.at(-1)||plan.nodes.at(-1)?.id);
          created.op=setArg(created.op,'FORMULA',formula);
          change(insertNode(plan,created,branch));choose(created.id);toggleBranch(false);
        }
        setTool('');
      }}/>}
    {node&&tool==='axes'&&<AxisEditor plan={plan} node={node} shape={dims} close={()=>setTool('')}
      done={(p,id)=>{change(p);choose(id);setTool('')}}/>}
    {node&&tool==='replace'&&<Replacement items={sections} plan={plan} node={node} close={()=>setTool('')}
      done={p=>{change(p);setTool('')}}/>}
    {node&&tool.startsWith('size:')&&<SizeEditor field={tool.slice(5)} plan={plan} node={node} close={()=>setTool('')}
      done={p=>{change(p);setTool('')}}/>}
    {probe&&<dialog className="module-library" ref={d=>{if(d&&!d.open)d.showModal();}} onCancel={()=>inspectSample(undefined)}>
      <header><strong>Test one sample</strong><button onClick={()=>inspectSample(undefined)}>Close</button></header>
      <div style={{padding:18}}><ModuleTest {...probe}/></div>
    </dialog>}
    <div className="network-toolbar">
      <button className="net-mobile-tools" onClick={()=>showTools(!mobileTools)}>{mobileTools?'Canvas':'Layers'}</button>
      {inner?<div className="net-breadcrumb">
        <button disabled={dirty} onClick={()=>{reset();navigate([]);}}>Model</button>
        {path.map((item,i)=><button key={item.id} disabled={dirty||i===path.length-1}
          onClick={()=>{reset();navigate(path.slice(0,i+1));}}>› {item.name}</button>)}
      </div>:plan.kind==='fresh'?<strong>{!plan.preset?plan.name:plan.preset==='None'?'Blank graph':plan.preset+' · new model'}</strong>:
        <select aria-label="Choose model" value={plan.id} disabled={dirty} onChange={e=>{pick(e.target.value);reset();}}>
          {all.map(item=><option key={item.id} value={item.id}>{item.name}{item.kind==='observed'?'':item.locked?' · blocks':' · editable'}</option>)}
        </select>}
      <span className="net-totals">{plan.requiresRun?'Dynamic model':(plan.nodes.length-inputs.length)+(grouped?' layer blocks':' layers')+' · '+tens(check.params)+' params'}</span>
      <div className="net-actions">
        {!inner&&<button disabled={busy||dirty} onClick={()=>showLibrary(true)}><Boxes size={16}/>Modules</button>}
        <button disabled={disabled||!dirty} onClick={()=>{if(edits.length===1)reset();else {record(edits.slice(0,-1));setLink('');notify('');}}}><Undo2 size={16}/>Undo</button>
        {dirty && <button onClick={reset}>Discard</button>}
        <button className="net-apply" disabled={disabled||!dirty||!!issue} onClick={save}>{inner?'Update module':'Apply to blocks'}</button>
      </div>
    </div>
    <aside className="net-library">
      {inner&&<div className="net-form">
        <div className="net-heading"><b>{inner.name}</b></div>
        <p>Editing this definition updates {Math.max(0,uses)} call{uses===1?'':'s'}. Input shapes here are examples.</p>
        <button disabled={dirty} onClick={()=>goTo(inner.id)}>Edit ports in Blocks</button>
      </div>}
      {!inner&&!disabled&&chosen.length>0&&<div className="net-form net-extract">
        <div className="net-heading"><b>{chosen.length} selected</b><button onClick={()=>mark([])}>Clear</button></div>
        <div>{selection?.inputs.length} inputs · {selection?.outputs.length} outputs</div>
        <input aria-label="Module name" placeholder="Module name" value={name} onChange={e=>rename(e.target.value)}/>
        <div className="net-row">
          <button disabled={!name.trim()||!!issue} onClick={createModule}>Create module</button>
          <button disabled={chosen.length<2||!!issue} onClick={()=>{
            try{change(groupLayers(plan,chosen,name));mark([]);rename('');setTool('view');}catch(e){notify((e as Error).message)}
          }}>Group</button>
        </div>
      </div>}
      {plan.kind==='observed'&&<div className="net-form">
        <button disabled={busy} onClick={maybeCopy}>Create editable copy</button>
        <p>Copy the executed architecture into a new model. The original program stays intact.</p>
      </div>}
      <Budget plan={plan} check={check} choose={choose}/>
      {!disabled&&!inner&&<button className="net-new" disabled={!!issue} onClick={()=>setTool('view')}><ScanLine size={16}/>Architecture view</button>}
      {!disabled&&<LinkedSizes plan={plan} change={change}/>}
      {node && detail && <div className="net-form">
        <div className="net-heading"><b>{nodeName(node)}</b><button title="Close properties" onClick={()=>select('')}>×</button></div>
        <div className="net-description">{detail.results&&detail.results.length>1?detail.results.length+' outputs':shapeText(detail.shape)} · {tens(detail.params)} params</div>
        {!!dims.length&&<div className="net-axis">
          <span>{portRole(plan,node.id)}</span>
          <button onClick={()=>showBatch(!batch)} title="Toggle batch axis">{batch?'Batch N ×':'Show batch'}</button>
          {dims.map((d,i)=><span key={i}>{axes[i]??'Axis '+i} {d}</span>)}
        </div>}
        {!disabled&&<div className="net-row">
          {node.group&&<button onClick={()=>change({...plan,nodes:plan.nodes.map(n=>n.group?.id===node.group!.id?{...n,group:undefined}:n)})}>Ungroup {node.group.name}</button>}
          {canExpand(node)&&<button disabled={!!issue} onClick={()=>{
            try{change(expandOperation(plan,node.id));choose(node.id)}catch(e){notify((e as Error).message)}
          }}>Show math</button>}
          {opKey(node)==='formula_activation'&&<button onClick={()=>setTool('formula')}>Edit formula</button>}
          {!!dims.length&&<button onClick={()=>setTool('axes')}>Edit axes</button>}
          {!inputNode(node)&&<button onClick={()=>setTool('replace')}>Replace</button>}
        </div>}
        {opKey(node)==='op_parameter'&&<label>Name<input value={String(node.op.fields?.NAME??'W')}
          disabled={disabled} onChange={e=>modify({...node,op:{...node.op,fields:{...node.op.fields,NAME:e.target.value}}})}/></label>}
        {isCall&&<div className="net-module-actions">
          <button disabled={dirty} onClick={()=>openDefinition(String(node.op.fields?.NAME),node)}>Open definition</button>
          {opKey(node)!=='module_scan'&&<button disabled={disabled} onClick={()=>{
            try{change(unfoldModule(state,plan,node.id));select('');}catch(e){notify((e as Error).message);}
          }}>Expand here</button>}
          {opKey(node)!=='module_scan'&&plan.modules&&plan.modules.size>1&&<label>Architecture switch
            <select disabled={disabled} value={String(node.op.fields?.NAME)} onChange={e=>{
              const name=e.target.value,def=plan.modules!.get(name)!;
              const inputs={...node.op.inputs};
              delete inputs.SETTINGS;
              const alt={...node,portNames:String(def.fields?.LABELS??'').split(','),op:{...node.op,fields:{...node.op.fields,NAME:name},inputs}};
              const report=checkNetwork({...plan,nodes:plan.nodes.map(n=>n===node?alt:n)});
              if(report.problems.length)notify(report.problems[0].message);
              else modify(alt);
            }}>
              {[...plan.modules].filter(([,def])=>Number(def.fields?.INPUTS)===node.parents.length&&
                Number(def.fields?.OUTPUTS)===Number(definition?.fields?.OUTPUTS)).map(([name])=><option key={name}>{name}</option>)}
            </select>
          </label>}
          {opKey(node)!=='module_scan'&&<label>Repeat<input type="checkbox" disabled={disabled} checked={opKey(node)==='module_repeat'}
            onChange={e=>{
              const op={...node.op,type:e.target.checked?'gradflow_module_repeat':'gradflow_module_call',inputs:{...node.op.inputs}};
              delete op.inputs.TIMES;
              modify({...node,op:e.target.checked?setArg(op,'TIMES',blockScalar(2,diagramId())):op});
            }}/></label>}
        </div>}
        {definition&&<ModuleProperties node={node} def={definition} info={detail} modify={modify}
          disabled={disabled} selectOutput={selectOutput}/>}
        {opKey(node)==='module_output'&&<label>Output<input type="number" min={1} max={64} value={Number(node.op.fields?.INDEX??1)}
          onChange={e=>modify({...node,op:{...node.op,fields:{INDEX:Number(e.target.value)}}})}/></label>}
        {opKey(node)==='component' && <p className="net-note">
          Visuals shows the layers inside this component after a run.
          {node.op.fields?.WEIGHTS==='shared' && ' Shared parameters count once, at the first use.'}
        </p>}
        {inputNode(node) && plan.kind==='chain' && <p className="net-note">
          This shape follows the training data. Setting it here creates an explicit Input block.
        </p>}
        {ports(node).map((text,i)=>pinSelector(node,i,text))}
        {Object.keys(args).map(k=>argument(node,k))}
        {Object.entries({...fieldOptions,...transformFields(opKey(node))}).map(([field,options])=>node.op.fields?.[field]!==undefined&&<label key={field}>
          {field.toLowerCase()}
          <select value={String(node.op.fields[field])} disabled={disabled} onChange={e=>modify({...node,
            op:{...node.op,fields:{...node.op.fields,[field]:e.target.value}}})}>
            {(field==='OP'&&opKey(node)==='op_binary'?['add','subtract','multiply','divide']:
              field==='OP'&&opKey(node)==='op_reduce'?['mean','sum','min','max']:
              field==='RETURN'&&opKey(node)==='module_scan'?['last','sequence','all']:options).map(o=><option key={o}>{o}</option>)}
          </select>
        </label>)}
        {['BIAS','CAUSAL','KEEP','TRAINABLE','DETACH'].map(field=>node.op.fields?.[field]!==undefined&&<label key={field}>{field.toLowerCase()}
          <input type="checkbox" checked={String(node.op.fields[field]).toLowerCase()==='true'} disabled={disabled}
            onChange={e=>modify({...node,op:{...node.op,fields:{...node.op.fields,[field]:e.target.checked}}})}/>
        </label>)}
        {['attention','multihead_attention','masked_attention'].includes(opKey(node))&&
          <label>Separate Q, K, V<input type="checkbox" disabled={disabled} checked={node.parents.length>=3} onChange={e=>{
            const mask=opKey(node)==='masked_attention'?[node.parents.at(-1)!]:[];
            modify({...node,parents:e.target.checked?[node.parents[0],'','',...mask]:[node.parents[0],...mask]});
          }}/></label>}
        {!inputNode(node)&&<label>Model output<input type="checkbox" disabled={disabled} checked={output>=0}
          onChange={e=>change({...plan,outputs:e.target.checked?[...plan.outputs,node.id]:plan.outputs.filter(id=>id!==node.id)})}/></label>}
        {!disabled&&!inner&&!inputNode(node)&&<label title="Shift-click layers to select a module">Select for module
          <input type="checkbox" checked={chosen.includes(node.id)} onChange={()=>toggle(node.id)}/></label>}
        <div className="net-row">
          {node.source&&<button disabled={dirty} onClick={()=>goTo(node.source)}>Show block</button>}
          {!disabled&&<button className="net-delete" onClick={()=>{change(removeNode(plan,node.id));select('');}}>Remove</button>}
        </div>
      </div>}
      {plan.locked?<p className="net-note">{plan.locked}</p>:<>
        <div className="net-tools">
          <div className="net-heading"><b>Add layer</b></div>
          <div className="net-toggle">
            <button aria-pressed={!branch} onClick={()=>toggleBranch(false)}><ListPlus size={16}/>Insert</button>
            <button aria-pressed={branch} onClick={()=>toggleBranch(true)}><Split size={16}/>Branch</button>
          </div>
          <p>{branch?'Start a path at the selected node.':'Add after selection or drop onto a node.'}</p>
          <input placeholder="Find a layer…" aria-label="Find a layer" type="search" value={search} onChange={e=>query(e.target.value)}/>
        </div>
        {(!search||/activation|formula|custom|silu/i.test(search))&&<button className="net-new" onClick={()=>setTool('formula')}><Plus size={16}/>Custom activation</button>}
        {plan.modules&&[...plan.modules.keys()].some(k=>!path.some(p=>p.name===k))&&<div className="net-group"><h4>Modules</h4>
          {[...plan.modules.keys()].filter(k=>!path.some(p=>p.name===k)).map(k=>libraryButton('module_call',k,k))}</div>}
        {plan.components.size>0 && <div className="net-group"><h4>Components</h4>
          {[...plan.components.keys()].map(name=>libraryButton('component',name,name))}</div>}
        {sections.map(([title,items])=>{
          const results=Object.entries(items).filter(([type,label])=>filters.every(w=>(title+' '+label+' '+type).toLowerCase().includes(w)));
          return !!results.length && <div className="net-group" key={title}>
            <h4>{title}</h4>{results.map(([type,name])=>libraryButton(type,name))}
          </div>;
        })}
      </>}

      {!disabled&&<button className="net-new" disabled={!!issue} onClick={()=>{
        try{inspectSample(sampleDefinition(state,plan));}catch(e){notify((e as Error).message);}
      }}>Test one sample</button>}
      {!dirty&&!inner&&<button className="net-new" disabled={busy} onClick={()=>create('None')}>+ New model</button>}
    </aside>
    {offer&&<div className="net-suggest" role="group" aria-label="Continue this connection">
      <div className="net-heading"><b>Connect {shapeText(sourceShape)}</b><button onClick={()=>suggest('')}>×</button></div>
      {(sourceShape?.length===3?['patchify','grid_to_tokens','window_attention','conv2d','up2d','globalavgpool2d','relu']:sourceShape?.length===2?
        ['multihead_attention','cls_token','learned_position','layernorm','linear','pool_tokens']:['linear','relu','tanh','op_parameter']).map(k=>{
          const next=makeNode(k,offer);
          const problem=checkNetwork(insertNode(plan,next)).problems.find(p=>p.node===next.id);
          return <button key={k} disabled={!!problem} title={problem?.message} onClick={()=>add(k,undefined,offer)}>{nodeName(next)}</button>;
        })}
    </div>}
    {plan.requiresRun ? <div className="network-canvas net-dynamic">
      <div className="net-start">
        <h2>{observed.length?'Inspect a run':'Run to see this network'}</h2>
        <p>These blocks can change the layers or connections at runtime. Run the program to see the network it builds for your inputs.</p>
        <div>
          {observed.length>0&&<button onClick={()=>{pick(observed[0].id);reset();}}>Show last run</button>}
          <button onClick={()=>goTo(plan.id)}>Edit in Blocks</button>
        </div>
      </div>
    </div> : <NetworkCanvas key={plan.id} marked={chosen} mark={inner?undefined:toggle}
      layout={(id,position)=>change({...plan,nodes:plan.nodes.map(n=>n.id===id?{...n,position}:n)})}
      suggest={id=>{select(id);setLink('');suggest(id);}} plan={plan} check={check} selected={selected} select={id=>{select(id);notify('');}}
      inspect={()=>{if (window.matchMedia('(max-width:675px)').matches) showTools(true);}}
      disabled={disabled} connect={connect} insert={add} link={link} setLink={setLink} focusId={focusId}/>}
    <div className={'net-foot'+(issue?' issue':'')}>
      {link?<><span>Choose an input port to connect.</span><button onClick={()=>setLink('')}>Cancel</button></>:
       notice?<span>{notice}</span>:
       issue?<><button onClick={()=>choose(issue.node)}>{check.problems.length} · {issue.message} {!projectable&&issue.hint}</button>
         {projectable&&!disabled&&<div className="net-fixes">
           {[0,1].map(i=><button key={i} onClick={()=>project(i)}>{i===0?'A':'B'} → Dense({branches![1-i]!.at(-1)})</button>)}
           <button onClick={()=>modify({...mismatch!,op:makeOp('graph_concat',mismatch!.op.id,{},{AXIS:blockScalar(-1,diagramId())})})}>Concat</button>
         </div>}</>:
       <span>{plan.locked?'Snapshot or linked expressions · edit the source in Blocks':dirty?'Unapplied changes · Apply to blocks to run or export.':'Drag a node to move it. Connect a bottom port to a top port. Select a layer to edit.'}</span>}
    </div>
  </section>;
}
