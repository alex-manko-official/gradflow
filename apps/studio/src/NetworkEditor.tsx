import { useEffect, useMemo, useState } from 'react';
import { ACTIVATIONS, autoSource, blockScalar, child, checkNetwork, copyExpression, diagramId, inputNode,
  insertNode, makeNode, makeOp, nodeName, observedNetwork, opKey, ports, removeNode, setArg, starterNetwork, writeNetwork,
  type NetworkPlan, type NetworkNode, type WorkspaceState, type ChartSpec } from '@gradflow/core';
import { NetworkCanvas, networkColor, shapeText, tens } from './NetworkCanvas';
import './networkEditor.css';

const sections: [string,Record<string,string>][]=[
  ['Structure',{graph_input:'Input',linear:'Dense',graph_merge:'Add branches',graph_concat:'Concat',flatten:'Flatten',reshape:'Reshape',dropout:'Dropout',batchnorm:'BatchNorm'}],
  ['Activations',ACTIVATIONS],
  ['Convolution',{conv2d:'Conv2D',maxpool2d:'MaxPool2D',avgpool2d:'AvgPool2D',globalavgpool2d:'GlobalAvgPool2D',conv1d:'Conv1D',maxpool1d:'MaxPool1D',avgpool1d:'AvgPool1D',globalavgpool1d:'GlobalAvgPool1D'}],
  ['Sequences',{embedding:'Embedding',rnn:'RNN',lstm:'LSTM',gru:'GRU',positional_encoding:'Positional encoding',layernorm:'LayerNorm'}],
  ['Attention',{attention:'Attention',self_attention:'SelfAttention',multihead_attention:'MultiHeadAttention',masked_attention:'Masked attention',masked_mean:'Masked mean'}],
];

const args:Record<string,string>={
  UNITS:'Units',SHAPE:'Sample shape',WIDTH:'Width',AXIS:'Axis',RATE:'Dropout rate',FILTERS:'Filters',
  KERNEL:'Kernel size',STRIDE:'Stride',SIZE:'Pool size',HEADS:'Heads',VOCAB:'Vocabulary',DIM:'Vector size',
};
const fieldOptions:Record<string,string[]>={
  OP:['add','subtract','average','multiply'],PADDING:['valid','same'],RETURN:['last','sequence'],WEIGHTS:['own','shared'],
};
interface Props {
  state:WorkspaceState;
  plans:NetworkPlan[];
  snapshots:ChartSpec[];
  busy:boolean;
  onApply:(state:WorkspaceState)=>void;
  onDirty:(dirty:boolean)=>void;
  goTo:(id?:string)=>void;
}
export default function NetworkEditor({state,plans,snapshots,busy,onApply,onDirty,goTo}:Props){
  const observed=useMemo(()=>snapshots.map((c,i)=>observedNetwork(c,i,state)),[snapshots,state]);
  const all=[...plans,...observed];
  const [picked,pick]=useState('');
  const [edits,record]=useState<NetworkPlan[]>([]);
  const [selected,select]=useState('');
  const [focusId,focus]=useState<{id:string}>();
  const [link,setLink]=useState('');
  const [notice,notify]=useState('');
  const [branch,toggleBranch]=useState(false);
  const [search,query]=useState('');
  const [mobileTools,showTools]=useState(false);
  const plan=edits.at(-1) ?? all.find(p=>p.id===picked) ?? plans.find(p=>!p.locked) ?? observed[0] ?? plans[0];
  const dirty=edits.length>0;
  const disabled=busy||!!plan?.locked;
  const check=useMemo(()=>plan?checkNetwork(plan):undefined,[plan]);
  const node=plan?.nodes.find(n=>n.id===selected);
  const detail=check?.details.get(selected);
  const inputs=plan?.nodes.filter(inputNode)??[];
  const grouped=plan?.nodes.some(n=>opKey(n)==='component');
  const output=plan?.outputs.indexOf(selected)??-1;
  const issue=plan?.locked ? undefined : check?.problems.find(p=>p.node===selected)??check?.problems[0];
  const choose=(id:string)=>{select(id);focus({id});};
  const reset=()=>{
    onDirty(false);record([]);select('');setLink('');notify('');toggleBranch(false);
  };
  const change=(p:NetworkPlan)=>{
    record(prev=>[...prev.slice(-39),p]); onDirty(true); notify(''); setLink('');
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
    if (component) {
      const w=Number(plan.components.get(component)?.fields?.DEFAULT_WIDTH ?? 8);
      created.op=setArg(created.op,'WIDTH',blockScalar(w,diagramId()));
    }
    const p=insertNode(plan,created,branch);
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
      const next=writeNetwork(state,plan);
      onApply(next);
      pick(plan.id);reset();notify('Applied to Blocks');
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
  if(!plan || !check) return <div className="network-editor empty">
    <div className="net-start">
      <div className="net-sketch" aria-hidden="true"><i/><i/><i/></div>
      <h2>Build a network</h2>
      <p>Start with a connected model and its training blocks, or wire your own layers from a blank input.</p>
      <div>{['XOR','Iris','Spiral','Blobs','None'].map(k=><button key={k} disabled={busy} onClick={()=>create(k)}>{k==='None'?'Blank graph':k}</button>)}</div>
      <p>Models built by loops, functions or loaded files appear here after you run the program.</p>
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
    const editable=!value || ['math_number','text'].includes(value.type);
    const option= inputNode(n)?source:k==='UNITS'&&opKey(n)==='linear'?target:undefined;
    const loss=plan.losses?.[head] ?? plan.losses?.[0];
    const mode=head<0?'hidden':loss==='bce'?'binary':loss==='crossentropy'?'classes':loss?'regression':'output';
    const set=(v:string|number)=>modify({...n,op:setArg(n.op,k,blockScalar(v,diagramId()))});
    return <div className="net-argument" key={k}><span>{args[k]}</span>
      {editable?<input type={k==='SHAPE'?'text':'number'} aria-label={args[k]} step={k==='RATE'?0.05:1}
        value={String(value?.fields?.NUM ?? value?.fields?.TEXT ?? '')} disabled={disabled}
        onChange={e=>set(k==='SHAPE'?e.target.value:Number(e.target.value))}/>:
        <span className="net-expr">{auto?'Auto':'Blocks'}</span>}
      {!disabled && option && editable && <button className="net-inline" onClick={()=>modify({...n,op:setArg(n.op,k,
        makeOp(inputNode(n)?'auto_shape':'auto_size',diagramId(),inputNode(n)?{}:{MODE:mode},{DATA:copyExpression(option)}))})}>Auto</button>}
      {!disabled && auto && <button className="net-inline" onClick={()=>set(k==='SHAPE'?(detail?.shape??[2]).join(', '):detail?.shape?.at(-1)??8)}>Manual</button>}
    </div>;
  }
  const filters=search.toLowerCase().trim().split(/\s+/);
  const libraryButton=(type:string,label:string,component?:string)=>
    <button key={component||type} draggable disabled={disabled} className="net-add" aria-label={'Add '+label}
      onDragStart={e=>e.dataTransfer.setData('application/gradflow-layer',JSON.stringify([type,component]))}
      onClick={()=>add(type,component)}><i style={{background:networkColor(type)}}/>{label}<span>+</span></button>;
  return <section className={'network-editor'+(mobileTools?' tools-open':'')} aria-label="Network editor">
    <div className="network-toolbar">
      <button className="net-mobile-tools" onClick={()=>showTools(!mobileTools)}>{mobileTools?'Canvas':'Layers'}</button>
      {plan.kind==='fresh'?<strong>{plan.preset==='None'?'Blank graph':plan.preset+' · new model'}</strong>:
        <select aria-label="Choose model" value={plan.id} disabled={dirty} onChange={e=>{pick(e.target.value);reset();}}>
          {all.map(item=><option key={item.id} value={item.id}>{item.name}{item.kind==='observed'?'':item.locked?' · blocks':' · editable'}</option>)}
        </select>}
      <span className="net-totals">{plan.requiresRun?'Dynamic model':(plan.nodes.length-inputs.length)+(grouped?' layer blocks':' layers')+' · '+tens(check.params)+' params'}</span>
      <div className="net-actions">
        <button disabled={disabled||!dirty} onClick={()=>{if(edits.length===1)reset();else {record(edits.slice(0,-1));setLink('');notify('');}}}>Undo</button>
        {dirty && <button onClick={reset}>Discard</button>}
        <button className="net-apply" disabled={disabled||!dirty||!!issue} onClick={save}>Apply to blocks</button>
      </div>
    </div>
    <aside className="net-library">
      {node && detail && <div className="net-form">
        <div className="net-heading"><b>{nodeName(node)}</b><button title="Close properties" onClick={()=>select('')}>×</button></div>
        <div className="net-description">{shapeText(detail.shape)} · {tens(detail.params)} params</div>
        {opKey(node)==='component' && <p className="net-note">
          Visuals shows the layers inside this component after a run.
          {node.op.fields?.WEIGHTS==='shared' && ' Shared parameters count once, at the first use.'}
        </p>}
        {inputNode(node) && plan.kind==='chain' && <p className="net-note">
          This shape follows the training data. Setting it here creates an explicit Input block.
        </p>}
        {ports(node).map((text,i)=>pinSelector(node,i,text))}
        {Object.keys(args).map(k=>argument(node,k))}
        {Object.entries(fieldOptions).map(([field,options])=>node.op.fields?.[field]!==undefined&&<label key={field}>
          {field.toLowerCase()}
          <select value={String(node.op.fields[field])} disabled={disabled} onChange={e=>modify({...node,
            op:{...node.op,fields:{...node.op.fields,[field]:e.target.value}}})}>
            {options.map(o=><option key={o}>{o}</option>)}
          </select>
        </label>)}
        {['BIAS','CAUSAL'].map(field=>node.op.fields?.[field]!==undefined&&<label key={field}>{field.toLowerCase()}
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
        <div className="net-row">
          {node.source&&<button disabled={dirty} onClick={()=>goTo(node.source)}>Show block</button>}
          {!disabled&&<button className="net-delete" onClick={()=>{change(removeNode(plan,node.id));select('');}}>Remove</button>}
        </div>
      </div>}
      {plan.locked?<p className="net-note">{plan.locked}</p>:<>
        <div className="net-tools">
          <div className="net-heading"><b>Add layer</b></div>
          <div className="net-toggle">
            <button aria-pressed={!branch} onClick={()=>toggleBranch(false)}>Insert</button>
            <button aria-pressed={branch} onClick={()=>toggleBranch(true)}>Branch</button>
          </div>
          <p>{branch?'Start a path at the selected node.':'Add after selection or drop onto a node.'}</p>
          <input placeholder="Find a layer…" aria-label="Find a layer" type="search" value={search} onChange={e=>query(e.target.value)}/>
        </div>
        {plan.components.size>0 && <div className="net-group"><h4>Components</h4>
          {[...plan.components.keys()].map(name=>libraryButton('component',name,name))}</div>}
        {sections.map(([title,items])=>{
          const results=Object.entries(items).filter(([type,label])=>filters.every(w=>(title+' '+label+' '+type).toLowerCase().includes(w)));
          return !!results.length && <div className="net-group" key={title}>
            <h4>{title}</h4>{results.map(([type,name])=>libraryButton(type,name))}
          </div>;
        })}
      </>}
      {!dirty&&<button className="net-new" disabled={busy} onClick={()=>create('None')}>+ New model</button>}
    </aside>
    {plan.requiresRun ? <div className="network-canvas net-dynamic">
      <div className="net-start">
        <h2>{observed.length?'Inspect a run':'Run to see this network'}</h2>
        <p>These blocks can change the layers or connections at runtime. Run the program to see the network it builds for your inputs.</p>
        <div>
          {observed.length>0&&<button onClick={()=>{pick(observed[0].id);reset();}}>Show last run</button>}
          <button onClick={()=>goTo(plan.id)}>Edit in Blocks</button>
        </div>
      </div>
    </div> : <NetworkCanvas key={plan.id} plan={plan} check={check} selected={selected} select={id=>{select(id);notify('');}}
      inspect={()=>{if (window.matchMedia('(max-width:675px)').matches) showTools(true);}}
      disabled={disabled} connect={connect} insert={add} link={link} setLink={setLink} focusId={focusId}/>}
    <div className={'net-foot'+(issue?' issue':'')}>
      {link?<><span>Choose an input port to connect.</span><button onClick={()=>setLink('')}>Cancel</button></>:
       notice?<span>{notice}</span>:
       issue?<button onClick={()=>choose(issue.node)}>{check.problems.length} · {issue.message} {issue.hint}</button>:
       <span>{plan.locked?'Snapshot or linked expressions · edit the source in Blocks':dirty?'Unapplied changes · Apply to blocks to run or export.':'Drag a node to move it. Connect a bottom port to a top port. Select a layer to edit.'}</span>}
    </div>
  </section>;
}
