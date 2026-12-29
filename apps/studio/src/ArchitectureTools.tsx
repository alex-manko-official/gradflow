import {useMemo,useState, type ReactNode} from 'react';
import {expandedNetwork,axisNames,adjustAxes,insertAxis,renameAxes,estimateNetwork,linkedSizes,updateSize,
  dimensionModes,sizeTerm,sizeExpression,calculateSize,child,blockScalar,diagramId,setArg,literal,
  checkNetwork,nodeName,replaceLayer, type AxisOp,type NetworkPlan,type NetworkNode,type NetworkCheck,type DimensionMode} from '@gradflow/core';
import './architecture.css';

export function ToolDialog({title,close,children}:{title:string;close:()=>void;children:ReactNode}){
  return <dialog className="arch-dialog" aria-label={title} ref={d=>{if(d&&!d.open)d.showModal()}} onCancel={close}>
    <header><b>{title}</b><button onClick={close}>Close</button></header>{children}
  </dialog>
}

export function AxisEditor({plan,node,shape,done,close}:{plan:NetworkPlan;node:NetworkNode;shape:number[];done:(p:NetworkPlan,id:string)=>void;close:()=>void}){
  const [names,label]=useState(()=>axisNames(node,shape));
  const [axis,pick]=useState(0);
  const [action,mode]=useState<AxisOp['action']>('split');
  const [index,pos]=useState(0);
  const [count,setCount]=useState(2);
  const spec:AxisOp={type:'op_axis',action,axis,index,count};
  let next:ReturnType<typeof adjustAxes>|undefined,warning='';
  try{
    if(!Number.isInteger(index)||!Number.isInteger(count)||count<=0)throw new Error('Use whole numbers and a positive count.');
    next=adjustAxes(shape,names,spec);
  }catch(e){warning=(e as Error).message;}
  const number=({slice:'Length',split:'Inner size',merge:'Adjacent axes',tile:'Copies',repeat:'Copies per item',part:'Parts'} as Record<string,string>)[action];
  const target=({slice:'From index',move:'Destination',roll:'Shift',part:'Part index',unstack:'Slice index'} as Record<string,string>)[action];
  return <ToolDialog title="Edit axes" close={close}>
    <p>Rename an axis or drag its handle onto another row to move it. Batch stays separate.</p>
    <div className="axis-list">
      {shape.map((n,i)=><div key={i} className={axis===i?'active':''} onDragOver={e=>e.preventDefault()} onDrop={e=>{
        e.preventDefault(); const k=e.dataTransfer.getData('application/x-axis');
        if(k){mode('move');pick(Number(k));pos(i)}
      }}>
        <button draggable aria-label={'Select axis '+i} onDragStart={e=>e.dataTransfer.setData('application/x-axis',String(i))} onClick={()=>pick(i)}>⠿ {i}</button>
        <input aria-label={'Name axis '+i} onFocus={()=>pick(i)} value={names[i]} maxLength={36} onChange={e=>label(names.map((s,k)=>k===i?e.target.value:s))}/>
        <strong>{n}</strong>
      </div>)}
    </div>
    <div className="arch-controls">
      <label>Operation<select aria-label="Axis operation" value={action} onChange={e=>mode(e.target.value as AxisOp['action'])}>
        {['split','merge','move','insert','squeeze','slice','reverse','repeat','tile','roll','part','unstack'].map(k=><option key={k}>{k}</option>)}
      </select></label>
      {number&&<label>{number}<input type="number" min={1} value={count} onChange={e=>setCount(Number(e.target.value))}/></label>}
      {target&&<label>{target}<input type="number" value={index} onChange={e=>pos(Number(e.target.value))}/></label>}
    </div>
    <div className="arch-preview">{next?next.shape.map((n,i)=><span key={i}>{next!.names[i]} <b>{n}</b></span>):warning}</div>
    <footer><button onClick={()=>done({...plan,nodes:plan.nodes.map(n=>n.id===node.id?renameAxes(n,names):n)},node.id)}>Save names</button>
    <button className="net-apply" disabled={!next} onClick={()=>{
      const result=insertAxis(plan,node,spec,names,next!.names);done(result.plan,result.id);
    }}>Insert operation</button></footer>
  </ToolDialog>;
}

export function SizeEditor({plan,node,field,done,close}:{plan:NetworkPlan;node:NetworkNode;field:string;done:(p:NetworkPlan)=>void;close:()=>void}){
  const current=child(node.op,field), terms=linkedSizes(plan);
  const expr=current?.type==='gradflow_dimension'?current:null;
  const left=expr?.fields?.MODE==='value'?expr:child(expr,'A');
  const right=child(expr,'B');
  const [mode,pick]=useState<DimensionMode>((expr?.fields?.MODE as DimensionMode)??'value');
  const [a,setA]=useState(String(left?.fields?.NAME??''));
  const [b,setB]=useState(String(right?.fields?.NAME??''));
  const [av,numA]=useState(Number(child(left,'A')?.fields?.NUM??left?.fields?.NUM??current?.fields?.NUM??1));
  const [bv,numB]=useState(Number(child(right,'A')?.fields?.NUM??right?.fields?.NUM??2));
  const term=(name:string,value:number)=>name.trim()?sizeTerm(name.trim(),terms.get(name.trim())??value):blockScalar(value,diagramId());
  const operand=(title:string,name:string,set:(v:string)=>void,v:number,num:(v:number)=>void)=>
    <div className="arch-controls"><label>{title}<input list="arch-settings" maxLength={32} placeholder="Optional size name" value={name} onChange={e=>set(e.target.value)}/></label>
      <label>Value<input type="number" disabled={terms.has(name.trim())} value={terms.get(name.trim())??v} onChange={e=>num(Number(e.target.value))}/></label></div>;
  let value:number|undefined,error='';
  try{value=calculateSize(mode,terms.get(a.trim())??av,terms.get(b.trim())??bv)}catch(e){error=(e as Error).message}
  return <ToolDialog title={'Link size · '+field.toLowerCase()} close={close}>
    <p>Give a value a name to reuse it across layers. Change its value under Linked sizes in this model.</p>
    <datalist id="arch-settings">{[...terms].map(([name,v])=><option key={name} value={name}>{v}</option>)}</datalist>
    {operand('First size',a,setA,av,numA)}
    <div className="arch-controls"><label>Calculation<select value={mode} onChange={e=>pick(e.target.value as DimensionMode)}>
      {Object.entries(dimensionModes).map(([id,title])=><option value={id} key={id}>{title}</option>)}
    </select></label></div>
    {mode!=='round'&&mode!=='value'&&operand('Second size',b,setB,bv,numB)}
    <div className="arch-preview">{error||'Result · '+value}</div>
    <footer><button className="net-apply" disabled={!!error} onClick={()=>{
      const expr=sizeExpression(term(a,av),mode,term(b,bv));
      done({...plan,nodes:plan.nodes.map(n=>n.id===node.id?{...n,relative:n.relative===field?undefined:n.relative,op:setArg(n.op,field,expr)}:n)});
    }}>Set size</button></footer>
  </ToolDialog>
}
export function LinkedSizes({plan,change}:{plan:NetworkPlan;change:(p:NetworkPlan)=>void}){
  const sizes=linkedSizes(plan);
  return sizes.size?<div className="net-form"><div className="net-heading"><b>Linked sizes</b></div>
    {[...sizes].map(([key,v])=><label key={key}>{key}<input type="number" value={v} onChange={e=>change(updateSize(plan,key,Number(e.target.value)))}/></label>)}
  </div>:null;
}
export function Replacement({plan,node,items,done,close}:{plan:NetworkPlan;node:NetworkNode;items:[string,Record<string,string>][];done:(p:NetworkPlan)=>void;close:()=>void}){
  const [key,pick]=useState('linear');
  let next:NetworkPlan|undefined,problem='',out='';
  try{
    const module=key.startsWith('module:');
    next=replaceLayer(plan,node,module?'module_call':key,module?key.slice(7):undefined);
    const check=checkNetwork(next);
    problem=check.problems[0]?.message??'';
    out=check.details.get(node.id)?.shape?.join(' × ')??'Dynamic shape';
  }catch(e){problem=(e as Error).message}
  return <ToolDialog title={'Replace · '+nodeName(node)} close={close}>
    <p>Keep existing inputs and consumers. The new layer starts with its default settings.</p>
    <div className="arch-controls"><label>New layer<select value={key} onChange={e=>pick(e.target.value)}>
      {[...plan.modules?.keys()??[]].map(name=><option key={name} value={'module:'+name}>{name}</option>)}
      {items.map(([group,map])=><optgroup key={group} label={group}>{Object.entries(map).filter(([id])=>id!=='graph_input').map(([id,label])=><option key={id} value={id}>{label}</option>)}</optgroup>)}
    </select></label></div>
    <div className="arch-preview">{problem||'Output · '+out}</div>
    <footer><button className="net-apply" disabled={!next||!!problem} onClick={()=>done(next!)}>Replace layer</button></footer>
  </ToolDialog>
}

const bytes=(n:number)=>n<1024?n+' B':n<1048576?(n/1024).toFixed(1)+' KiB':(n/1048576).toFixed(2)+' MiB';
export function Budget({plan,check,choose}:{plan:NetworkPlan;check:NetworkCheck;choose:(id:string)=>void}){
  const [batch,size]=useState(0);
  let initial=1;
  try{initial=Number(literal(child(plan.train,'BATCH'),plan))||1}catch{ /* Unknown until run */ }
  const b=batch||initial;
  const [open,toggle]=useState(false);
  const info=useMemo(()=>{
    try{
      const base=estimateNetwork(plan,check,b);
      if(!open||!base.partial||check.problems.length||!plan.modules?.size)return base;
      try{
        const state={blocks:{languageVersion:0,blocks:[...plan.modules.values(),...plan.components.values()]}};
        const expanded=expandedNetwork(state,plan,false);
        const estimate=estimateNetwork(expanded,checkNetwork(expanded),b);
        if(!check.details.has(estimate.peakId))estimate.peakId=base.peakId;
        return estimate;
      }catch{return base}
    }catch{return null}
  },[plan,check,b,open]);
  if(!info)return null;
  return <details className="net-estimate" onToggle={e=>toggle(e.currentTarget.open)}><summary>Resources · {bytes(info.weights)} weights</summary>
    <label>Batch <input type="number" min="1" max="65536" value={b} onChange={e=>size(Math.max(1,Math.min(65536,Number(e.target.value))))}/></label>
    <dl>{Object.entries({'Parameters':check.params?.toLocaleString()??'…','Scores / sample':info.scores.toLocaleString(),'MACs / sample ≈':info.macs.toLocaleString(),
      'Activations':bytes(info.activations),'Adam state':bytes(2*info.weights),'Training estimate':bytes(info.training)}).map(([label,v])=>
        <div key={label}><dt>{label}</dt><dd>{v}</dd></div>)}</dl>
    <p>{info.partial?'Partial estimate. Expand modules to include internal operations. ':''}Float32 estimate excluding backend buffers.</p>
    {info.peak>4194304&&<p role="alert">Large activation. Try a smaller batch, larger patches or window attention.</p>}
    {info.peakId&&<button onClick={()=>choose(info.peakId)}>Find largest activation</button>}
  </details>
}
