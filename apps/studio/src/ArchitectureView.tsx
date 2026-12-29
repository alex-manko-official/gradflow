import {useMemo,useState} from 'react';
import {checkNetwork,collapseGroups,expandedNetwork, type NetworkPlan,type WorkspaceState} from '@gradflow/core';
import {NetworkCanvas,shapeText,tens} from './NetworkCanvas';

export function ArchitectureView({state,plan,close,apply}:{state:WorkspaceState;plan:NetworkPlan;close:()=>void;apply:(next:NetworkPlan)=>void}){
  const [level,setLevel]=useState('Simple'),[selected,select]=useState('');
  const preview=useMemo(()=>{
    try{
      if(level==='Simple')return collapseGroups(plan,checkNetwork(plan));
      if(level==='Detailed'&&!plan.nodes.some(n=>/module_(call|repeat)$/.test(n.op.type)))return {plan,check:checkNetwork(plan)};
      const next=expandedNetwork(state,plan,level==='Mathematical');
      return {plan:next,check:checkNetwork(next)};
    }catch(e){return {error:(e as Error).message}}
  },[level,state,plan]);
  const info=preview.check?.details.get(selected);
  return <dialog className="network-breakdown" aria-label="Architecture view" onCancel={close} ref={d=>{if(d&&!d.open)d.showModal()}}>
    <header>
      <div className="net-toggle">{['Simple','Detailed','Mathematical'].map(mode=><button key={mode}
        onClick={()=>{setLevel(mode);select('')}} aria-pressed={mode===level}>{mode}</button>)}</div>
      <button onClick={close}>Close</button>
    </header>
    {preview.plan?<NetworkCanvas plan={preview.plan} check={preview.check} key={level} selected={selected} select={select}
      inspect={()=>{}} disabled link="" setLink={()=>{}} connect={()=>{}} insert={()=>{}}/>:<p>{preview.error}</p>}
    <footer>
      <span>{info?<b>{info.name} · {shapeText(info.shape)} · {tens(info.params)} parameters</b>:
        preview.plan&&<b>{preview.plan.nodes.length} nodes · {tens(preview.check.params)} parameters</b>}
      {level==='Simple'?'Saved groups are collapsed. The network stays editable in the main view.':
        'Independent calls expand with their current dimensions. Editing a copy uses fresh weights.'}</span>
      {level!=='Simple'&&plan!==preview.plan&&<button className="net-apply" disabled={!preview.plan} onClick={()=>apply(preview.plan!)}>Edit as draft</button>}
    </footer>
  </dialog>
}
