import { blockScalar, child, diagramId, makeOp, moduleSettings, opKey, setArg, type AstBlock,
  type NetworkNode, type NodeInfo } from '@gradflow/core';
import { shapeText } from './NetworkCanvas';

function readSettings(op:AstBlock) {
  const block=child(op,'SETTINGS');
  const settings=new Map<string,number>();
  if(!block)return settings;
  if(block.type!=='gradflow_dict')return;
  for(const key of Object.keys(block.inputs??{}).filter(k=>k.startsWith('KEY'))){
    const value=child(block,'VALUE'+key.slice(3)),name=child(block,key);
    if(value?.type!=='math_number'||name?.type!=='text')return;
    settings.set(String(name.fields?.TEXT),Number(value.fields?.NUM));
  }
  return settings;
}
function withSettings(op:AstBlock,settings:Map<string,number>){
  const count=settings.size;
  if(!count){
    const inputs={...op.inputs};
    delete inputs.SETTINGS;
    return {...op,inputs};
  }
  const dict=makeOp('dict',diagramId(),{COUNT:count});
  dict.extraState={count};
  Array.from(settings).forEach(([name,value],i)=>{
    dict.inputs!['KEY'+i]={block:blockScalar(name,diagramId())};
    dict.inputs!['VALUE'+i]={block:blockScalar(value,diagramId())};
  });
  return setArg(op,'SETTINGS',dict);
}
export default function ModuleProperties({node,def,info,modify,selectOutput,disabled}:{
  node:NetworkNode;def:AstBlock;info:NodeInfo;modify:(node:NetworkNode)=>void;
  selectOutput:(index:number)=>void;disabled:boolean;
}){
  const {op,parents}=node;
  const scan=opKey(node)==='module_scan';
  const labels=String(def.fields?.LABELS??'').split(',');
  const names=String(def.fields?.RETURNS??'').split(',');
  const ports=Array.from({length:Math.min(64,Number(def.fields?.INPUTS??1))},(_,i)=>labels[i]?.trim()||'In '+(i+1));
  const initial=!!child(op,'STATE'),mask=!!child(op,'MASK');
  const settings=readSettings(op);
  function configure(enable:boolean,state:boolean,keep:boolean){
    const inputs={...op.inputs},fields={...op.fields};
    delete inputs.TIMES;delete inputs.STATE;delete inputs.MASK;
    delete fields.RETURN;delete fields.DETACH;
    const portNames=enable?['Steps',...state?ports.slice(1):[],...keep?['Mask']:[]]:ports;
    const sources=[parents[0]];
    if(enable){
      fields.RETURN=op.fields?.RETURN??'last';
      fields.DETACH=op.fields?.DETACH??false;
      if(state)inputs.STATE={block:blockScalar(0,diagramId())};
      if(keep)inputs.MASK={block:blockScalar(0,diagramId())};
    }
    if(!enable||state)ports.slice(1).forEach((_,i)=>sources.push(!scan||initial?parents[i+1]??'':''));
    if(enable&&keep)sources.push(mask?parents.at(-1)!:'');
    modify({...node,portNames,parents:sources,op:{...op,inputs,fields,type:enable?'gradflow_module_scan':'gradflow_module_call'}});
  }
  return <>
    {ports.length>=2&&<label>Scan over time<input type="checkbox" checked={scan} disabled={disabled}
      onChange={e=>configure(e.target.checked,parents.slice(1).some(Boolean),false)}/></label>}
    {scan&&<>
      <label>Initial state from graph<input type="checkbox" checked={initial} disabled={disabled}
        onChange={e=>configure(true,e.target.checked,mask)}/></label>
      <label>Step mask<input type="checkbox" checked={mask} disabled={disabled}
        onChange={e=>configure(true,initial,e.target.checked)}/></label>
    </>}
    {settings&&Array.from(moduleSettings(def)).map(([key,fallback])=>
      <label key={key}>{key}<input type="number" step="any" value={settings.get(key)??''} placeholder={String(fallback??'Auto')}
        disabled={disabled} onChange={e=>{
          if(e.target.value==='')settings.delete(key);else settings.set(key,Number(e.target.value));
          modify({...node,op:withSettings(op,settings)});
        }}/></label>)}
    {info.results&&info.results.length>1&&<div className="net-module-actions">
      {info.results.map((s,i)=><button disabled={disabled} key={i} onClick={()=>selectOutput(i+1)}>
        {scan?(i===0?'Sequence':ports[i]):names[i]?.trim()||'Output '+(i+1)} {shapeText(s)}
      </button>)}
    </div>}
  </>;
}
