import type { AstBlock } from './interpreter';
import { child, literal, blockScalar, makeOp, setArg, type NetworkNode, type NetworkPlan, type NetworkCheck } from './blueprint';
import { diagramId, insertNode, makeNode } from './networkEdit';
import { checkNetwork, inputNode, opKey } from './networkCheck';
import { mathLayout, type MathLayer } from './mathLayers';
import type {DimensionMode} from './dimensions';

type Tagged=AstBlock&{data?:string};
export function axisNames(n:NetworkNode,shape:number[]){
  const data=(n.op as Tagged).data;
  if(typeof data==='string'&&data.startsWith('gf-axes:')){
    try{
      const names=JSON.parse(data.slice(8));
      if(Array.isArray(names)&&names.length===shape.length&&names.every(s=>typeof s==='string'&&s.length<=36))
        return names as string[];
    }catch{ /* Keep the inferred labels for old projects. */ }
  }
  if(opKey(n)==='op_parameter'&&shape.length===2)return ['Rows','Columns'];
  if(opKey(n)==='op_split_heads')return ['Heads','Tokens','Features'];
  if(opKey(n)==='window_partition')return ['Windows','Tokens','Features'];
  if(shape.length===3)return ['Height','Width','Channels'];
  if(shape.length===2)return ['Tokens','Features'];
  if(shape.length===1)return ['Features'];
  return shape.map((_,i)=>'Axis '+i);
}
export function renameAxes(node:NetworkNode,names:string[]){
  return {...node,op:{...node.op,data:'gf-axes:'+JSON.stringify(names.map((s,i)=>s.trim().slice(0,36)||'Axis '+i))}};
}
type AxisLayer=Extract<MathLayer,{type:'op_axis'}>;
export type AxisOp=Omit<AxisLayer,'action'>&{action:AxisLayer['action']|'insert'|'squeeze'|'slice'};
function axisSpec(spec:AxisOp):MathLayer{
  const {action,axis,index,count}=spec;
  if(action==='insert'||action==='squeeze')return {type:action==='insert'?'op_expand':'op_squeeze',axis};
  if(action==='slice')return {type:'op_slice',axis,start:index,size:count};
  return {...spec,action};
}
export function adjustAxes(shape:number[],labels:string[],spec:AxisOp){
  const next=mathLayout(axisSpec(spec),[shape]).shape, names=labels.slice(), i=spec.axis;
  switch(spec.action){
    case 'insert':names.splice(i,0,'New axis');break;
    case 'squeeze':names.splice(i,1);break;
    case 'move':names.splice(spec.index,0,names.splice(i,1)[0]);break;
    case 'split':names.splice(i,1,labels[i]+' groups',labels[i]+' within');break;
    case 'merge':names.splice(i,spec.count,labels.slice(i,i+spec.count).join(' × '));break;
    case 'unstack':if(labels.length>1)names.splice(i,1);break;
  }
  return {shape:next,names};
}
export function insertAxis(plan:NetworkPlan,source:NetworkNode,spec:AxisOp,labels:string[],next:string[]){
  const op=axisSpec(spec);
  const layer=makeNode(op.type,source.id);
  if(op.type==='op_axis')layer.op.fields={ACTION:op.action};
  for(const key of Object.keys(layer.op.inputs??{})){
    const value=(op as Record<string,unknown>)[key.toLowerCase()];
    layer.op=setArg(layer.op,key,blockScalar(Number(value),diagramId()));
  }
  const named={...plan,nodes:plan.nodes.map(n=>n.id===source.id?renameAxes(n,labels):n)};
  return {plan:insertNode(named,renameAxes(layer,next)),id:layer.id};
}

export function sizeTerm(name:string,value:number){
  return makeOp('dimension',diagramId(),{NAME:name,MODE:'value'},{A:blockScalar(value,diagramId()),B:blockScalar(1,diagramId())});
}
export function sizeExpression(a:AstBlock,mode:DimensionMode,b:AstBlock){
  return mode==='value'?a:makeOp('dimension',diagramId(),{NAME:'result',MODE:mode},{A:a,B:b});
}
export function linkedSizes(plan:NetworkPlan){
  const result=new Map<string,number>();
  const visit=(b:AstBlock|null,depth=0)=>{
    if(!b||depth>12||b.type!=='gradflow_dimension')return;
    if(b.fields?.MODE==='value'){
      const value=child(b,'A');
      if(value?.type==='math_number')result.set(String(b.fields.NAME),Number(value.fields?.NUM));
    }else for(const k of ['A','B'])visit(child(b,k),depth+1);
  };
  for(const n of plan.nodes)for(const k of Object.keys(n.op.inputs??{}))visit(child(n.op,k));
  return result;
}
export function updateSize(plan:NetworkPlan,name:string,value:number){
  function edit(b:AstBlock,depth=0):AstBlock{
    if(depth>12)return b;
    if(b.type==='gradflow_dimension'&&b.fields?.MODE==='value'&&b.fields?.NAME===name&&child(b,'A')?.type==='math_number')
      return setArg(b,'A',blockScalar(value,diagramId()));
    for(const k of Object.keys(b.inputs??{})){
      const term=child(b,k);
      if(term?.type==='gradflow_dimension')b=setArg(b,k,edit(term,depth+1));
    }
    return b;
  }
  return {...plan,nodes:plan.nodes.map(n=>({...n,op:edit(n.op)}))};
}
export function replaceLayer(plan:NetworkPlan,source:NetworkNode,key:string,component?:string) {
  const next=makeNode(key,undefined,component);
  if(inputNode(source)||source.parents.length!==next.parents.length)throw new Error('Choose a layer with the same number of inputs.');
  const replacement:NetworkNode={...source,op:next.op,portNames:undefined,relative:undefined};
  if(key==='linear'){
    const d=checkNetwork(plan).details.get(source.id)?.shape?.at(-1);
    if(d)replacement.op=setArg(next.op,'UNITS',blockScalar(d,diagramId()));
  }
  if(key==='module_call'){
    const def=plan.modules?.get(component!);
    if(!def||Number(def.fields?.INPUTS)!==1||Number(def.fields?.OUTPUTS)!==1)throw new Error('Use a single-input, single-output module.');
  }
  return {...plan,nodes:plan.nodes.map(n=>n.id===source.id?replacement:n)};
}
export function estimateNetwork(plan:NetworkPlan,report:NetworkCheck,batch:number){
  let activations=0, scores=0, macs=0, peak=0,peakId='',partial=false;
  const product=(a:number[])=>a.reduce((n,k)=>n*k,1);
  const operators=new Map(plan.nodes.map(n=>[n.id,opKey(n)]));
  for(const node of report.order){
    const info=report.details.get(node.id);
    const out=info?.shape;
    if(!out){partial=true;continue;}
    const size=product(out);
    const input=report.details.get(node.parents[0])?.shape;
    const key=opKey(node);
    const arg=(k:string,fallback=1)=>Number(literal(child(node.op,k),plan))||fallback;
    let matrix=0;
    if(input&&['attention','self_attention','multihead_attention','masked_attention'].includes(key)){
      const q=input[0], k=node.parents.length>=3?report.details.get(node.parents[1])?.shape?.[0]??q:q;
      matrix=arg('HEADS')*q*k;
      macs+=2*q*k*input[1]+(info?.params??0)*q;
    }else if(key==='window_attention'&&input){
      matrix=input[0]*input[1]*arg('PH')*arg('PW')*arg('HEADS');
      macs+=2*matrix*input[2]/arg('HEADS')+(info?.params??0)*input[0]*input[1];
    }else if(key==='op_similarity'){matrix=size;macs+=size*(input?.at(-1)??1);}
    else if(key==='linear'||key==='dense'||key==='op_matmul'){
      if(key==='op_matmul'&&operators.get(node.parents[1])==='op_permute')scores+=size;
      macs+=size*(input?.at(-1)??1);
    }
    else if(key==='conv2d')macs+=size*arg('KERNEL')**2*(input?.at(-1)??1);
    else if(key.startsWith('module_')||key==='component'||node.observed)partial=true;
    activations+=size;
    scores+=matrix;
    if(size+matrix>peak){peak=size+matrix;peakId=node.id;}
  }
  const weights=(report.params??0)*4;
  return {activations:activations*batch*4,weights,scores,macs,peakId,peak:peak*batch,
    training:4*weights+(2*activations+2*scores)*batch*4,partial:partial||report.params===null};
}
