/** Draft-only transformations. Rebuilding the graph never touches a training frame. */
import {type NetworkNode,type NetworkPlan,type NetworkCheck,blockScalar,child,literal,setArg} from './blueprint';
import {diagramId,makeNode,copyExpression} from './networkEdit';
import {checkNetwork,inputNode,opKey} from './networkCheck';
import {expandModule} from './moduleEdit';
import type {WorkspaceState} from './interpreter';

const primitives=['linear','cls_token','attention','self_attention','multihead_attention'];
export function canExpand(node:NetworkNode){return primitives.includes(opKey(node));}
function validate(next:NetworkPlan){
  const report=checkNetwork(next);
  if(report.problems.length)throw new Error(report.problems[0].message);
  return next;
}

export function expandOperation(plan:NetworkPlan,id:string):NetworkPlan{
  const source=plan.nodes.find(n=>n.id===id);
  if(!source||!canExpand(source))throw new Error('Choose a Dense, CLS or attention layer.');
  const report=checkNetwork(plan);
  const x=source.parents[0];
  const shape=report.details.get(x)?.shape;
  if(!shape)throw new Error('Set the input shape first.');
  const width=shape.at(-1)!;
  const key=opKey(source), made:NetworkNode[]=[];
  const add=(type:string,parents:string[],args:Record<string,string|number>={},fields:Record<string,string>={},caption?:string)=>{
    const node=makeNode(type);
    node.parents=parents;
    node.caption=caption;
    for(const [k,v] of Object.entries(args))node.op=setArg(node.op,k,blockScalar(v,diagramId()));
    node.op.fields={...node.op.fields,...fields};
    made.push(node);
    return node.id;
  };
  if(key==='linear'){
    const units=report.details.get(id)?.shape?.at(-1);
    if(!units)throw new Error('Set a numeric output width first.');
    const w=add('op_parameter',[x],{SHAPE:'in, '+units},{NAME:'matrix',INIT:'xavier'});
    const b=add('op_parameter',[x],{SHAPE:String(units)},{NAME:'bias',INIT:'zeros'});
    const product=add('op_matmul',[x,w]);
    add('op_binary',[product,b],{},{OP:'add'});
  }else if(key==='cls_token'){
    const token=add('op_parameter',[x],{SHAPE:'1, in'},{NAME:'cls',INIT:'normal'});
    add('graph_concat',[token,x],{AXIS:0});
  }else{
    const heads=key==='multihead_attention'?Number(literal(child(source.op,'HEADS'),plan)):1;
    const projected=key!=='attention';
    const branch=(input:string,role:string)=>{
      const projection=projected?add('linear',[input],{UNITS:width},{},role):input;
      return heads===1?projection:add('op_split_heads',[projection],{HEADS:heads});
    };
    const q=branch(x,'Query'),k=branch(source.parents[1]??x,'Key'),v=branch(source.parents[2]??x,'Value');
    const transposed=add('op_permute',[k],{ORDER:heads===1?'1, 0':'0, 2, 1'});
    const scores=add('op_matmul',[q,transposed]);
    const scaled=add('op_scale',[scores],{FACTOR:1/Math.sqrt(width/heads)});
    const probability=add('op_softmax',[scaled],{AXIS:-1});
    const mixed=add('op_matmul',[probability,v]);
    const joined=heads===1?mixed:add('op_merge_heads',[mixed]);
    if(projected)add('linear',[joined],{UNITS:width},{},'Output projection');
  }
  const last=made.at(-1)!;
  Object.assign(last,{id,variable:source.variable,caption:source.caption});
  last.op.id=id;
  return validate({...plan,nodes:plan.nodes.flatMap(n=>n.id===id?made:[n])});
}

export function unfoldModule(state:WorkspaceState,plan:NetworkPlan,id:string){
  const node=plan.nodes.find(n=>n.id===id)!;
  if(opKey(node)==='module_call')return validate(expandModule(state,plan,id));
  const times=Number(literal(child(node.op,'TIMES'),plan));
  if(node.parents.length!==1||Number(plan.modules?.get(String(node.op.fields?.NAME))?.fields?.OUTPUTS)!==1||
    !Number.isInteger(times)||times<1||times>256)throw new Error('Unroll one input and output with a fixed repeat count.');
  const calls:NetworkNode[]=[];
  for(let i=0;i<times;i++){
    const op=copyExpression(node.op);
    op.type='gradflow_module_call';
    if(op.inputs)delete op.inputs.TIMES;
    calls.push({id:i===times-1?id:diagramId(),parents:i?[calls[i-1].id]:node.parents,op});
  }
  let next={...plan,nodes:plan.nodes.flatMap(n=>n.id===id?calls:[n])};
  for(const call of calls)next=expandModule(state,next,call.id);
  return validate(next);
}
export function expandedNetwork(state:WorkspaceState,source:NetworkPlan,math:boolean){
  let plan=source;
  for(let i=0;i<256;i++){
    const call=plan.nodes.find(n=>['module_call','module_repeat'].includes(opKey(n))&&n.op.fields?.WEIGHTS!=='shared');
    if(!call)break;
    plan=unfoldModule(state,plan,call.id);
  }
  if(math){
    for(const n of plan.nodes.filter(n=>canExpand(n)&&opKey(n)!=='linear'))plan=expandOperation(plan,n.id);
    for(const n of plan.nodes.filter(n=>opKey(n)==='linear'))plan=expandOperation(plan,n.id);
  }
  if(source===plan)throw new Error('No more independent layers to expand at this level. Open shared definitions individually.');
  return validate(plan);
}

export function groupLayers(plan:NetworkPlan,ids:string[],name:string){
  const group={name:name.trim().slice(0,60)||'Layer group',id:diagramId()};
  const next={...plan,nodes:plan.nodes.map(n=>ids.includes(n.id)&&!inputNode(n)?{...n,group}:n)};
  const hidden=collapseGroups(next,checkNetwork(next));
  if(!hidden.groups.has(group.id))throw new Error('Select a connected group without paths that leave and re-enter it.');
  return next;
}

/** Fold a projection for display, keeping the complete editable graph as the source. */
export function collapseGroups(plan:NetworkPlan,report:NetworkCheck){
  const groups=new Map<string,NetworkNode[]>();
  for(const n of report.order)if(n.group&&!inputNode(n)){
    if(!groups.has(n.group.id))groups.set(n.group.id,[]);
    groups.get(n.group.id)!.push(n);
  }
  const redirect=new Map<string,string>();
  for(const [id,nodes] of groups){
    const members=new Set(nodes.map(n=>n.id));
    const first=nodes[0];
    const touched=new Set([first.id]);
    for(let i=0;i<nodes.length;i++){
      const before=touched.size;
      for(const node of nodes)if(touched.has(node.id)||node.parents.some(p=>touched.has(p))){
        touched.add(node.id);
        for(const p of node.parents)if(members.has(p))touched.add(p);
      }
      if(before===touched.size)break;
    }
    const descendants=new Set<string>();
    let safe=nodes.length>1&&touched.size===members.size;
    for(const n of report.order){
      if(members.has(n.id)){if(n.parents.some(p=>descendants.has(p)))safe=false;}
      else if(n.parents.some(p=>members.has(p)||descendants.has(p)))descendants.add(n.id);
    }
    if(!safe){groups.delete(id);continue;}
    for(const n of nodes)redirect.set(n.id,first.id);
  }
  const link=(p:string)=>redirect.get(p)??p;
  const details=new Map(report.details);
  const nodes=report.order.filter(n=>link(n.id)===n.id).map(n=>{
    const members=n.group&&groups.get(n.group.id);
    if(!members)return {...n,parents:n.parents.map(link)};
    const parents=[...new Set(members.flatMap(m=>m.parents).map(link).filter(p=>p!==n.id))];
    const outputs=members.filter(m=>plan.outputs.includes(m.id)||plan.nodes.some(o=>link(o.id)!==n.id&&o.parents.includes(m.id)));
    const shape=outputs.length===1?details.get(outputs[0].id)?.shape??null:null;
    const params=members.reduce((v,m)=>v+(details.get(m.id)?.params??0),0);
    details.set(n.id,{...details.get(n.id)!,name:n.group!.name,shape,params,results:outputs.map(o=>details.get(o.id)?.shape??null)});
    return {...n,caption:members.length+' layers',parents,portNames:parents.map((_,i)=>'In '+(i+1))};
  });
  const order:NetworkNode[]=[];
  const todo=new Set(nodes);
  while(todo.size){
    const active=new Set(Array.from(todo,n=>n.id));
    for(const n of todo)if(!n.parents.some(p=>active.has(p))){
      details.set(n.id,{...details.get(n.id)!,depth:Math.max(-1,...n.parents.map(p=>details.get(p)?.depth??-1))+1});
      todo.delete(n);order.push(n);
    }
    if(todo.size===active.size)return {plan,check:report,groups:new Map<string,NetworkNode[]>()};
  }
  return {plan:{...plan,nodes,outputs:plan.outputs.map(link)},check:{...report,details,order},groups};
}
