import type { AstBlock as Block, WorkspaceState } from './interpreter';
import { readNetworks as readNetworksForValidation, blockScalar, child, literal, makeOp, refId, setArg, shapeBlock, stack, type NetworkPlan, type NetworkNode } from './blueprint';
import { checkNetwork, opKey, inputNode, nodeName } from './networkCheck';
import { copyExpression, diagramId, makeNode, writeNetwork } from './networkEdit';
import { modulePlan } from './modulePlan';

function transform(block:Block,fn:(b:Block)=>Block|undefined):Block{
  const replacement=fn(block);
  if(replacement)return replacement;
  let result=block;
  for(const k of Object.keys(block.inputs??{})){
    const v=child(block,k);
    if(v)result=setArg(result,k,transform(v,fn));
  }
  return result;
}

export function selectionPorts(plan:NetworkPlan,ids:string[]){
  const report=checkNetwork(plan);
  const selected=report.order.filter(n=>ids.includes(n.id)&&!inputNode(n));
  const inside=new Set(selected.map(n=>n.id));
  const sources=[...new Set(selected.flatMap(n=>n.parents).filter(id=>!inside.has(id)))];
  const used=new Set([...plan.outputs,...plan.nodes.filter(n=>!inside.has(n.id)).flatMap(n=>n.parents)]);
  const outputs=selected.filter(n=>used.has(n.id));
  const inputs=sources.map(id=>plan.nodes.find(n=>n.id===id)!);
  return {inputs,outputs,selected,inside,report};
}

/** Reuse the ordinary graph writer, then replace its external references by module ports. */
function definition(state:WorkspaceState,plan:NetworkPlan,name:string,ports:ReturnType<typeof selectionPorts>,existing?:Block){
  const {inputs,outputs,selected,report}=ports;
  if(!inputs.length||inputs.some(n=>!n)||!outputs.length||!selected.length)throw new Error('Select connected layers with an input and an output.');
  if(inputs.length>64||outputs.length>64)throw new Error('Use at most 64 inputs and outputs.');
  const mini:NetworkPlan={...plan,kind:'fresh',id:diagramId(),binding:undefined,train:undefined,statements:[],losses:undefined,
    nodes:[...inputs.map(n=>({id:n.id,op:shapeBlock(n.id,report.details.get(n.id)?.shape??[8]),parents:[]})),
      ...selected.map(n=>{
        let op={...n.op,inputs:{...n.op.inputs}};
        const connections=opKey(n).startsWith('module_')?['SOURCE','MASK','STATE']:['graph_merge','graph_concat'].includes(opKey(n))?['A','B']:[];
        for(const k of connections){
          if((k==='MASK'||k==='STATE')&&child(op,k))op.inputs[k]={block:blockScalar(0,diagramId())};
          else delete op.inputs[k];
        }
        if(n.relative)op.inputs[n.relative]={block:makeOp('auto_size',diagramId(),child(op,n.relative)?.fields)};
        if(!existing)op=transform(op,b=>{
          if(n.relative&&child(op,n.relative)===b)return b;
          if(b.type==='variables_get'||b.type==='gradflow_vocab_size'||b.type.startsWith('gradflow_auto_')){
            const v=literal(b,plan);
            if(typeof v==='number'||typeof v==='string')return blockScalar(v,diagramId());
            throw new Error('Set dynamic layer arguments to fixed values before extracting the module.');
          }
        }) as typeof op;
        return {...n,op,variable:existing?n.variable:undefined};
      })],outputs:outputs.map(n=>n.id)};
  const scratch=writeNetwork({variables:state.variables??[]},mini);
  const code=stack(scratch.blocks!.blocks![0]).slice(1);
  const graph=child(code.pop(),'VALUE');
  const external=code.splice(0,inputs.length).map(s=>refId(s.fields?.NAME));
  const rewrite=(b:Block)=>transform(b,v=>{
    if(v.type!=='variables_get')return;
    const index=external.indexOf(refId(v.fields?.VAR));
    if(index>=0)return makeOp('module_port',diagramId(),{INDEX:index+1});
  });
  const locals=new Set(code.map(b=>refId(b.fields?.NAME)));
  const body=code.map(s=>setArg({...s,next:null},'VALUE',rewrite(child(s,'VALUE')!)));
  body.forEach((s,i)=>{if(body[i+1])s.next={block:body[i+1]};else delete s.next;});
  const titles=(list:NetworkNode[])=>list.map(n=>(n.caption||nodeName(n)).replaceAll(',',' ')).join(', ');
  const fields={NAME:name,INPUTS:inputs.length,OUTPUTS:outputs.length,DEFAULT_WIDTH:0,
    LABELS:titles(inputs),RETURNS:titles(outputs),DESCRIPTION:'',...existing?.fields};
  const shapes=inputs.map(n=>report.details.get(n.id)?.shape??[8]);
  const layout=[...inputs,...selected].map(n=>n.position?[Math.round(n.position.x),Math.round(n.position.y)]:null);
  const def={...existing,data:'gf-module:'+JSON.stringify({shapes,layout}),...makeOp('module_define',existing?.id??diagramId(),fields,
    {BODY:body[0],RESULT:rewrite(child(graph,'OUTPUTS')!)})};
  const newVars=scratch.variables!.slice(state.variables?.length??0).filter(v=>locals.has(v.id));
  const tops=state.blocks?.blocks??[];
  const blocks=existing?tops.map(b=>b===existing?def:b):[...tops,{...def,x:850+320*(plan.modules?.size??0),y:40}];
  return {def,state:{...state,blocks:{languageVersion:0,...state.blocks,blocks},variables:[...state.variables??[],...newVars]}};
}

/** Isolate a diagram for a one-sample probe, leaving training and I/O outside the test. */
export function sampleDefinition(state:WorkspaceState,plan:NetworkPlan){
  const ports=selectionPorts(plan,plan.nodes.map(n=>n.id));
  const problem=ports.report.problems[0];
  if(problem)throw new Error(problem.message);
  ports.inputs=plan.nodes.filter(inputNode);
  if(ports.inputs.some(n=>!ports.report.details.get(n.id)?.shape))
    throw new Error('Set the sample shape on each input before testing.');
  ports.outputs=plan.outputs.map(id=>plan.nodes.find(n=>n.id===id)!);
  const draft=definition(state,plan,'Sample '+diagramId(),ports);
  return {state:draft.state,def:draft.def};
}

export function extractModule(state:WorkspaceState,plan:NetworkPlan,ids:string[],rawName:string):WorkspaceState{
  const name=rawName.trim();
  if(!name||name.length>80||plan.modules?.has(name))throw new Error('Choose a unique module name of up to 80 characters.');
  const ports=selectionPorts(plan,ids);
  const {inputs,outputs,inside}=ports;
  const draft=definition(state,plan,name,ports);
  const call=makeNode('module_call',inputs[0].id,name);
  call.parents=inputs.map(n=>n.id);
  call.portNames=inputs.map(n=>n.caption||nodeName(n));
  const additions=[call];
  const mapping=new Map<string,string>();
  outputs.forEach((out,i)=>{
    const replacement=outputs.length===1?call:makeNode('module_output',call.id);
    if(replacement!==call){replacement.op.fields={INDEX:i+1};additions.push(replacement);}
    replacement.variable=out.variable;
    replacement.position=out.position;
    mapping.set(out.id,replacement.id);
  });
  const swap=(id:string)=>mapping.get(id)??id;
  const nodes=[...plan.nodes.filter(n=>!inside.has(n.id)).map(n=>({...n,parents:n.parents.map(swap)})),...additions];
  const next={...plan,nodes,modules:new Map(plan.modules).set(name,draft.def),outputs:plan.outputs.map(swap)};
  const result=writeNetwork({...state,variables:draft.state.variables},next);
  result.blocks!.blocks!.push(draft.state.blocks.blocks.at(-1)!);
  return result;
}

export function updateModule(state:WorkspaceState,plan:NetworkPlan):WorkspaceState{
  const def=state.blocks?.blocks?.find(b=>b.id===plan.id&&b.type==='gradflow_module_define');
  if(!def)throw new Error('Open the module again.');
  const ports=selectionPorts(plan,plan.nodes.map(n=>n.id));
  ports.outputs=plan.outputs.map(id=>plan.nodes.find(n=>n.id===id)!);
  ports.inputs=plan.nodes.filter(inputNode);
  if(ports.inputs.length!==Number(def.fields?.INPUTS)||ports.outputs.length!==Number(def.fields?.OUTPUTS))
    throw new Error('Keep the original port count or change the definition in Blocks.');
  const next=definition(state,plan,plan.name,ports,def).state;
  for(const model of readNetworksForValidation(next)){
    if(model.locked)continue;
    const issue=checkNetwork(model).problems[0];
    if(issue)throw new Error(model.name+' · '+issue.message);
  }
  return next;
}

export function expandModule(state:WorkspaceState,plan:NetworkPlan,id:string):NetworkPlan{
  const call=plan.nodes.find(n=>n.id===id);
  if(!call||opKey(call)!=='module_call')throw new Error('Select one module call.');
  const config=child(call.op,'SETTINGS');
  const settings=new Map<string,number>();
  if(config){
    if(config.type!=='gradflow_dict')throw new Error('Use fixed module settings before expanding this call.');
    for(const k of Object.keys(config.inputs??{}).filter(k=>k.startsWith('KEY'))){
      const key=literal(child(config,k),plan),value=literal(child(config,'VALUE'+k.slice(3)),plan);
      if(typeof key!=='string'||typeof value!=='number')throw new Error('Use numeric module settings before expanding this call.');
      settings.set(key.trim(),value);
    }
  }
  if(call.op.fields?.WEIGHTS==='shared')throw new Error('Choose separate weights before making an independent copy.');
  const detail=checkNetwork(plan).details;
  const shapes=call.parents.map(p=>detail.get(p)?.shape);
  const width=literal(child(call.op,'WIDTH'),plan);
  if(!shapes.every((s):s is number[]=>!!s)||typeof width!=='number')throw new Error('Set the module width and input shapes first.');
  const inner=modulePlan(state,String(call.op.fields?.NAME),shapes,width||shapes[0].at(-1));
  const refs=new Map(inner.nodes.filter(inputNode).map((n,i)=>[n.id,call.parents[i]]));
  const layers=inner.nodes.filter(n=>!inputNode(n));
  for(const n of layers)refs.set(n.id,diagramId());
  const fresh=layers.map(n=>({id:refs.get(n.id)!,parents:n.parents.map(p=>refs.get(p)!),portNames:n.portNames,relative:n.relative,
    op:transform(copyExpression(n.op),b=>{
      if(b.type==='gradflow_module_width')return blockScalar(inner.moduleWidth!,diagramId());
      if(b.type==='gradflow_module_setting'){
        const value=settings.get(String(b.fields?.KEY??'').trim());
        return value===undefined?child(b,'DEFAULT')??blockScalar(1,diagramId()):blockScalar(value,diagramId());
      }
    })}));
  const replace=new Map<string,string>();
  const results=inner.outputs.map(k=>refs.get(k)!);
  if(results.length===1)replace.set(id,results[0]);
  else for(const node of plan.nodes.filter(n=>n.parents.includes(id))){
    if(opKey(node)!=='module_output')throw new Error('Select individual outputs before expanding this module.');
    replace.set(node.id,results[Number(node.op.fields?.INDEX)-1]);
  }
  const swap=(p:string)=>replace.get(p)??p;
  const nodes=plan.nodes.filter(n=>n.id!==id&&!replace.has(n.id)).map(n=>({...n,parents:n.parents.map(swap)}));
  return {...plan,nodes:[...nodes,...fresh],outputs:plan.outputs.map(swap)};
}
