import { child, makeOp, readNetworks, refId, shapeBlock, stack, type NetworkPlan } from './blueprint';
import type { AstBlock, WorkspaceState } from './interpreter';

/** Optional editor hints travel in Blockly's documented per-block data string. */
export function moduleHints(def:AstBlock){
  const data=(def as AstBlock&{data?:string}).data;
  if(typeof data==='string'&&data.startsWith('gf-module:')&&data.length<=32000){
    try{
      const meta=JSON.parse(data.slice(10));
      const shapes=meta.shapes as number[][];
      if(!Array.isArray(shapes)||shapes.length!==Number(def.fields?.INPUTS)||!shapes.every(s=>
        Array.isArray(s)&&s.length>0&&s.length<=5&&s.every(d=>Number.isSafeInteger(d)&&d>0&&d<=65536)))return;
      const layout=Array.isArray(meta.layout)?meta.layout:[];
      return {shapes,layout};
    }catch{ /* Older files can omit editor hints. */ }
  }
}

/** Convert a pure module body to a temporary graph. No user code is evaluated. */
export function modulePlan(state:WorkspaceState,name:string,shapes?:number[][],width?:number):NetworkPlan{
  const defs=state.blocks?.blocks?.filter(b=>['gradflow_module_define','gradflow_component_define'].includes(b.type))??[];
  const def=defs.find(d=>d.type==='gradflow_module_define'&&String(d.fields?.NAME).trim()===name);
  if(!def)throw new Error('Missing module '+name+'.');
  const meta=moduleHints(def);
  shapes??=meta?.shapes;
  const n=Number(def.fields?.INPUTS??1);
  if(!Number.isSafeInteger(n)||n<1||n>64)throw new Error('Choose 1 to 64 module inputs.');
  const output=child(def,'RESULT');
  if(!output)throw new Error('Connect a return value in Blocks first.');
  const body=stack(child(def,'BODY')??undefined);
  if(body.length>256||body.some(b=>!['gradflow_set','variables_set'].includes(b.type)))
    throw new Error('Open this module in Blocks to edit its control flow.');
  const labels=String(def.fields?.LABELS??'').split(',');
  const inputs=Array.from({length:n},(_,i)=>({name:labels[i]?.trim()||'Input '+(i+1),id:'external_'+i+'_'+def.id}));
  const localWidth=width||Number(def.fields?.DEFAULT_WIDTH)||shapes?.[0]?.at(-1)||8;
  let serial=0;
  const id=()=>def.id+'_plan_'+serial++;
  const ref=(i:number):AstBlock=>({type:'variables_get',id:id(),fields:{VAR:{id:inputs[i]?.id}}});
  const replace=(b:AstBlock,depth=0):AstBlock=>{
    if(depth>128||serial>20000)throw new Error('Open deeply nested expressions in Blocks.');
    if(b.type==='gradflow_module_port')return ref(Number(b.fields?.INDEX)-1);
    const item={...b,inputs:{...b.inputs}};
    delete item.next;
    for(const k of Object.keys(b.inputs??{})){
      const sub=child(b,k);
      if(sub)item.inputs[k]={block:replace(sub,depth+1)};
    }
    return item;
  };
  const sources=inputs.map((_,i)=>ref(i));
  const ports=n===1?sources[0]:{type:'lists_create_with',id:id(),extraState:{itemCount:n},
    inputs:Object.fromEntries(sources.map((block,i)=>['ADD'+i,{block}]))};
  const code=[makeOp('when_clicked',id()),...inputs.map(({id:variable},i)=>makeOp('set',id(),{NAME:{id:variable}},
    {VALUE:shapeBlock(id(),shapes?.[i]??[localWidth])})),...body.map(b=>replace(b)),
    makeOp('set',id(),{NAME:{id:id()}},{VALUE:makeOp('graph_model',id(),{}, {INPUTS:ports,OUTPUTS:replace(output)})})];
  code.forEach((s,i)=>{if(code[i+1])s.next={block:code[i+1]};});
  const plan=readNetworks({blocks:{languageVersion:0,blocks:[code[0],...defs.map(({id,type,fields})=>({id,type,fields}))]},variables:[...inputs,...state.variables??[]]})[0];
  if(!plan||plan.locked||plan.statements.length!==code.length-1)
    throw new Error('Open this module in Blocks to preserve dynamic expressions and disconnected statements.');
  if(plan.outputs.length!==Number(def.fields?.OUTPUTS??1))throw new Error('Return every declared module output.');
  plan.modules=new Map(defs.filter(b=>b.type==='gradflow_module_define').map(d=>[String(d.fields?.NAME).trim(),d]));
  plan.components=new Map(defs.filter(b=>b.type==='gradflow_component_define').map(d=>[String(d.fields?.NAME).trim(),d]));
  plan.nodes.forEach((node,i)=>{
    const point=meta?.layout[i];
    if(Array.isArray(point)&&point.length===2&&point.every(n=>Number.isFinite(n)&&n>=0&&n<=100000))
      node.position={x:point[0],y:point[1]};
  });
  plan.moduleWidth=localWidth;
  plan.name=name;
  plan.id=def.id;
  plan.nodes.forEach(n=>{if(n.variable&&inputs.some(i=>i.id===refId(n.variable)))delete n.variable;});
  return plan;
}
