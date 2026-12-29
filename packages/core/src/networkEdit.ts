import type { AstBlock as Block, WorkspaceState } from './interpreter';
import { child, basePlan, makeOp, setArg, blockScalar, stack, automaticShape, shapeBlock, readNetworks, type NetworkNode, type NetworkPlan } from './blueprint';
import { isTransformType, transforms } from './transformations';
import { spatialDefaults, spatialFieldOptions } from './spatialLayers';
import { checkNetwork, inputNode, opKey, ports } from './networkCheck';

export const diagramId = () => 'net_' + crypto.randomUUID();
const reference = (id: string): Block => ({type:'variables_get',id:diagramId(),fields:{VAR:{id}}});
const statement = (variable: string, value: Block, id = diagramId()): Block => makeOp('set', id,{NAME:{id:variable}},{VALUE:value});

function group(items: Block[]): Block {
  if (items.length === 1) return items[0];
  if (items.length === 2) return makeOp('graph_pair',diagramId(),{}, {A:items[0],B:items[1]});
  return {type:'lists_create_with',id:diagramId(),extraState:{itemCount:items.length},
    inputs:Object.fromEntries(items.map((block,i)=>['ADD'+i,{block}]))};
}

/** Cloned Auto sources and parameter expressions must never reuse a Blockly ID. */
export function copyExpression(source: Block): Block {
  const block = structuredClone(source);
  const rename = (b: Block) => {
    b.id = diagramId();
    for (const value of Object.values(b.inputs ?? {})) {
      if (!value) continue;
      if (Array.isArray(value)) value.forEach(rename);
      else if ('type' in value) rename(value as Block);
      else {
        if (value.block) rename(value.block);
        if (value.shadow) rename(value.shadow as Block);
      }
    }
    if (b.next?.block) rename(b.next.block);
  };
  rename(block);
  return block;
}

export function makeNode(type: string, source?: string, component?: string): NetworkNode {
  const id = diagramId();
  const values: Record<string,number|string> = {};
  const fields: Record<string,unknown> = {};
  if (isTransformType(type)) {
    Object.assign(values,transforms[type].inputs);
    for(const [k,v] of Object.entries(transforms[type].fields))fields[k]=v[0];
  }
  if(Object.hasOwn(spatialFieldOptions,type)){
    const options=spatialFieldOptions[type as keyof typeof spatialFieldOptions]!;
    for(const [k,v] of Object.entries(options))fields[k]=v[0];
  }
  if (Object.hasOwn(spatialDefaults,type)) Object.assign(values,spatialDefaults[type as keyof typeof spatialDefaults]);
  switch (type) {
    case 'up2d': case 'resize2d': fields.METHOD='nearest'; break;
    case 'op_parameter': fields.NAME='W'; fields.INIT='xavier'; fields.TRAINABLE=true;
      values.SHAPE='in, 8'; values.VALUE=0; values.SEED=0; break;
    case 'op_scale': values.FACTOR=0.5; break;
    case 'op_binary': fields.OP='add'; break;
    case 'op_reduce': fields.OP='mean'; fields.KEEP=false; values.AXIS=-1; break;
    case 'op_softmax': values.AXIS=-1; break;
    case 'op_masked_softmax': fields.CAUSAL=false; break;
    case 'op_slice': values.AXIS=0; values.START=0; values.SIZE=1; break;
    case 'op_gather': case 'op_expand': case 'op_squeeze': case 'op_stack': values.AXIS=0; break;
    case 'op_permute': values.ORDER='1, 0'; break;
    case 'op_broadcast': values.SHAPE='2, in'; break;
    case 'linear': values.UNITS = 8; break;
    case 'dropout': values.RATE=0.2; break;
    case 'reshape': values.SHAPE='2, 2'; break;
    case 'graph_input': values.SHAPE='2'; break;
    case 'graph_merge': fields.OP='add'; break;
    case 'graph_concat': values.AXIS=-1; break;
    case 'module_call': case 'module_repeat': fields.NAME=component; fields.WEIGHTS='own'; values.WIDTH=0;
      if(type==='module_repeat')values.TIMES=2;break;
    case 'module_output': fields.INDEX=1;break;
    case 'component': fields.NAME=component; fields.WEIGHTS='own'; values.WIDTH=8; break;
    case 'rnn': case 'lstm': case 'gru': fields.RETURN='last'; values.UNITS=8; break;
    case 'embedding': values.VOCAB=128; values.DIM=8; break;
    case 'multihead_attention': values.HEADS=2; break;
    case 'masked_attention': values.HEADS=2; fields.CAUSAL=true; break;
    case 'conv1d': case 'conv2d': fields.PADDING='same'; fields.BIAS=true;
      values.FILTERS=8; values.KERNEL=3; values.STRIDE=1; break;
    case 'maxpool1d': case 'maxpool2d': case 'avgpool1d': case 'avgpool2d':
      values.SIZE=2; values.STRIDE=2; fields.PADDING='valid'; break;
  }
  const op = makeOp(type,id,fields,Object.fromEntries(Object.entries(values).map(([k,v])=>[k,blockScalar(v,diagramId())])));
  const node: NetworkNode = {id,op,parents:[]};
  node.parents = ports(node).map((_,i)=>!i && source ? source : '');
  return node;
}

export function starterNetwork(state:WorkspaceState, preset = 'XOR') {
  const plan = basePlan(state,diagramId(),'New model');
  plan.kind = 'fresh';
  plan.preset = preset;
  const data = diagramId();
  const labels = () => makeOp('labels',diagramId(),{}, {DATASET:reference(data)});
  const features = makeOp('features',diagramId(),{}, {DATASET:reference(data)});
  const input = makeNode('graph_input');
  if (preset === 'None') {plan.nodes=[input]; return plan;}
  plan.facts.set(data,{shape:[preset==='Iris'?4:2],classes:preset==='XOR'?2:3,target:[1]});
  input.op=automaticShape(input.id,reference(data));
  const hidden=makeNode('linear',input.id);
  hidden.op=setArg(hidden.op,'UNITS',makeOp('auto_size',diagramId(),{MODE:'hidden'},{DATA:reference(data)}));
  const act=makeNode('relu',hidden.id);
  const last=makeNode('linear',act.id);
  last.op=setArg(last.op,'UNITS',makeOp('auto_size',diagramId(),{MODE:'output'},{DATA:reference(data)}));
  plan.nodes=[input,hidden,act,last]; plan.outputs=[last.id]; plan.losses=['crossentropy'];
  plan.train=makeOp('train',diagramId(),{}, {X:features,Y:labels(),EPOCHS:blockScalar(preset==='XOR'?200:80,diagramId()),BATCH:blockScalar(preset==='XOR'?4:16,diagramId())});
  return plan;
}

export function insertNode(plan:NetworkPlan, node:NetworkNode, asBranch=false):NetworkPlan {
  const from = node.parents[0];
  if (!from || asBranch) return {...plan,nodes:[...plan.nodes,node]};
  const nodes=plan.nodes.map(n => n.parents.includes(from) ? {...n,parents:n.parents.map(p=>p===from?node.id:p)} : n);
  const outputs = plan.outputs.map(id=>id===from?node.id:id);
  if (!outputs.length && !nodes.some(n => n.parents.includes(from))) outputs.push(node.id);
  return {...plan,nodes:[...nodes,node],outputs};
}

export function removeNode(plan:NetworkPlan, id:string) {
  const n=plan.nodes.find(n=>n.id===id);
  if (!n) return plan;
  const replacement=n.parents[0] ?? '';
  const nodes=plan.nodes.filter(n=>n.id!==id).map(n=>({...n,parents:n.parents.map(p=>p===id?replacement:p)}));
  const outputs=[...new Set(plan.outputs.map(p=>p===id?replacement:p))].filter(o=>nodes.some(n=>n.id===o&&!inputNode(n)));
  return {...plan,nodes,outputs};
}

/** Replace just the owned declaration span. Blocks before and after the network,
 * other entry stacks, comments, functions and training code stay in place. */
export function writeNetwork(state:WorkspaceState,plan:NetworkPlan):WorkspaceState {
  if (plan.locked || plan.kind==='observed') throw new Error('Edit this network in Blocks.');
  const report=checkNetwork(plan);
  if (report.problems.length) throw new Error(report.problems[0].message);
  // An import, rename or new external reference can invalidate a pending edit
  // even when the IDs of all the assignment statements still match.
  const current = readNetworks(state);
  if (current[0]?.analysisLimited) throw new Error(current[0].locked);
  if (plan.kind !== 'fresh') {
    const source = current.find(p => p.id === plan.id);
    if (!source || source.locked || source.declaration !== plan.declaration || source.binding !== plan.binding ||
        source.statements.join('\n') !== plan.statements.join('\n')) {
      throw new Error('The blocks changed. Open the network again.');
    }
  }
  let next: WorkspaceState;
  try { next = structuredClone(state); }
  catch { throw new Error('Cannot safely copy this program. Edit it in Blocks.'); }
  const tops=(next.blocks ??= {languageVersion:0}).blocks ??= [];
  let start=tops.find(b=>b.type==='gradflow_when_clicked');
  if (!start) {
    if (plan.kind!=='fresh') throw new Error('This program no longer contains the network.');
    start={...makeOp('when_clicked',diagramId()),...{x:36,y:32}};
    tops.push(start);
  }
  const code=stack(start);
  if (code.at(-1)?.next?.block) throw new Error('This program is too long for diagram edits. Edit it in Blocks.');
  const region=new Set(plan.statements);
  const at=plan.kind==='fresh'?code.length:code.findIndex(b=>region.has(b.id));
  if (at<1 || code.slice(at,at+region.size).filter(b=>region.has(b.id)).length !== region.size) throw new Error('The blocks changed. Open the network again.');
  const variables=next.variables ??= [];
  const names=new Set(variables.map(v=>v.name.toLowerCase()));
  function allocate(base:string,id=diagramId()) {
    let name=base;
    for (let i=2;names.has(name.toLowerCase());i++) name=base+'_'+i;
    names.add(name.toLowerCase()); variables.push({name,id});
    return id;
  }
  const binding=plan.binding ?? allocate('model');
  const inputs=plan.nodes.filter(inputNode);
  const body:Block[]=[];
  if (plan.kind==='fresh' && plan.train) {
    const data=[...plan.facts.keys()][0];
    body.push(statement(allocate('data',data),makeOp('dataset',diagramId(),{DATASET:plan.preset})));
  }
  const layers=report.order.filter(n=>!inputNode(n));
  const linear = plan.kind==='chain' && inputs.length === 1 && layers.length <= 64 &&
    plan.outputs.length === 1 && plan.outputs[0] === layers.at(-1)?.id &&
    layers.every((n,i)=>!n.relative&&!opKey(n).startsWith('module_') && n.parents.length===1 && n.parents[0] === (i?layers[i-1].id:inputs[0].id));
  let value:Block;
  if (linear) {
    const entries = Object.fromEntries(layers.map((n,i)=>['LAYER'+i,{...copyExpression(n.op),id:n.id}]));
    value=makeOp('sequential',diagramId(),{COUNT:layers.length},entries);
    value.extraState={count:layers.length};
  } else {
    const bindings=new Map<string,string>();
    const ref=(id:string)=>reference(bindings.get(id)!);
    for (const n of report.order) {
      const variable=n.variable ?? allocate(inputNode(n)?'input':opKey(n).replace('graph_',''));
      bindings.set(n.id,variable);
      const parents=n.parents.map(ref);
      let op:Block;
      if (inputNode(n)) {
        if (!child(n.op,'SHAPE')) throw new Error('Set the input shape before branching.');
        op=copyExpression(n.op);
      } else if (opKey(n).startsWith('module_')) {
        op=setArg(copyExpression(n.op),'SOURCE',opKey(n)==='module_scan'?parents[0]:group(parents));
        if(opKey(n)==='module_scan'){
          const mask=child(n.op,'MASK');
          if(child(n.op,'STATE'))op=setArg(op,'STATE',group(parents.slice(1,mask?-1:undefined)));
          if(mask)op=setArg(op,'MASK',parents.at(-1)!);
        }
      } else if (['graph_merge','graph_concat'].includes(opKey(n))) {
        op=makeOp(opKey(n),diagramId(),{...n.op.fields},{A:parents[0],B:parents[1]});
        const axis=child(n.op,'AXIS');
        if (axis) op=setArg(op,'AXIS',copyExpression(axis));
      } else if (parents.length===3 && opKey(n)!=='op_where') {
        op=makeOp('graph_attention',diagramId(),{}, {LAYER:copyExpression(n.op),Q:parents[0],K:parents[1],V:parents[2]});
      } else op=makeOp('graph_apply',diagramId(),{}, {LAYER:copyExpression(n.op),SOURCE:group(parents)});
      // Preserve source IDs so weight transfers and the inspector can find moved layers.
      if((opKey(n)==='graph_merge'||opKey(n)==='graph_concat') && 'data' in n.op)Object.assign(op,{data:n.op.data});
      op.id=n.id;
      if(n.relative){
        const layer=child(op,'LAYER')!;
        op=setArg(op,'LAYER',setArg(layer,n.relative,setArg(child(layer,n.relative)!,'DATA',ref(n.parents[0]))));
      }
      body.push(statement(variable,op));
    }
    value=makeOp('graph_model',diagramId(),{}, {INPUTS:group(inputs.map(n=>ref(n.id))),OUTPUTS:group(plan.outputs.map(ref))});
  }
  const owner=code.find(b=>b.id===plan.id);
  if (owner) body.push(setArg(owner,'VALUE',value));
  else body.push(statement(binding,value,plan.id));
  const modelBlock=body.at(-1)! as Block&{data?:string};
  if(!modelBlock.data||modelBlock.data.startsWith('gf-layout:')){
    const layout=[...inputs,...layers].map(n=>{
      const xy=n.position?[Math.round(n.position.x),Math.round(n.position.y)]:null;
      return n.group?[...xy??[null,null],n.group.id,n.group.name]:xy;
    });
    if(layout.some(Boolean))modelBlock.data='gf-layout:'+JSON.stringify(layout);
    else delete modelBlock.data;
  }
  if (plan.kind==='fresh' && plan.train) {
    body.push(makeOp('compile_network',diagramId(),{},{MODEL:reference(binding),OPTIMIZER:makeOp('optimizer_adam',diagramId(),{},{LR:blockScalar(0.03,diagramId())}),LOSS:makeOp('loss_crossentropy',diagramId())}));
    body.push(setArg(structuredClone(plan.train),'MODEL',reference(binding)));
  }
  code.splice(at,region.size,...body);
  code.forEach((b,i)=>{ if (code[i+1]) b.next={block:code[i+1]}; else delete b.next; });
  return next;
}
