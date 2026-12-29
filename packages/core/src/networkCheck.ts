import type { AstBlock as Block, ChartSpec, WorkspaceState } from './interpreter';
import { blockScalar, setArg, child, safeFacts, literal, basePlan, shapeBlock, type NetworkNode, type NetworkPlan, type NetworkCheck, type NodeInfo } from './blueprint';
import { autoSize } from './auto';
import { modulePlan } from './modulePlan';
import { mathLabels } from './mathLayers';
import { spatialLabels } from './spatialLayers';
import { inferLayer, inputSize } from './graph';
import { advancedValue, isAdvancedBlock } from './advancedLayers';
import { newNetworkValue, isNetworkBlock } from './network';
import { ACTIVATIONS, isLayerSpec, layerName, type Value, type LayerSpec } from './ir';
import { denseLayer, dropoutLayer, reshapeLayer } from './engine';

export const inputNode = (node: NetworkNode) => node.op.type === 'gradflow_graph_input';
export const opKey = (node: NetworkNode) => node.op.type.replace(/^gradflow_/, '');
export function nodeName(node: NetworkNode) {
  const b = node.op;
  const type = opKey(node);
  if (node.observed) return node.observed.title;
  if (Object.hasOwn(mathLabels,type)) return mathLabels[type as keyof typeof mathLabels];
  if (Object.hasOwn(spatialLabels,type)) return spatialLabels[type as keyof typeof spatialLabels];
  if (type==='module_output') return 'Output '+String(b.fields?.INDEX??1);
  if (type.startsWith('module_')) return (type==='module_scan'?'Scan · ':type==='module_repeat'?'Repeat · ':'')+String(b.fields?.NAME??'Module');
  if (type === 'component') return String(b.fields?.NAME ?? 'Component');
  if (type === 'graph_merge') return String(b.fields?.OP ?? 'add');
  const label: Record<string,string> = {
    graph_input:'Input', graph_concat:'Concat', linear:'Dense', batchnorm:'BatchNorm', masked_attention:'Masked attention',
    positional_encoding:'Position encoding', formula_activation:'Custom activation', missing:'Empty layer',
    layernorm:'LayerNorm', multihead_attention:'MultiHeadAttention', self_attention:'SelfAttention',
    rnn:'RNN', gru:'GRU', lstm:'LSTM', variables_get:'Layer variable',
  };
  return label[type] ?? (ACTIVATIONS as Record<string,string>)[type] ?? type[0]?.toUpperCase()+type.slice(1).replaceAll('_',' ');
}
export function ports(node: NetworkNode): string[] {
  if (inputNode(node)) return [];
  if (node.portNames) return node.portNames;
  const type = opKey(node);
  if (type === 'graph_merge' || type === 'graph_concat') return ['A','B'];
  if (['op_binary','op_stack','op_matmul'].includes(type)) return ['A','B'];
  if (type === 'op_similarity') return ['Queries','Keys'];
  if (type === 'op_gather') return ['X','IDs'];
  if (type === 'op_where') return ['Mask','A','B'];
  if (type === 'op_masked_softmax') return ['Scores','Mask'];
  if (type === 'masked_mean') return ['X','Mask'];
  if (type === 'masked_attention') return node.parents.length === 4 ? ['Q','K','V','Mask'] : ['X','Mask'];
  if (node.parents.length === 3) return ['Q','K','V'];
  return node.observed ? node.parents.map((_,i) => String(i+1)) : ['X'];
}
/** Describe constraints imposed by consumers of a port, without evaluating data. */
export function portRole(plan:NetworkPlan,id:string){
  const uses=plan.nodes.filter(n=>n.parents.includes(id));
  if(uses.some(n=>n.parents.some((p,i)=>p===id&&ports(n)[i]==='Mask')))return 'Binary mask';
  if(uses.some(n=>opKey(n)==='embedding'||opKey(n)==='op_gather'&&n.parents[1]===id))return 'Indices';
  if(uses.some(n=>opKey(n)==='module_scan'&&n.parents.indexOf(id)>0))return 'State';
  return 'Float';
}

class RuntimeValue extends Error {}
function sizes(v: Value) {
  const dims = Array.isArray(v) ? v.map(Number) : String(v).trim().replace(/^\[|\]$/g,'').split(/[,×x\s]+/).map(Number);
  if (!dims.length || dims.some(n => !Number.isSafeInteger(n) || n < 1)) throw new Error('Use positive sample dimensions, for example 28, 28, 1.');
  return dims;
}
type Summary = {shape: number[] | null; params: number | null; label?: string};
interface Inspection {
  groups: Map<string, { width: number; shape?: string }>;
  visits: number;
  layers: number;
}

function inspectOp(op: Block, shapes: (number[] | null)[], plan: NetworkPlan, state: Inspection, path: string[]=[], width?: number): Summary {
  // Count every expansion, even for a shared component. Its weights are reused,
  // but each call still adds its layers to the model. A depth limit alone does
  // not bound fan-out in a tree of nested component definitions.
  if (++state.visits > 33 * 256 + 64 ||
      (op.type !== 'gradflow_component' && op.type !== 'gradflow_graph_input' && ++state.layers > 256)) {
    throw new Error('A network can contain up to 256 layers after expanding components.');
  }
  const input = (k: string, fallback?: Value): Value => {
    const raw = child(op,k);
    if (!raw) {
      if (fallback !== undefined) return fallback;
      throw new Error('Connect ' + k.toLowerCase() + ' in Blocks.');
    }
    const value = raw.type === 'gradflow_component_width' ? width : literal(raw,plan);
    if (value === undefined) throw new RuntimeValue();
    return value;
  };
  if (op.type === 'missing') throw new Error('Connect a layer or remove the empty slot.');
  if (op.type === 'gradflow_graph_input') {
    if (!child(op,'SHAPE') && plan.kind === 'chain') throw new RuntimeValue();
    return {shape: inputSize(sizes(input('SHAPE'))),params:0};
  }
  if (op.type === 'gradflow_component') {
    const name = String(op.fields?.NAME ?? '').trim();
    const def = plan.components.get(name);
    if (!def) throw new Error('Define the component ' + name + ' in Blocks.');
    if (path.includes(name) || path.length >= 32) throw new Error('Components cannot call themselves or nest more than 32 levels deep.');
    const w = Number(input('WIDTH', Number(def.fields?.DEFAULT_WIDTH ?? 8)));
    if (!Number.isSafeInteger(w) || w < 1 || w > 4096) throw new Error('Use a whole component width from 1 to 4,096.');
    const count = Number(def.fields?.COUNT ?? def.extraState?.count ?? 2);
    if (!Number.isSafeInteger(count) || count < 1 || count > 64) throw new Error('A component needs 1–64 slots.');
    const shared = op.fields?.WEIGHTS === 'shared';
    const previous = shared ? state.groups.get(name) : undefined;
    const signature = shapes[0]?.join();
    if (previous && (previous.width !== w || (signature && previous.shape && previous.shape !== signature))) {
      throw new Error('Shared ' + name + ' needs the same width and input shape on both branches.');
    }
    let shape = shapes[0], params:number|null = 0;
    for (let i=0; i<count; i++) {
      const layer = child(def, 'LAYER'+i);
      if (!layer) throw new Error(name + ' needs layer ' + (i+1) + '.');
      const info = inspectOp(layer,[shape],plan,state,[...path,name],w);
      shape = info.shape;
      if (info.params === null) params = null;
      else if (params !== null) params += info.params;
    }
    if (shared) {
      if (previous) params = 0;
      state.groups.set(name, {width:w, shape:signature ?? previous?.shape});
    }
    return {shape,params,label:name + ' · ' + w};
  }
  if (op.type === 'gradflow_formula_activation') {
    if (!child(op,'FORMULA')) throw new Error('Connect an activation formula.');
    const todo = [child(op,'FORMULA')!];
    let variable = false;
    for (let i=0; todo.length && i<96; i++) {
      const term=todo.pop()!;
      if (term.type==='gradflow_formula_arg' && term.fields?.ARG==='weight') {
        return {shape:shapes[0],params:shapes[0]?.at(-1) ?? null};
      }
      if (term.type==='variables_get') variable=true;
      for (const k of ['A','B']) {
        const sub=child(term,k);
        if (sub) todo.push(sub);
      }
    }
    return {shape:shapes[0],params:variable ? null : 0};
  }
  let layer: Value | undefined;
  if (op.type === 'gradflow_graph_merge' || op.type === 'gradflow_graph_concat') {
    const merge = op.type.endsWith('concat') ? 'concat' : String(op.fields?.OP ?? 'add');
    layer = {type:'merge',op:merge,axis:Number(input('AXIS',-1))} as LayerSpec;
  } else if (isAdvancedBlock(op.type)) layer = advancedValue(op,input);
  else if (isNetworkBlock(op.type)) layer = newNetworkValue(op,input);
  else if (op.type === 'gradflow_dropout') layer = dropoutLayer(input('RATE',0.2));
  else if (op.type === 'gradflow_flatten') layer = {type:'flatten'};
  else if (op.type === 'gradflow_reshape') layer = reshapeLayer(sizes(input('SHAPE')));
  else if (op.type === 'gradflow_dense') layer = denseLayer(input('UNITS',8),String(op.fields?.ACTIVATION ?? 'relu'));
  if (!isLayerSpec(layer)) throw new RuntimeValue();
  const label = layerName(layer);
  if (!shapes.every((s):s is number[] => !!s)) {
    if (layer.type === 'reshape') return {shape:layer.shape,params:0,label};
    if (layer.type === 'linear' || layer.type === 'dense') return {shape:[layer.units],params:null,label};
    return {shape:null, params:layer.type === 'activation' ? 0 : null,label};
  }
  return {...inferLayer(layer,shapes,op.id),label};
}

function sequence(b: Block|null): (Block|null)[] {
  if (!b) return [];
  if (b.type === 'gradflow_graph_pair') return [child(b,'A'), child(b,'B')];
  if (b.type === 'lists_create_with') return Array.from({length:Math.min(256,Number(b.extraState?.itemCount ?? 0))},(_,i) => child(b,'ADD'+i));
  return [b];
}

function inspectModule(n:NetworkNode,parents:NodeInfo[],plan:NetworkPlan,path:string[],budget:{visits:number},inspection:Inspection):
  Summary & {results?:(number[]|null)[]} {
  const key=opKey(n);
  if(key==='module_output'){
    const i=Number(n.op.fields?.INDEX??1)-1;
    const outs=parents[0].results??[parents[0].shape];
    if(i<0||i>=outs.length)throw new Error('Choose an existing module output.');
    return {shape:outs[i],params:0};
  }
  const name=String(n.op.fields?.NAME??'').trim(),def=plan.modules?.get(name);
  if(!def)throw new Error('Define '+name+' in Modules.');
  if(path.includes(name)||path.length>=24)throw new Error('A module cannot call itself or exceed 24 levels of nesting.');
  const shapes=parents.map(p=>p.shape);
  if(!shapes.every((s):s is number[]=>!!s))throw new RuntimeValue();
  const scan=key==='module_scan', steps=shapes[0][0];
  const size=child(n.op,'WIDTH');
  const w=size?literal(size,plan):Number(def.fields?.DEFAULT_WIDTH??8);
  const times=key==='module_repeat'?literal(child(n.op,'TIMES'),plan):1;
  if(w===undefined||times===undefined)throw new RuntimeValue();
  const width=Number(w)||shapes[0].at(-1)!;
  if(!Number.isInteger(width)||width<1||width>4096||!Number.isInteger(times)||Number(times)<1||Number(times)>256)
    throw new Error('Use a width from 0 to 4096 and 1 to 256 repeats.');
  const count=Number(def.fields?.INPUTS??1);
  if(count<1||count>64||!Number.isInteger(count))throw new Error('Choose 1–64 inputs.');
  if(scan&&(count<2||shapes[0].length<2||steps>256))throw new Error('Scan needs [time, features] and a cell with at least two inputs.');
  if(scan&&child(n.op,'MASK')&&String(shapes.at(-1))!==String(steps))throw new Error('Connect a mask with one flag per step.');
  const states=child(n.op,'STATE')?shapes.slice(1,child(n.op,'MASK')?-1:undefined):Array.from({length:count-1},()=>[width]);
  if(scan && states.length!==count-1)throw new Error('Provide one initial value for each state or leave the states empty.');
  let sources=scan?[shapes[0].slice(1),...states]:shapes;
  const defs=[...plan.modules!.values(),...plan.components.values()];
  let params:number|null=0, results:(number[]|null)[]=[];
  const shared=n.op.fields?.WEIGHTS==='shared';
  const group='module:'+name;
  for(let i=0;i<Number(times);i++){
    if(sources.length!==count)throw new Error('Check the number of inputs and outputs for '+name+'.');
    const signature=JSON.stringify(sources);
    const previous=shared?inspection.groups.get(group):undefined;
    if(previous&&(previous.width!==width||previous.shape!==signature))
      throw new Error('Shared calls to '+name+' need matching input shapes and width.');
    let inner:NetworkPlan;
    try{inner=modulePlan({blocks:{languageVersion:0,blocks:defs}},name,sources,width);}
    catch(e){if((e as Error).message.includes('in Blocks'))throw new RuntimeValue();throw e;}
    const config=child(n.op,'SETTINGS');
    if(config){
      if(config.type!=='gradflow_dict')throw new RuntimeValue();
      inner.settings=new Map();
      for(const field of Object.keys(config.inputs??{}).filter(k=>k.startsWith('KEY'))){
        const key=literal(child(config,field),plan),value=literal(child(config,'VALUE'+field.slice(3)),plan);
        if(typeof key!=='string'||typeof value!=='number')throw new RuntimeValue();
        inner.settings.set(key.trim(),value);
      }
    }
    const report=inspectPlan(inner,[...path,name],budget);
    if(report.problems.length)throw new Error(name+' · '+report.problems[0].message);
    const expanded=scan?steps*(2+report.expanded):report.expanded;
    inspection.layers+=expanded;
    if(inspection.layers>256)throw new Error('Expansion requires at least '+inspection.layers+' layers. Reduce the repeat count, sequence length or depth to stay within 256.');
    results=inner.outputs.map(o=>report.details.get(o)?.shape??null);
    if(!previous)params=report.params===null||params===null?null:params+report.params;
    if(shared)inspection.groups.set(group,{width,shape:signature});
    if(scan){
      const states=results.length===1?results:results.slice(1);
      if(states.length!==count-1||states.some((s,j)=>s&&String(s)!==String(sources[j+1])))
        throw new Error('The next state must match the shape of the previous state.');
      const sequence=results[0]?[steps,...results[0]]:null;
      results=n.op.fields?.RETURN==='all'?[sequence,...states]:n.op.fields?.RETURN==='sequence'?[sequence]:[results[0]];
    }
    if(i+1<Number(times)){
      if(!results.every((s):s is number[]=>!!s))throw new RuntimeValue();
      sources=results;
    }
  }
  return {shape:results.length===1?results[0]:null,params,results};
}

export function checkNetwork(plan:NetworkPlan):NetworkCheck{
  return inspectPlan(plan);
}

function inspectPlan(plan: NetworkPlan, path:string[]=[], budget={visits:0}): NetworkCheck {
  const details = new Map<string,NodeInfo>(), order: NetworkNode[] = [];
  const problems: NetworkCheck['problems'] = [];
  const map = new Map(plan.nodes.map(n => [n.id,n]));
  const visiting = new Set<string>();
  const inspection: Inspection = { groups: new Map(), visits: 0, layers: 0 };
  const problem = (id:string,message:string,hint?:string) => {
    if (!problems.some(p => p.node === id && p.message === message)) problems.push({node:id,message,hint});
  };
  const visit = (n:NetworkNode, depth=0) => {
    if (details.has(n.id)) return;
    if (visiting.has(n.id) || depth > 256) {
      problem(n.id,'This connection creates a cycle or exceeds the layer limit.','Use an RNN, GRU or LSTM for recurrent state.');
      return;
    }
    visiting.add(n.id);
    const parentInfo = n.parents.map(id => {
      const parent = map.get(id);
      if (parent) visit(parent,depth+1);
      return details.get(id);
    });
    const data: NodeInfo = { name:nodeName(n), shape:null, params:null, depth: parentInfo.reduce((v,p) => Math.max(v,(p?.depth ?? 0)+1),0) };
    if (++budget.visits>8192) {
      problem(n.id,'Reduce module nesting or use fewer layers.');
    } else if (n.observed) {
      data.shape = n.observed.shape; data.params = n.observed.params;
    } else if (n.parents.length !== ports(n).length || parentInfo.some(p => !p)) {
      problem(n.id,'Connect every input on ' + data.name + '.','Choose a layer output, then the empty input.');
    } else if(opKey(n)!=='module_output'&&parentInfo.some(p=>(p?.results?.length??0)>1)) {
      problem(n.id,'Choose an individual module output.','Select the module and choose a named result.');
    } else {
      try {
        const key=opKey(n);
        let op=n.op;
        if(n.relative){
          const mode=String(child(op,n.relative)?.fields?.MODE);
          const size=autoSize(mode,{shape:parentInfo[0]?.shape??undefined});
          if(typeof size!=='number')throw new RuntimeValue();
          op=setArg(op,n.relative,blockScalar(size,op.id+'_auto'));
        }
        const info = key.startsWith('module_') ? inspectModule(n,parentInfo as NodeInfo[],plan,path,budget,inspection)
          : inspectOp(op,parentInfo.map(p => p?.shape ?? null),plan,inspection);
        if('results' in info)data.results=info.results as NodeInfo['results'];
        data.shape = info.shape;
        data.params = info.params;
        data.name = info.label ?? data.name;
        if (data.shape && data.shape.reduce((a,b)=>a*b,1)>1_000_000) problem(n.id,'Layer output exceeds one million values per sample.');
      } catch (e) {
        if (!(e instanceof RuntimeValue)) {
          const message = (e as Error).message;
          const hint = (e as {hint?:string}).hint ?? (/reshape/i.test(message) ? 'Match the product of the dimensions, or insert Flatten.' :
            /conv|pool/i.test(message) ? 'Check the number of axes, kernel and stride.' : undefined);
          problem(n.id,message,hint);
        }
      }
    }
    visiting.delete(n.id); details.set(n.id,data); order.push(n);
  };
  plan.nodes.forEach(n => visit(n));
  const inputs = plan.nodes.filter(inputNode);
  if (plan.kind !== 'observed') {
    if (map.size !== plan.nodes.length) problem('', 'Each diagram node needs a distinct ID.');
    if (new Set(plan.outputs).size !== plan.outputs.length) problem('', 'Use each layer only once as an output.');
    const used = new Set(plan.outputs);
    for (const n of [...order].reverse()) if (used.has(n.id)) n.parents.forEach(p => used.add(p));
    if (!inputs.length) problem(plan.nodes[0]?.id ?? '', 'Add an input with the shape of one sample.');
    if (!plan.outputs.length) problem(plan.nodes.at(-1)?.id ?? '', 'Choose an output layer.');
    for (const n of plan.nodes) if (!used.has(n.id)) problem(n.id, nodeName(n) + ' has no path to an output.', 'Connect it to another layer, mark it as an output or remove it.');
    if (plan.nodes.length - inputs.length > 256 || inputs.length > 64 || plan.outputs.length > 64) problem('', 'A network can have up to 256 layers and 64 inputs or outputs.');
    const xs=sequence(child(plan.train,'X')), ys=sequence(child(plan.train,'Y'));
    if (plan.train && xs.length && xs.length !== inputs.length && !xs.some(b=>b?.type==='variables_get')) problem(inputs[0]?.id ?? '', 'Training supplies ' + xs.length + ' inputs for ' + inputs.length + ' input ports.');
    if (plan.train && ys.length && ys.length !== plan.outputs.length && !ys.some(b=>b?.type==='variables_get')) problem(plan.outputs[0] ?? '', 'Connect a target for each output in Train.');
    inputs.forEach((n,i) => {
      const shape = details.get(n.id)?.shape;
      const feed = safeFacts(xs[i],plan)?.shape;
      if (shape && feed && shape.join() !== feed.join()) problem(n.id,'Input expects [' + shape + '] but training supplies [' + feed + '].','Select Auto or change the sample shape.');
    });
    plan.outputs.forEach((id,i) => {
      const node = map.get(id), result = details.get(id);
      if (!node || inputNode(node)) { problem(id,'Choose an applied layer for each output.'); return; }
      const loss = plan.losses?.[i] ?? plan.losses?.[0];
      if (!loss || !result?.shape || node.op.type === 'gradflow_dense') return;
      const shape = result.shape;
      const target = safeFacts(ys[i],plan);
      const classification = loss === 'crossentropy' || loss === 'bce';
      const expected = loss === 'crossentropy' && shape.length===1 ? target?.classes || undefined : loss === 'bce' ? 1 : undefined;
      const classes = shape.at(-1) ?? 0;
      const prefix = shape.slice(0,-1);
      const badTarget = target?.target && shape.length>1 && target.target.join()!==prefix.join() &&
        !(loss==='bce' && target.target.join()===shape.join());
      if (classification && badTarget) {
        problem(id,'Expected one label per position ['+prefix+'], received ['+target?.target+'].','Choose matching labels or reduce the sequence or image before classification.');
      } else if (classification && ((expected && classes !== expected) || (loss === 'crossentropy' && classes < 2))) {
        problem(id,'Output ' + (i+1) + ' has shape [' + shape + ']. Expected ' + (expected ? '[' + expected + '].' : 'one value per class.'),
          shape.length > 1 ? 'Insert Flatten or global pooling before Dense.' : 'Set the final Dense width to Auto or choose matching units.');
      } else if (classification && Object.hasOwn(ACTIVATIONS,opKey(node)) && opKey(node) !== (loss === 'bce' ? 'sigmoid' : 'softmax')) {
        problem(id,'Incompatible final activation.','Use logits or ' + (loss === 'bce' ? 'Sigmoid.' : 'Softmax.'));
      } else if (['mse','mae','huber'].includes(loss) && target?.target && shape.join() !== target.target.join()) {
        problem(id,'Numeric targets have shape [' + target.target + '] but this output is [' + shape + '].','Change the last Dense width or reshape the targets.');
      }
    });
  }
  const params = [...details.values()].reduce<number|null>((a,v)=>a===null || v.params===null ? null : a+v.params,0);
  if (params && params>5_000_000) problem(plan.outputs[0] ?? '','Reduce the number of parameters to five million or fewer.');
  for (const p of problems) {
    const info = details.get(p.node);
    if (info && !info.error) {info.error=p.message; info.hint=p.hint;}
  }
  return {details,order,problems,params,expanded:inspection.layers};
}

export function observedNetwork(chart: ChartSpec, index: number, state: WorkspaceState): NetworkPlan {
  const arch = chart.architecture!;
  const plan = basePlan(state,'observed_'+index,'Last run · model ' + (index+1));
  plan.kind = 'observed';
  plan.locked = 'Snapshot of the executed network. Select a layer to find its source. Edit control flow in Blocks.';
  const ref = (n: number) => 'observed_'+index+'_'+n;
  arch.inputs.forEach((s,i) => plan.nodes.push({id:ref(-i-1),op:shapeBlock(ref(-i-1)),parents:[],
    observed:{title:'Input '+(i+1),shape:s,params:0}}));
  arch.layers.forEach((l,i) => plan.nodes.push({id:ref(i),op:{id:ref(i),type:'observed'},parents:l.parents.map(ref),
    source:l.blockId,observed:{title:l.name,shape:l.output,params:l.params}}));
  plan.outputs = arch.outputs.map(ref);
  return plan;
}
