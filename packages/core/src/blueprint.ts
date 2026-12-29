/** A reversible, non-executing view of network declarations in Blockly JSON.
 * Keep whole layer expressions (including user expressions) on the nodes.
 * Control flow is never evaluated or flattened by the editor. */
import { calculateSize } from './dimensions';
import { pickBlock, type AstBlock as Block, type WorkspaceState } from './interpreter';
import { type SampleInfo, autoSize } from './auto';
import type { Value } from './ir';

export const child = (b: Block | undefined | null, key: string) => pickBlock(b?.inputs?.[key]);
export const refId = (v: unknown) => typeof v === 'string' ? v : (v as {id?: string})?.id ?? '';
const get = (b?: Block | null) => b?.type === 'variables_get' ? refId(b.fields?.VAR) : '';
const set = (b: Block) => b.type === 'gradflow_set' ? refId(b.fields?.NAME) : b.type === 'variables_set' ? refId(b.fields?.VAR) : '';
const key = (b: Block) => b.type.replace(/^gradflow_/, '');
export function stack(top?: Block) {
  const blocks: Block[] = [];
  for (let b = top; b && blocks.length < 10000; b = b.next?.block) blocks.push(b);
  return blocks;
}

export type NetworkNode = {
  id: string;
  op: Block;
  parents: string[];
  source?: string;
  variable?: string;
  caption?: string;
  portNames?: string[];
  relative?: string;
  position?: {x:number;y:number};
  group?: {id:string;name:string};
  observed?: { shape: number[] | null; params: number | null; title: string };
};
export type NetworkPlan = {
  id: string;
  name: string;
  kind: 'chain' | 'graph' | 'fresh' | 'observed';
  nodes: NetworkNode[];
  outputs: string[];
  statements: string[];
  declaration?: string;
  analysisLimited?: boolean;
  binding?: string;
  locked?: string;
  requiresRun?: boolean;
  train?: Block;
  losses?: string[];
  facts: Map<string, SampleInfo>;
  literals: Map<string, Value>;
  components: Map<string, Block>;
  modules?: Map<string, Block>;
  moduleWidth?: number;
  settings?: Map<string,number>;
  preset?: string;
};
export interface NodeInfo {
  name: string;
  shape: number[] | null;
  params: number | null;
  depth: number;
  results?: (number[]|null)[];
  error?: string;
  hint?: string;
}
export interface NetworkCheck {
  details: Map<string, NodeInfo>;
  order: NetworkNode[];
  problems: {node: string; message: string; hint?: string}[];
  params: number | null;
  expanded: number;
}

function list(b?: Block | null): (Block | null)[] {
  if (!b) return [];
  if (b.type === 'gradflow_graph_pair') return [child(b, 'A'), child(b, 'B')];
  if (b.type === 'lists_create_with') return Array.from({length: Math.min(256, Number(b.extraState?.itemCount ?? 0))}, (_, i) => child(b, 'ADD' + i));
  return [b];
}

export function literal(b: Block | null, plan: NetworkPlan, depth = 0): Value | undefined {
  if (!b || depth > 12) return;
  if (get(b)) return plan.literals.get(get(b));
  if (b.type==='gradflow_dimension'){
    const mode=String(b.fields?.MODE??'value');
    const left=literal(child(b,'A'),plan,depth+1);
    const right=mode==='value'||mode==='round'?1:literal(child(b,'B'),plan,depth+1);
    if(typeof left==='number'&&typeof right==='number')return calculateSize(mode,left,right,b.id);
    return;
  }
  if (b.type === 'gradflow_module_setting') {
    const k=String(b.fields?.KEY??'').trim();
    return plan.settings?.get(k)??(child(b,'DEFAULT')?literal(child(b,'DEFAULT'),plan,depth+1):1);
  }
  if (b.type === 'gradflow_module_width') return plan.moduleWidth;
  if (b.type === 'math_number' || b.type === 'math_integer') return Number(b.fields?.NUM ?? 0);
  if (b.type === 'text') return String(b.fields?.TEXT ?? '');
  if (b.type === 'gradflow_auto_shape' || b.type === 'gradflow_auto_size') {
    const data = child(b, 'DATA');
    return autoSize(b.type.endsWith('shape') ? 'shape' : String(b.fields?.MODE ?? 'output'), facts(data, plan, depth + 1) ?? {}, b.id);
  }
  if (b.type === 'lists_create_with') {
    const values = list(b).map(v => literal(v, plan, depth + 1));
    if (values.every((v): v is number => typeof v === 'number')) return values;
    if (values.every((v): v is string => typeof v === 'string')) return values;
  }
  if (b.type === 'gradflow_list_length' && child(b, 'LIST')?.type === 'gradflow_classes') {
    return facts(child(child(b, 'LIST'), 'DATASET'), plan, depth + 1)?.classes;
  }
  if (b.type === 'gradflow_vocab_size') return facts(child(b, 'VOCABULARY'), plan, depth + 1)?.tokens;
}

/** Infer dimensions from constant metadata only. Never read files, prompt, run
 * a loop, train a model or call a custom function during an edit. */
export function facts(b: Block | null, plan: NetworkPlan, depth = 0): SampleInfo | undefined {
  if (!b || depth > 14) return;
  if (get(b)) return plan.facts.get(get(b));
  const trace = (k: string) => facts(child(b,k), plan, depth + 1);
  const number = (k: string) => Number(literal(child(b,k),plan,depth + 1));
  switch (key(b)) {
    case 'shape_pairs': {
      const size=number('SIZE');
      if(!Number.isInteger(size))return;
      return b.fields?.MODE==='labels'?{shape:[size,size],target:[size,size],classes:2}:{shape:[size,size,1]};
    }
    case 'language_batch': {
      const width=number('LENGTH');
      if(Number.isInteger(width))return {shape:[width],target:[width],classes:trace('VOCABULARY')?.tokens};
      return;
    }
    case 'text_dictionary': {
      const v=literal(child(b,'TEXTS'),plan,depth+1);
      const text=typeof v==='string'?v:Array.isArray(v)&&v.every(s=>typeof s==='string')?v.join(''):'';
      if(text&&text.length<=500000)return {tokens:4+new Set(text).size};
      return;
    }
    case 'dataset': {
      const ds = b.fields?.DATASET ?? 'Iris';
      return {shape: [ds === 'Iris' ? 4 : 2], classes: ds === 'XOR' ? 2 : 3, target:[1]};
    }
    case 'image_pairs': {
      const height=number('HEIGHT'),width=number('WIDTH');
      if(!Number.isInteger(height)||!Number.isInteger(width))return;
      return {shape:[height,width,b.fields?.CHANNELS==='rgb'?3:1],target:[height,width],classes:b.fields?.MASK==='ids'?undefined:2};
    }
    case 'image_pair_data': {
      const pairs=trace('PAIRS');
      if(pairs)return b.fields?.MODE==='masks'?{...pairs,shape:pairs.target}:{shape:pairs.shape};
      return;
    }
    case 'image_digits': return {shape:[8,8,1],classes:10,target:[1]};
    case 'image_dataset': {
      const dims = [number('HEIGHT'), number('WIDTH'), 3];
      if (dims.every(Number.isFinite)) return { shape: dims };
      return;
    }
    case 'labels': {
      const ds = trace('DATASET');
      if (ds) return {shape:[1], target:[1], classes:ds.classes};
      return;
    }
    case 'split': case 'three_way': case 'shuffle': case 'features': return trace('DATASET');
    case 'split_part': return trace('SPLIT');
    case 'encode_tokens': return number('LENGTH') > 0 ? {shape:[number('LENGTH')]} : undefined;
    case 'tensor_slice': {
      const shape = trace('TENSOR')?.shape?.slice();
      const axis = number('AXIS') - 1;
      if (shape && axis >= 0 && axis < shape.length && number('STEP') === 1 && number('START') >= 0 && number('END') <= shape[axis]) {
        shape[axis] = number('END') - number('START');
        return {shape};
      }
      return;
    }
    case 'tensor_unsqueeze': if (number('AXIS') === 1 && child(b,'TENSOR')?.type === 'gradflow_tensor_arange') return {shape:[1],target:[1]}; return;
    case 'lists_create_with': {
      const first = child(b,'ADD0');
      if (first?.type === 'lists_create_with') return {shape:[list(first).length], target:[list(first).length]};
      if (first?.type === 'math_number') return {shape:[1], target:[1]};
      return;
    }
    case 'tensor': {
      const raw = child(b,'LIST');
      if (raw?.type !== 'gradflow_parse_data' || raw.fields?.FORMAT !== 'json') return trace('LIST');
      const text = literal(child(raw,'TEXT'),plan,depth+1);
      if (typeof text !== 'string' || text.length > 100000) return;
      try {
        let v = JSON.parse(text)?.[0];
        const shape: number[] = [];
        while (Array.isArray(v) && shape.length < 5) { shape.push(v.length); v = v[0]; }
        if (typeof v === 'number') return {shape:shape.length ? shape : [1], target:shape.length ? shape : [1]};
      } catch { /* incomplete text */ }
    }
  }
}

export function basePlan(state: WorkspaceState, id: string, name: string): NetworkPlan {
  return { id, name, kind:'chain', nodes:[], outputs:[], statements:[], facts:new Map(), literals:new Map(),
    modules:new Map((state.blocks?.blocks ?? []).filter(b => b.type === 'gradflow_module_define').map(b=>[String(b.fields?.NAME ?? '').trim(),b])),
    components:new Map((state.blocks?.blocks ?? []).filter(b => b.type === 'gradflow_component_define').map(b => [String(b.fields?.NAME ?? '').trim(), b])) };
}

/** Inspect each block once, including inactive stacks, custom functions and every
 * branch of a multi-way conditional. No recursion through user-controlled stacks. */
const limitReason = 'The diagram cannot safely read this program. Check its size, nesting and block IDs in Blocks.';
const modelTypes = new Set(['gradflow_sequential', 'gradflow_new_model', 'gradflow_graph_model']);

function scanProgram(state: WorkspaceState, entry: Block | undefined) {
  const reads = new Map<string, Set<string>>();
  const dynamicModels = new Set<string>();
  const changed = new Set<string>();
  const roots = state.blocks?.blocks ?? [];
  if (roots.length > 10_000 || (state.variables?.length ?? 0) > 20_000) return;
  const pending = roots.map(block => ({ block, owner: block?.id, main: block === entry, depth: 0 }));
  const seen = new Set<Block>();
  const ids = new Set<string>();
  let modelCount = 0, statements = 0;
  while (pending.length) {
    const { block, main, owner, depth } = pending.pop()!;
    if (depth > 320 || seen.size >= 20_000 || seen.has(block) || typeof block?.type !== 'string') return;
    if (block.id && ids.has(block.id)) return;
    seen.add(block);
    if (block.id) ids.add(block.id);
    if (main && ++statements > 10_000) return;
    if (main && set(block) && modelTypes.has(child(block, 'VALUE')?.type ?? '') && ++modelCount > 64) return;
    const read = get(block);
    if (read) {
      if (!reads.has(read)) reads.set(read, new Set());
      reads.get(read)!.add(owner);
    }
    if (!main && block.type === 'gradflow_add_layer') dynamicModels.add(get(child(block, 'MODEL')));
    if (!main && set(block)) changed.add(set(block));
    if (['gradflow_change', 'math_change', 'gradflow_ask'].includes(block.type)) {
      changed.add(refId(block.fields?.NAME ?? block.fields?.VAR));
    }
    if (['gradflow_for', 'gradflow_for_each', 'gradflow_for_dict'].includes(block.type)) {
      changed.add(refId(block.fields?.VAR));
      if (block.type === 'gradflow_for_dict') changed.add(refId(block.fields?.KEY));
    }
    const next = block.next?.block;
    if (next) pending.push({ block: next, owner: main ? next.id : owner, main, depth });
    for (const input of Object.values(block.inputs ?? {})) {
      const sub = pickBlock(input);
      if (sub) pending.push({ block: sub, owner, main: false, depth: depth + 1 });
      if (pending.length > 20_000) return;
    }
  }
  return { reads, changed, dynamicModels };
}

export function declarationSnapshot(code: Block[], region: Set<string>): string {
  return JSON.stringify(code.filter(b => region.has(b.id)).map(({ next: _next, ...statement }) => statement));
}

/** Metadata is optional, e.g. an incomplete Auto expression in Train. */
export function safeFacts(block: Block | null, plan: NetworkPlan) {
  try { return facts(block, plan); } catch { return undefined; }
}
const dynamicReason = 'Built by a function, loop or changing expression. Edit its blocks or run to inspect the resulting network.';
const graphTypes = ['graph_input','graph_apply','graph_attention','graph_merge','graph_concat','module_call','module_output','module_repeat','module_scan'];
export function readNetworks(state: WorkspaceState): NetworkPlan[] {
  const entry = state.blocks?.blocks?.find(b => b?.type === 'gradflow_when_clicked');
  const scan = scanProgram(state, entry);
  if (!scan) {
    const plan = basePlan({}, 'limited', 'Large program');
    plan.locked = limitReason;
    plan.analysisLimited = true;
    return [plan];
  }
  const { reads, changed, dynamicModels } = scan;
  const env = basePlan(state, '', '');
  const plans: NetworkPlan[] = [];
  const vars = new Map(state.variables?.map(v => [v.id,v.name]));
  const code = stack(entry);
  const nodes = new Map<string, NetworkNode>();
  const declared = new Map<string, Block>();
  const variableNodes = new Map<string, string>();
  const models = new Map<string, NetworkPlan>();
  const resolve = (block: Block | null): string => {
    if (!block) return '';
    if (get(block)) return variableNodes.get(get(block)) ?? '';
    if (!graphTypes.includes(key(block))) return '';
    if (nodes.has(block.id)) return block.id;
    const type = key(block);
    const parents = type === 'graph_input' ? [] : type==='module_scan' ?
      [resolve(child(block,'SOURCE')),...list(child(block,'STATE')).map(resolve),...(child(block,'MASK')?[resolve(child(block,'MASK'))]:[])] :
      (type === 'graph_apply' || type.startsWith('module_')) ? list(child(block,'SOURCE')).map(resolve) :
      (type === 'graph_attention' ? ['Q','K','V'] : ['A','B']).map(k => resolve(child(block,k)));
    const op = type === 'graph_apply' || type === 'graph_attention' ? child(block,'LAYER') : block;
    const def=env.modules?.get(String(block.fields?.NAME??'').trim());
    const names=String(def?.fields?.LABELS??'').split(',');
    const portNames=type==='module_scan'?['Steps',...list(child(block,'STATE')).map((_,i)=>names[i+1]?.trim()||'State '+(i+1)),...(child(block,'MASK')?['Mask']:[])]:
      type==='module_call'||type==='module_repeat'?Array.from({length:Math.min(64,Number(def?.fields?.INPUTS??parents.length))},(_,i)=>names[i]?.trim()||'In '+(i+1)):undefined;
    const relative=['UNITS','FILTERS','DIM'].find(k=>{
      const arg=child(op,k),source=get(child(arg,'DATA'));
      return arg?.type==='gradflow_auto_size'&&source&&variableNodes.get(source)===parents[0]&&
        ['features','double','half'].includes(String(arg.fields?.MODE));
    });
    nodes.set(block.id, {id:block.id, parents, portNames, relative, op: op ?? {type:'missing',id:block.id}, source:block.id});
    return block.id;
  };
  for (const s of code) {
    if ((s as Block & {enabled?:boolean}).enabled === false) continue;
    const varId = set(s);
    const b = varId ? child(s, 'VALUE') : null;
    const m = models.get(get(child(s,'MODEL')));
    if (m) {
      if (s.type === 'gradflow_add_layer' && m.kind !== 'chain') m.locked = dynamicReason;
      if (s.type === 'gradflow_add_layer' && m.kind === 'chain') {
        const op = child(s,'LAYER') ?? { type:'missing',id:s.id };
        m.nodes.push({id:op.id,op,source:op.id,parents:[m.nodes.at(-1)!.id]});
        m.outputs = [op.id];
        m.statements.push(s.id);
      }
      if (s.type === 'gradflow_compile_network' || s.type === 'gradflow_compile') {
        const losses = list(child(s,'LOSS')).map(l => l?.type.replace('gradflow_loss_','') ?? '');
        m.losses = losses.length ? losses : [String(s.fields?.LOSS ?? '')];
      }
      if (s.type === 'gradflow_train' || s.type === 'gradflow_resume' || s.type === 'gradflow_backward') {
        m.train = s;
        const data = list(child(s,'X'));
        const hint = safeFacts(data[0],env);
        if (m.kind === 'chain' && hint?.shape) m.nodes[0].op = shapeBlock(m.nodes[0].id, hint.shape);
        if (m.kind === 'chain' && data[0] && canRepeat(data[0],m)) {
          m.nodes[0].op = automaticShape(m.nodes[0].id, data[0]);
        }
      }
    }
    if (b) {
      if (declared.has(varId)) changed.add(varId);
      declared.set(varId,s);
      env.facts.delete(varId); env.literals.delete(varId);
      try {
        const meta = facts(b,env), value = literal(b,env);
        if (meta) env.facts.set(varId, meta);
        if (value !== undefined) env.literals.set(varId, value);
      } catch { /* A bad field is diagnosed on the corresponding layer. */ }
      if (graphTypes.includes(key(b))) {
        const ref = resolve(b);
        const node = nodes.get(ref)!;
        node.variable = varId;
        node.caption = vars.get(varId);
        variableNodes.set(varId, ref);
      } else variableNodes.delete(varId);
      if (modelTypes.has(b.type)) {
        const plan = basePlan(state, s.id, vars.get(varId) ?? 'model');
        plan.binding = varId;
        plan.facts = new Map(env.facts); plan.literals = new Map(env.literals);
        if (b.type === 'gradflow_graph_model') {
          plan.kind = 'graph';
          const inputs = list(child(b,'INPUTS')).map(resolve);
          plan.outputs = list(child(b,'OUTPUTS')).map(resolve);
          const needed = new Set<string>(inputs);
          const pending = [...plan.outputs];
          while (pending.length) {
            const ref = pending.pop()!;
            if (needed.has(ref)) continue;
            needed.add(ref);
            pending.push(...(nodes.get(ref)?.parents ?? []));
          }
          const selected = [...nodes.values()].filter(n => needed.has(n.id));
          plan.nodes = [...inputs.map(i => nodes.get(i)!), ...selected.filter(n => !inputs.includes(n.id))].filter(Boolean);
          if (needed.has('') || inputs.some(i => nodes.get(i)?.op.type !== 'gradflow_graph_input') ||
              new Set(inputs).size !== inputs.length || selected.some(n => !n.parents.length && !inputs.includes(n.id))) plan.locked = dynamicReason;
          for (const node of selected) if (node.variable) plan.statements.push(declared.get(node.variable)!.id);
        } else {
          const first = 'input_' + b.id;
          plan.nodes.push({ id:first, op:shapeBlock(first),parents:[],source:b.id });
          const n = Math.min(64, Number(b.fields?.COUNT ?? b.extraState?.count ?? 3));
          if (b.type === 'gradflow_sequential') for (let i=0; i<n; i++) {
            const op = child(b,'LAYER'+i) ?? {type:'missing',id:b.id + '_' + i};
            plan.nodes.push({id:op.id, op, parents:[plan.nodes.at(-1)!.id],source:op.type === 'missing' ? b.id : op.id});
          }
          plan.outputs = plan.nodes.slice(1).length ? [plan.nodes.at(-1)!.id] : [];
        }
        const data=(s as Block&{data?:string}).data;
        if(typeof data==='string'&&data.startsWith('gf-layout:')&&data.length<32000){
          try{
            const positions=JSON.parse(data.slice(10));
            plan.nodes.forEach((node,i)=>{
              const p=positions?.[i];
              if(!Array.isArray(p))return;
              if(p.length>=2&&p.slice(0,2).every(n=>Number.isFinite(n)&&n>=0&&n<=100000))node.position={x:p[0],y:p[1]};
              if(typeof p[2]==='string'&&p[2].length<=80&&typeof p[3]==='string'&&p[3].length<=60)
                node.group={id:p[2],name:p[3]};
            });
          }catch { /* Ignore stale layout data. */ }
        }
        plan.statements.push(s.id);
        plans.push(plan); models.set(varId,plan);
      }
    }
  }
  for (const plan of plans) {
    if (plan.nodes.length > 320 || plan.outputs.length > 64) {
      plan.nodes = [];
      plan.outputs = [];
      plan.locked = 'A diagram supports up to 256 layers and 64 inputs or outputs. Edit this model in Blocks.';
      continue;
    }
    const region = new Set(plan.statements);
    const indices = code.flatMap((b,i) => region.has(b.id) ? [i] : []);
    if (indices.length !== region.size || indices.at(-1)! - indices[0] + 1 !== indices.length ||
        dynamicModels.has(plan.binding!) || changed.has(plan.binding!)) plan.locked = dynamicReason;
    if (plan.nodes.some(n => n.op.type === 'gradflow_dense')) plan.locked = 'Legacy Dense uses automatic sizing. Edit it in Blocks.';
    for (const n of plan.nodes) {
      if (!n.variable) continue;
      if (changed.has(n.variable)) plan.locked = dynamicReason;
      for (const source of reads.get(n.variable) ?? []) {
        if (!region.has(source)) {
          plan.locked = 'A connection is used outside this model. Edit its blocks to keep those references intact.';
          break;
        }
      }
    }
    if (dynamicModels.has(plan.binding!) || plan.locked === dynamicReason) plan.requiresRun = true;
    if (!plan.locked) {
      try { plan.declaration = declarationSnapshot(code, region); }
      catch { plan.locked = limitReason; }
    }
  }
  return plans;
}

function canRepeat(b: Block, plan: NetworkPlan) {
  if (get(b)) return plan.facts.has(get(b));
  return ['gradflow_features','gradflow_labels'].includes(b.type) && !!get(child(b,'DATASET')) && plan.facts.has(get(child(b,'DATASET')));
}

export function autoSource(plan: NetworkPlan, target: boolean, index = 0): Block | undefined {
  const source = list(child(plan.train, target ? 'Y':'X'))[index];
  if (source && canRepeat(source,plan)) return child(source,'DATASET') ?? source;
  return undefined;
}

export function makeOp(type: string, id: string, fields: Record<string,unknown> = {}, children: Record<string,Block> = {}): Block {
  return {type:'gradflow_'+type,id,fields,inputs:Object.fromEntries(Object.entries(children).map(([k,block]) => [k,{block}]))};
}
export function blockScalar(n: string|number, id: string): Block {
  return typeof n === 'number' ? {type:'math_number',id,fields:{NUM:n}} : {type:'text',id,fields:{TEXT:n}};
}
export function setArg(b: Block, k: string, arg: Block): Block {
  return {...b,inputs:{...b.inputs,[k]:{block:arg}}};
}
export function shapeBlock(id: string, shape?: number[]): Block {
  return makeOp('graph_input',id,{},shape ? {SHAPE:blockScalar(shape.join(', '), id+'_shape')} : {});
}
export function automaticShape(id:string, data:Block) {
  return makeOp('graph_input',id,{},{SHAPE:makeOp('auto_shape',id+'_shape',{}, {DATA:data})});
}
