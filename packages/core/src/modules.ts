import type { AstBlock } from './interpreter';
import { GradflowError, isDictionary, isNode, toNumber, type GraphNode, type LayerSpec, type Value } from './ir';
import { inferLayer } from './graph';
import { checkedSize } from './tensor';

export function moduleDefinitions(top: AstBlock[]) {
  const definitions = new Map<string, AstBlock>();
  for (const def of top) {
    if (def.type !== 'gradflow_module_define') continue;
    const name = String(def.fields?.NAME ?? '').trim();
    if (!name) fail(def, 'Give your module a name.');
    if (definitions.has(name)) fail(def, 'Two modules are named "' + name + '". Rename one.');
    definitions.set(name, def);
  }
  return definitions;
}

function fail(block: AstBlock, message: string): never {
  throw new GradflowError(message, { blockId: block.id });
}

type Input = (name: string, fallback?: Value) => Value;
type Evaluate = (def: AstBlock) => Value;
type Frame = {
  def: AstBlock; ports: GraphNode[]; width: number; group?: string; nested: number; step?: number;
  settings: ReadonlyMap<string, number>;
};

function nodes(value: Value, block: AstBlock): GraphNode[] {
  const list = Array.isArray(value) ? value : [value];
  if (!list.length || !list.every(isNode)) {
    return fail(block, 'Connect a graph node or a list of nodes. Use Pair to supply two connections.');
  }
  return list;
}

function count(value: number, role: string, max: number, block: AstBlock): number {
  if (!Number.isSafeInteger(value) || value < 1 || value > max) {
    fail(block, 'Choose a whole number from 1 to ' + max + ' for ' + role + '.');
  }
  return value;
}

function apply(block: AstBlock, layer: LayerSpec, ...parents: GraphNode[]): GraphNode {
  const { shape } = inferLayer(layer, parents.map(n => n.shape), block.id);
  checkedSize(shape, block.id);
  return { kind: 'node', parents, shape, layer, blockId: block.id };
}

/**
 * Expand a visual module into ordinary graph nodes. Stop at the caller's ports
 * and copy each internal node exactly once, even when branches reconverge.
 * A shared outer call owns unshared children. Explicit inner ties take priority.
 */
function expand(frame: Frame, outputs: GraphNode[], call: AstBlock): GraphNode[] {
  const memo = new Map<GraphNode, GraphNode>(frame.ports.map(port => [port, port]));
  const portCount = memo.size;
  let total = 0;
  function visit(node: GraphNode): GraphNode {
    const known = memo.get(node);
    if (known) return known;
    if (!node.layer) fail(frame.def, 'Use module inputs for external connections instead of creating a graph input inside the module.');
    if (++total > 256) fail(call, 'A module can expand to at most 256 layers.');
    const parents = node.parents.map(visit);
    const weightGroup = node.weightGroup ?? (frame.group && JSON.stringify(['module', frame.group, memo.size - portCount]));
    const copy = { ...node, parents, weightGroup, step: node.step ?? frame.step };
    memo.set(node, copy);
    return copy;
  }
  return outputs.map(visit);
}

export class ModuleRuntime {
  private readonly stack: Frame[] = [];
  private calls = 0;
  private serial = 0;
  constructor(private readonly definitions: Map<string, AstBlock>) {}

  value(block: AstBlock, input: Input, evaluate: Evaluate): Value {
    const current = this.stack.at(-1);
    if (block.type === 'gradflow_module_width') {
      return current?.width ?? fail(block, 'Use module width inside a module definition.');
    }
    if (block.type === 'gradflow_module_setting') {
      if (!current) return fail(block, 'Use a module setting inside a module definition.');
      const key = String(block.fields?.KEY ?? '').trim();
      if (!key) return fail(block, 'Give this module setting a name.');
      return current.settings.get(key) ?? toNumber(input('DEFAULT', 1), block.id, 'the default for ' + key);
    }
    if (block.type === 'gradflow_module_port' || block.type === 'gradflow_module_output') {
      const list = block.type === 'gradflow_module_output' ? nodes(input('SOURCE'), block) : current?.ports;
      if (!list) return fail(block, 'Use module input inside a module definition.');
      return list[count(Number(block.fields?.INDEX ?? 1), 'the port number', list.length, block) - 1];
    }
    const name = String(block.fields?.NAME ?? '').trim();
    const def = this.definitions.get(name);
    if (!def) return fail(block, 'Module "' + name + '" is not defined. Choose an existing module or create its definition.');
    if (!current) this.calls = 0;
    if (this.stack.some(f => f.def === def) || this.stack.length >= 24) {
      fail(block, 'Modules cannot call themselves or nest more than 24 levels deep.');
    }
    const ins = count(Number(def.fields?.INPUTS ?? 1), 'the number of inputs', 64, def);
    const outs = count(Number(def.fields?.OUTPUTS ?? 1), 'the number of outputs', 64, def);
    const source = nodes(input('SOURCE'), block);
    const size = toNumber(input('WIDTH', Number(def.fields?.DEFAULT_WIDTH ?? 8)), block.id, 'module width');
    const width = count(size === 0 ? source[0].shape.at(-1)! : size, 'the module width', 4096, block);
    const config = input('SETTINGS', null);
    const settings = new Map<string, number>();
    if (config != null) {
      if (!isDictionary(config)) return fail(block, 'Connect a dictionary of named numbers to Settings.');
      for (const [k, value] of config) {
        const key = k.trim();
        if (!key || settings.has(key)) fail(block, 'Choose distinct, non-empty setting names.');
        settings.set(key, toNumber(value, block.id, 'the setting ' + key));
      }
    }
    const scan = block.type === 'gradflow_module_scan';
    const group = block.fields?.WEIGHTS === 'shared' ? 'named:' + name : !scan ? undefined
      : current?.group ? current.group + '/scan:' + ++current.nested : 'scan:' + ++this.serial;
    const invoke = (ports: GraphNode[], step?: number) => {
      if (ports.length !== ins) {
        fail(block, 'Module "' + name + '" needs ' + ins + ' input(s), received ' + ports.length + '.');
      }
      if (++this.calls > 1024) fail(block, 'Too many nested module calls. Reduce the number of steps or repeats.');
      const frame: Frame = { def, ports, width, group, nested: 0, step, settings };
      this.stack.push(frame);
      try {
        const result = nodes(evaluate(def), def);
        if (result.length !== outs) {
          fail(def, 'Module "' + name + '" declares ' + outs + ' output(s) but returns ' + result.length + '.');
        }
        return expand(frame, result, block);
      } finally {
        this.stack.pop();
      }
    };
    if (scan) {
      if (source.length !== 1 || ins < 2 || !(outs === ins || (ins === 2 && outs === 1))) {
        fail(block, 'Scan one sequence with a cell taking [step, state] and returning state, or [step, h, …] returning [output, next h, …].');
      }
      return this.scan(block, input, source[0], width, ins - 1, invoke);
    }
    const times = block.type === 'gradflow_module_repeat'
      ? count(toNumber(input('TIMES', 2), block.id), 'the repeat count', 256, block) : 1;
    let result = source;
    for (let i = 0; i < times; i++) result = invoke(result);
    return result.length === 1 ? result[0] : result;
  }

  /** Unroll time along sample axis zero. The batch axis is implicit. */
  private scan(
    block: AstBlock, input: Input, source: GraphNode, width: number, stateCount: number,
    invoke: (ports: GraphNode[], step: number) => GraphNode[],
  ): Value {
    const steps = count(source.shape[0], 'the sequence length', 256, block);
    if (source.shape.length < 2) fail(block, 'A sequence needs a time axis and at least one feature axis.');
    const mask = input('MASK', null);
    if (mask != null && (!isNode(mask) || mask.shape.length !== 1 || mask.shape[0] !== steps)) {
      fail(block, 'Use a mask of shape [' + steps + '] with one keep flag per step.');
    }
    const initial = input('STATE', null);
    let states = initial != null ? nodes(initial, block) : Array.from({ length: stateCount }, (_, i) =>
      apply(block, { type: 'op_parameter', shape: String(width), name: 'initial_' + (i + 1),
        init: 'zeros', value: 0, seed: 0, trainable: false }, source));
    if (states.length !== stateCount) fail(block, 'This cell requires ' + stateCount + ' initial state(s).');
    const detach = String(block.fields?.DETACH).toLowerCase() === 'true';
    const mode = String(block.fields?.RETURN ?? 'last');
    let sequence: GraphNode | undefined;
    let last: GraphNode | undefined;
    for (let i = 0; i < steps; i++) {
      const at = (layer: LayerSpec, ...parents: GraphNode[]): GraphNode => ({ ...apply(block, layer, ...parents), step: i + 1 });
      const slice = (n: GraphNode) => at({ type: 'op_slice', axis: 0, start: i, size: 1 }, n);
      const step = at({ type: 'op_squeeze', axis: 0 }, slice(source));
      const previous = detach && i > 0 ? states.map(s => at({ type: 'op_stop' }, s)) : states;
      const outputs = invoke([step, ...previous], i + 1);
      const keep = mask != null ? slice(mask) : undefined;
      const next = outputs.length === 1 ? outputs : outputs.slice(1);
      states = next.map((s, j) => {
        if (String(s.shape) !== String(previous[j].shape)) {
          fail(block, 'State ' + (j + 1) + ' must keep shape [' + previous[j].shape + '], received [' + s.shape + '].');
        }
        return keep ? at({ type: 'op_where' }, keep, s, previous[j]) : s;
      });
      let y = outputs[0];
      if (outputs.length === 1) y = states[0];
      else if (keep) {
        const fallback = last ? (detach ? at({ type: 'op_stop' }, last) : last) : at({ type: 'op_scale', factor: 0 }, y);
        y = at({ type: 'op_where' }, keep, y, fallback);
      }
      last = y;
      if (mode !== 'last') {
        const sample = at({ type: 'op_expand', axis: 0 }, y);
        sequence = sequence ? at({ type: 'merge', op: 'concat', axis: 0 }, sequence, sample) : sample;
      }
    }
    if (mode === 'all') return [sequence!, ...states];
    return sequence ?? last!;
  }
}
