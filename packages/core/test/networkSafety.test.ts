import { describe, it, expect } from 'vitest';
import { child, blockScalar, makeOp, readNetworks, setArg, stack } from '../src/blueprint';
import { checkNetwork } from '../src/networkCheck';
import { insertNode, makeNode, starterNetwork, writeNetwork } from '../src/networkEdit';
import { EXAMPLES, irisExample, residualExample, xorExample } from '../src/examples';
import type { AstBlock, WorkspaceState } from '../src/interpreter';

let seq = 0;
const id = () => 'safety_' + ++seq;
const variable = (value: string): AstBlock => ({ type: 'variables_get', id: id(), fields: { VAR: { id: value } } });
const binding = (name: string, value: AstBlock) => makeOp('set', id(), { NAME: { id: name } }, { VALUE: value });

describe('non-destructive network edits', () => {
  it('keeps existing declarations in the example gallery editable through a round trip', () => {
    const ids = ['xor', 'iris', 'residual', 'two-inputs', 'component-stack', 'shared-encoder', 'masked-attention', 'encoder-decoder'];
    for (const name of ids) {
      const original = EXAMPLES.find(e => e.id === name)!.workspace();
      const backup = structuredClone(original);
      const [plan] = readNetworks(original);
      expect(plan.locked, name).toBeUndefined();
      const updated = writeNetwork(original, plan);
      expect(original).toEqual(backup);
      const [after] = readNetworks(updated);
      expect(after.locked, name).toBeUndefined();
      expect(checkNetwork(after).problems, name).toEqual([]);
      expect(checkNetwork(after).params, name).toBe(checkNetwork(plan).params);
    }
  });

  it('preserves independent stacks, detached definitions and training statements', () => {
    const state = irisExample();
    const definition = makeOp('define', id(), { NAME: 'Extra', ARGC: 0 }, {
      DO: makeOp('show', id(), {}, { VALUE: blockScalar('unchanged', id()) }),
    });
    state.blocks!.blocks!.push(definition);
    const [plan] = readNetworks(state);
    const after = writeNetwork(state, insertNode(plan, makeNode('relu', plan.nodes[1].id)));
    expect(after.blocks!.blocks!.at(-1)).toEqual(definition);
    expect(readNetworks(after)[0].train).toEqual(plan.train);
  });

  it('blocks stale edits even when IDs survived an in-place change', () => {
    const state = irisExample();
    const [plan] = readNetworks(state);
    const layer = plan.nodes.find(n => n.op.type === 'gradflow_linear')!;
    child(layer.op, 'UNITS')!.fields!.NUM = 31;
    const backup = structuredClone(state);
    expect(() => writeNetwork(state, plan)).toThrow(/blocks changed/i);
    expect(state).toEqual(backup);
  });

  it('protects connection variables captured by a detached definition added during an edit', () => {
    const state = residualExample();
    const [plan] = readNetworks(state);
    const captured = plan.nodes.find(n => n.variable)!.variable!;
    state.blocks!.blocks!.push(makeOp('define', id(), { NAME: 'Inspect' }, {
      DO: makeOp('show', id(), {}, { VALUE: variable(captured) }),
    }));
    expect(readNetworks(state)[0].locked).toMatch(/outside this model/);
    expect(() => writeNetwork(state, plan)).toThrow(/blocks changed/i);
  });

  it('recognizes mutations in later conditional branches and leaves malformed graphs read-only', () => {
    const state = xorExample();
    const [plan] = readNetworks(state);
    const end = stack(state.blocks!.blocks![0]).at(-1)!;
    end.next = { block: { type: 'controls_if', id: id(), inputs: {
      DO7: { block: makeOp('add_layer', id(), {}, { MODEL: variable(plan.binding!), LAYER: makeOp('relu', id()) }) },
    } } };
    expect(readNetworks(state)[0].locked).toBeTruthy();
    const empty = makeOp('when_clicked', id());
    const model = binding('m', makeOp('graph_model', id()));
    empty.next = { block: model };
    model.next = { block: makeOp('add_layer', id(), {}, { MODEL: variable('m'), LAYER: makeOp('relu', id()) }) };
    expect(readNetworks({ blocks: { blocks: [empty] } })[0].locked).toBeTruthy();
  });

  it('never truncates the end of an oversized statement list or follows a cycle indefinitely', () => {
    const start = makeOp('when_clicked', id());
    const state: WorkspaceState = { blocks: { blocks: [start] } };
    let end = start;
    for (let i = 0; i < 10_000; i++) {
      const step = makeOp('clear_visuals', id());
      end.next = { block: step };
      end = step;
    }
    const plan = starterNetwork(state);
    expect(readNetworks(state)[0].analysisLimited).toBe(true);
    expect(() => writeNetwork(state, plan)).toThrow(/diagram/);
    expect(stack(start).at(-1)?.next?.block).toBe(end);
    start.next = { block: start };
    expect(readNetworks(state)[0].analysisLimited).toBe(true);
  });

  it('limits total component expansion, including repeated calls to the same module', () => {
    const plan = starterNetwork({});
    const call = (name: string) => makeOp('component', id(), { NAME: name, WEIGHTS: 'shared' });
    for (let i = 0; i < 9; i++) {
      const layers = Object.fromEntries(Array.from({ length: 10 }, (_, j) =>
        ['LAYER' + j, i === 8 ? makeOp('relu', id()) : call('Part ' + (i + 1))]));
      plan.components.set('Part ' + i, makeOp('component_define', id(), { COUNT: 10 }, layers));
    }
    plan.nodes[1].op = call('Part 0');
    expect(checkNetwork(plan).problems.some(p => /256 layers/.test(p.message))).toBe(true);
  });

  it('validates component widths and sharing even without a known training shape', () => {
    const state = EXAMPLES.find(e => e.id === 'component-stack')!.workspace();
    const [plan] = readNetworks(state);
    plan.nodes[0].op.inputs = {};
    for (const node of plan.nodes.filter(n => n.op.type === 'gradflow_component')) {
      node.op = { ...node.op, fields: { ...node.op.fields, WEIGHTS: 'shared' } };
    }
    expect(checkNetwork(plan).problems.some(p => /same width/.test(p.message))).toBe(true);
    plan.nodes[1].op = setArg(plan.nodes[1].op, 'WIDTH', blockScalar(1.5, id()));
    expect(checkNetwork(plan).problems.some(p => /whole component width/.test(p.message))).toBe(true);
  });
});
