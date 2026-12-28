import { beforeAll, describe, expect, it } from 'vitest';
import '@tensorflow/tfjs-backend-cpu';
import * as tf from '@tensorflow/tfjs-core';
import { WorkspaceRunner, type AstBlock, type WorkspaceState } from '../src/interpreter';
import { GradflowError, type GraphNode, type Model, type Value } from '../src/ir';
import { MODULE_EXAMPLES } from '../src/moduleExamples';
import { exportModule, importModule, listModuleNames } from '../src/moduleFile';
import { testModule } from '../src/moduleTest';
import { program } from '../src/advancedExamples';
import { disposeModel, predictHeads } from '../src/engine';
import { restoreModel, serializeModel } from '../src/modelFile';
import { inspectModel } from '../src/network';
import { workspaceToPython } from '../src/python';
import { weightLinks } from '../src/components';

beforeAll(async () => { await tf.setBackend('cpu'); await tf.ready(); });
const control = { waitIfPaused: async () => {}, isStopped: () => false };
const { op, get, set, text, number, workspace } = program('test');
const port = (INDEX = 1) => op('module_port', {}, { INDEX });
const pair = (A: AstBlock, B: AstBlock) => op('graph_pair', { A, B });
const add = (A: AstBlock, B: AstBlock) => op('graph_merge', { A, B }, { OP: 'add' });
const apply = (LAYER: AstBlock, SOURCE: AstBlock) => op('graph_apply', { LAYER, SOURCE });
const input = (shape = '2') => op('graph_input', { SHAPE: text(shape) });
const define = (NAME: string, RESULT: AstBlock, INPUTS = 1, OUTPUTS = 1) =>
  op('module_define', { RESULT }, { NAME, INPUTS, OUTPUTS, DEFAULT_WIDTH: 2 });
const use = (NAME: string, SOURCE: AstBlock = input(), units = 2) =>
  op('module_call', { SOURCE, WIDTH: number(units) }, { NAME, WEIGHTS: 'own' });
const project = () => apply(op('linear', { UNITS: op('module_width') }), port());
const state = (...blocks: AstBlock[]): WorkspaceState => ({ blocks: { blocks } });
const interpreter = (...blocks: AstBlock[]) => new WorkspaceRunner(state(...blocks), {}, control);

describe('visual modules', () => {
  it('keeps shared branches intact, scopes local assignments and resolves nested widths', async () => {
    const inner = define('Inner', project());
    const outer = op('module_define', {
      BODY: set('branch', use('Inner', port(), 3)),
      RESULT: pair(add(get('branch'), get('branch')), project()),
    }, { NAME: 'Outer', OUTPUTS: 2 });
    const s = workspace(set('branch', number(10)), set('result', use('Outer', input(), 4)));
    s.blocks!.blocks!.push(outer, inner);
    let values!: ReadonlyMap<string, Value>;
    const runner = new WorkspaceRunner(s, { onVariables: v => { values = v; } }, control);
    await runner.run();
    expect(values.get('branch')).toBe(10);
    const [a, b] = values.get('result') as GraphNode[];
    expect(a.shape).toEqual([3]);
    expect(a.parents[0]).toBe(a.parents[1]);
    expect(a.parents[0].parents[0]).toBe(b.parents[0]);
    expect(b.shape).toEqual([4]);
    const select = op('module_output', { SOURCE: use('Outer') }, { INDEX: 2 });
    expect((runner.evalBlock(select) as GraphNode).shape).toEqual([2]);
  });

  it('ties repeated copies only if requested', () => {
    const runner = interpreter(define('Project', project()));
    for (const WEIGHTS of ['shared', 'own']) {
      const out = runner.evalBlock(op('module_repeat', { SOURCE: input(), TIMES: number(3) },
        { NAME: 'Project', WEIGHTS })) as GraphNode;
      const copies = [out, out.parents[0], out.parents[0].parents[0]];
      if (WEIGHTS === 'shared') expect(copies.every(n => n.weightGroup && n.weightGroup === out.weightGroup)).toBe(true);
      else expect(copies.every(n => !n.weightGroup)).toBe(true);
    }
  });

  it('rejects recursion, hidden inputs, invalid ports, wrong arity and changing state shape', () => {
    expect(() => interpreter(define('A', use('B', port())), define('B', use('A', port()))).evalBlock(use('A'))).toThrow(/themselves/);
    expect(() => interpreter(define('A', input())).evalBlock(use('A'))).toThrow(/external connections/);
    expect(() => interpreter(define('A', port(3))).evalBlock(use('A'))).toThrow(/port number/);
    expect(() => interpreter(define('A', port(), 2)).evalBlock(use('A'))).toThrow(/needs 2/);
    expect(() => interpreter(define('A', pair(port(), port()))).evalBlock(use('A'))).toThrow(/declares 1/);
    const cell = define('Cell', port(), 2);
    expect(() => interpreter(cell).evalBlock(op('module_scan', { SOURCE: input('3, 1') }, { NAME: 'Cell' }))).toThrow(/must keep shape/);
    expect(() => interpreter().evalBlock(port())).toThrow(/inside a module/);
  });

  it('executes a masked scan, carries hidden state and returns a sequence plus the final state', async () => {
    const before = tf.memory().numTensors;
    const cell = define('Sum', add(port(1), port(2)), 2);
    const scan = define('Scan', op('module_scan', { SOURCE: port(), STATE: port(2), MASK: port(3), WIDTH: number(1) },
      { NAME: 'Sum', RETURN: 'all', DETACH: true }), 3, 2);
    const results = await testModule(state(cell, scan), 'Scan', [[3, 1], [1], [3]], 1, [[2, 3, 4], [1], [1, 0, 1]]);
    expect(results.outputs).toEqual([[3, 1], [1]]);
    expect(results.values).toEqual([[3, 3, 7], [7]]);
    expect(tf.memory().numTensors).toBe(before);
  });

  it('tests a module with a separate forward pass and checks the sample sizes', async () => {
    const before = tf.memory().numTensors;
    const s = MODULE_EXAMPLES[0].workspace();
    const original = JSON.stringify(s);
    const result = await testModule(s, 'Residual', [[3]], 0);
    expect(result).toMatchObject({ outputs: [[3]], layers: 4, params: 24, values: [[0, 0, 0]] });
    await expect(testModule(s, 'Residual', [[3]], 0, [[0]])).rejects.toThrow(/3 finite numbers/);
    expect(JSON.stringify(s)).toBe(original);
    expect(tf.memory().numTensors).toBe(before);
  });

  it.each(MODULE_EXAMPLES)('trains, serializes and reloads $id with working weights', async example => {
    const before = tf.memory().numTensors;
    const s = example.workspace();
    const errors: GradflowError[] = [];
    let values!: ReadonlyMap<string, Value>;
    const runner = new WorkspaceRunner(s, {
      onVariables: globals => { values = globals; }, onError: e => errors.push(e),
    }, control);
    let restored: Model | undefined;
    try {
      await runner.run();
      expect(errors.map(e => e.message)).toEqual([]);
      const model = values.get('model') as Model;
      expect(model.status).toBe('trained');
      const recurrent = example.id === 'custom-rnn';
      if (recurrent) {
        expect(inspectModel(model).params).toBe(61);
        expect(weightLinks(model)?.some((first, i) => first != null && first !== i)).toBe(true);
      } else expect(weightLinks(model)).toBeUndefined();
      const saved = await serializeModel(model);
      restored = await restoreModel(saved);
      const x = values.get('samples') as Parameters<typeof predictHeads>[1];
      expect(predictHeads(restored, x)).toEqual(predictHeads(model, x));
      expect(weightLinks(restored)).toEqual(weightLinks(model));
      const python = workspaceToPython(s);
      expect(python).toContain('@graph_module');
      expect(python).toContain(recurrent ? 'scan_cell(module_Memory_cell' : 'module_Residual(projection');
      const name = listModuleNames(s)[0];
      const file = exportModule(s, name, saved);
      const imported = importModule(s, file, name + ' copy');
      expect(imported.modelText).toEqual(saved);
      expect(listModuleNames(imported.state)).toEqual([name, name + ' copy']);
      const result = await testModule(imported.state, name + ' copy', recurrent ? [[1], [6]] : [[8]]);
      expect(result.outputs).toEqual(recurrent ? [[6]] : [[8]]);
    } finally {
      runner.dispose();
      if (restored) disposeModel(restored);
    }
    expect(tf.memory().numTensors).toBe(before);
  });
});

describe('module library', () => {
  it('imports only used definitions and renames nested modules and components on conflict', async () => {
    const layers = op('component_define', { LAYER0: op('relu') }, { NAME: 'ReLU', COUNT: 1 });
    const inner = define('Inner', apply(op('component', {}, { NAME: 'ReLU' }), port()));
    const outer = define('Outer', use('Inner', port()));
    const s = state(layers, inner, outer, define('Other', project()));
    const file = exportModule(s, 'Outer');
    expect(file).not.toContain('Other');
    expect(() => importModule(s, file)).toThrow(/unique name/);
    const imported = importModule(s, file, 'Copy');
    expect(listModuleNames(imported.state)).toEqual(['Inner', 'Outer', 'Other', 'Copy', 'Inner 2']);
    expect(listModuleNames(s)).toEqual(['Inner', 'Outer', 'Other']);
    expect((await testModule(imported.state, 'Copy', [[2]], 0, [[-2, 1]])).values).toEqual([[0, 1]]);
  });

  it('rejects invalid, unrelated and recursive files', () => {
    const a = define('A', project());
    expect(() => exportModule(state(define('A', use('A', port()))), 'A')).toThrow(/Recursive/);
    const data = JSON.parse(exportModule(state(a), 'A'));
    data.state.blocks.blocks.push(op('when_clicked'));
    expect(() => importModule({}, JSON.stringify(data))).toThrow(/only module/);
    expect(() => importModule({}, '{')).toThrow(/valid Gradflow/);
    expect(() => exportModule(state(a), 'A', '{}')).toThrow(/model or weights/);
  });
});
