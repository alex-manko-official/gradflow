import { describe, expect, it } from 'vitest';
import { WorkspaceRunner, type AstBlock, type InterpreterEvents, type WorkspaceState } from '../src/interpreter';
import { type GradflowError, type Value } from '../src/ir';
import { workspaceToPython } from '../src/python';

let index = 0;
function block(type: string, inputs: Record<string, AstBlock> = {}, fields: Record<string, unknown> = {}): AstBlock {
  const sockets = Object.fromEntries(Object.entries(inputs).map(([name, child]) => [name, { block: child }]));
  return { type, id: 'b' + ++index, inputs: sockets, fields };
}
function chain(...blocks: AstBlock[]) {
  blocks.slice(1).forEach((b, i) => { blocks[i].next = { block: b }; });
  return blocks[0];
}
function workspace(body: AstBlock, ...defs: AstBlock[]): WorkspaceState {
  return { blocks: { blocks: [chain(block('gradflow_when_clicked'), body), ...defs] } };
}

const n = (NUM: number) => block('math_number', {}, { NUM });
const t = (TEXT: string) => block('text', {}, { TEXT });
const get = (VAR: string) => block('variables_get', {}, { VAR });
const set = (NAME: string, VALUE: AstBlock) => block('gradflow_set', { VALUE }, { NAME });
const add = (NAME: string, VALUE: AstBlock) => block('gradflow_change', { VALUE }, { NAME });
const show = (VALUE: AstBlock) => block('gradflow_show', { VALUE });
const compare = (A: AstBlock, OP: string, B: AstBlock) => block('logic_compare', { A, B }, { OP });
const math = (A: AstBlock, OP: string, B: AstBlock) => block('math_arithmetic', { A, B }, { OP });
const when = (COND: AstBlock, DO: AstBlock) => block('gradflow_if', { COND, DO });
const ret = (VALUE: AstBlock) => block('gradflow_return', { VALUE });
const call = (NAME: string, ARG0: AstBlock) => block('gradflow_call', { ARG0 }, { NAME, ARGC: '1' });
const define = (NAME: string, DO: AstBlock) => block('gradflow_define', { DO }, { NAME, ARG0: 'x', ARGC: '1' });

async function run(state: WorkspaceState, events: InterpreterEvents = {}, isStopped = () => false) {
  const log: string[] = [];
  const steps: string[] = [];
  const snapshots: ReadonlyMap<string, Value>[] = [];
  let error: GradflowError | undefined;
  let stopped = false;
  const runner = new WorkspaceRunner(state, {
    onPrint: text => log.push(text),
    onVariables: values => snapshots.push(values),
    onStep: id => steps.push(id!),
    onError: e => { error = e; },
    onStop: () => { stopped = true; },
    ...events,
  }, { isStopped, waitIfPaused: async () => {} });
  await runner.run();
  return { log, steps, snapshots, error, stopped, globals: runner.context.globals };
}

describe('programming blocks', () => {
  it('converts primitive values, splits text and slices one-based characters', async () => {
    const source = t('a🐍b');
    const result = await run(workspace(chain(
      show(block('gradflow_convert', { VALUE: t('12.7') }, { TYPE: 'integer' })),
      show(block('gradflow_is_type', { VALUE: n(7) }, { TYPE: 'number' })),
      show(block('gradflow_type', { VALUE: block('logic_null') })),
      show(block('gradflow_split_text', { TEXT: t('A|B'), SEP: t('|') })),
      show(block('gradflow_replace_text', { TEXT: t('aab'), FIND: t('a'), WITH: t('!') })),
      show(block('gradflow_character', { TEXT: source, INDEX: n(2) })),
      show(block('gradflow_text_slice', { TEXT: source, START: n(2), END: n(3) })),
    )));
    expect(result.error).toBeUndefined();
    expect(result.log).toEqual(['12', 'true', 'null', '["A", "B"]', '!!b', '🐍', '🐍b']);
  });

  it('edits a list in place, iterates it, and respects one-based positions', async () => {
    const LIST = get('data');
    const state = workspace(chain(
      set('data', block('gradflow_empty_list')),
      block('gradflow_list_append', { LIST, VALUE: n(10) }),
      block('gradflow_list_insert', { LIST, INDEX: n(1), VALUE: n(3) }),
      block('gradflow_list_replace', { LIST, INDEX: n(1), VALUE: n(2) }),
      block('gradflow_list_sort', { LIST }, { ORDER: 'ASC' }),
      show(LIST),
      block('gradflow_list_reverse', { LIST }),
      show(block('gradflow_list_slice', { LIST, START: n(1), END: n(2) })),
      show(block('gradflow_list_contains', { LIST, VALUE: n(10) })),
      block('gradflow_list_remove', { LIST, INDEX: n(1) }),
      block('gradflow_for_each', { LIST, DO: show(get('n')) }, { VAR: 'n' }),
    ));
    const result = await run(state);
    expect(result.error).toBeUndefined();
    expect(result.log).toEqual(['[2, 10]', '[10, 2]', 'true', '2']);
    expect(workspaceToPython(state)).toContain('data.insert(1 - 1, 3)');
  });

  it('supports nested dictionaries and iteration without reserving object property names', async () => {
    const DICT = get('config');
    const KEY = t('__proto__');
    const state = workspace(chain(
      set('config', block('gradflow_dict', { KEY0: KEY, VALUE0: block('gradflow_dict') }, { COUNT: '1' })),
      block('gradflow_dict_set', { DICT, KEY: t('lr'), VALUE: n(1) }),
      show(block('gradflow_dict_has', { DICT, KEY })),
      show(block('gradflow_dict_get', { DICT, KEY })),
      block('gradflow_for_dict', { DICT, DO: chain(show(get('k')), show(get('v'))) }, { KEY: 'k', VAR: 'v' }),
      block('gradflow_dict_remove', { DICT, KEY }),
      show(block('gradflow_dict_keys', { DICT })),
      show(block('gradflow_dict_values', { DICT })),
      block('gradflow_dict_set', { DICT, KEY: t('self'), VALUE: DICT }),
      show(DICT),
    ));
    const result = await run(state);
    expect(result.error).toBeUndefined();
    expect(result.log).toEqual(['true', '{}', '__proto__', '{}', 'lr', '1', '["lr"]', '[1]', '{"lr": 1, "self": …}']);
    expect(workspaceToPython(state)).toContain('for k, v in list(config.items()):');
  });

  it('breaks or continues only the innermost loop and handles a descending for', async () => {
    const state = workspace(chain(
      set('total', n(0)),
      block('gradflow_for', {
        FROM: n(5), TO: n(1), STEP: n(-2),
        DO: chain(
          when(compare(get('i'), 'EQ', n(3)), block('gradflow_continue')),
          block('gradflow_forever', { DO: chain(add('total', get('i')), block('gradflow_break')) }),
        ),
      }, { VAR: 'i' }),
      show(get('total')),
      block('gradflow_while', { COND: compare(get('total'), 'GT', n(4)), DO: add('total', n(-1)) }),
      block('gradflow_until', { COND: compare(get('total'), 'EQ', n(5)), DO: add('total', n(1)) }),
      block('controls_if', {
        IF0: compare(get('total'), 'LT', n(5)), DO0: show(t('too small')),
        IF1: compare(get('total'), 'EQ', n(5)), DO1: show(t('correct')), ELSE: show(t('too big')),
      }),
    ));
    const result = await run(state);
    expect(result.error).toBeUndefined();
    expect(result.log).toEqual(['6', 'correct']);
    const py = workspaceToPython(state);
    expect(py).toContain('for i in range(5, 1 - 1, -2):');
    expect(py).toContain('elif (total == 5):');
    expect(py).not.toContain('TODO');
  });

  it('lets the host stop an infinite loop through the event loop', async () => {
    let stop = false;
    setTimeout(() => { stop = true; }, 1);
    let count = 0;
    const state = workspace(block('gradflow_forever', { DO: add('n', n(1)) }));
    const result = await run(state, { onVariables: undefined, onStep: () => { count++; } }, () => stop || count > 100000);
    expect(stop).toBe(true);
    expect(result.stopped).toBe(true);
    expect(result.error).toBeUndefined();
  });

  it('pins validation errors to the block that caused them', async () => {
    for (const bad of [block('gradflow_continue'), block('gradflow_return'), block('gradflow_for', { STEP: n(0) })]) {
      const result = await run(workspace(bad));
      expect(result.error?.blockId).toBe(bad.id);
    }
    const lookup = block('gradflow_dict_get', { DICT: block('gradflow_dict'), KEY: t('missing') });
    const result = await run(workspace(show(lookup)));
    expect(result.error?.blockId).toBe(lookup.id);
    expect(result.error?.message).toContain('missing');
  });
});

describe('user functions', () => {
  it('recurses, steps into nested calls, and preserves caller variables', async () => {
    const baseCase = ret(n(1));
    const recurse = ret(math(get('x'), 'MULTIPLY', call('factorial', math(get('x'), 'MINUS', n(1)))));
    const functionBlock = define('factorial', chain(when(compare(get('x'), 'LTE', n(1)), baseCase), recurse));
    const state = workspace(chain(set('x', n(8)), show(call('factorial', n(5))), show(get('x'))), functionBlock);
    const result = await run(state);
    expect(result.error).toBeUndefined();
    expect(result.log).toEqual(['120', '8']);
    expect(result.steps.filter(id => id === recurse.id)).toHaveLength(4);
    expect(result.snapshots.some(s => s.get('x') === 1)).toBe(true);
    expect(result.snapshots.at(-1)?.get('x')).toBe(8);
    expect(workspaceToPython(state)).toContain('def factorial(x):');
  });

  it('waits for terminal input inside an expression and short-circuits unused calls', async () => {
    const fn = define('ask', chain(
      block('gradflow_ask', { PROMPT: get('x') }, { NAME: 'value', TYPE: 'integer' }),
      ret(get('value')),
    ));
    const state = workspace(chain(
      show(block('logic_ternary', {
        IF: block('logic_boolean', {}, { BOOL: 'TRUE' }), THEN: call('ask', t('count')), ELSE: call('ask', t('never')),
      })),
      block('gradflow_call_stmt', { ARG0: t('again') }, { NAME: 'ask', ARGC: '1' }),
    ), fn);
    const prompts: string[] = [];
    const result = await run(state, { onInput: async ({ prompt }) => { prompts.push(prompt); return 42; } });
    expect(result.error).toBeUndefined();
    expect(result.log).toEqual(['42']);
    expect(prompts).toEqual(['count', 'again']);
    expect(result.globals.size).toBe(0);
    expect(workspaceToPython(state)).toContain('value = int(input(x))');
  });

  it('reports unresolved, wrongly called, and recursive definitions', async () => {
    const noDefinition = await run(workspace(show(call('missing', n(1)))));
    expect(noDefinition.error?.message).toMatch(/not defined/);
    const wrongCount = await run(workspace(show(block('gradflow_call', {}, { NAME: 'f', ARGC: '0' })), define('f', ret(n(1)))));
    expect(wrongCount.error?.message).toMatch(/expects 1/);
    const recursive = await run(workspace(show(call('f', n(1))), define('f', ret(call('f', get('x'))))));
    expect(recursive.error?.message).toMatch(/nested calls/);
  });

  it('keeps the failing frame visible without leaking its variables into globals', async () => {
    const fn = define('divide', chain(set('divisor', n(0)), ret(math(get('x'), 'DIVIDE', get('divisor')))));
    const result = await run(workspace(chain(set('global', n(8)), show(call('divide', n(6)))), fn));
    expect(result.error?.message).toMatch(/division by zero/i);
    expect(Object.fromEntries(result.snapshots.at(-1)!)).toEqual({ x: 6, divisor: 0, global: 8 });
    expect(Object.fromEntries(result.globals)).toEqual({ global: 8 });
  });
});
