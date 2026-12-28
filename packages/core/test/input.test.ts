import { describe, expect, it, vi } from 'vitest';
import { parseInput, type InputRequest, type InputType } from '../src/input';
import { WorkspaceRunner, type AstBlock } from '../src/interpreter';
import { GradflowError, StopSignal, type Value } from '../src/ir';
import { summaryExample } from '../src/examples';
import { workspaceToPython } from '../src/python';

describe('terminal replies', () => {
  it('keeps text literal and reads finite numbers, booleans and lists', () => {
    expect(parseInput('  hello ', 'text')).toBe('  hello ');
    expect(parseInput(' -12 ', 'integer')).toBe(-12);
    expect(parseInput('.25e-2', 'number')).toBe(0.0025);
    expect(parseInput('Y', 'boolean')).toBe(true);
    expect(parseInput('FALSE', 'boolean')).toBe(false);
    expect(parseInput(' 1.5  -2  4e-3 ', 'list')).toEqual([1.5, -2, 0.004]);
    expect(parseInput('red, blue', 'list')).toEqual(['red', 'blue']);
    expect(parseInput('[[1, 2], [3, 4], true, "a b"]', 'list')).toEqual([[1, 2], [3, 4], true, 'a b']);
    expect(parseInput('[]', 'list')).toEqual([]);
  });

  it('rejects invalid replies without converting them to zero or false', () => {
    const invalid: [InputType, string][] = [
      ['integer', '1.2'], ['number', ' '], ['number', '1e999'], ['boolean', 'maybe'],
      ['list', ''], ['list', '1,,3'], ['list', '[1,'], ['list', '[{"x":1}]'],
    ];
    for (const [type, text] of invalid) expect(() => parseInput(text, type)).toThrow(GradflowError);
  });
});

describe('interactive programs', () => {
  const control = { waitIfPaused: async () => {}, isStopped: () => false };
  it('waits for a reply, then steps into a function and publishes the returned dictionary', async () => {
    const state = summaryExample();
    const replies: InputRequest[] = [];
    const log: string[] = [];
    const variables: ReadonlyMap<string, Value>[] = [];
    let send!: (value: Value) => void;
    const runner = new WorkspaceRunner(state, {
      onInput(request) {
        replies.push(request);
        return new Promise(resolve => { send = resolve; });
      },
      onPrint: text => log.push(text),
      onVariables: snapshot => variables.push(snapshot),
    }, control);
    const done = runner.run();
    await vi.waitFor(() => expect(replies).toHaveLength(1));
    expect(runner.isRunning).toBe(true);
    expect(log).toEqual([]);
    send(parseInput('3 4 5', replies[0].type));
    await done;
    expect(log).toEqual(['{"count": 3, "sum": 12}']);
    expect(variables.some(scope => scope.get('total') === 7)).toBe(true);
    expect(variables.at(-1)?.get('summary')).toEqual(new Map([['count', 3], ['sum', 12]]));
    expect(variables.at(-1)?.has('items')).toBe(false);
    expect(workspaceToPython(state)).toContain('def summarize(items):');
    expect(workspaceToPython(state)).toContain('parse_list(input(');
  });

  it('treats a cancelled request as Stop and never writes an answer', async () => {
    const onStop = vi.fn(), onError = vi.fn(), onFinish = vi.fn();
    const runner = new WorkspaceRunner(summaryExample(), {
      onInput: async () => { throw new StopSignal(); },
      onError, onStop, onFinish,
    }, control);
    await runner.run();
    expect(onStop).toHaveBeenCalledOnce();
    expect(onError).not.toHaveBeenCalled();
    expect(onFinish).not.toHaveBeenCalled();
    expect(runner.context.globals.size).toBe(0);
  });

  it('clears only output and reports a missing input host at the ask block', async () => {
    const state = summaryExample();
    const start = state.blocks!.blocks![0];
    const ask = start.next!.block;
    const clear: AstBlock = { type: 'gradflow_clear_terminal', id: 'clear', next: start.next };
    start.next = { block: clear };
    const onClear = vi.fn(), onError = vi.fn();
    await new WorkspaceRunner(state, { onClear, onError }, control).run();
    expect(onClear).toHaveBeenCalledOnce();
    expect(onError).toHaveBeenCalledWith(expect.objectContaining({ blockId: ask.id }));
  });
});
