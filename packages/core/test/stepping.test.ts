import { beforeAll, describe, expect, it } from 'vitest';
import '@tensorflow/tfjs-backend-cpu';
import * as tf from '@tensorflow/tfjs-core';
import { WorkspaceRunner, type PauseControl } from '../src/interpreter';
import { EXAMPLES } from '../src/examples';

beforeAll(async () => {
  await tf.setBackend('cpu');
  await tf.ready();
});

/**
 * Step mode: every statement pauses at the gate, and releasing the gate runs
 * exactly one gen.next() before the next pause. `train` is one statement, so a
 * single release must run the whole epoch loop (via waitBetweenEpochs) instead
 * of pausing inside it or hanging on the awaited promise.
 */
describe('single stepping', () => {
  it('walks XOR statement by statement and includes the standalone activation', async () => {
    const state = EXAMPLES.find((e) => e.id === 'xor')!.workspace();
    let reached!: (release: () => void) => void;
    const gate = () => new Promise<() => void>(resolve => { reached = resolve; });
    let next = gate();
    const steps: string[] = [];
    const control: PauseControl = {
      waitIfPaused: async () => {
        await new Promise<void>(resolve => reached(resolve));
      },
      // In step mode a single press runs the whole train block.
      waitBetweenEpochs: async () => {},
      isStopped: () => false,
    };
    const runner = new WorkspaceRunner(
      state,
      {
        onStep: (id) => steps.push(id ?? ''),
        onFinish: () => steps.push('FINISH'),
        onError: (e) => steps.push('ERR:' + e.message),
      },
      control,
    );
    const done = runner.run();
    // Wait for the next statement to pause, irrespective of how long training
    // spent between gates. A fixed sequence of timers can miss all later steps.
    let gates = 0;
    while (true) {
      const release = await Promise.race([next, done.then(() => null)]);
      if (!release) break;
      // The final generator call consumes the end of the chain without emitting a step.
      expect(++gates).toBeLessThanOrEqual(11);
      next = gate();
      release();
    }
    await done;
    expect(gates).toBe(11);
    const plainSteps = steps.filter((s) => s !== 'FINISH');
    // start hat is not a statement; the XOR example has 10 statements in its body
    expect(plainSteps).toHaveLength(10);
    expect(steps[steps.length - 1]).toBe('FINISH');
  }, 30000);
});
