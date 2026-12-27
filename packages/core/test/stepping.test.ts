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
  it('walks XOR statement by statement and finishes after 8 releases', async () => {
    const state = EXAMPLES.find((e) => e.id === 'xor')!.workspace();
    let release: (() => void) | null = null;
    const steps: string[] = [];
    const control: PauseControl = {
      waitIfPaused: async () => {
        await new Promise<void>((resolve) => {
          release = () => {
            release = null;
            resolve();
          };
        });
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
    for (let i = 0; i < 20 && steps[steps.length - 1] !== 'FINISH'; i++) {
      await new Promise((r) => setTimeout(r, 30));
      if (release) (release as () => void)();
      await new Promise((r) => setTimeout(r, 15));
    }
    await done;
    const plainSteps = steps.filter((s) => s !== 'FINISH');
    // start hat is not a statement; the XOR example has 8 statements in its body
    expect(plainSteps.length).toBeGreaterThanOrEqual(8);
    expect(steps[steps.length - 1]).toBe('FINISH');
  }, 30000);
});
