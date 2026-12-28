import { beforeAll, describe, expect, it } from 'vitest';
import '@tensorflow/tfjs-backend-cpu';
import * as tf from '@tensorflow/tfjs-core';
import {
  WorkspaceRunner,
  type ChartSpec,
  type InterpreterEvents,
  type PauseControl,
} from '../src/interpreter';
import { EXAMPLES, xorExample, irisExample, regressionExample, starterExample } from '../src/examples';
import { workspaceToPython } from '../src/python';
import { GradflowError } from '../src/ir';

beforeAll(async () => {
  await tf.setBackend('cpu');
  await tf.ready();
});

function noPause(): PauseControl {
  return { waitIfPaused: async () => {}, isStopped: () => false };
}

interface Collected {
  prints: string[];
  visuals: ChartSpec[];
  steps: string[];
  error?: GradflowError;
  finished: boolean;
}

async function run(state: ReturnType<typeof xorExample>, control: PauseControl = noPause(), extra: Partial<InterpreterEvents> = {}): Promise<Collected> {
  const out: Collected = { prints: [], visuals: [], steps: [], finished: false };
  const events: InterpreterEvents = {
    onPrint: (t) => out.prints.push(t),
    onVisual: (v) => out.visuals.push(v),
    onStep: (id) => out.steps.push(id ?? ''),
    onError: (e) => (out.error = e),
    onFinish: () => (out.finished = true),
    ...extra,
  };
  const runner = new WorkspaceRunner(state, events, control);
  await runner.run();
  return out;
}

describe('WorkspaceRunner', () => {
  it('runs the XOR example to completion: trains, prints loss/accuracy, shows probabilities', async () => {
    const res = await run(xorExample());
    expect(res.error).toBeUndefined();
    expect(res.finished).toBe(true);
    const accLine = res.prints.find((p) => p.startsWith('accuracy'));
    expect(accLine).toBeDefined();
    const acc = Number(accLine!.split(' ')[1].replace('%', ''));
    expect(acc).toBeGreaterThanOrEqual(99);
    const lossChart = res.visuals.filter((v) => v.kind === 'loss');
    expect(lossChart.length).toBeGreaterThan(1);
    expect(lossChart[lossChart.length - 1].series!.length).toBe(400);
    const probs = res.visuals.find((v) => v.kind === 'probabilities');
    expect(probs).toBeDefined();
    expect(probs!.classNames).toEqual(['class 0', 'class 1']);
    expect(probs!.probs!.length).toBe(4);
  });

  it('runs the Iris example with a confusion matrix', async () => {
    const res = await run(irisExample());
    expect(res.error).toBeUndefined();
    expect(res.finished).toBe(true);
    const conf = res.visuals.find((v) => v.kind === 'confusion');
    expect(conf).toBeDefined();
    expect(conf!.matrix!.length).toBe(3);
    expect(conf!.classNames).toEqual(['setosa', 'versicolor', 'virginica']);
    const total = conf!.matrix!.flat().reduce((a, b) => a + b, 0);
    expect(total).toBe(30);
    const accLine = res.prints.find((p) => p.startsWith('accuracy'));
    expect(Number(accLine!.split(' ')[1].replace('%', ''))).toBeGreaterThanOrEqual(85);
  });

  it('runs the regression example and reaches a tiny MSE', async () => {
    const res = await run(regressionExample());
    expect(res.error).toBeUndefined();
    expect(res.finished).toBe(true);
    const loss = Number(res.prints.find((p) => /^0\./.test(p) || p.includes('e-')) ?? 'NaN');
    expect(loss).toBeLessThan(0.05);
    const predictions = JSON.parse(res.prints.at(-1)!);
    expect(predictions).toHaveLength(6);
    expect(predictions[0]).toBeCloseTo(1, 1);
    expect(predictions[5]).toBeCloseTo(11, 1);
  });

  it('reports a friendly error when there is no start block', async () => {
    const res = await run({ blocks: { languageVersion: 0, blocks: [] } } as never);
    expect(res.error).toBeInstanceOf(GradflowError);
    expect(res.error!.message).toMatch(/when ▶ clicked/);
    expect(res.finished).toBe(false);
  });

  it('reports a friendly error when the start block has nothing under it', async () => {
    const res = await run(starterExample());
    expect(res.error).toBeInstanceOf(GradflowError);
    expect(res.error!.message).toMatch(/nothing attached/);
  });

  it('reports a friendly error for an uncompiled model', async () => {
    const state = {
      blocks: {
        languageVersion: 0,
        blocks: [
          {
            type: 'gradflow_when_clicked',
            id: 'hat',
            next: {
              block: {
                type: 'gradflow_set',
                id: 'setm',
                fields: { NAME: 'model' },
                inputs: { VALUE: { block: { type: 'gradflow_new_model', id: 'nm' } } },
                next: {
                  block: {
                    type: 'gradflow_train',
                    id: 'tr',
                    inputs: {
                      MODEL: { block: { type: 'variables_get', id: 'vm', fields: { VAR: 'model' } } },
                      X: { block: { type: 'gradflow_features', id: 'f', inputs: { DATASET: { block: { type: 'gradflow_dataset', id: 'd', fields: { DATASET: 'XOR' } } } } } },
                      Y: { block: { type: 'gradflow_labels', id: 'l', inputs: { DATASET: { block: { type: 'gradflow_dataset', id: 'd2', fields: { DATASET: 'XOR' } } } } } },
                      EPOCHS: { shadow: { type: 'math_number', fields: { NUM: 1 } } },
                      BATCH: { shadow: { type: 'math_number', fields: { NUM: 1 } } },
                    },
                  },
                },
              },
            },
          },
        ],
      },
    };
    const res = await run(state as never);
    expect(res.error).toBeInstanceOf(GradflowError);
    expect(res.error!.message).toMatch(/not compiled/i);
    expect(res.error!.blockId).toBe('tr');
    expect(res.error!.hint).toBeTruthy();
  });

  it('evaluates expressions, loops, conditionals and variables', async () => {
    // when clicked: set sum to 0; repeat 5 times { change sum by n }; if sum = 15 then show "ok"
    const state = {
      blocks: {
        languageVersion: 0,
        blocks: [
          {
            type: 'gradflow_when_clicked',
            id: 'hat',
            next: {
              block: {
                type: 'gradflow_set',
                id: 's',
                fields: { NAME: 'sum' },
                inputs: { VALUE: { block: { type: 'math_number', id: 'n0', fields: { NUM: 0 } } } },
                next: {
                  block: {
                    type: 'gradflow_repeat',
                    id: 'rep',
                    inputs: {
                      TIMES: { block: { type: 'math_number', id: 'n5', fields: { NUM: 5 } } },
                      DO: {
                        block: {
                          type: 'gradflow_change',
                          id: 'ch',
                          fields: { NAME: 'sum' },
                          inputs: { VALUE: { block: { type: 'math_number', id: 'n3', fields: { NUM: 3 } } } },
                        },
                      },
                    },
                    next: {
                      block: {
                        type: 'gradflow_show',
                        id: 'sh',
                        inputs: {
                          VALUE: {
                            block: {
                              type: 'logic_compare',
                              id: 'cmp',
                              fields: { OP: 'EQ' },
                              inputs: {
                                A: { block: { type: 'variables_get', id: 'vsum', fields: { VAR: 'sum' } } },
                                B: { block: { type: 'math_number', id: 'n15', fields: { NUM: 15 } } },
                              },
                            },
                          },
                        },
                      },
                    },
                  },
                },
              },
            },
          },
        ],
      },
    };
    const res = await run(state as never);
    expect(res.error).toBeUndefined();
    expect(res.prints).toEqual(['true']);
    // 1 (set) + 5 * 3 (repeat + change + ...) statement steps for the loop
    expect(res.steps.length).toBeGreaterThan(5);
  });

  it('stops when Stop is requested during training', async () => {
    const state = xorExample();
    let stopped = false;
    let epochsSeen = 0;
    const control: PauseControl = {
      waitIfPaused: async () => {},
      isStopped: () => stopped,
    };
    const res = await run(state, control, {
      onVisual: (v) => {
        if (v.kind === 'loss') {
          epochsSeen = v.series?.length ?? 0;
          if (epochsSeen >= 3) stopped = true;
        }
      },
    });
    expect(res.error).toBeUndefined();
    expect(epochsSeen).toBeGreaterThanOrEqual(3);
    expect(epochsSeen).toBeLessThan(200);
    // A stopped program unwinds silently: it does not report "finished" and does
    // not run the evaluation blocks that follow training.
    expect(res.finished).toBe(false);
    expect(res.prints.some((p) => p.includes('accuracy'))).toBe(false);
  });

  it('pauses between statements and resumes', async () => {
    let resumed = false;
    let pauses = 0;
    const control: PauseControl = {
      waitIfPaused: async () => {
        if (pauses === 0) {
          pauses++;
          await new Promise<void>((resolve) => setTimeout(resolve, 20));
          resumed = true;
        }
      },
      isStopped: () => false,
    };
    const res = await run(xorExample(), control);
    expect(resumed).toBe(true);
    expect(res.finished).toBe(true);
  });
});

describe('examples', () => {
  it('every example has a name, a blurb and a unique id', () => {
    expect(EXAMPLES.length).toBeGreaterThanOrEqual(4);
    expect(new Set(EXAMPLES.map((e) => e.id)).size).toBe(EXAMPLES.length);
    for (const e of EXAMPLES) {
      const ws = e.workspace();
      expect(ws.blocks?.blocks?.length).toBeGreaterThan(0);
    }
  });
});

describe('PyTorch preview', () => {
  it('generates imports and a training loop for XOR', () => {
    const py = workspaceToPython(xorExample());
    expect(py).toContain('import torch');
    expect(py).toContain('import torch.nn as nn');
    expect(py).toContain('import torch.optim as optim');
    expect(py).toContain('load_dataset("XOR")');
    expect(py).toMatch(/nn\.(Lazy)?Linear/);
    expect(py).toContain('nn.ReLU()');
    expect(py).toContain('optim.Adam');
    expect(py).toContain('CrossEntropyLoss');
    expect(py).toContain('for epoch in range(400):');
    expect(py).toContain('loss.backward()');
    expect(py).toContain('print(');
  });

  it('generates a dataset split and evaluation for Iris', () => {
    const py = workspaceToPython(irisExample());
    expect(py).toContain('load_dataset("Iris")');
    expect(py).toContain('split(');
    expect(py).toContain('.train');
    expect(py).toContain('.test');
    expect(py).toContain('argmax');
  });

  it('generates an empty comment for an empty workspace', () => {
    expect(workspaceToPython({ blocks: { blocks: [] } })).toContain('No "when ▶ clicked"');
  });
});
