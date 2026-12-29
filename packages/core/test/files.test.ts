import { beforeAll, describe, expect, it } from 'vitest';
import '@tensorflow/tfjs-backend-cpu';
import * as tf from '@tensorflow/tfjs-core';
import { EXAMPLES, saveReloadExample, tensorMathExample } from '../src/examples';
import { type FileHost, type ProgramFile, acceptsFile, DATA_FILE_MAX_BYTES, fileKind, outputFileName } from '../src/files';
import { alternateModelName } from '../src/compatibility';
import { WorkspaceRunner, type AstBlock, type ChartSpec, type WorkspaceState } from '../src/interpreter';
import { type EidovelError, type Table, StopSignal } from '../src/ir';
import { workspaceToPython } from '../src/python';
import { exportDataFile, parseDataFile } from '../src/table';

beforeAll(async () => {
  await tf.setBackend('cpu');
  await tf.ready();
});

const txt = (TEXT: string): AstBlock => ({ type: 'text', id: TEXT, fields: { TEXT } });
const number = (NUM: number): AstBlock => ({ type: 'math_number', id: String(NUM), fields: { NUM } });
const variable = (VAR: string): AstBlock => ({ type: 'variables_get', id: VAR, fields: { VAR } });
const read = (file?: string): AstBlock => ({
  id: 'read', type: 'eidovel_read_file', fields: { FORMAT: 'auto', NAME: 'data' },
  inputs: { FILE: file ? txt(file) : { type: 'eidovel_choose_file', id: 'pick' } },
});
const write = (FORMAT: string, VALUE = variable('data')): AstBlock => ({
  type: 'eidovel_write_file', id: 'save', fields: { FORMAT }, inputs: { FILE: txt('result'), VALUE },
});

function program(...steps: AstBlock[]): WorkspaceState {
  const start: AstBlock = { type: 'eidovel_when_clicked', id: 'start' };
  let tail = start;
  for (const step of steps) {
    tail.next = { block: step };
    tail = step;
  }
  return { blocks: { blocks: [start] } };
}

async function execute(state: WorkspaceState, initial: ProgramFile[] = [], host: FileHost = {}) {
  const files = new Map(initial.map(f => [f.name, f]));
  const output: string[] = [], charts: ChartSpec[] = [];
  let error: EidovelError | undefined, finished = false, stopped = false;
  const runner = new WorkspaceRunner(state, {
    onPrint: msg => output.push(msg),
    onVisual: chart => charts.push(chart),
    onReadFile: async request => {
      const file = files.get(request.name);
      if (!file) throw new Error('Missing ' + request.name);
      return file;
    },
    onWriteFile: file => files.set(file.name, file),
    onError: e => { error = e; },
    onFinish: () => { finished = true; },
    onStop: () => { stopped = true; },
    ...host,
  }, { isStopped: () => false, waitIfPaused: async () => {} });
  try {
    await runner.run();
    return { files, output, error, finished, stopped, charts, globals: runner.context.globals };
  } finally { runner.dispose(); }
}

describe('File blocks in a running workspace', () => {
  it('exports every element of the matrix product and keeps vector output readable', async () => {
    const run = await execute(tensorMathExample());
    expect(run.error).toBeUndefined();
    expect(run.output[1]).toBe('[2] [1, 4]');
    const product = parseDataFile(run.files.get('product.csv')!.text, 'csv') as Table;
    expect(product.rows).toEqual([[5, 14], [14, 50]]);
    expect(workspaceToPython(tensorMathExample())).toContain('torch.matmul(matrix, transposed)');
  });

  it('reads the example CSV, fits transformations, exports rows and describes class balance', async () => {
    const demo = EXAMPLES.find(e => e.id === 'csv-workshop')!;
    const run = await execute(demo.workspace(), demo.files);
    expect(run.error).toBeUndefined();
    expect(run.globals.get('data')).toMatchObject({
      classes: ['retry', 'pass'], featureNames: ['hours', 'method=solo', 'method=group'],
    });
    const output = parseDataFile(run.files.get('cleaned.csv')!.text, 'csv') as Table;
    expect(output.rows).toHaveLength(6);
    expect(output.rows[1]).toEqual([0, 0, 1, 'pass']);
    expect(run.charts.at(-1)?.bars?.map(b => b.value)).toEqual([3, 3]);
    expect(workspaceToPython(demo.workspace())).toContain('pd.read_csv("study.csv"');
  });

  it('delivers an explicit file request, awaits the reply and reads results written in the same run', async () => {
    const requested: string[] = [];
    let answer = { name: 'слова.txt', text: '  Привет!\n' };
    const run = await execute(program(read(), write('txt'), read('result.txt'), write('json')), [], {
      onReadFile: async request => {
        requested.push(request.name);
        await Promise.resolve();
        return answer;
      },
      onWriteFile: file => { answer = file; },
    });
    expect(run.finished).toBe(true);
    expect(requested).toEqual(['', 'result.txt']);
    expect(answer.name).toBe('result.json');
    expect(JSON.parse(answer.text)).toBe('  Привет!\n');
  });

  it('handles JSON records, including non-Latin text, and does not truncate TXT exports', async () => {
    const rows = Array.from({ length: 14 }, (_, i) => ({ index: i, word: 'мир' }));
    const run = await execute(program(read('rows.JSON'), write('csv'), read('result.csv'), write('txt')),
      [{ name: 'rows.JSON', text: JSON.stringify(rows) }]);
    expect(run.error).toBeUndefined();
    expect(JSON.parse(run.files.get('result.txt')!.text)).toEqual(rows);
    expect(exportDataFile(2.5, 'csv')).toBe('value\r\n2.5');
  });

  it('exports each recorded training metric and leaves out unavailable accuracy', () => {
    const report = { kind: 'report' as const, label: 'Run', epochs: 1, losses: [0.4], accs: [0.8],
      validationLosses: [0.5], validationAccs: [0.7], learningRates: [0.01] };
    expect(exportDataFile(report, 'csv')).toBe('epoch,loss,accuracy,val_loss,val_accuracy,learning_rate\r\n1,0.4,0.8,0.5,0.7,0.01');
    expect(exportDataFile({ ...report, accs: [NaN], validationAccs: [NaN] }, 'csv'))
      .toBe('epoch,loss,val_loss,learning_rate\r\n1,0.4,0.5,0.01');
  });

  it('cancels selection without executing the next statement', async () => {
    const run = await execute(program(read(), write('csv')), [], { onReadFile: async () => { throw new StopSignal(); } });
    expect(run).toMatchObject({ finished: false, stopped: true, error: undefined });
    expect(run.files.size).toBe(0);
  });

  it('reports the block that tried an invalid path, format, oversized file or failed write', async () => {
    let calls = 0;
    const invalid = await execute(program(read('../bad.txt')), [], {
      onReadFile: async () => { calls++; throw new Error(); },
    });
    expect(invalid.error?.blockId).toBe('read');
    expect(calls).toBe(0);
    expect(acceptsFile({ kind: 'auto', name: '', blockId: 'read' }, 'a.eidovel.weights.json')).toBe(false);
    const large = await execute(program(read('a.txt')), [{ name: 'a.txt', text: 'x'.repeat(DATA_FILE_MAX_BYTES + 1) }]);
    expect(large.error).toMatchObject({ blockId: 'read', message: expect.stringContaining('8 MiB') });
    const failed = await execute(program(write('txt', txt('test'))), [], {
      onWriteFile: () => { throw new Error('Name conflict'); },
    });
    expect(failed.error).toMatchObject({ message: 'Name conflict', blockId: 'save' });
  });

  it('distinguishes model and weights files from plain JSON under both names', () => {
    for (const kind of ['model', 'weights'] as const) {
      const current = 'line.eidovel.' + kind + '.json';
      const previous = 'line.gradflow.' + kind + '.json';
      expect(fileKind(previous)).toBe(kind);
      expect(fileKind(current)).toBe(kind);
      expect(acceptsFile({kind: 'auto', name: '', blockId: 'data'}, previous)).toBe(false);
      expect(outputFileName('line', kind)).toBe(current);
      expect(outputFileName(previous, kind)).toBe(previous);
      expect(alternateModelName(previous)).toBe(current);
      expect(alternateModelName(current)).toBe(previous);
    }
    expect(alternateModelName('user.gradflow.json')).toBe('user.gradflow.json');
  });

  it('saves and restores the trained model in one run and disposes both copies', async () => {
    const before = tf.memory().numTensors;
    const run = await execute(saveReloadExample());
    expect(run.error).toBeUndefined();
    expect(run.finished).toBe(true);
    const results = run.output.filter(line => line.startsWith('['));
    expect(results).toHaveLength(2);
    expect(results[0]).toEqual(results[1]);
    expect(Array.from(run.files.keys())).toEqual(['line.eidovel.model.json', 'line.eidovel.weights.json']);
    expect(tf.memory().numTensors).toBe(before);
    const py = workspaceToPython(saveReloadExample());
    expect(py).toContain('save_eidovel_weights');
    expect(py).toContain('load_eidovel_model("line.eidovel.model.json")');
    expect(py).not.toContain('TODO');
  });

  it('exports every prediction of a custom classifier even when its chart only shows ten samples', async () => {
    const before = tf.memory().numTensors;
    const csv = 'x,target\n' + Array.from({ length: 18 }, (_, i) => i % 2 ? '1,yes' : '-1,no').join('\n');
    const dataset: AstBlock = {
      type: 'eidovel_dataset_from_table', id: 'dataset', inputs: { TABLE: variable('data') },
    };
    const X = { id: 'features', type: 'eidovel_features', inputs: { DATASET: variable('training') } };
    const MODEL = variable('model');
    const run = await execute(program(
      read('train.csv'),
      { id: 'set', type: 'eidovel_set', fields: { NAME: 'training' }, inputs: { VALUE: dataset } },
      { id: 'set-model', type: 'eidovel_set', fields: { NAME: 'model' },
        inputs: { VALUE: { type: 'eidovel_new_model', id: 'new' } } },
      { id: 'add', type: 'eidovel_add_layer', inputs: { MODEL,
        LAYER: { type: 'eidovel_linear', id: 'units', inputs: { UNITS: number(2) } } } },
      { id: 'compile', type: 'eidovel_compile', fields: { OPTIMIZER: 'sgd', LOSS: 'crossentropy' }, inputs: { MODEL } },
      { id: 'train', type: 'eidovel_train', inputs: { MODEL, X, EPOCHS: number(2), BATCH: number(6),
        Y: { id: 'labels', type: 'eidovel_labels', inputs: { DATASET: variable('training') } } } },
      write('csv', { type: 'eidovel_predict', id: 'predict', inputs: { MODEL, X } }),
    ), [{ name: 'train.csv', text: csv }]);
    expect(run.error).toBeUndefined();
    expect(run.charts.at(-1)?.probs).toHaveLength(10);
    const output = parseDataFile(run.files.get('result.csv')!.text, 'csv') as Table;
    expect(output.columns).toEqual(['prediction', 'p(no)', 'p(yes)']);
    expect(output.rows).toHaveLength(18);
    expect(tf.memory().numTensors).toBe(before);
  });
});
