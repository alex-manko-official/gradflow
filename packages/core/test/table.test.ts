import { describe, expect, it } from 'vitest';
import { evalTableBlock, exportDataFile, isTableBlock, parseDataFile, tablePython } from '../src/table';
import { seededRandom, splitDataset } from '../src/datasets';
import { featuresTensor, labelsTensor } from '../src/engine';
import { GradflowError, type Dataset, type Table, type Value } from '../src/ir';
import { WorkspaceRunner, type AstBlock } from '../src/interpreter';

function run(op: string, inputs: Record<string, Value>, fields: Record<string, string> = {}) {
  const block = { type: 'gradflow_' + op, id: 'where', fields };
  expect(isTableBlock(block.type)).toBe(true);
  return evalTableBlock(block, (name, fallback) => Object.hasOwn(inputs, name) ? inputs[name] : fallback);
}
const csv = (s: string) => parseDataFile(s, 'csv') as Table;

describe('data files', () => {
  it('handles BOM, escaped quotes, CRLF inside a field, scientific notation, empty cells and string IDs', () => {
    const table = csv('\uFEFFid,name,note,num,ok\r\n007,"Lee, Ann","She said ""yes""\r\nthen left",1e-2,true\r\n008,Ann,,,false\r\n');
    expect(table.rows).toEqual([
      ['007', 'Lee, Ann', 'She said "yes"\r\nthen left', 0.01, true],
      ['008', 'Ann', null, null, false],
    ]);
    expect(csv(exportDataFile(table, 'csv'))).toEqual(table);
  });

  it('detects semicolons and tabs outside quoted headers', () => {
    expect(csv('"Last, First";N\r\nAda;2').columns).toEqual(['Last, First', 'N']);
    expect(csv('a\tb\n3\t4\n').rows).toEqual([[3, 4]]);
  });

  it('round-trips CSV without changing text that looks like numbers, booleans or delimiters', () => {
    const table = run('table_from_rows', { ROWS: [[' true '], ['12'], ['false'], ['a;b'], [null], ['']] });
    expect(csv(exportDataFile(table, 'csv'))).toEqual(table);
  });

  it('rejects malformed or ambiguous CSV at the calling block', () => {
    for (const data of ['', 'a,a\n1,2', 'a,\n1,2', 'a,b\n1', 'a\n"unclosed', 'a\n"x"oops']) {
      expect(() => parseDataFile(data, 'csv', 'read')).toThrow(expect.objectContaining({ blockId: 'read' }));
    }
  });

  it('converts plain JSON objects to maps recursively, preserves reserved keys, and handles TXT verbatim', () => {
    const text = '{"__proto__":42,"values":[1,{"constructor":true},null]}';
    const value = parseDataFile(text, 'json');
    expect(value).toEqual(new Map<string, Value>([
      ['__proto__', 42], ['values', [1, new Map([['constructor', true]]), null]],
    ]));
    expect(JSON.parse(exportDataFile(value, 'json'))).toEqual(JSON.parse(text));
    expect(exportDataFile(parseDataFile('  exact \nλ\n', 'txt'), 'txt')).toBe('  exact \nλ\n');
    expect(() => parseDataFile('{"broken":}', 'json')).toThrow(GradflowError);
    expect(() => parseDataFile('1e400', 'json')).toThrow(GradflowError);
  });

  it('rejects cycles and accepts shared children when encoding JSON', () => {
    const record = new Map<string, Value>([['n', 1]]);
    expect(JSON.parse(exportDataFile([record, record], 'json'))).toEqual([{ n: 1 }, { n: 1 }]);
    record.set('self', record);
    expect(() => exportDataFile(record, 'json')).toThrow(/circular/);
  });

  it('converts JSON records with optional keys, reorders columns and copies the rows', () => {
    const records = run('parse_data', { TEXT: '[{"a":1},{"a":3,"b":"ok"}]' }, { FORMAT: 'json' });
    const data = run('table_from_rows', { ROWS: records });
    expect(run('table_columns', { TABLE: data })).toEqual(['a', 'b']);
    const table = run('table_select', { TABLE: data, COLUMNS: 'b, a' }) as Table;
    const rows = run('table_rows', { TABLE: table }) as Value[][];
    expect(rows).toEqual([[null, 1], ['ok', 3]]);
    rows[0][1] = 'changed';
    expect(run('table_column', { TABLE: table, COLUMN: 'a' })).toEqual([1, 3]);
    const json = run('format_data', { VALUE: table }, { FORMAT: 'json' }) as string;
    expect(JSON.parse(json)).toEqual([{ b: null, a: 1 }, { b: 'ok', a: 3 }]);
  });
});

describe('preprocessing', () => {
  const table = csv('x,color,target\n2,blue,A\n,red,B\n4,,B');
  it('drops, fills and imputes missing values without modifying source data', () => {
    expect((run('table_drop_missing', { TABLE: table }) as Table).rows).toEqual([[2, 'blue', 'A']]);
    expect((run('table_drop_missing', { TABLE: table, COLUMNS: ['x'] }) as Table).rows).toHaveLength(2);
    const filled = run('table_fill_missing', { TABLE: table, COLUMNS: 'color', VALUE: 'other' });
    const clean = run('table_mean_missing', { TABLE: filled, COLUMNS: 'x' }) as Table;
    expect(clean.rows).toEqual([[2, 'blue', 'A'], [3, 'red', 'B'], [4, 'other', 'B']]);
    expect(table.rows[1][0]).toBeNull();
    expect(table.rows[2][1]).toBeNull();
  });

  it('uses reference statistics on held-out data, including constant columns', () => {
    const train = csv('x,y\n1,3\n3,3');
    const data = csv('y,x\n3,\n3,5');
    const inputs = { TABLE: data, REFERENCE: train };
    expect((run('table_mean_missing', inputs) as Table).rows).toEqual([[3, 2], [3, 5]]);
    expect((run('table_standardize', inputs) as Table).rows).toEqual([[0, null], [0, 3]]);
    expect((run('table_min_max', inputs) as Table).rows).toEqual([[0, null], [0, 2]]);
  });

  it('derives one-hot columns only from training categories and encodes new categories as zeros', () => {
    const train = csv('color,n\nblue,0\nred,1');
    const data = csv('color,n\nred,2\ngreen,3');
    const encoded = run('table_one_hot', { TABLE: data, COLUMNS: 'color', REFERENCE: train }) as Table;
    expect(encoded.columns).toEqual(['color=blue', 'color=red', 'n']);
    expect(encoded.rows).toEqual([[0, 1, 2], [0, 0, 3]]);
  });

  it('rejects missing categories and oversized expansions before allocating the output matrix', () => {
    expect(() => run('table_one_hot', { TABLE: table, COLUMNS: 'color' })).toThrow(/missing/);
    const ids = Array.from({ length: 2000 }, (_, i) => [i]);
    expect(() => run('table_one_hot', { TABLE: ids })).toThrow(/too large/);
    expect(() => run('table_mean_missing', { TABLE: csv('x,y\n,1'), COLUMNS: 'x' })).toThrow(/no values/);
  });
});

describe('custom datasets', () => {
  it('selects features in order, encodes class names and preserves the mapping in both splits', () => {
    const data = csv('name,b,a,target\np1,9,1,cat\np2,7,3,dog\np3,6,4,dog\np4,5,5,cat');
    const dataset = run('dataset_from_table', { TABLE: data, FEATURES: ['a', 'b'] }) as Dataset;
    expect(dataset.featureNames).toEqual(['a', 'b']);
    expect(dataset.classes).toEqual(['cat', 'dog']);
    expect(dataset.labels).toEqual([0, 1, 1, 0]);
    expect(dataset.features[0]).toEqual([1, 9]);
    const { train, test } = splitDataset(dataset, 0.5, seededRandom(42));
    for (const part of [train, test]) {
      expect(part.classes).toEqual(dataset.classes);
      expect(part.labels.slice().sort()).toEqual([0, 1]);
    }
    const restored = run('table_from_dataset', { DATASET: dataset }) as Table;
    expect(restored.rows[1]).toEqual([3, 7, 'dog']);
    expect(csv(exportDataFile(dataset, 'csv'))).toEqual(restored);
  });

  it('uses every feature except the target by default and keeps numeric binary labels stable', () => {
    const data = csv('x,answer\n4,1\n2,0');
    const ds = run('dataset_from_table', { TABLE: data, TARGET: 'answer' }) as Dataset;
    expect(ds.featureNames).toEqual(['x']);
    expect(ds.labels).toEqual([1, 0]);
    expect(labelsTensor(ds).dtype).toBe('int32');
  });

  it('keeps negative and fractional targets in tensors and splits regression rows without stratification', () => {
    const X = Array.from({ length: 10 }, (_, i) => i);
    const Y = X.map(i => [i - 1.25]);
    const ds = run('dataset_from_lists', { X, Y }, { TASK: 'regression' }) as Dataset;
    expect(ds.classes).toEqual([]);
    expect(featuresTensor(ds).shape).toEqual([10, 1]);
    expect(Array.from(labelsTensor(ds).data)).toEqual(Y.flat());
    const { train, test } = splitDataset(ds, 0.3, seededRandom(1));
    expect(test.labels).toHaveLength(3);
    expect(train.labels).toHaveLength(7);
    for (const part of [train, test]) {
      expect(part.labels).toEqual(part.features.map(([x]) => x - 1.25));
    }
  });

  it('points to invalid inputs instead of leaking targets or silently losing rows', () => {
    const data = csv('x,target\n1,red\n2,blue');
    expect(() => run('dataset_from_table', { TABLE: data, FEATURES: 'x,target' })).toThrow(/Remove the target/);
    expect(() => run('dataset_from_table', { TABLE: data, TARGET: 'missing' })).toThrow(/Unknown column/);
    expect(() => run('dataset_from_table', { TABLE: data }, { TASK: 'regression' })).toThrow(/needs a number/);
    expect(() => run('dataset_from_lists', { X: [[1], [1, 2]], Y: [1, 0] })).toThrow(/Row 2/);
    expect(() => run('dataset_from_lists', { X: [0, 1], Y: [1] })).toThrow(/one target/);
    expect(() => splitDataset(run('dataset_from_lists', { X: [1], Y: [1] }) as Dataset, 0.2)).toThrow(/two rows/);
  });
});

describe('Blockly integration', () => {
  const text = (TEXT: string): AstBlock => ({ type: 'text', id: 'string', fields: { TEXT } });
  it('executes a CSV-to-dataset stack through the interpreter', async () => {
    const parse: AstBlock = { type: 'gradflow_parse_data', id: 'parse', inputs: { TEXT: text('x,target\n1,yes\n2,no') } };
    const convert: AstBlock = { type: 'gradflow_dataset_from_table', id: 'convert', inputs: { TABLE: { block: parse } } };
    const save: AstBlock = { type: 'gradflow_set', id: 'set', fields: { NAME: 'ds' }, inputs: { VALUE: convert } };
    const errors: Error[] = [];
    const runner = new WorkspaceRunner(
      { blocks: { blocks: [{ type: 'gradflow_when_clicked', id: 'start', next: { block: save } }] } },
      { onError: e => errors.push(e) }, { isStopped: () => false, waitIfPaused: async () => {} },
    );
    await runner.run();
    expect(errors).toEqual([]);
    expect(runner.context.globals.get('ds')).toMatchObject({ classes: ['yes', 'no'], labels: [0, 1] });
    runner.dispose();
  });

  it('shows selected columns and the training reference in Python', () => {
    const block: AstBlock = {
      type: 'gradflow_table_standardize', id: 'scale',
      inputs: { TABLE: text('test'), COLUMNS: { shadow: text('x, y') }, REFERENCE: text('train') },
    };
    expect(tablePython(block, b => String(b?.fields?.TEXT))).toBe('standardize(test, columns=["x","y"], fit_on=train)');
  });
});
