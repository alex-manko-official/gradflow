/** Scalar table operations. Each operation returns fresh rows and preserves column order. */
import type { AstBlock } from './interpreter';
import {
  GradflowError, isDataset, isTable, type Dataset, type Table, type TableCell, type Value,
} from './ir';
import { asTable, cell, checkSize, columnNames, datasetToTable, decimal, rowsToTable } from './tableData';
import { exportDataFile, parseDataFile, type DataFormat } from './dataFiles';

export { parseDataFile, exportDataFile };
export { tablePython } from './tablePython';

const blocks = new Set([
  'parse_data', 'format_data', 'table_from_rows', 'table_from_dataset', 'table_columns', 'table_rows',
  'table_column', 'table_select', 'dataset_from_table', 'dataset_from_lists', 'table_drop_missing',
  'table_fill_missing', 'table_mean_missing', 'table_one_hot', 'table_standardize', 'table_min_max',
].map(s => 'gradflow_' + s));

export function isTableBlock(type: string): boolean {
  return blocks.has(type);
}

function missing(value: TableCell) {
  return value === null || (typeof value === 'string' && !value.trim());
}

function index(table: Table, name: Value, blockId: string): number {
  const i = typeof name === 'string' ? table.columns.indexOf(name) : -1;
  if (i < 0) {
    throw new GradflowError(`Unknown column "${String(name)}".`, {
      blockId, hint: 'Use “column names” to check the spelling and case.',
    });
  }
  return i;
}

function indices(table: Table, names: Value, blockId: string): number[] {
  return names === '*' ? table.columns.map((_, i) => i) : columnNames(names, blockId).map(k => index(table, k, blockId));
}

function numeric(value: TableCell, name: string, row: number, blockId: string): number {
  if (typeof value === 'boolean' || typeof value === 'number' ||
      (typeof value === 'string' && decimal.test(value.trim()) && Number.isFinite(Number(value)))) return Number(value);
  throw new GradflowError(`Row ${row + 1}, column "${name}" needs a number.`, {
    blockId,
    hint: missing(value) ? 'Fill the missing cells or drop incomplete rows first.' : 'Use one-hot encoding for categorical features.',
  });
}

function dataset(
  table: Table, features: number[], targets: TableCell[], task: unknown, blockId: string,
): Dataset {
  if (!features.length) throw new GradflowError('Choose at least one feature column.', { blockId });
  if (!table.rows.length) throw new GradflowError('Provide at least one data row.', { blockId });
  if (task !== 'classification' && task !== 'regression') throw new GradflowError('Choose classification or regression.', { blockId });
  const missingTarget = targets.findIndex(missing);
  if (missingTarget >= 0) throw new GradflowError(`Row ${missingTarget + 1} has no target value.`, { blockId });

  // Preserve ordinary 0/1 class indices even if the first record is positive.
  const classes = task === 'classification' ? [...new Set(targets.map(String))] : [];
  if (targets.every(v => typeof v === 'number')) classes.sort((a, b) => Number(a) - Number(b));
  const classIds = new Map(classes.map((v, i) => [v, i]));
  const labels = targets.map((v, i) =>
    task === 'classification' ? classIds.get(String(v))! : numeric(v, 'target', i, blockId));
  return {
    kind: 'dataset', id: 'custom', name: 'Custom dataset', classes, labels,
    featureNames: features.map(i => table.columns[i]),
    features: table.rows.map((row, i) => features.map(j => numeric(row[j], table.columns[j], i, blockId))),
  };
}

function oneHot(table: Table, reference: Table, selected: number[], blockId: string): Table {
  const categories = new Map<number, string[]>();
  const columns: string[] = [];
  for (const [j, name] of table.columns.entries()) {
    if (!selected.includes(j)) {
      columns.push(name);
      continue;
    }
    const source = index(reference, name, blockId);
    const values = new Set<string>();
    for (const row of reference.rows) {
      if (missing(row[source])) throw new GradflowError(`Fill missing values in "${name}" before one-hot encoding.`, { blockId });
      values.add(String(row[source]));
      checkSize(table.rows.length, columns.length + values.size, blockId);
    }
    if (!values.size) throw new GradflowError('One-hot encoding needs at least one reference row.', { blockId });
    categories.set(j, [...values]);
    for (const value of values) columns.push(`${name}=${value}`);
  }
  checkSize(table.rows.length, columns.length, blockId);
  columnNames(columns, blockId);
  const rows = table.rows.map(row => {
    const out: TableCell[] = [];
    row.forEach((v, i) => {
      const levels = categories.get(i);
      if (!levels) out.push(v);
      else {
        if (missing(v)) throw new GradflowError(`Fill missing values in "${table.columns[i]}" before one-hot encoding.`, { blockId });
        // Unseen categories must not change the feature dimension at inference time.
        for (const level of levels) out.push(Number(String(v) === level));
      }
    });
    return out;
  });
  return { kind: 'table', columns, rows };
}

function transform(table: Table, reference: Table, selected: number[], kind: string, blockId: string): Table {
  const rows = table.rows.map(row => row.slice());
  for (const j of selected) {
    const name = table.columns[j];
    const source = index(reference, name, blockId);
    let count = 0, mean = 0, m2 = 0, min = Infinity, max = -Infinity;
    for (const [r, row] of reference.rows.entries()) {
      if (missing(row[source])) continue;
      const n = numeric(row[source], name, r, blockId);
      min = Math.min(min, n);
      max = Math.max(max, n);
      // Welford's update avoids catastrophic cancellation on large offsets.
      const delta = n - mean;
      mean += delta / ++count;
      m2 += delta * (n - mean);
    }
    if (!count) throw new GradflowError(`Column "${name}" has no values to learn from.`, { blockId });
    const spread = kind === 'gradflow_table_standardize' ? Math.sqrt(m2 / count) : max - min;
    const center = kind === 'gradflow_table_standardize' ? mean : min;
    for (const [r, row] of rows.entries()) {
      if (kind === 'gradflow_table_mean_missing') {
        if (missing(row[j])) row[j] = mean;
      } else if (!missing(row[j])) {
        const x = numeric(row[j], name, r, blockId);
        row[j] = spread === 0 ? 0 : (x - center) / spread;
      }
    }
  }
  return { kind: 'table', columns: table.columns.slice(), rows };
}

export function evalTableBlock(block: AstBlock, input: (name: string, fallback?: Value) => Value): Value {
  const { type, id } = block;
  const task = block.fields?.TASK ?? 'classification';
  const format = (block.fields?.FORMAT ?? 'csv') as DataFormat;
  switch (type) {
    case 'gradflow_parse_data': {
      const text = input('TEXT');
      if (typeof text !== 'string') throw new GradflowError('Connect text to parse.', { blockId: id });
      return parseDataFile(text, format, id);
    }
    case 'gradflow_format_data':
      return exportDataFile(input('VALUE'), format, id);
    case 'gradflow_table_from_rows':
      return rowsToTable(input('ROWS'), input('COLUMNS', '*'), id);
    case 'gradflow_table_from_dataset': {
      const value = input('DATASET');
      if (!isDataset(value)) throw new GradflowError('Connect a dataset to convert it to a table.', { blockId: id });
      return datasetToTable(value, id);
    }
    case 'gradflow_dataset_from_lists': {
      const table = rowsToTable(input('X'), '*', id);
      const y = input('Y');
      if (!Array.isArray(y) || y.length !== table.rows.length) {
        throw new GradflowError(`Provide one target per feature row (${table.rows.length} expected).`, { blockId: id });
      }
      const targets = y.map(v => cell(Array.isArray(v) && v.length === 1 ? v[0] : v, id));
      return dataset(table, indices(table, '*', id), targets, task, id);
    }
  }

  const table = asTable(input('TABLE'), id);
  const { columns, rows } = table;
  switch (type) {
    case 'gradflow_table_rows': return rows.map(row => row.slice());
    case 'gradflow_table_columns': return columns.slice();
    case 'gradflow_table_column': {
      const column = index(table, input('COLUMN'), id);
      return rows.map(row => row[column]);
    }
    case 'gradflow_dataset_from_table': {
      const target = index(table, input('TARGET', 'target'), id);
      const names = input('FEATURES', '*');
      const selected = indices(table, names, id);
      if (names !== '*' && selected.includes(target)) {
        throw new GradflowError('Remove the target column from the model inputs.', { blockId: id });
      }
      return dataset(table, selected.filter(j => j !== target), rows.map(row => row[target]), task, id);
    }
  }

  const selected = indices(table, input('COLUMNS', '*'), id);
  switch (type) {
    case 'gradflow_table_select':
      return { kind: 'table', columns: selected.map(j => columns[j]), rows: rows.map(row => selected.map(j => row[j])) };
    case 'gradflow_table_drop_missing':
      return { kind: 'table', columns: columns.slice(), rows: rows.filter(row => selected.every(j => !missing(row[j]))).map(row => row.slice()) };
    case 'gradflow_table_fill_missing': {
      const value = cell(input('VALUE', 0), id);
      const result = rows.map(row => {
        const copy = row.slice();
        for (const j of selected) if (missing(copy[j])) copy[j] = value;
        return copy;
      });
      return { kind: 'table', columns: columns.slice(), rows: result };
    }
  }
  const ref = input('REFERENCE', null);
  const reference = ref == null ? table : ref;
  if (!isTable(reference)) throw new GradflowError('Use a table to fit the transformation.', { blockId: id });
  if (type === 'gradflow_table_one_hot') return oneHot(table, reference, selected, id);
  return transform(table, reference, selected, type, id);
}
