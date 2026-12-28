/** Tabular boundaries. Cells are scalars and every row has exactly one value per column. */
import {
  GradflowError, isDataset, isDictionary, isTable, isTensor, type Dataset, type Table,
  type TableCell, type Value,
} from './ir';
import { toNested } from './tensor';

export function checkSize(rows: number, columns: number, blockId?: string) {
  // A small CSV can expand quadratically when a high-cardinality column is one-hot encoded.
  if (rows > 200_000 || columns > 4096 || rows * columns > 2_000_000) {
    throw new GradflowError('Table is too large for the studio.', {
      blockId,
      hint: 'Use up to 200,000 rows, 4,096 columns and 2,000,000 cells. Avoid one-hot encoding unique IDs.',
    });
  }
}

export function columnNames(input: Value, blockId?: string): string[] {
  const names = typeof input === 'string' ? input.split(',').map(s => s.trim()) : input;
  if (!Array.isArray(names) || !names.length || names.some(k => typeof k !== 'string' || !k.trim())) {
    throw new GradflowError('Use non-empty column names, separated by commas or provided as a list.', { blockId });
  }
  if (new Set(names).size !== names.length) {
    throw new GradflowError('Each column name must be unique.', { blockId });
  }
  return names.slice() as string[];
}

export function cell(value: unknown, blockId?: string): TableCell {
  if (value === null || typeof value === 'string' || typeof value === 'boolean' ||
      (typeof value === 'number' && Number.isFinite(value))) return value;
  throw new GradflowError('Each cell must be a number, text, boolean or null.', { blockId });
}

/** Accept a matrix, a single feature vector, or JSON-style records with optional keys. */
export function rowsToTable(data: Value, names: Value = '*', blockId?: string): Table {
  if (!Array.isArray(data)) {
    throw new GradflowError('Expected a list of rows or a list of dictionaries.', { blockId });
  }
  const inferred = names === '*';
  const columns = inferred ? [] : columnNames(names, blockId);
  checkSize(data.length, columns.length, blockId);
  if (!data.length && !columns.length) {
    throw new GradflowError('Provide column names when creating an empty table.', { blockId });
  }
  if (isDictionary(data[0])) {
    if (!data.every(isDictionary)) throw new GradflowError('Every record must be a dictionary.', { blockId });
    const keys = new Set<string>();
    for (const record of data) {
      for (const key of record.keys()) keys.add(key);
      if (inferred) checkSize(data.length, keys.size, blockId);
    }
    const selected = inferred ? columnNames([...keys], blockId) : columns;
    const unknown = selected.find(name => !keys.has(name));
    if (unknown) throw new GradflowError(`No column named "${unknown}" in the records.`, { blockId });
    const rows = data.map(record => selected.map(name => cell(record.get(name) ?? null, blockId)));
    return { kind: 'table', columns: selected, rows };
  }
  const first = data[0];
  const matrix = Array.isArray(first);
  const width = matrix ? first.length : 1;
  if (inferred) {
    if (!width) throw new GradflowError('The first row has no cells.', { blockId });
    checkSize(data.length, width, blockId);
    for (let i = 1; i <= width; i++) columns.push('x' + i);
  }
  const rows = data.map((item, i) => {
    const row = matrix ? item : [item];
    if (!Array.isArray(row) || row.length !== columns.length) {
      throw new GradflowError(`Row ${i + 1} needs ${columns.length} cells.`, { blockId });
    }
    return row.map(value => cell(value, blockId));
  });
  return { kind: 'table', columns, rows };
}

export function datasetToTable(dataset: Dataset, blockId?: string): Table {
  const columns = dataset.featureNames.slice();
  let target = 'target';
  for (let i = 1; columns.includes(target); i++) target = 'target_' + i;
  columns.push(target);
  checkSize(dataset.features.length, columns.length, blockId);
  const rows = dataset.features.map((row, i) => {
    const y = dataset.labels[i];
    return [...row, dataset.classes[y] ?? y];
  });
  return { kind: 'table', columns, rows };
}

export function asTable(value: Value, blockId?: string): Table {
  if (isTable(value)) return value;
  if (isDataset(value)) return datasetToTable(value, blockId);
  if (isTensor(value)) value = toNested(value, blockId) as Value;
  if (isDictionary(value)) value = [value];
  if (Array.isArray(value)) return rowsToTable(value, '*', blockId);
  throw new GradflowError('Expected a table, dataset or list of rows.', { blockId });
}

export const decimal = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/;
