import { EidovelError, type Table, type TableCell } from './ir';
import { blank } from './validation';

export function column(t: Table, name: string) {
  const i = t.columns.indexOf(name);
  if (i < 0) throw new EidovelError('Missing column “' + name + '”.');
  return i;
}

export function uniqueIds(t: Table, name: string) {
  const j = column(t,name);
  const index = new Map<string, number>();
  t.rows.forEach((row,i) => {
    const id = String(row[j]);
    if (blank(row[j]) || index.has(id)) throw new EidovelError('Missing or duplicate ID in “' + name + '”, row ' + (i+1) + '.');
    index.set(id,i);
  });
  return index;
}

export type OutputMode = 'Labels' | 'Probability' | 'All classes' | 'Values';

/** Project a prediction table onto an exact template. Never sort or coerce IDs numerically. */
export function submission(data: Table, sample?: Table, id = '', mode: OutputMode = 'Labels'): Table {
  id ||= data.columns[0];
  const schema = sample ?? data;
  if (!data.rows.length || schema.rows.length !== data.rows.length) throw new EidovelError('Submission and predictions must have the same nonzero row count.');
  if (schema.columns.length < 2 || data.columns.length !== schema.columns.length) throw new EidovelError('Check the number of submission columns.');
  const index = uniqueIds(data, id);
  uniqueIds(schema, id);
  const key = column(schema,id);
  const order = schema.columns.map(name => column(data,name));
  const rows = schema.rows.map((row,i) => {
    const pos = index.get(String(row[key]));
    if (pos == null) throw new EidovelError('No prediction for ID “' + row[key] + '”.');
    let sum = 0;
    const result = order.map((j,k) => {
      if (k === key) return row[k];
      const v = data.rows[pos][j];
      if (blank(v) || (typeof v === 'number' && !Number.isFinite(v))) throw new EidovelError('Missing prediction at row ' + (i+1) + '.');
      if (mode !== 'Labels') {
        if (typeof v !== 'number' || (mode !== 'Values' && (v < 0 || v > 1))) throw new EidovelError('Invalid ' + mode.toLowerCase() + ' at row ' + (i+1) + '.');
        sum += v;
      }
      return v;
    });
    if (mode === 'All classes' && Math.abs(sum-1) > 1e-5) throw new EidovelError('Class probabilities must sum to 1 per row.');
    return result;
  });
  return { kind:'table', columns: schema.columns.slice(), rows };
}

export function blend(left: Table, right: Table, id: string, weight: number): Table {
  if (!Number.isFinite(weight) || weight < 0 || weight > 1) throw new EidovelError('Use a blend weight from 0 to 1.');
  const ordered = submission(right,left,id,'Values');
  const key = column(left,id);
  return {kind:'table',columns:left.columns.slice(),rows:left.rows.map((row,i) => row.map((v,j) => {
    if (j === key) return v;
    if (typeof v !== 'number') throw new EidovelError('Blend numeric predictions or probabilities.');
    return weight*v + (1-weight)*Number(ordered.rows[i][j]);
  }))};
}
