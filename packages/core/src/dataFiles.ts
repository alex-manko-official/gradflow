/** File codecs shared by the browser file picker and the text conversion blocks. */
import {
  describeValue, GradflowError, isDataset, isDictionary, isPrediction, isReport, isTable,
  isTensor, type Table, type TableCell, type Value,
} from './ir';
import { toNested } from './tensor';
import { asTable, checkSize, columnNames, datasetToTable, decimal } from './tableData';

export type DataFormat = 'csv' | 'json' | 'txt';

function delimiter(text: string): string {
  const counts = new Map([ [',', 0], [';', 0], ['\t', 0] ]);
  let quoted = false;
  for (const c of text) {
    if (c === '"') quoted = !quoted;
    if (quoted) continue;
    if (c === '\n' || c === '\r') break;
    if (counts.has(c)) counts.set(c, counts.get(c)! + 1);
  }
  return [...counts].sort((a, b) => b[1] - a[1])[0][0];
}

function unquoted(text: string): TableCell {
  const s = text.trim();
  if (!s) return null;
  if (s === 'true' || s === 'false') return s === 'true';
  if (!decimal.test(s) || /^[+-]?0\d/.test(s)) return s;
  const n = Number(s);
  // Preserve IDs with leading zeros or more significant digits than JS can represent.
  if (!Number.isFinite(n) || (Number.isInteger(n) && !Number.isSafeInteger(n))) return s;
  return n;
}

/** State is kept across physical lines for quoted fields containing line breaks. */
function parseCsv(text: string, blockId?: string): Table {
  text = text.replace(/^(?:[ \t]*\r?\n)+/, '');
  const sep = delimiter(text);
  let columns: string[] | undefined;
  const rows: TableCell[][] = [];
  let i = 0;
  while (i < text.length) {
    if (text[i] === '\r' || text[i] === '\n') { i++; continue; }
    const row: TableCell[] = [];
    const fail = (why: string) => new GradflowError(
      `CSV ${columns ? 'row ' + (rows.length + 1) : 'header'}, field ${row.length + 1}. ${why}`, { blockId },
    );
    for (;;) {
      let raw = '';
      const quoted = text[i] === '"';
      if (quoted) {
        i++;
        for (;;) {
          const close = text.indexOf('"', i);
          if (close === -1) throw fail('Missing closing quote.');
          raw += text.slice(i, close);
          i = close + 1;
          if (text[i] !== '"') break;
          raw += '"';
          i++;
        }
        while (text[i] === ' ') i++;
        if (i < text.length && ![sep, '\r', '\n'].includes(text[i])) {
          throw fail('Unexpected characters after a closing quote.');
        }
      } else {
        const start = i;
        while (i < text.length && text[i] !== sep && text[i] !== '\r' && text[i] !== '\n') {
          if (text[i] === '"') throw fail('Enclose fields containing quotes in double quotes.');
          i++;
        }
        raw = text.slice(start, i).trim();
      }
      row.push(quoted || !columns ? raw : unquoted(raw));
      checkSize(rows.length + 1, row.length, blockId);
      if (text[i] !== sep) break;
      i++;
    }
    if (!columns) columns = columnNames(row, blockId);
    else {
      if (row.length !== columns.length) {
        throw new GradflowError(`CSV row ${rows.length + 1} has ${row.length} cells, expected ${columns.length}.`, { blockId });
      }
      rows.push(row);
    }
    if (text[i] === '\r') i++;
    if (text[i] === '\n') i++;
  }
  if (!columns) throw new GradflowError('CSV needs a header row with column names.', { blockId });
  return { kind: 'table', columns, rows };
}

function csvCell(value: TableCell): string {
  if (value === null) return '';
  if (typeof value !== 'string') return String(value);
  // Quote text that would otherwise be inferred as a number, boolean or missing cell.
  return /[,;\t"\r\n]/.test(value) || unquoted(value) !== value
    ? '"' + value.replaceAll('"', '""') + '"'
    : value;
}

function exportCsv(table: Table): string {
  const lines = [table.columns.map(csvCell).join(',')];
  for (const row of table.rows) {
    // Whitespace distinguishes a single missing cell from a blank line.
    lines.push(row.map(csvCell).join(',') || ' ');
  }
  return lines.join('\r\n');
}

export function parseDataFile(text: string, format: DataFormat, blockId?: string): Value {
  if (format === 'txt') return text;
  text = text.replace(/^\uFEFF/, '');
  if (format === 'csv') return parseCsv(text, blockId);
  if (format !== 'json') throw new GradflowError('Choose CSV, JSON or TXT.', { blockId });
  try {
    return JSON.parse(text, (_key, value) => {
      if (typeof value === 'number' && !Number.isFinite(value)) {
        throw new GradflowError('JSON numbers must be finite.', { blockId });
      }
      return value !== null && typeof value === 'object' && !Array.isArray(value)
        ? new Map(Object.entries(value)) : value;
    });
  } catch (error) {
    if (error instanceof GradflowError) throw error;
    throw new GradflowError('Could not read JSON.', { blockId, hint: (error as Error).message });
  }
}

function jsonValue(value: Value, parents: Set<object>, blockId?: string): unknown {
  if (value === null || typeof value === 'string' || typeof value === 'boolean') return value;
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) throw new GradflowError('JSON numbers must be finite.', { blockId });
    return value;
  }
  if (Array.isArray(value) || isDictionary(value)) {
    if (parents.has(value)) throw new GradflowError('Cannot save a circular list or dictionary as JSON.', { blockId });
    parents.add(value);
    const convert = (v: Value): unknown => jsonValue(v, parents, blockId);
    const out = Array.isArray(value)
      ? value.map(v => convert(v as Value))
      : Object.fromEntries([...value].map(([key, v]) => [key, convert(v)]));
    parents.delete(value);
    return out;
  }
  if (isTensor(value)) return jsonValue(toNested(value, blockId) as Value, parents, blockId);
  if (isDataset(value)) value = datasetToTable(value, blockId);
  if (isTable(value)) {
    const { columns, rows } = value;
    return rows.map(row => Object.fromEntries(columns.map((name, i) => [name, row[i]])));
  }
  if (isPrediction(value) || isReport(value)) return value;
  throw new GradflowError('Save a value, collection, tensor, prediction, report, dataset or table as JSON.', { blockId });
}

export function exportDataFile(value: Value, format: DataFormat, blockId?: string): string {
  if (format === 'txt') {
    if (typeof value === 'string') return value;
    if (isTensor(value) || isPrediction(value) || isReport(value) || isDataset(value) || isTable(value) ||
        isDictionary(value) || Array.isArray(value)) return exportDataFile(value, 'json', blockId);
    return typeof value === 'number' ? String(value) : describeValue(value);
  }
  if (format === 'csv') {
    if (isReport(value)) {
      const { accs, losses, validationLosses, validationAccs, learningRates } = value;
      const series = new Map<string, number[]>([['loss', losses]]);
      if (accs.some(Number.isFinite)) series.set('accuracy', accs);
      if (validationLosses?.length) series.set('val_loss', validationLosses);
      if (validationAccs?.some(Number.isFinite)) series.set('val_accuracy', validationAccs);
      if (learningRates?.length) series.set('learning_rate', learningRates);
      return exportCsv({
        kind: 'table', columns: ['epoch', ...series.keys()],
        rows: losses.map((_, i) => [i + 1, ...Array.from(series.values(), data => Number.isFinite(data[i]) ? data[i] : null)]),
      });
    }
    if (isPrediction(value)) {
      const { probs, classNames } = value;
      const names = probs[0].map((_, i) => classNames?.[i] ?? String(i));
      checkSize(probs.length, names.length + 1, blockId);
      return exportCsv({
        kind: 'table', columns: ['prediction', ...names.map(name => 'p(' + name + ')')],
        rows: probs.map(row => {
          const best = row.reduce((winner, p, i) => p > row[winner] ? i : winner, 0);
          return [names[best], ...row];
        }),
      });
    }
    if (value === null || ['string', 'number', 'boolean'].includes(typeof value)) {
      return exportCsv({ kind: 'table', columns: ['value'], rows: [[value as TableCell]] });
    }
    return exportCsv(asTable(value, blockId));
  }
  if (format !== 'json') throw new GradflowError('Choose CSV, JSON or TXT.', { blockId });
  try {
    return JSON.stringify(jsonValue(value, new Set(), blockId), null, 2);
  } catch (error) {
    if (error instanceof GradflowError) throw error;
    throw new GradflowError('This value is too large or deeply nested to export as JSON.', { blockId });
  }
}
