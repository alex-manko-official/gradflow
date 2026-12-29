import { Variable as VariableIcon } from 'lucide-react';
import { useCallback, useEffect, useRef, useState } from 'react';
import {
  describeValue, formatShape, inspectModel, isDataset, isDictionary, isModel,
  isPrediction, isReport, isSplit, isTable, isTensor, shortType, type Value,
} from '@gradflow/core';

/** Immutable display values only. Models and their native TF objects stay in the runner. */
export interface VariableRow {
  name: string;
  type: string;
  summary: string;
  children?: VariableRow[];
}

function inspect(name: string, value: Value, parents = new Set<object>(), budget = { left: 160 }): VariableRow {
  const type = typeof value === 'number' && Number.isInteger(value) ? 'integer'
    : typeof value === 'string' ? 'text' : shortType(value);
  const children: VariableRow[] = [];
  const field = (name: string, summary: string, type = '') => children.push({ name, type, summary });
  const names = (items: readonly string[]) => items.slice(0, 12).join(', ') + (items.length > 12 ? ' …' : '');
  let summary: string;
  if (Array.isArray(value) || isDictionary(value)) {
    if (parents.has(value)) return { name, type, summary: '↩ Circular reference' };
    const size = Array.isArray(value) ? value.length : value.size;
    const unit = Array.isArray(value) ? 'item' : 'key';
    summary = `${size} ${unit}${size === 1 ? '' : 's'}`;
    parents.add(value);
    for (const [key, entry] of value.entries()) {
      if (parents.size > 5 || budget.left <= 0 || children.length >= 50) {
        field('…', `${size - children.length} more`);
        break;
      }
      budget.left--;
      const label = typeof key === 'number' ? `[${key + 1}]` : JSON.stringify(key);
      children.push(inspect(label, entry as Value, parents, budget));
    }
    parents.delete(value);
  } else if (isModel(value)) {
    let model: ReturnType<typeof inspectModel>;
    try { model = inspectModel(value); }
    catch (error) {
      // The runner can publish a partially built model while reporting a shape error.
      return { name, type, summary: error instanceof Error ? error.message : 'Check layer shapes' };
    }
    const shape = (dims: number[] | null) => dims ? formatShape(dims) : '?';
    const params = (n: number | null) => n?.toLocaleString('en-US') ?? '?';
    summary = `${value.status} · ${model.layers.length} layers · ${params(model.params)} params`;
    for (const [i, layer] of model.layers.entries()) {
      field(`${i + 1}. ${layer.name}`, `${shape(layer.input)} → ${shape(layer.output)}`, `${params(layer.params)} params`);
    }
    if (model.optimizer) field('Optimizer', `${model.optimizer} · lr ${model.lr}`);
    if (model.loss) field('Loss', model.loss);
    if (value.featureNames?.length) field('Features', names(value.featureNames));
    if (value.headClasses) value.headClasses.forEach((labels, i) =>
      field('Output ' + (i + 1), labels.length ? names(labels) : 'Regression'));
    else if (value.classNames?.length) field('Classes', names(value.classNames));
    if (model.params === null) field('?', 'Input size is known once training starts.');
  } else if (isTensor(value)) {
    summary = `${value.dtype} · ${value.data.length} values`;
    field('Preview', describeValue(value));
    if (value.featureNames?.length) field('Features', names(value.featureNames));
    if (value.classNames?.length) field('Classes', names(value.classNames));
  } else if (isTable(value)) {
    summary = `${value.rows.length} rows × ${value.columns.length} columns`;
    value.columns.slice(0, 50).forEach((col, i) => {
      const missing = value.rows.reduce((count, row) => {
        const cell = row[i];
        return count + Number(cell == null || (typeof cell === 'string' && !cell.trim()));
      }, 0);
      field(col, describeValue(value.rows.slice(0, 5).map(row => row[i])), missing ? `${missing} missing` : '');
    });
    if (value.columns.length > 50) field('…', `${value.columns.length - 50} more columns`);
  } else if (isDataset(value)) {
    summary = describeValue(value);
    if (value.sampleShape) field('Sample shape', formatShape(value.sampleShape));
    else field('Features', names(value.featureNames));
    if (value.classes.length) field('Classes', names(value.classes));
    else field('Task', 'Regression');
    value.features.slice(0, 3).forEach((row, i) =>
      field(`[${i + 1}]`, `${describeValue(row.slice(0, 8))}${row.length > 8 ? ' …' : ''} → ${value.classes[value.labels[i]] ?? value.labels[i]}`));
  } else if (isSplit(value)) {
    summary = describeValue(value);
    children.push(inspect('Train', value.train));
    if (value.validation) children.push(inspect('Validation', value.validation));
    children.push(inspect('Test', value.test));
  } else if (isReport(value)) {
    summary = describeValue(value);
    field('Last losses', describeValue(value.losses.slice(-5)));
    if (value.accs.some(Number.isFinite)) field('Last accuracies', describeValue(value.accs.slice(-5)));
    if (value.validationLosses?.length) field('Validation losses', describeValue(value.validationLosses.slice(-5)));
    if (value.validationAccs?.some(Number.isFinite)) field('Validation accuracies', describeValue(value.validationAccs.slice(-5)));
    if (value.learningRates?.length) field('Learning rates', describeValue(value.learningRates.slice(-5)));
    if (value.bestEpoch) field('Best epoch', String(value.bestEpoch));
  } else if (isPrediction(value)) {
    summary = value.classNames?.[value.index] ?? `Class ${value.index}`;
    field('Probabilities', describeValue(value.probs.slice(0, 3)));
  } else {
    summary = typeof value === 'string' ? JSON.stringify(value) : describeValue(value);
  }
  return { name, type, summary, children: children.length ? children : undefined };
}

/** Rapid loops can publish many times per frame. Only inspect the latest frame. */
export function useVariables() {
  const [rows, setRows] = useState<VariableRow[]>([]);
  const pending = useRef<ReadonlyMap<string, Value>>();
  const timer = useRef<number>();
  const flush = useCallback(() => {
    window.clearTimeout(timer.current);
    timer.current = undefined;
    if (pending.current) {
      setRows(Array.from(pending.current, ([name, value]) => inspect(name, value)));
      pending.current = undefined;
    }
  }, []);
  const update = useCallback((variables: ReadonlyMap<string, Value>) => {
    pending.current = variables;
    timer.current ??= window.setTimeout(flush, 75);
  }, [flush]);
  const clear = useCallback(() => {
    pending.current = new Map();
    flush();
  }, [flush]);
  useEffect(() => () => window.clearTimeout(timer.current), []);
  return { rows, update, clear, flush };
}

function Variable({ row }: { row: VariableRow }) {
  const { name, type, summary, children } = row;
  const heading = useRef<HTMLSpanElement>(null);
  const signature = JSON.stringify(row);
  const previous = useRef(signature);
  useEffect(() => {
    if (previous.current !== signature && !window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      heading.current?.animate([{ background: 'var(--amber-soft)' }, { background: 'transparent' }], 850);
    }
    previous.current = signature;
  }, [signature]);

  const content = (
    <span ref={heading} className="variable-value">
      <span className="variable-heading">
        <strong>{name}</strong>
        <span>{type}</span>
      </span>
      <span className="variable-preview">{summary}</span>
    </span>
  );
  if (!children) return <div className="variable">{content}</div>;
  return (
    <details className="variable">
      <summary>{content}</summary>
      <div className="variable-children">
        {children.map((child) => <Variable key={child.name} row={child} />)}
      </div>
    </details>
  );
}

export default function Variables({ rows }: { rows: VariableRow[] }) {
  return rows.length ? (
    <div className="variables">
      {rows.map((row) => <Variable key={row.name} row={row} />)}
    </div>
  ) : (
    <div className="empty-visuals">
      <VariableIcon className="empty-glyph" size={40} strokeWidth={1.6} aria-hidden/>
      <h3>No variables yet</h3>
      <p>Run a program with a <strong>set</strong> block. Use <strong>Step</strong> to watch values change one block at a time.</p>
    </div>
  );
}
