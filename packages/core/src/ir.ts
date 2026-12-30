/**
 * Intermediate representation: runtime values and helper types for Eidovel.
 * Native network state stays separate from serializable model descriptions.
 */

import { advancedName, isAdvancedLayer, type AdvancedLayer } from './advancedLayers';
import type { TrainingPlan } from './training';
import type { Formula, FormulaCode } from './formula';

export type Dtype = 'float32' | 'int32';

/** A dense n-dimensional tensor. Row-major, flat data. */
export interface Tensor {
  readonly kind: 'tensor';
  readonly dtype: Dtype;
  readonly shape: readonly number[];
  readonly data: Float32Array | Int32Array;
  /** Explicit numeric objective mask. A target value of -1 remains ordinary data. */
  readonly lossMask?: Uint8Array;
  /** Optional human labels carried over from a dataset (used by charts). */
  readonly featureNames?: readonly string[];
  readonly classNames?: readonly string[];
}

export type TableCell = string | number | boolean | null;
export interface Table {
  readonly kind: 'table';
  readonly columns: string[];
  readonly rows: TableCell[][];
}

export interface Dataset {
  readonly kind: 'dataset';
  readonly id: string;
  readonly name: string;
  /** One entry per row, one numeric value per feature. */
  readonly features: number[][];
  /** Class names in index order. */
  readonly classes: string[];
  /** Class index per row, or a numeric regression target if classes is empty. */
  readonly labels: number[];
  readonly featureNames: string[];
  readonly sampleShape?: number[];
}

export interface Split {
  readonly kind: 'split';
  readonly train: Dataset;
  readonly test: Dataset;
  readonly validation?: Dataset;
}

export type Activation = 'relu' | 'tanh' | 'sigmoid' | 'linear';
export const OPTIMIZERS = { adam: 'Adam', adamw: 'AdamW', sgd: 'SGD', rmsprop: 'RMSprop' } as const;
export const LOSSES = { crossentropy: 'CrossEntropy', bce: 'BCE', mse: 'MSE', mae: 'MAE', huber: 'Huber' } as const;
export type OptimizerName = keyof typeof OPTIMIZERS;
export type LossName = keyof typeof LOSSES | 'custom';
export type OptimizerSpec = { readonly kind: 'optimizer'; readonly name: OptimizerName; readonly lr: number };
export type LossSpec = { readonly kind: 'loss'; readonly name: LossName; readonly formula?: FormulaCode };
export const ACTIVATIONS = {
  relu: 'ReLU', leaky_relu: 'LeakyReLU', tanh: 'Tanh', sigmoid: 'Sigmoid',
  softmax: 'Softmax', gelu: 'GELU', elu: 'ELU',
} as const;
export type ActivationName = keyof typeof ACTIVATIONS;

export interface GraphNode {
  readonly kind: 'node';
  /** One-based recurrent step for the live network inspector. */
  readonly step?: number;
  readonly weightGroup?: string;
  readonly layer?: LayerSpec;
  readonly parents: GraphNode[];
  readonly shape: number[];
  readonly blockId?: string;
}

/** Topologically sorted layers. Negative references address inputs, starting at -1. */
export interface ModelGraph {
  inputs: number[][];
  parents: number[][];
  outputs: number[];
}

export type LayerSpec =
  | AdvancedLayer
  | { readonly type: 'merge'; readonly op: 'add' | 'multiply' | 'subtract' | 'average' | 'concat'; readonly axis: number }
  | { readonly type: 'linear'; readonly units: number }
  | { readonly type: 'activation'; readonly name: ActivationName }
  | { readonly type: 'batchnorm' }
  /** Legacy compound layer in v1 workspaces. */
  | { readonly type: 'dense'; readonly units: number; readonly activation: Activation }
  | { readonly type: 'dropout'; readonly rate: number }
  | { readonly type: 'flatten' }
  | { readonly type: 'reshape'; readonly shape: number[] };

export interface CompileSpec {
  readonly optimizer: OptimizerName;
  readonly lr: number;
  readonly loss: LossName;
  readonly headLosses?: LossName[];
  /** One non-negative coefficient per output. A zero disables its contribution. */
  readonly lossWeights?: number[];
  readonly customLoss?: FormulaCode;
}

/** A component expands into its constituent layers before building a model. */
export interface LayerGroup {
  kind: 'component';
  name: string;
  layers: LayerSpec[];
  layerIds: string[];
  weightGroups: (string | null)[];
}

export type ModelStatus = 'empty' | 'draft' | 'compiled' | 'trained';

export interface Model {
  readonly kind: 'model';
  readonly id: string;
  readonly layers: LayerSpec[];
  compile: CompileSpec | null;
  status: ModelStatus;
  /** Class names learned from the training labels (used by charts). */
  classNames?: string[];
  /** Width of the training input, known only once a tensor has been connected. */
  inputDim?: number;
  inputShape?: number[];
  graph?: ModelGraph;
  layerIds?: (string | undefined)[];
  /** Parallel to layerIds. Null entries belong to the graph outside a scan. */
  layerSteps?: (number | null)[];
  /** Equal keys bind layers to one set of variables inside this model. */
  weightGroups?: (string | null)[];
  /** Zero-based readModelWeights slot -> flat row-major positions that training leaves unchanged. */
  frozen?: Record<string, number[]>;
  training?: TrainingPlan;
  /** Complete metrics and epoch represented by the current weights (may be the best epoch). */
  history?: Report;
  trainedEpoch?: number;
  /** Transferred parameters can start a new history without reinitializing. */
  warmStart?: boolean;
  headClasses?: string[][];
  featureNames?: string[];
  /** Created lazily when compiling. Kept external to core types to allow test fakes. */
  native?: unknown;
}

export interface Report {
  readonly kind: 'report';
  readonly losses: number[];
  readonly accs: number[];
  readonly epochs: number;
  readonly validationLosses?: number[];
  readonly validationAccs?: number[];
  readonly learningRates?: number[];
  readonly bestEpoch?: number;
  readonly earlyStopped?: boolean;
  /** Label used by the chart title, e.g. "XOR · Dense(8)". */
  readonly label: string;
  /** Number of output classes the model was trained on, if known. */
  readonly classes?: string[];
}

export interface Prediction {
  readonly kind: 'prediction';
  readonly probs: number[][];
  readonly index: number;
  readonly classNames?: readonly string[];
}

export interface ShapeInfo {
  readonly kind: 'shape';
  readonly text: string;
}

/** String keys, insertion order, and no collision with JS object properties. */
export type Dictionary = Map<string, Value>;

export function isDictionary(value: unknown): value is Dictionary {
  return value instanceof Map;
}

export type Value =
  | import('./competition').MLValue
  | number
  | string
  | boolean
  | null
  | undefined
  | unknown[]
  | Dictionary
  | Table
  | Tensor
  | Dataset
  | Split
  | Model
  | GraphNode
  | LayerGroup
  | Report
  | Prediction
  | ShapeInfo
  | OptimizerSpec
  | LossSpec
  | Formula
  | LayerSpec;

/**
 * Human-friendly error. `blockId` lets the UI highlight the offending block.
 */
export class EidovelError extends Error {
  readonly blockId?: string;
  readonly hint?: string;

  constructor(message: string, opts: { blockId?: string; hint?: string } = {}) {
    super(message);
    this.name = 'EidovelError';
    this.blockId = opts.blockId;
    this.hint = opts.hint;
  }
}

/** Thrown to unwind the interpreter on Stop. Never shown to the user as an error. */
export class StopSignal extends Error {
  constructor() {
    super('Program stopped');
    this.name = 'StopSignal';
  }
}

export function isTensor(v: unknown): v is Tensor {
  return typeof v === 'object' && v !== null && (v as Tensor).kind === 'tensor';
}
export function isTable(v: unknown): v is Table {
  return typeof v === 'object' && v !== null && (v as Table).kind === 'table';
}
export function isDataset(v: unknown): v is Dataset {
  return typeof v === 'object' && v !== null && (v as Dataset).kind === 'dataset';
}
export function isSplit(v: unknown): v is Split {
  return typeof v === 'object' && v !== null && (v as Split).kind === 'split';
}
export function isNode(v: unknown): v is GraphNode {
  return typeof v === 'object' && v !== null && (v as GraphNode).kind === 'node';
}
export function isLayerGroup(v: unknown): v is LayerGroup {
  return typeof v === 'object' && v !== null && (v as LayerGroup).kind === 'component';
}
export function isModel(v: unknown): v is Model {
  return typeof v === 'object' && v !== null && (v as Model).kind === 'model';
}
export function isReport(v: unknown): v is Report {
  return typeof v === 'object' && v !== null && (v as Report).kind === 'report';
}
export function isPrediction(v: unknown): v is Prediction {
  return typeof v === 'object' && v !== null && (v as Prediction).kind === 'prediction';
}
export function isShapeInfo(v: unknown): v is ShapeInfo {
  return typeof v === 'object' && v !== null && (v as ShapeInfo).kind === 'shape';
}
export function isLayerSpec(v: unknown): v is LayerSpec {
  return (
    typeof v === 'object' &&
    v !== null &&
    (['linear', 'activation', 'batchnorm', 'dense', 'dropout', 'flatten', 'reshape', 'merge'].includes((v as LayerSpec).type) || isAdvancedLayer(v as LayerSpec)) &&
    !('kind' in (v as object))
  );
}
export function isOptimizer(v: unknown): v is OptimizerSpec {
  return typeof v === 'object' && v !== null && 'kind' in v && v.kind === 'optimizer';
}
export function isLoss(v: unknown): v is LossSpec {
  return typeof v === 'object' && v !== null && 'kind' in v && v.kind === 'loss';
}

/** Short, readable representation of any runtime value (used by `show`, logger, tests). */
export function describeValue(v: Value): string {
  return formatValue(v, new Set());
}

function formatValue(v: Value, parents: Set<object>): string {
  if (v === null) return 'null';
  if (v === undefined) return 'undefined';
  if (typeof v === 'number') return formatNumber(v);
  if (typeof v === 'string') return v;
  if (typeof v === 'boolean') return v ? 'true' : 'false';
  if (Array.isArray(v) || isDictionary(v)) {
    if (parents.has(v) || parents.size >= 12) return '…';
    parents.add(v);
    const format = (item: Value) => typeof item === 'string' ? JSON.stringify(item) : formatValue(item, parents);
    const result = Array.isArray(v)
      ? `[${v.map((item) => format(item as Value)).join(', ')}]`
      : `{${Array.from(v, ([key, item]) => `${JSON.stringify(key)}: ${format(item)}`).join(', ')}}`;
    parents.delete(v);
    return result;
  }
  if (typeof v==='object' && v && 'kind' in v && v.kind==='competition') return v.description;
  if (isTensor(v)) return `${formatShape(v.shape)} ${formatTensorRows(v)}`;
  if (isTable(v)) {
    const header = v.columns.slice(0, 8).join(' · ');
    const sample = v.rows.slice(0, 3).map(row => row.slice(0, 8).map(x => String(x ?? '—').slice(0, 48)).join(' · '));
    return [`table · ${v.rows.length} rows × ${v.columns.length} columns`, header, ...sample].join('\n');
  }
  if (isDataset(v)) return `${v.name} · ${v.features.length} rows × ${v.featureNames.length} features · ${v.classes.length ? v.classes.length + ' classes' : 'regression'}`;
  if (isSplit(v)) return `split(train ${v.train.features.length}${v.validation ? ' · validation ' + v.validation.features.length : ''} · test ${v.test.features.length})`;
  if (isNode(v)) return (v.layer ? layerName(v.layer) : 'Input') + ' → ' + formatShape(v.shape);
  if (isModel(v)) return modelDescription(v);
  if (isReport(v)) {
    const last = v.losses[v.losses.length - 1];
    const acc = v.accs[v.accs.length - 1];
    const validation = v.validationLosses?.at(-1);
    return `report[${v.epochs} epochs] loss ${formatNumber(last ?? NaN)}${Number.isFinite(acc) ? ` · acc ${formatPercent(acc)}` : ''}` +
      (validation !== undefined ? ' · val loss ' + formatNumber(validation) : '') +
      (v.earlyStopped ? ' · stopped early' : '');
  }
  if (isPrediction(v)) {
    const name = v.classNames?.[v.index];
    const label = name && name !== 'class ' + v.index && name !== String(v.index) ? ' · ' + name : '';
    return `prediction[class ${v.index}${label}] probs [${v.probs[0]?.map((p) => formatNumber(p)).join(', ') ?? ''}]`;
  }
  if (isShapeInfo(v)) return v.text;
  if (isLayerSpec(v)) return layerName(v);
  if (isLayerGroup(v)) return v.name + ' · ' + v.layers.length + ' layers' + (v.weightGroups.some(Boolean) ? ' · shared' : '');
  if (isOptimizer(v)) return `${OPTIMIZERS[v.name]}(lr=${v.lr})`;
  if (isLoss(v)) return v.name === 'custom' ? 'Custom loss' : LOSSES[v.name];
  if ('kind' in v && v.kind === 'formula') return 'Formula (' + v.code.join(' ') + ')';
  return String(v);
}

export function modelDescription(m: Model): string {
  const status =
    m.status === 'trained'
      ? 'trained'
      : m.status === 'compiled'
        ? 'compiled'
        : m.status === 'draft'
          ? 'not compiled'
          : 'empty';
  const layers = m.layers.map((l) => layerName(l)).join(' → ');
  return `model[${layers || 'no layers'} · ${status}]`;
}

export function layerName(l: LayerSpec): string {
  switch (l.type) {
    case 'merge': return l.op === 'concat' ? 'Concat(' + l.axis + ')' : l.op[0].toUpperCase() + l.op.slice(1);
    default: return advancedName(l);
    case 'linear':
      return `Dense(${l.units})`;
    case 'activation':
      return ACTIVATIONS[l.name];
    case 'batchnorm':
      return 'BatchNorm';
    case 'dense':
      return `Dense(${l.units}, ${l.activation})`;
    case 'dropout':
      return `Dropout(${l.rate})`;
    case 'flatten':
      return 'Flatten';
    case 'reshape':
      return `Reshape(${l.shape.join('×')})`;
  }
}

export function formatShape(shape: readonly number[]): string {
  return `[${shape.join(', ')}]`;
}

export function formatNumber(n: number): string {
  if (!Number.isFinite(n)) return String(n);
  if (Number.isInteger(n)) return String(n);
  if (Math.abs(n) < 0.001) return n.toExponential(2);
  return n.toFixed(4);
}

export function formatPercent(x: number): string {
  return `${(x * 100).toFixed(1)}%`;
}

function formatTensorRows(t: Tensor): string {
  if (!t.shape.length) return formatNumber(t.data[0]);
  if (t.shape.length === 1) {
    const values = Array.from(t.data.slice(0, 8), formatNumber);
    return '[' + values.join(', ') + (t.data.length > 8 ? ', …' : '') + ']';
  }
  const firstDim = t.shape[0] ?? 0;
  const rest = t.shape.slice(1);
  const restSize = rest.reduce((a, b) => a * b, 1);
  const rowsToShow = Math.min(firstDim, 3);
  const rows: string[] = [];
  for (let r = 0; r < rowsToShow; r++) {
    if (rest.length <= 1) {
      const vals: string[] = [];
      for (let i = 0; i < Math.min(restSize, 6); i++) {
        vals.push(formatNumber(Number(t.data[r * restSize + i])));
      }
      rows.push(restSize > 6 ? `[${vals.join(', ')}, …]` : `[${vals.join(', ')}]`);
    } else {
      rows.push(`<${rest.join('×')}>`);
    }
  }
  return firstDim > rowsToShow ? `[${rows.join(', ')}, …]` : `[${rows.join(', ')}]`;
}

/** Coerce any runtime value to a JS number, or throw a EidovelError. */
export function toNumber(v: Value, blockId?: string, what = 'value'): number {
  if (typeof v === 'number' && Number.isFinite(v)) return v;
  if (typeof v === 'boolean') return v ? 1 : 0;
  if (typeof v === 'string' && v.trim() !== '' && Number.isFinite(Number(v))) return Number(v);
  if (isTensor(v) && v.data.length === 1) return Number(v.data[0]);
  throw new EidovelError(`Expected a number for ${what}, got ${shortType(v)}`, { blockId });
}

export function toStringValue(v: Value): string {
  if (typeof v === 'string') return v;
  if (typeof v === 'number') return String(v);
  if (typeof v === 'boolean') return v ? 'true' : 'false';
  return describeValue(v);
}

export function toBoolean(v: Value): boolean {
  if (typeof v === 'boolean') return v;
  if (typeof v === 'number') return v !== 0 && !Number.isNaN(v);
  if (typeof v === 'string') return v.length > 0 && v !== 'false' && v !== '0';
  if (v === null || v === undefined) return false;
  if (Array.isArray(v)) return v.length > 0;
  if (isDictionary(v)) return v.size > 0;
  return true;
}

export function shortType(v: Value): string {
  if (v === null) return 'null';
  if (v === undefined) return 'undefined';
  if (typeof v === 'number') return 'number';
  if (typeof v === 'string') return 'string';
  if (typeof v === 'boolean') return 'boolean';
  if (Array.isArray(v)) return 'list';
  if (isDictionary(v)) return 'dictionary';
  if (typeof v==='object' && v && 'kind' in v && v.kind==='competition') return v.type;
  if (isTable(v)) return 'table';
  if (isTensor(v)) return `tensor ${formatShape(v.shape)}`;
  if (isDataset(v)) return 'dataset';
  if (isSplit(v)) return 'split';
  if (isNode(v)) return 'connection';
  if (isModel(v)) return 'model';
  if (isReport(v)) return 'report';
  if (isPrediction(v)) return 'prediction';
  if (isShapeInfo(v)) return 'shape';
  if (isLayerSpec(v)) return 'layer';
  if (isLayerGroup(v)) return 'component';
  if (isOptimizer(v)) return 'optimizer';
  if (isLoss(v)) return 'loss';
  return typeof v;
}
