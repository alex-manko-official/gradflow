/**
 * Intermediate representation: runtime values and helper types for Gradflow.
 * No TensorFlow imports here — this file is safe to use everywhere.
 */

export type Dtype = 'float32' | 'int32';

/** A dense n-dimensional tensor. Row-major, flat data. */
export interface Tensor {
  readonly kind: 'tensor';
  readonly dtype: Dtype;
  readonly shape: readonly number[];
  readonly data: Float32Array | Int32Array;
  /** Optional human labels carried over from a dataset (used by charts). */
  readonly featureNames?: readonly string[];
  readonly classNames?: readonly string[];
}

export interface Dataset {
  readonly kind: 'dataset';
  readonly id: string;
  readonly name: string;
  /** One entry per row, one numeric value per feature. */
  readonly features: number[][];
  /** Class names in index order. */
  readonly classes: string[];
  /** Integer class index per row (0..classes.length-1). */
  readonly labels: number[];
  readonly featureNames: string[];
}

export interface Split {
  readonly kind: 'split';
  readonly train: Dataset;
  readonly test: Dataset;
}

export type Activation = 'relu' | 'tanh' | 'sigmoid' | 'linear';
export type OptimizerName = 'sgd' | 'adam';
export type LossName = 'mse' | 'crossentropy';

export type LayerSpec =
  | { readonly type: 'dense'; readonly units: number; readonly activation: Activation }
  | { readonly type: 'dropout'; readonly rate: number }
  | { readonly type: 'flatten' }
  | { readonly type: 'reshape'; readonly shape: number[] };

export interface CompileSpec {
  readonly optimizer: OptimizerName;
  readonly lr: number;
  readonly loss: LossName;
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
  /** Created lazily when compiling. Kept external to core types to allow test fakes. */
  native?: unknown;
}

export interface Report {
  readonly kind: 'report';
  readonly losses: number[];
  readonly accs: number[];
  readonly epochs: number;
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

export type Value =
  | number
  | string
  | boolean
  | null
  | undefined
  | unknown[]
  | Tensor
  | Dataset
  | Split
  | Model
  | Report
  | Prediction
  | ShapeInfo
  | LayerSpec;

/**
 * Human-friendly error. `blockId` lets the UI highlight the offending block.
 */
export class GradflowError extends Error {
  readonly blockId?: string;
  readonly hint?: string;

  constructor(message: string, opts: { blockId?: string; hint?: string } = {}) {
    super(message);
    this.name = 'GradflowError';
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
export function isDataset(v: unknown): v is Dataset {
  return typeof v === 'object' && v !== null && (v as Dataset).kind === 'dataset';
}
export function isSplit(v: unknown): v is Split {
  return typeof v === 'object' && v !== null && (v as Split).kind === 'split';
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
    typeof (v as LayerSpec).type === 'string' &&
    !('kind' in (v as object))
  );
}

/** Short, readable representation of any runtime value (used by `show`, logger, tests). */
export function describeValue(v: Value): string {
  if (v === null) return 'null';
  if (v === undefined) return 'undefined';
  if (typeof v === 'number') return formatNumber(v);
  if (typeof v === 'string') return v;
  if (typeof v === 'boolean') return v ? 'true' : 'false';
  if (Array.isArray(v)) return `[${v.map((x) => describeValue(x as Value)).join(', ')}]`;
  if (isTensor(v)) return `${formatShape(v.shape)} ${formatTensorRows(v)}`;
  if (isDataset(v)) return `${v.name} · ${v.features.length} rows × ${v.featureNames.length} features · ${v.classes.length} classes`;
  if (isSplit(v)) return `split(train ${v.train.features.length} · test ${v.test.features.length})`;
  if (isModel(v)) return modelDescription(v);
  if (isReport(v)) {
    const last = v.losses[v.losses.length - 1];
    const acc = v.accs[v.accs.length - 1];
    return `report[${v.epochs} epochs] loss ${formatNumber(last ?? NaN)}${Number.isFinite(acc) ? ` · acc ${formatPercent(acc)}` : ''}`;
  }
  if (isPrediction(v)) {
    return `prediction[class ${v.index}] probs [${v.probs[0]?.map((p) => formatNumber(p)).join(', ') ?? ''}]`;
  }
  if (isShapeInfo(v)) return v.text;
  if (isLayerSpec(v)) return layerName(v);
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

/** Coerce any runtime value to a JS number, or throw a GradflowError. */
export function toNumber(v: Value, blockId?: string, what = 'value'): number {
  if (typeof v === 'number' && Number.isFinite(v)) return v;
  if (typeof v === 'boolean') return v ? 1 : 0;
  if (typeof v === 'string' && v.trim() !== '' && Number.isFinite(Number(v))) return Number(v);
  if (isTensor(v) && v.data.length === 1) return Number(v.data[0]);
  throw new GradflowError(`Expected a number for ${what}, got ${shortType(v)}`, { blockId });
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
  return true;
}

export function shortType(v: Value): string {
  if (v === null) return 'null';
  if (v === undefined) return 'undefined';
  if (typeof v === 'number') return 'number';
  if (typeof v === 'string') return 'string';
  if (typeof v === 'boolean') return 'boolean';
  if (Array.isArray(v)) return 'list';
  if (isTensor(v)) return `tensor ${formatShape(v.shape)}`;
  if (isDataset(v)) return 'dataset';
  if (isSplit(v)) return 'split';
  if (isModel(v)) return 'model';
  if (isReport(v)) return 'report';
  if (isPrediction(v)) return 'prediction';
  if (isShapeInfo(v)) return 'shape';
  if (isLayerSpec(v)) return 'layer';
  return typeof v;
}
