/**
 * Framework-free tensor helpers. All operations are pure and return new Tensor objects.
 * Training/model code lives in engine.ts and is the only place that touches TensorFlow.
 */
import { GradflowError, isTensor, type Dtype, type Tensor, type Value } from './ir';

/** One dense buffer may use up to 16 MiB. Check the shape before allocating. */
export const MAX_TENSOR_VALUES = 4_194_304;
export const MAX_TENSOR_RANK = 16;
// HWC inputs have a separate pixel budget. Keep the existing vector and per-axis caps.
export const MAX_IMAGE_PIXELS = 65_536;
export const MAX_IMAGE_VALUES = 3 * MAX_IMAGE_PIXELS;
export const imageShape = (shape:readonly number[]) => shape.length===3 &&
  [1,3].includes(shape[2]) && shape[0]*shape[1]<=MAX_IMAGE_PIXELS;

export function checkedSize(shape: readonly number[], blockId?: string): number {
  if (shape.length > MAX_TENSOR_RANK) {
    throw new GradflowError(`A tensor can have at most ${MAX_TENSOR_RANK} dimensions.`, { blockId });
  }
  let size = 1;
  for (const n of shape) {
    if (!Number.isSafeInteger(n) || n < 1) {
      throw new GradflowError(`Tensor dimensions must be positive whole numbers, got [${shape.join(', ')}].`, { blockId });
    }
    size *= n;
    if (size > MAX_TENSOR_VALUES) {
      throw new GradflowError('This tensor would exceed 4,194,304 values.', {
        blockId, hint: 'Use smaller dimensions or process one batch at a time.',
      });
    }
  }
  return size;
}

export function createTensor(
  data: ArrayLike<number>,
  shape: number[],
  dtype: Dtype = 'float32',
): Tensor {
  const size = checkedSize(shape);
  if (size !== data.length) {
    throw new GradflowError(
      `Cannot build a tensor of shape [${shape.join(', ')}] from ${data.length} numbers`,
      { hint: `Shape [${shape.join(', ')}] needs exactly ${size} values.` },
    );
  }
  const out = dtype === 'int32' ? new Int32Array(size) : new Float32Array(size);
  for (let i = 0; i < size; i++) {
    const n = Number(data[i]);
    out[i] = n;
    if (!Number.isFinite(out[i]) || (dtype === 'int32' && out[i] !== n)) {
      throw new GradflowError(`Tensor value ${n} cannot be stored as ${dtype}.`);
    }
  }
  return { kind: 'tensor', dtype, shape: shape.slice(), data: out };
}

export function createIntTensor(data: ArrayLike<number>, shape: number[]): Tensor {
  return createTensor(data, shape, 'int32');
}

export function scalar(n: number): Tensor {
  return createTensor([n], [1]);
}

export function shapeOf(t: Tensor): number[] {
  return t.shape.slice();
}

/** Turn a (possibly nested) JS list into a tensor. Numbers, booleans and numeric strings are accepted. */
export function fromNested(list: Value, dtype: Dtype = 'float32', blockId?: string): Tensor {
  if (!Array.isArray(list)) {
    throw new GradflowError(`A tensor needs a list of numbers, got ${typeof list}`, { blockId });
  }
  const ragged = () =>
    new GradflowError('A tensor list must be rectangular — every row needs the same length', { blockId });

  // Infer from the first branch, then validate every row while filling the
  // checked buffer. A recursive list cannot overflow the call stack.
  const shape: number[] = [];
  let first: unknown = list;
  while (Array.isArray(first)) {
    if (!first.length) throw new GradflowError('A tensor cannot contain an empty list.', { blockId });
    shape.push(first.length);
    checkedSize(shape, blockId);
    first = first[0];
  }
  const size = checkedSize(shape, blockId);
  const data = dtype === 'int32' ? new Int32Array(size) : new Float32Array(size);
  let pos = 0;
  const fill = (v: unknown, depth: number): void => {
    if (depth < shape.length) {
      if (!Array.isArray(v) || v.length !== shape[depth]) throw ragged();
      for (const item of v) fill(item, depth + 1);
      return;
    }
    if (Array.isArray(v)) throw ragged();
    const n = coerceNumber(v, blockId);
    data[pos] = n;
    if (!Number.isFinite(data[pos]) || (dtype === 'int32' && data[pos] !== n)) {
      throw new GradflowError(`Tensor value ${n} cannot be stored as ${dtype}.`, { blockId });
    }
    pos++;
  };
  fill(list, 0);
  return { kind: 'tensor', dtype, shape, data };
}

function coerceNumber(v: unknown, blockId?: string): number {
  if (typeof v === 'number' && Number.isFinite(v)) return v;
  if (typeof v === 'boolean') return v ? 1 : 0;
  if (typeof v === 'string' && v.trim() !== '' && Number.isFinite(Number(v))) return Number(v);
  if (typeof v === 'number') {
    throw new GradflowError('Tensor values must be finite numbers', { blockId });
  }
  throw new GradflowError(`Tensor values must be numbers, got ${v === null ? 'null' : typeof v}`, {
    blockId,
  });
}

export function toNested(t: Tensor, blockId?: string): unknown {
  // Nested JS arrays cost much more than the source typed array.
  let nodes = 0;
  let width = 1;
  for (const dim of t.shape) {
    width *= dim;
    nodes += width;
    if (nodes > 524_288) {
      throw new GradflowError('Too many values or rows for a nested list.', { blockId, hint: 'Slice the tensor first.' });
    }
  }
  return nest(t.data, t.shape, 0, 0);
}

function nest(data: ArrayLike<number>, shape: readonly number[], dim: number, offset: number): unknown {
  if (dim === shape.length) return Number(data[offset]);
  const len = shape[dim];
  const inner = shape.slice(dim + 1).reduce((a, b) => a * b, 1);
  const out: unknown[] = [];
  for (let i = 0; i < len; i++) out.push(nest(data, shape, dim + 1, offset + i * inner));
  return out;
}

/** Row count (first dimension). Scalars have 0 rows. */
export function numRows(t: Tensor): number {
  return t.shape[0] ?? 0;
}

/** Size of one row. */
export function numCols(t: Tensor): number {
  return t.shape.slice(1).reduce((a, b) => a * b, 1);
}

/** For a 2-D tensor return the i-th row as a number[]. */
export function row2D(t: Tensor, i: number): number[] {
  if (t.shape.length !== 2) {
    throw new GradflowError(`Expected a 2-D tensor, got ${t.shape.length}-D [${t.shape.join(', ')}]`);
  }
  const cols = t.shape[1];
  return Array.from(t.data.slice(i * cols, i * cols + cols), Number);
}

export function column2D(t: Tensor, col: number): number[] {
  if (t.shape.length !== 2) {
    throw new GradflowError(`Expected a 2-D tensor, got ${t.shape.length}-D [${t.shape.join(', ')}]`);
  }
  const [rows, cols] = t.shape;
  const out: number[] = [];
  for (let r = 0; r < rows; r++) out.push(Number(t.data[r * cols + col]));
  return out;
}

export function sliceRows(t: Tensor, start: number, end: number, blockId?: string): Tensor {
  const n = numRows(t);
  const a = clamp(Math.trunc(start), 0, n);
  const b = clamp(Math.trunc(end), 0, n);
  if (t.shape.length === 0 || a >= b) {
    throw new GradflowError(
      `Row slice [${start}..${end}] is empty or out of range for a tensor with ${n} rows`,
      { blockId, hint: `Use rows 0 to ${n}.` },
    );
  }
  const cols = numCols(t);
  const out = t.data.slice(a * cols, b * cols);
  const sliced = createTensor(out, [b - a, ...t.shape.slice(1)], t.dtype);
  return {
    ...sliced,
    ...(t.lossMask && { lossMask: t.lossMask.slice(a * cols, b * cols) }),
    ...(t.featureNames ? { featureNames: t.featureNames } : {}),
    ...(t.classNames ? { classNames: t.classNames } : {}),
  };
}

export function concatRows(tensors: Tensor[], blockId?: string): Tensor {
  if (tensors.length === 0) throw new GradflowError('Nothing to stack', { blockId });
  const shape = tensors[0].shape;
  for (const t of tensors) {
    if (t.shape.length !== shape.length || t.shape.slice(1).some((d, i) => d !== shape[i + 1])) {
      throw new GradflowError('Only tensors with the same row size can be stacked', {
        blockId,
        hint: `Got [${shape.join(', ')}] and [${t.shape.join(', ')}].`,
      });
    }
  }
  const totalRows = tensors.reduce((a, t) => a + numRows(t), 0);
  const cols = numCols(tensors[0]);
  const data = new Float32Array(checkedSize([totalRows, cols], blockId));
  const lossMask = tensors.some(t => !!t.lossMask) ? new Uint8Array(data.length).fill(1) : undefined;
  let offset = 0;
  for (const t of tensors) {
    data.set(t.data, offset);
    if (t.lossMask) lossMask!.set(t.lossMask, offset);
    offset += t.data.length;
  }
  const joined = createTensor(data, [totalRows, ...shape.slice(1)]);
  return lossMask ? { ...joined, lossMask } : joined;
}

export function transpose2D(t: Tensor, blockId?: string): Tensor {
  if (t.shape.length !== 2) {
    throw new GradflowError(`transpose needs a 2-D tensor, got [${t.shape.join(', ')}]`, { blockId });
  }
  const [r, c] = t.shape;
  const data = t.dtype === 'int32' ? new Int32Array(r * c) : new Float32Array(r * c);
  for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) data[j * r + i] = t.data[i * c + j];
  return createTensor(data, [c, r], t.dtype);
}

/** Per-column z-score normalisation. 2-D tensors only; constant columns become 0. */
export function normalise2D(t: Tensor, blockId?: string): Tensor {
  if (t.shape.length !== 2) {
    throw new GradflowError(
      `normalise expects a dataset tensor [rows, features], got [${t.shape.join(', ')}]`,
      { blockId },
    );
  }
  const [rows, cols] = t.shape;
  const data = new Float32Array(t.data.length);
  for (let c = 0; c < cols; c++) {
    let mean = 0;
    for (let r = 0; r < rows; r++) mean += Number(t.data[r * cols + c]);
    mean /= rows;
    let variance = 0;
    for (let r = 0; r < rows; r++) {
      const d = Number(t.data[r * cols + c]) - mean;
      variance += d * d;
    }
    const std = Math.sqrt(variance / rows) || 1;
    for (let r = 0; r < rows; r++) {
      data[r * cols + c] = (Number(t.data[r * cols + c]) - mean) / std;
    }
  }
  return createTensor(data, [rows, cols]);
}

export function addNoise(t: Tensor, amount: number, seed = Math.random): Tensor {
  const data = new Float32Array(t.data.length);
  for (let i = 0; i < t.data.length; i++) {
    data[i] = Number(t.data[i]) + (seed() * 2 - 1) * amount;
  }
  return createTensor(data, t.shape.slice(), t.dtype);
}

export function argmaxRow(t: Tensor, row: number): number {
  const cols = t.shape[1] ?? 0;
  let best = 0;
  let bestVal = -Infinity;
  for (let c = 0; c < cols; c++) {
    const v = Number(t.data[row * cols + c]);
    if (v > bestVal) {
      bestVal = v;
      best = c;
    }
  }
  return best;
}

export function rowCount(shape: readonly number[]): number {
  return shape[0] ?? 0;
}

export function product(shape: readonly number[]): number {
  return shape.reduce((a, b) => a * b, 1);
}

export function equalsShape(a: readonly number[], b: readonly number[]): boolean {
  return a.length === b.length && a.every((d, i) => d === b[i]);
}

export function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

/** Shape text for the language's `shape` reporter: tensor → "[150, 4]", number → "scalar". */
export function shapeText(v: Value): string {
  if (isTensor(v)) return `[${v.shape.join(', ')}]`;
  if (typeof v === 'number' || typeof v === 'boolean') return 'scalar';
  if (typeof v === 'string') return 'text';
  if (Array.isArray(v)) {
    const inner = v[0];
    if (Array.isArray(inner)) return `list × ${v.length} rows × ${inner.length}`;
    return `list × ${v.length}`;
  }
  return '';
}
