/** Row-major CPU tensors and their sample-wise equivalents on graph nodes. */
import type { AstBlock } from './interpreter';
import { inferLayer } from './graph';
import {
  GradflowError, formatShape, isNode, isShapeInfo, isTensor, shortType, toNumber,
  type Dtype, type GraphNode, type LayerSpec, type Tensor, type Value,
} from './ir';
import {
  MAX_TENSOR_RANK, checkedSize, clamp, createTensor, equalsShape, product, toNested,
} from './tensor';

const PREFIX = 'gradflow_tensor_';
const reductions = ['sum', 'mean', 'min', 'max', 'argmax', 'std'];
const operations = new Set([
  'zeros', 'ones', 'random', 'arange', 'binary', 'dot', 'matmul', 'reshape',
  'flatten', 'squeeze', 'unsqueeze', 'transpose', 'select', 'get', 'slice',
  'concat', 'stack', 'dimensions', 'to_list', ...reductions,
].map(op => PREFIX + op));

export function isTensorOp(type: string): boolean {
  return operations.has(type);
}

type Input = (name: string, fallback?: Value) => Value;
type Shape = readonly number[];
type Buffer = Tensor['data'];

function error(message: string, hint?: string): never {
  throw new GradflowError(message, { hint });
}

function tensor(value: Value, name: string): Tensor {
  if (!isTensor(value)) {
    return error(`Expected a tensor for ${name}, got ${shortType(value)}.`, 'Try “tensor from list” or a tensor variable.');
  }
  return value;
}

function integer(value: Value, name: string): number {
  const n = toNumber(value, undefined, name);
  if (!Number.isSafeInteger(n)) error(`Use a whole number for ${name}, got ${n}.`);
  return n;
}

/** All axes and coordinates are zero-based, with negative offsets from the end. */
function position(value: Value, size: number, name: string): number {
  const n = integer(value, name);
  if (n < -size || n >= size) {
    error(`${name} ${n} is out of range.`, `Use 0 through ${size - 1}, or −1 for the last position.`);
  }
  return n < 0 ? n + size : n;
}

function all(value: Value): boolean {
  return typeof value === 'string' && value.trim().toLowerCase() === 'all';
}

/** Accept an editable shape such as "2, 3", a list, or the existing shape reporter. */
function integers(value: Value, name: string): number[] {
  let parts: unknown[];
  if (isShapeInfo(value)) value = value.text;
  if (typeof value === 'string') {
    const raw = value.trim().replace(/^\[(.*)\]$/, '$1').trim();
    if (!raw || raw.length > 256 || !/^[+-]?\d+(?:(?:\s*[,x×]\s*|\s+)[+-]?\d+)*$/.test(raw)) {
      error(`Invalid ${name} "${value}".`, 'Enter whole numbers separated by commas or connect a list.');
    }
    parts = raw.split(/[\s,x×]+/);
  } else if (Array.isArray(value)) parts = value;
  else parts = [value];
  if (!parts.length || parts.length > MAX_TENSOR_RANK) {
    error(`Provide between 1 and ${MAX_TENSOR_RANK} values for ${name}.`);
  }
  return parts.map(n => integer(n as Value, name));
}

function allocate(shape: Shape, dtype: Dtype = 'float32'): Buffer {
  const size = checkedSize(shape);
  return dtype === 'int32' ? new Int32Array(size) : new Float32Array(size);
}

/** Arithmetic is accumulated in JS doubles. Validate after narrowing to float32. */
function result(shape: number[], data: Buffer): Tensor | number {
  if (data instanceof Float32Array) {
    for (let i = 0; i < data.length; i++) {
      if (!Number.isFinite(data[i])) error('The result is outside the range of finite float32 values.');
    }
  }
  if (!shape.length) return data[0];
  return { kind: 'tensor', shape, data, dtype: data instanceof Int32Array ? 'int32' : 'float32' };
}

function range(input: Input): Tensor {
  const start = toNumber(input('START', 0), undefined, 'start');
  const end = toNumber(input('END', 6), undefined, 'end');
  const step = toNumber(input('STEP', 1), undefined, 'step');
  if (step === 0) error('Arange step cannot be zero.');
  const length = (end - start) / step;
  if (length <= 0) error('This range is empty.', 'Use a negative step to count down. The end is excluded.');
  // Avoid adding an extra item for 0.1 → 0.4 by 0.1 due to roundoff.
  const rounded = Math.round(length);
  const count = rounded > 0 && Math.abs(rounded - length) <= Number.EPSILON * 4 * length
    ? rounded : Math.ceil(length);
  const data = allocate([count]);
  for (let i = 0; i < count; i++) data[i] = start + i * step;
  return result([count], data) as Tensor;
}

function reshapeDimensions(length: number, shape: number[]): number[] {
  const inferred = shape.indexOf(-1);
  if (inferred !== -1) {
    shape[inferred] = 1;
    if (shape.includes(-1)) error('Only one reshape dimension may be inferred with −1.');
    const known = checkedSize(shape);
    if (length % known) error(`Cannot split ${length} values evenly into groups of ${known}.`);
    shape[inferred] = length / known;
  }
  const size = checkedSize(shape);
  if (size !== length) {
    error(`Shape ${formatShape(shape)} needs ${size} values, but the tensor has ${length}.`, 'Use −1 to infer one dimension.');
  }
  return shape;
}

function reshape(t: Tensor, shape: number[]): Tensor | number {
  reshapeDimensions(t.data.length, shape);
  if (!shape.length) return t.data[0];
  // Reshaping is a view. No operation mutates the buffer of an existing tensor.
  return { kind: 'tensor', dtype: t.dtype, data: t.data, shape };
}

function strides(shape: Shape, rank = shape.length): number[] {
  const steps = Array<number>(rank).fill(0);
  let stride = 1;
  for (let d = shape.length - 1; d >= 0; d--) {
    // A broadcast dimension always reads the same element.
    if (shape[d] !== 1) steps[d + rank - shape.length] = stride;
    stride *= shape[d];
  }
  return steps;
}

/** Increment a row-major coordinate and update both source offsets in place. */
function traverse(shape: Shape, a: Shape, b: Shape, write: (i: number, left: number, right: number) => void): void {
  const length = checkedSize(shape);
  const coordinate = Array<number>(shape.length).fill(0);
  let left = 0, right = 0;
  for (let i = 0; i < length; i++) {
    write(i, left, right);
    for (let axis = shape.length - 1; axis >= 0; axis--) {
      left += a[axis];
      right += b[axis];
      if (++coordinate[axis] < shape[axis]) break;
      coordinate[axis] = 0;
      left -= shape[axis] * a[axis];
      right -= shape[axis] * b[axis];
    }
  }
}

function transpose(t: Tensor, a: number, b: number): Tensor {
  const shape = t.shape.slice();
  const steps = strides(shape);
  [shape[a], shape[b]] = [shape[b], shape[a]];
  [steps[a], steps[b]] = [steps[b], steps[a]];
  const data = allocate(shape, t.dtype);
  traverse(shape, steps, steps, (i, j) => { data[i] = t.data[j]; });
  return result(shape, data) as Tensor;
}

function broadcast(a: Shape, b: Shape): number[] {
  const rank = Math.max(a.length, b.length);
  const shape = new Array<number>(rank);
  for (let k = 1; k <= rank; k++) {
    const x = a.at(-k) ?? 1;
    const y = b.at(-k) ?? 1;
    if (x !== y && x !== 1 && y !== 1) {
      error(`Cannot broadcast ${formatShape(a)} with ${formatShape(b)}.`,
        'Compare dimensions from the right. Each pair must match or include a 1.');
    }
    shape[rank - k] = Math.max(x, y);
  }
  return shape;
}

const binaryOps = {
  add: ['+', (a: number, b: number) => a + b],
  sub: ['-', (a: number, b: number) => a - b],
  mul: ['*', (a: number, b: number) => a * b],
  div: ['/', (a: number, b: number) => b === 0 ? error('Division by zero in tensor operation.') : a / b],
  pow: ['**', (a: number, b: number) => a ** b],
} as const;

function operator(block: AstBlock) {
  const key = String(block.fields?.OP ?? 'add');
  if (!Object.hasOwn(binaryOps, key)) error(`Unknown tensor operator "${key}".`);
  return binaryOps[key as keyof typeof binaryOps];
}

function elementwise(block: AstBlock, left: Value, right: Value): Tensor | number {
  const operand = (value: Value, name: string) =>
    typeof value === 'number' ? createTensor([value], []) : tensor(value, name);
  const a = operand(left, 'A'), b = operand(right, 'B');
  const shape = broadcast(a.shape, b.shape);
  const data = allocate(shape);
  const [, apply] = operator(block);
  traverse(shape, strides(a.shape, shape.length), strides(b.shape, shape.length), (i, j, k) => {
    data[i] = apply(a.data[j], b.data[k]);
  });
  return result(shape, data);
}

/** PyTorch-style matmul promotes vectors, broadcasts batch axes and drops the promoted axes. */
function matmul(a: Tensor, b: Tensor, dot: boolean): Tensor | number {
  const left = a.shape, right = b.shape;
  const leftVector = left.length === 1, rightVector = right.length === 1;
  if (dot && (!leftVector || !rightVector)) {
    error('Dot needs two vectors.', 'Use matmul for matrices, or flatten both tensors first.');
  }
  const rows = left.at(-2) ?? 1, cols = rightVector ? 1 : right.at(-1)!;
  const inner = left.at(-1)!;
  if (inner !== right.at(rightVector ? -1 : -2)) {
    error(`Cannot multiply ${formatShape(left)} by ${formatShape(right)}.`,
      dot ? 'Both vectors must have equal length.' : 'The inner dimensions must match.');
  }
  const leftBatch = left.slice(0, -2), rightBatch = right.slice(0, -2);
  const batch = broadcast(leftBatch, rightBatch);
  const shape = [...batch, ...leftVector ? [] : [rows], ...rightVector ? [] : [cols]];
  if (checkedSize(shape) * inner > 100_000_000) {
    error('This matrix product is too large for one block.', 'Use a smaller batch or fewer rows and columns.');
  }
  const output = allocate(shape);
  let pos = 0;
  traverse(batch, strides(leftBatch, batch.length), strides(rightBatch, batch.length), (_, x, y) => {
    const baseA = x * rows * inner, baseB = y * inner * cols;
    for (let i = 0; i < rows; i++) {
      for (let j = 0; j < cols; j++) {
        let sum = 0;
        for (let k = 0; k < inner; k++) {
          sum += a.data[baseA + i * inner + k] * b.data[baseB + k * cols + j];
        }
        output[pos++] = sum;
      }
    }
  });
  return result(shape, output);
}

/** Reduce independent strided lines. A global reduction walks one flattened line. */
function reduce(t: Tensor, op: string, axis?: number): Tensor | number {
  const shape = axis === undefined ? [] : t.shape.filter((_, i) => i !== axis);
  const width = axis === undefined ? t.data.length : t.shape[axis];
  const stride = axis === undefined ? 1 : product(t.shape.slice(axis + 1));
  const dtype = op === 'argmax' ? 'int32' : op === 'min' || op === 'max' ? t.dtype : 'float32';
  const data = allocate(shape, dtype);
  for (let i = 0; i < data.length; i++) {
    const start = Math.floor(i / stride) * stride * width + i % stride;
    let value = 0;
    if (op === 'std') {
      // Welford's algorithm avoids catastrophic cancellation on nearly constant data.
      let mean = 0, m2 = 0;
      for (let k = 0; k < width; k++) {
        const x = t.data[start + k * stride];
        const diff = x - mean;
        mean += diff / (k + 1);
        m2 += diff * (x - mean);
      }
      value = Math.sqrt(Math.max(0, m2 / width));
    } else if (op === 'sum' || op === 'mean') {
      let correction = 0;
      for (let k = 0; k < width; k++) {
        const x = t.data[start + k * stride];
        const next = value + x;
        correction += Math.abs(value) >= Math.abs(x) ? (value - next) + x : (x - next) + value;
        value = next;
      }
      value = (value + correction) / (op === 'mean' ? width : 1);
    } else {
      let best = t.data[start], index = 0;
      for (let k = 1; k < width; k++) {
        const x = t.data[start + k * stride];
        if (op === 'min' ? x < best : x > best) {
          best = x;
          index = k;
        }
      }
      value = op === 'argmax' ? index : best;
    }
    data[i] = value;
  }
  return result(shape, data);
}

function itemOffset(shape: Shape, indices: number[]): number {
  if (indices.length !== shape.length) {
    error(`Shape ${formatShape(shape)} needs ${shape.length} indices, got ${indices.length}.`,
      'Provide one position for each axis or use select to take one row.');
  }
  let offset = 0;
  for (const [axis, n] of indices.entries()) {
    offset = offset * shape[axis] + position(n, shape[axis], `Index on axis ${axis}`);
  }
  return offset;
}

function sliceRange(length: number, axis: number, input: Input) {
  const endpoint = (n: number) => clamp(n < 0 ? n + length : n, 0, length);
  const start = endpoint(integer(input('START', 0), 'slice start'));
  const end = endpoint(integer(input('END', length), 'slice end'));
  const step = integer(input('STEP', 1), 'slice step');
  if (step < 1) error('Slice step must be a positive whole number.');
  if (end <= start) error(`This slice of axis ${axis} is empty.`, `Try 0 to ${length}. The end is excluded.`);
  return { start, size: Math.ceil((end - start) / step), step };
}

/** Select drops the indexed axis. Slicing keeps it, including for a single item. */
function take(t: Tensor, axis: number, input: Input, select: boolean): Tensor | number {
  const length = t.shape[axis];
  const shape = t.shape.slice();
  const steps = strides(t.shape);
  let start: number;
  if (select) {
    start = position(input('INDEX', 0), length, 'Index');
    shape.splice(axis, 1);
    steps.splice(axis, 1);
  } else {
    const range = sliceRange(length, axis, input);
    start = range.start;
    shape[axis] = range.size;
    steps[axis] *= range.step;
  }
  const base = start * product(t.shape.slice(axis + 1));
  const data = allocate(shape, t.dtype);
  traverse(shape, steps, steps, (i, offset) => { data[i] = t.data[base + offset]; });
  return result(shape, data);
}

function join(a: Tensor, b: Tensor, axis: number, stack: boolean): Tensor {
  const shape = a.shape.slice();
  if (stack) {
    if (!equalsShape(shape, b.shape)) {
      error(`Stack needs equal shapes, got ${formatShape(shape)} and ${formatShape(b.shape)}.`);
    }
    shape.splice(axis, 0, 2);
  } else {
    if (shape.length !== b.shape.length || shape.some((n, d) => d !== axis && n !== b.shape[d])) {
      error(`Cannot concatenate ${formatShape(shape)} and ${formatShape(b.shape)} on axis ${axis}.`,
        'All other dimensions must match.');
    }
    shape[axis] += b.shape[axis];
  }
  const data = allocate(shape, a.dtype === b.dtype ? a.dtype : 'float32');
  const repeats = product(shape.slice(0, axis));
  const sizeA = a.data.length / repeats, sizeB = b.data.length / repeats;
  let pos = 0;
  for (let i = 0; i < repeats; i++) {
    for (let j = 0; j < sizeA; j++) data[pos++] = a.data[i * sizeA + j];
    for (let j = 0; j < sizeB; j++) data[pos++] = b.data[i * sizeB + j];
  }
  return result(shape, data) as Tensor;
}

/** Graph operands stay symbolic. Use the same validated layer specs as Apply,
 * so training, shared branches, model files and inspection share one backend. */
function graphOperation(block: AstBlock, op: string, input: Input, a: Value, b?: Value): GraphNode | number[] {
  const apply = (layer: LayerSpec, ...parents: GraphNode[]): GraphNode => {
    const { shape } = inferLayer(layer, parents.map(p => p.shape), block.id);
    checkedSize(shape, block.id);
    return { kind: 'node', parents, layer, shape, blockId: block.id };
  };
  if (op === 'binary') {
    const key = String(block.fields?.OP ?? 'add');
    const ops = { add: 'add', sub: 'subtract', mul: 'multiply', div: 'divide' } as const;
    if (!Object.hasOwn(ops, key)) {
      return error('Graph arithmetic supports +, −, × and ÷.', 'For a square, multiply a node by itself.');
    }
    const code = key as keyof typeof ops;
    if (isNode(a) && isNode(b)) return apply({ type: 'op_binary', op: ops[code] }, a, b);
    if ((isNode(a) && typeof b === 'number') || (isNode(b) && typeof a === 'number')) {
      const scalar = (typeof a === 'number' ? a : b) as number;
      const x = (isNode(a) ? a : b) as GraphNode;
      if (!Number.isFinite(Math.fround(scalar))) return error('Use a finite number for graph arithmetic.');
      if (code === 'div' && b === 0) return error('Division by zero in tensor operation.');
      if (code === 'mul') return apply({ type: 'op_scale', factor: scalar }, x);
      return apply({ type: 'formula_activation', formula: isNode(a) ? ['x', scalar, code] : [scalar, 'x', code] }, x);
    }
  }
  if (!isNode(a) || (b !== undefined && !isNode(b))) {
    return error('Cannot mix a graph node and a data tensor.', 'Use another Input or a Parameter for the second branch.');
  }
  const rank = a.shape.length;
  const axis = (length = rank) => position(input('AXIS', 0), length, 'Axis');
  if (isNode(b)) {
    if (op === 'concat') return apply({ type: 'merge', op, axis: axis() }, a, b);
    if (op === 'stack') return apply({ type: 'op_stack', axis: axis(rank + 1) }, a, b);
    if (op === 'dot' && (rank !== 1 || b.shape.length !== 1)) return error('Dot needs two vectors.');
    return apply({ type: 'op_matmul' }, a, b);
  }
  switch (op) {
    case 'dimensions': return a.shape.slice();
    case 'reshape': {
      const shape = reshapeDimensions(checkedSize(a.shape), integers(input('SHAPE'), 'shape'));
      return apply({ type: 'reshape', shape }, a);
    }
    case 'flatten': return apply({ type: 'flatten' }, a);
    case 'transpose': {
      const i = axis(), j = position(input('OTHER', 1), rank, 'Axis');
      const order = a.shape.map((_, n) => n === i ? j : n === j ? i : n);
      return apply({ type: 'op_permute', order }, a);
    }
    case 'unsqueeze': return apply({ type: 'op_expand', axis: axis(rank + 1) }, a);
    case 'squeeze': {
      const dim = input('AXIS', 'all');
      const selected = all(dim) ? undefined : position(dim, rank, 'Axis');
      const shape = a.shape.filter((n, d) => n !== 1 || (selected !== undefined && selected !== d));
      return apply({ type: 'reshape', shape: shape.length ? shape : [1] }, a);
    }
    case 'get': {
      const start = itemOffset(a.shape, integers(input('INDICES'), 'indices'));
      return apply({ type: 'op_slice', axis: 0, start, size: 1 }, rank === 1 ? a : apply({ type: 'flatten' }, a));
    }
    case 'select': {
      const dim = axis();
      const start = position(input('INDEX', 0), a.shape[dim], 'Index');
      const slice = apply({ type: 'op_slice', axis: dim, start, size: 1 }, a);
      return rank === 1 ? slice : apply({ type: 'op_squeeze', axis: dim }, slice);
    }
    case 'slice': {
      const dim = axis();
      const { start, size, step } = sliceRange(a.shape[dim], dim, input);
      if (step !== 1) return error('Use step 1 on graph nodes.', 'For nonconsecutive indices use Gather from Graph math.');
      return apply({ type: 'op_slice', axis: dim, start, size }, a);
    }
    case 'sum': case 'mean': case 'min': case 'max': {
      const dim = input('AXIS', 'all');
      const x = all(dim) && rank > 1 ? apply({ type: 'flatten' }, a) : a;
      return apply({ type: 'op_reduce', op, axis: all(dim) ? 0 : position(dim, rank, 'Axis'), keep: false }, x);
    }
    default: return error(op + ' expects a data tensor.', 'Use this block on samples or predictions outside the network.');
  }
}

function evaluate(block: AstBlock, input: Input): Value {
  const op = block.type.slice(PREFIX.length);
  const axis = (rank: number, name = 'AXIS', fallback = 0) => position(input(name, fallback), rank, 'Axis');
  const optionalAxis = (rank: number) => {
    const value = input('AXIS', 'all');
    return all(value) ? undefined : position(value, rank, 'Axis');
  };
  switch (op) {
    case 'zeros':
    case 'ones':
    case 'random': {
      const shape = integers(input('SHAPE'), 'shape');
      const data = allocate(shape);
      if (op === 'ones') data.fill(1);
      if (op === 'random') {
        // Exactly 24 random mantissa bits keep the float32 upper bound exclusive.
        for (let i = 0; i < data.length; i++) data[i] = Math.floor(Math.random() * 2 ** 24) / 2 ** 24;
      }
      return result(shape, data);
    }
    case 'arange': return range(input);
    case 'binary':
    case 'matmul':
    case 'dot':
    case 'concat':
    case 'stack': {
      const left = input('A'), right = input('B');
      if (isNode(left) || isNode(right)) return graphOperation(block, op, input, left, right);
      if (op === 'binary') return elementwise(block, left, right);
      const a = tensor(left, 'A'), b = tensor(right, 'B');
      if (op === 'matmul' || op === 'dot') return matmul(a, b, op === 'dot');
      return join(a, b, axis(a.shape.length + Number(op === 'stack')), op === 'stack');
    }
  }

  const value = input('TENSOR');
  if (isNode(value)) return graphOperation(block, op, input, value);
  const t = op === 'unsqueeze' && typeof value === 'number' ? createTensor([value], []) : tensor(value, 'input');
  const rank = t.shape.length;
  switch (op) {
    case 'dimensions': return t.shape.slice();
    case 'to_list': return toNested(t) as Value;
    case 'reshape': return reshape(t, integers(input('SHAPE'), 'shape'));
    case 'flatten': return reshape(t, [t.data.length]);
    case 'transpose': return transpose(t, axis(rank), axis(rank, 'OTHER', 1));
    case 'unsqueeze': {
      const shape = t.shape.slice();
      shape.splice(axis(rank + 1), 0, 1);
      return reshape(t, shape);
    }
    case 'squeeze': {
      const dim = optionalAxis(rank);
      return reshape(t, t.shape.filter((size, d) => size !== 1 || (dim !== undefined && dim !== d)));
    }
    case 'get': return t.data[itemOffset(t.shape, integers(input('INDICES'), 'indices'))];
    case 'select':
    case 'slice': return take(t, axis(rank), input, op === 'select');
    default:
      if (reductions.includes(op)) return reduce(t, op, optionalAxis(rank));
      return error(`Unknown tensor operation "${op}".`);
  }
}

export function evalTensorOp(block: AstBlock, input: Input): Value {
  try {
    return evaluate(block, input);
  } catch (e) {
    if (e instanceof GradflowError && !e.blockId) {
      throw new GradflowError(e.message, { blockId: block.id, hint: e.hint });
    }
    throw e;
  }
}

/** Mirror the same axes, slice endpoints, and population std in the PyTorch panel. */
export function tensorPython(block: AstBlock, expr: (b: AstBlock | null) => string): string | undefined {
  if (!isTensorOp(block.type)) return undefined;
  const op = block.type.slice(PREFIX.length);
  const child = (key: string) => {
    const input = block.inputs?.[key];
    if (!input) return null;
    if (Array.isArray(input)) return input[0] ?? null;
    if ('type' in input) return input as AstBlock;
    return (input.block ?? input.shadow ?? null) as AstBlock | null;
  };
  const arg = (key: string, fallback = 'None') => {
    const node = child(key);
    return node ? expr(node) : fallback;
  };
  const dims = (key: string) => {
    const node = child(key);
    if (node?.type === 'text') {
      try { return `[${integers(String(node.fields?.TEXT ?? ''), key).join(', ')}]`; }
      catch { /* Let an incomplete editable shape remain visible in the preview. */ }
    }
    if (node?.type === 'math_number') return `[${expr(node)}]`;
    return arg(key);
  };
  const dim = (key: string, fallback: string) => {
    const node = child(key);
    if (node?.type === 'text') {
      const raw = String(node.fields?.TEXT ?? '').trim();
      if (all(raw)) return '';
      if (/^[+-]?\d+$/.test(raw)) return String(Number(raw));
    }
    return arg(key, fallback);
  };
  const axis = dim('AXIS', reductions.includes(op) || op === 'squeeze' ? '' : '0');
  const x = arg('TENSOR');
  const a = arg('A'), b = arg('B');
  switch (op) {
    case 'zeros':
    case 'ones':
    case 'random': return `torch.${op === 'random' ? 'rand' : op}(${dims('SHAPE')})`;
    case 'arange': return `torch.arange(${arg('START', '0')}, ${arg('END', '6')}, ${arg('STEP', '1')}, dtype=torch.float32)`;
    case 'binary': return `(${a} ${operator(block)[0]} ${b})`;
    case 'dot': return `torch.dot(${a}, ${b}).item()`;
    case 'matmul': return `torch.matmul(${a}, ${b})`;
    case 'reshape': return `torch.reshape(${x}, ${dims('SHAPE')})`;
    case 'flatten': return `torch.flatten(${x})`;
    case 'squeeze': return `torch.squeeze(${x}${axis ? ', dim=' + axis : ''})`;
    case 'unsqueeze': return `torch.unsqueeze(torch.as_tensor(${x}), dim=${axis})`;
    case 'transpose': return `torch.transpose(${x}, ${axis}, ${dim('OTHER', '1')})`;
    case 'concat':
    case 'stack': return `torch.${op === 'concat' ? 'cat' : op}((${a}, ${b}), dim=${axis})`;
    case 'dimensions': return `list(${x}.shape)`;
    case 'to_list': return `${x}.tolist()`;
    case 'get': return `${x}[tuple(${dims('INDICES')})].item()`;
    case 'select': return `torch.select(${x}, dim=${axis}, index=${arg('INDEX', '0')})`;
    case 'slice': {
      const step = arg('STEP', '1');
      const span = `${arg('START', '0')}:${arg('END', '')}${step === '1' ? '' : ':' + step}`;
      const n = Number(axis);
      if (Number.isInteger(n) && Math.abs(n) <= MAX_TENSOR_RANK) {
        return n >= 0 ? `${x}[${':, '.repeat(n)}${span}]` : `${x}[..., ${span}${', :'.repeat(-n - 1)}]`;
      }
      return `${x}.movedim(${axis}, 0)[${span}].movedim(0, ${axis})`;
    }
    default: {
      const fn = op === 'min' || op === 'max' ? 'a' + op : op;
      const source = op === 'std' || op === 'mean' ? `${x}.float()` : x;
      const args = [source];
      if (axis) args.push('dim=' + axis);
      if (op === 'std') args.push('correction=0');
      return `torch.${fn}(${args.join(', ')})${axis ? '' : '.item()'}`;
    }
  }
}
