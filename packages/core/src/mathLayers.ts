/** Differentiable graph operations. Shapes and axes in the editor always exclude batch. */
import * as tf from '@tensorflow/tfjs-core';
import * as tfl from '@tensorflow/tfjs-layers';
import { GradflowError, isShapeInfo, toNumber, type Value } from './ir';
import { checkedSize } from './tensor';
import { transforms, type Transform, transformLabels, isTransform, isTransformType, readTransform, validateTransform, applyTransform, transformLayout } from './transformations';
import type { AstBlock } from './interpreter';

const initializers = ['xavier', 'he', 'zeros', 'ones', 'constant', 'uniform', 'normal'] as const;
const arithmetic = ['add', 'subtract', 'multiply', 'divide'] as const;
const reductions = ['mean', 'sum', 'min', 'max'] as const;

export type MathLayer = Transform
  | { type: 'op_parameter'; name: string; shape: string; init: typeof initializers[number];
      value: number; seed: number; trainable: boolean }
  | { type: 'op_binary'; op: typeof arithmetic[number] }
  | { type: 'op_matmul' | 'op_where' | 'op_stop' }
  | { type: 'op_scale'; factor: number }
  | { type: 'op_permute'; order: number[] }
  | { type: 'op_broadcast'; shape: string }
  | { type: 'op_reduce'; op: typeof reductions[number]; axis: number; keep: boolean }
  | { type: 'op_slice'; axis: number; start: number; size: number }
  | { type: 'op_gather' | 'op_stack' | 'op_softmax' | 'op_expand' | 'op_squeeze'; axis: number }
  | { type: 'op_masked_softmax'; causal: boolean };

export const mathLabels: Record<MathLayer['type'], string> = {
  ...transformLabels,
  op_parameter: 'Parameter', op_binary: 'Arithmetic', op_matmul: 'MatMul', op_where: 'Where',
  op_stop: 'Stop gradient', op_scale: 'Scale', op_permute: 'Permute', op_broadcast: 'Broadcast',
  op_reduce: 'Reduce', op_slice: 'Slice', op_gather: 'Gather', op_stack: 'Stack',
  op_softmax: 'Softmax', op_masked_softmax: 'Masked softmax', op_expand: 'Expand', op_squeeze: 'Squeeze',
};

export function isMathLayer(raw: unknown): raw is MathLayer {
  return typeof raw === 'object' && raw !== null && 'type' in raw &&
    typeof raw.type === 'string' && Object.hasOwn(mathLabels, raw.type);
}

function ensure(condition: unknown, message: string): asserts condition {
  if (!condition) throw new GradflowError(message);
}

function dimensions(raw: unknown): string[] {
  ensure(typeof raw === 'string' && raw.length <= 100, 'Use a short shape such as “in, 8”.');
  const dims = raw.split(',').map(d => d.trim());
  ensure(dims.length <= 5 && dims.every(d => /^(?:[1-9]\d{0,4}|in(?:[*/][1-9]\d{0,4})?)$/.test(d)),
    'Use 1 to 5 comma-separated dimensions. “in” is the input width, e.g. “in, in/2”.');
  return dims;
}

function resolveShape(spec: string, input: number[]): number[] {
  const width = input.at(-1)!;
  return dimensions(spec).map(d => {
    if (!d.startsWith('in')) return Number(d);
    if (d === 'in') return width;
    const value = Number(d.slice(3));
    return d[2] === '/' ? width / value : width * value;
  });
}

/** Rebuild only supported options, both for blocks and for serialized models. */
export function parseMathLayer(raw: unknown): MathLayer {
  ensure(isMathLayer(raw) && !Array.isArray(raw), 'Unknown tensor operation.');
  const parsed = readMathLayer(raw);
  ensure(Object.keys(raw).length === Object.keys(parsed).length && Object.keys(parsed).every(key => Object.hasOwn(raw, key)),
    'Unexpected fields for ' + mathLabels[raw.type] + '.');
  return parsed;
}

function readMathLayer(raw: MathLayer): MathLayer {
  if (isTransform(raw)) return validateTransform(raw);
  const source: Record<string, unknown> = raw;
  const type = raw.type;
  const number = (key: string, min?: number, max = 65536) => {
    const n = source[key];
    ensure(typeof n === 'number' && Number.isFinite(Math.fround(n)) &&
      (min === undefined || (Number.isInteger(n) && n >= min && n <= max)),
      'Invalid ' + key + ' in ' + mathLabels[type] + '.');
    return n;
  };
  const axis = () => number('axis', -5, 4);
  const boolean = (key: string) => {
    const b = source[key];
    ensure(typeof b === 'boolean', 'Invalid ' + key + ' in ' + mathLabels[type] + '.');
    return b;
  };
  switch (type) {
    case 'op_parameter':
      ensure(typeof raw.name === 'string' && /^[A-Za-z_][A-Za-z0-9_]{0,47}$/.test(raw.name),
        'Choose a parameter name with 1 to 48 letters, digits or underscores, starting with a letter or underscore.');
      ensure(raw.name !== 'moving_variance', 'The name moving_variance is reserved for BatchNorm statistics.');
      ensure(initializers.includes(raw.init), 'Unknown parameter initializer.');
      return { type, name: raw.name, shape: dimensions(raw.shape).join(', '), init: raw.init,
        value: number('value'), seed: number('seed', 0, 2147483647), trainable: boolean('trainable') };
    case 'op_binary':
      ensure(arithmetic.includes(raw.op), 'Choose add, subtract, multiply or divide.');
      return { type, op: raw.op };
    case 'op_reduce':
      ensure(reductions.includes(raw.op), 'Choose mean, sum, min or max.');
      return { type, op: raw.op, axis: axis(), keep: boolean('keep') };
    case 'op_scale': return { type, factor: number('factor') };
    case 'op_permute': {
      const order = raw.order;
      ensure(Array.isArray(order) && order.length > 0 && order.length <= 5 &&
        new Set(order).size === order.length && order.every(i => Number.isInteger(i) && i >= 0 && i < order.length),
        'List each sample axis once, starting at 0. For a matrix transpose use “1, 0”.');
      return { type, order: order.slice() };
    }
    case 'op_broadcast': return { type, shape: dimensions(raw.shape).join(', ') };
    case 'op_slice': return { type, axis: axis(), start: number('start', -65536), size: number('size', 1) };
    case 'op_gather': case 'op_stack': case 'op_softmax': case 'op_expand': case 'op_squeeze':
      return { type, axis: axis() };
    case 'op_masked_softmax': return { type, causal: boolean('causal') };
    case 'op_matmul': case 'op_where': case 'op_stop': return { type };
  }
}

function axisOf(axis: number, rank: number): number {
  ensure(axis >= -rank && axis < rank, 'Axis ' + axis + ' is outside a sample with ' + rank + ' dimensions. Count from 0, excluding batch.');
  return axis < 0 ? axis + rank : axis;
}

function broadcast(a: number[], b: number[]): number[] {
  const result = Array<number>(Math.max(a.length, b.length));
  for (let i = 1; i <= result.length; i++) {
    const x = a.at(-i) ?? 1;
    const y = b.at(-i) ?? 1;
    ensure(x === y || x === 1 || y === 1, 'Cannot broadcast [' + a + '] and [' + b + ']. Match dimensions from the right, or use 1.');
    result[result.length - i] = Math.max(x, y);
  }
  return result;
}

const same = (a: number[], b: number[]) => a.length === b.length && a.every((n, i) => n === b[i]);

function productShapes(a: number[], b: number[]) {
  const left = a.length === 1 ? [1, ...a] : a;
  const right = b.length === 1 ? [...b, 1] : b;
  const inner = left.at(-1)!;
  ensure(inner === right.at(-2), 'MatMul needs equal inner dimensions. Got [' + a + '] and [' + b + ']. Try Permute on the second input.');
  const leading = broadcast(left.slice(0, -2), right.slice(0, -2));
  const rows = left.at(-2)!;
  const cols = right.at(-1)!;
  const shape = [...leading, ...(a.length === 1 ? [] : [rows]), ...(b.length === 1 ? [] : [cols])];
  if (!shape.length) shape.push(1);
  return { left, right, leading, rows, inner, cols, shape };
}

export function mathLayout(layer: MathLayer, inputs: number[][]) {
  const name = mathLabels[layer.type];
  const arity = layer.type === 'op_where' ? 3 :
    ['op_similarity', 'op_binary', 'op_matmul', 'op_stack', 'op_gather', 'op_masked_softmax'].includes(layer.type) ? 2 : 1;
  ensure(inputs.length === arity, name + ' needs ' + arity + (arity === 1 ? ' input.' : ' inputs. Pass them as a list.'));
  const checkShape = (shape: number[]) => {
    ensure(shape.length > 0 && shape.length <= 5 && checkedSize(shape) <= 65536,
      name + ' supports 1 to 5 dimensions and at most 65,536 values per sample.');
  };
  inputs.forEach(checkShape);
  const [a, b, c] = inputs;
  const axis = 'axis' in layer ? axisOf(layer.axis, a.length + Number(layer.type === 'op_stack' || layer.type === 'op_expand')) : -1;
  if (isTransform(layer)) {
    const plan=transformLayout(layer,a,b,axis);
    checkShape(plan.shape);
    return plan;
  }
  let shape = a.slice();
  let cost = 0;
  const weights: { name: string; shape: number[] }[] = [];
  switch (layer.type) {
    case 'op_parameter':
      shape = resolveShape(layer.shape, a);
      weights.push({ name: layer.name, shape });
      break;
    case 'op_binary': shape = broadcast(a, b); break;
    case 'op_where': shape = broadcast(a, broadcast(b, c)); break;
    case 'op_broadcast':
      shape = resolveShape(layer.shape, a);
      ensure(same(shape, broadcast(a, shape)), 'Broadcast cannot remove a dimension or reduce its size.');
      break;
    case 'op_matmul': {
      const plan = productShapes(a, b);
      shape = plan.shape;
      checkShape([...plan.leading, plan.rows, plan.inner]);
      checkShape([...plan.leading, plan.inner, plan.cols]);
      cost = checkedSize(shape) * plan.inner;
      ensure(cost <= 50_000_000, 'MatMul requires too many operations. Use a smaller input.');
      break;
    }
    case 'op_permute':
      ensure(layer.order.length === a.length, 'Give Permute one axis for every dimension of [' + a + '].');
      shape = layer.order.map(i => a[i]);
      break;
    case 'op_reduce':
      if (layer.keep || a.length === 1) shape[axis] = 1;
      else shape.splice(axis, 1);
      break;
    case 'op_slice': {
      const start = layer.start < 0 ? layer.start + a[axis] : layer.start;
      ensure(start >= 0 && start + layer.size <= a[axis], 'Slice goes outside axis ' + axis + ' of [' + a + '].');
      shape[axis] = layer.size;
      break;
    }
    case 'op_gather':
      ensure(b.length === 1, 'Gather expects a vector of integer indices per sample as its second input.');
      shape[axis] = b[0];
      break;
    case 'op_expand': shape.splice(axis, 0, 1); break;
    case 'op_squeeze':
      ensure(shape[axis] === 1 && a.length > 1, 'Squeeze can only remove an axis of length 1 and must leave at least one axis.');
      shape.splice(axis, 1);
      break;
    case 'op_stack':
      ensure(same(a, b), 'Stack needs two identically shaped inputs.');
      shape.splice(axis, 0, 2);
      break;
    case 'op_masked_softmax':
      ensure(same(a, broadcast(a, b)), 'Mask dimensions must fit the scores [' + a + '].');
      ensure(!layer.causal || a.length >= 2, 'Causal masking needs query and key dimensions.');
      break;
  }
  checkShape(shape);
  const params = layer.type === 'op_parameter' && layer.trainable ? checkedSize(shape) : 0;
  return { shape, params, weights, cost };
}

/** Insert singleton axes AFTER batch. Adding zeros avoids tf.tile's gradient rank limit. */
function expand(x: tf.Tensor, shape: number[]): tf.Tensor {
  const full = [x.shape[0], ...shape];
  if (same(full, x.shape)) return x;
  checkedSize(full);
  const padded = [x.shape[0], ...Array(full.length - x.rank).fill(1), ...x.shape.slice(1)];
  return tf.add(tf.reshape(x, padded), tf.zeros(full));
}

function matmul(a: tf.Tensor, b: tf.Tensor) {
  const { left, right, leading, rows, inner, cols, shape } = productShapes(a.shape.slice(1), b.shape.slice(1));
  const batch = a.shape[0];
  const x = expand(tf.reshape(a, [batch, ...left]), [...leading, rows, inner]);
  const y = expand(tf.reshape(b, [batch, ...right]), [...leading, inner, cols]);
  // Explicit broadcasting before the kernel also reduces gradients along the repeated axes.
  const product = tf.matMul(tf.reshape(x, [-1, rows, inner]), tf.reshape(y, [-1, inner, cols]));
  return tf.reshape(product, [batch, ...shape]);
}

function swap(x: tf.Tensor, i: number, j: number): tf.Tensor {
  if (i === j) return x;
  const perm = x.shape.map((_, n) => n === i ? j : n === j ? i : n);
  return tf.transpose(x, perm);
}

function gather(x: tf.Tensor, indices: tf.Tensor, axis: number) {
  // Flatten (batch, axis) into a single lookup table so duplicate indices sum correctly on backward.
  const rows = swap(x, 1, axis);
  const [batch, count, ...rest] = rows.shape;
  const size = indices.shape[1]!;
  const selected = Int32Array.from(indices.dataSync(), (value, i) => {
    ensure(Number.isInteger(value) && value >= 0 && value < count,
      'Gather expected an integer index between 0 and ' + (count - 1) + ', got ' + value + '.');
    return Math.floor(i / size) * count + value;
  });
  const result = tf.gather(tf.reshape(rows, [batch * count, ...rest]), tf.tensor1d(selected, 'int32'));
  return swap(tf.reshape(result, [batch, size, ...rest]), 1, axis);
}

export function graphMask(mask: tf.Tensor, shape: number[], causal = false) {
  // The mask is a discrete selector. Build it outside the value tape.
  const flags = mask.dataSync();
  ensure(flags.every(v => v === 0 || v === 1), 'Use a binary mask. 1 keeps a value and 0 hides it.');
  let gate = expand(tf.tensor(flags, mask.shape), shape);
  if (causal) {
    const [rows, cols] = shape.slice(-2);
    const triangle = new Float32Array(rows * cols);
    for (let i = 0; i < rows; i++) triangle.fill(1, i * cols, i * cols + Math.min(i + 1, cols));
    gate = tf.mul(gate, tf.tensor2d(triangle, [rows, cols]));
  }
  return gate;
}

const stopGradient = tf.customGrad(x => ({
  value: tf.clone(x as tf.Tensor),
  gradFunc: (dy: tf.Tensor) => tf.zerosLike(dy),
}));

// The anchor provides shape information only. Return an explicit zero for it so
// optimizers can also handle branches connected solely through that anchor.
const batchedParameter = tf.customGrad((anchor, value) => {
  const shape = (anchor as tf.Tensor).shape;
  const weight = value as tf.Tensor;
  return {
    value: tf.add(tf.zeros([shape[0], ...weight.shape]), weight),
    gradFunc: (dy: tf.Tensor) => [tf.zeros(shape), tf.sum(dy, 0)],
  };
});

function initialize(spec: Extract<MathLayer, { type: 'op_parameter' }>) {
  const seed = spec.seed || undefined;
  switch (spec.init) {
    case 'zeros': return tfl.initializers.zeros();
    case 'ones': return tfl.initializers.ones();
    case 'constant': return tfl.initializers.constant({ value: spec.value });
    case 'uniform': return tfl.initializers.randomUniform({ minval: -0.05, maxval: 0.05, seed });
    case 'normal': return tfl.initializers.randomNormal({ mean: 0, stddev: 0.05, seed });
    case 'he': return tfl.initializers.heNormal({ seed });
    case 'xavier': return tfl.initializers.glorotUniform({ seed });
  }
}

class TensorOperation extends tfl.layers.Layer {
  static className = 'GradflowTensorOperation';
  private parameter?: tfl.LayerVariable;

  constructor(private readonly spec: MathLayer) { super({}); }

  private plan(raw: tfl.Shape | tfl.Shape[]) {
    const shapes = (Array.isArray(raw[0]) ? raw : [raw]) as tfl.Shape[];
    const batch = shapes[0][0];
    ensure(shapes.every(s => s[0] === batch), 'All inputs must have the same batch size.');
    const { shape } = mathLayout(this.spec, shapes.map(s => s.slice(1) as number[]));
    return { batch, shape };
  }

  override computeOutputShape(raw: tfl.Shape | tfl.Shape[]): tfl.Shape {
    const { batch, shape } = this.plan(raw);
    return [batch, ...shape];
  }

  override build(raw: tfl.Shape | tfl.Shape[]) {
    const { shape } = this.plan(raw);
    const spec = this.spec;
    if (spec.type === 'op_gain') this.parameter=this.addWeight('scale',[shape.at(-1)!],'float32',tfl.initializers.constant({value:spec.value}));
    if (spec.type === 'op_parameter') {
      this.parameter = this.addWeight(spec.name, shape, 'float32', initialize(spec), undefined, spec.trainable);
    }
    this.built = true;
  }

  override call(inputs: tf.Tensor | tf.Tensor[], kwargs: {training?:boolean}={}): tf.Tensor {
    const args = Array.isArray(inputs) ? inputs : [inputs];
    const [a, b, c] = args;
    const { shape } = this.plan(args.map(x => x.shape));
    const full = [a.shape[0], ...shape];
    checkedSize(full);
    const spec = this.spec;
    const axis = 'axis' in spec ?
      1 + axisOf(spec.axis, a.rank - 1 + Number(spec.type === 'op_expand' || spec.type === 'op_stack')) : -1;
    return tf.tidy(() => {
      if (isTransform(spec)) return applyTransform(spec,a,b,axis,full,!!kwargs.training,this.parameter?.read());
      switch (spec.type) {
        case 'op_parameter': return batchedParameter(a, this.parameter!.read());
        case 'op_binary': {
          const fn = { add: tf.add, subtract: tf.sub, multiply: tf.mul, divide: tf.div }[spec.op];
          return fn(expand(a, shape), expand(b, shape));
        }
        case 'op_matmul': return matmul(a, b);
        case 'op_where': return tf.where(tf.cast(graphMask(a, shape), 'bool'), expand(b, shape), expand(c, shape));
        case 'op_scale': return tf.mul(a, spec.factor);
        case 'op_stop': return stopGradient(a);
        case 'op_permute': return tf.transpose(a, [0, ...spec.order.map(i => i + 1)]);
        case 'op_broadcast': return expand(a, shape);
        case 'op_reduce': {
          const fn = { mean: tf.mean, sum: tf.sum, min: tf.min, max: tf.max }[spec.op];
          return tf.reshape(fn(a, axis, spec.keep), full);
        }
        case 'op_slice': {
          const begin = a.shape.map(() => 0);
          begin[axis] = spec.start < 0 ? spec.start + a.shape[axis]! : spec.start;
          return tf.slice(a, begin, full);
        }
        case 'op_gather': return gather(a, b, axis);
        case 'op_stack': return tf.stack([a, b], axis);
        case 'op_expand': case 'op_squeeze': return tf.reshape(a, full);
        case 'op_softmax': return swap(tf.softmax(swap(a, axis, a.rank - 1)), axis, a.rank - 1);
        case 'op_masked_softmax': {
          const gate = graphMask(b, shape, spec.causal);
          const logits = tf.where(tf.cast(gate, 'bool'), a, tf.fill(full, -3.4028234663852886e38));
          // Fully masked rows represent no keys, and have zero output and zero derivative.
          return tf.mul(tf.softmax(logits), gate);
        }
      }
    });
  }
}

export function createMathLayer(layer: MathLayer): tfl.layers.Layer {
  return new TensorOperation(parseMathLayer(layer));
}

type Input = (name: string, fallback?: Value) => Value;

function checked(block: AstBlock, field: string, fallback = false) {
  return String(block.fields?.[field] ?? fallback).toUpperCase() === 'TRUE';
}

export function mathValue(block: AstBlock, input: Input): MathLayer {
  const type = block.type.slice('gradflow_'.length);
  const fields = block.fields;
  const number = (key: string, fallback: number) => toNumber(input(key, fallback), block.id, key.toLowerCase());
  const axis = () => number('AXIS', type === 'op_softmax' || type === 'op_reduce' ? -1 : 0);
  const shape = (fallback: string) => {
    const value = input('SHAPE', fallback);
    if (isShapeInfo(value)) return value.text.replace(/^\[|\]$/g, '').split(/[,×x\s]+/).join(', ');
    if (typeof value === 'number') return String(value);
    return Array.isArray(value) ? value.join(', ') : value;
  };
  let spec: unknown;
  switch (type) {
    case 'op_parameter':
      spec = { type, name: fields?.NAME ?? 'W', init: fields?.INIT ?? 'xavier', shape: shape('in, 8'),
        value: number('VALUE', 0), seed: number('SEED', 0), trainable: checked(block, 'TRAINABLE', true) };
      break;
    case 'op_binary': spec = { type, op: fields?.OP ?? 'add' }; break;
    case 'op_reduce': spec = { type, op: fields?.OP ?? 'mean', axis: axis(), keep: checked(block, 'KEEP') }; break;
    case 'op_scale': spec = { type, factor: number('FACTOR', 0.5) }; break;
    case 'op_permute': {
      const value = input('ORDER', '1, 0');
      const order = typeof value === 'string' ? value.split(',').map(d => /^\d+$/.test(d.trim()) ? Number(d) : NaN) : value;
      spec = { type, order };
      break;
    }
    case 'op_broadcast': spec = { type, shape: shape('2, in') }; break;
    case 'op_slice': spec = { type, axis: axis(), start: number('START', 0), size: number('SIZE', 1) }; break;
    case 'op_gather': case 'op_stack': case 'op_softmax': case 'op_expand': case 'op_squeeze':
      spec = { type, axis: axis() }; break;
    case 'op_masked_softmax': spec = { type, causal: checked(block, 'CAUSAL') }; break;
    default: spec = isTransformType(type) ? readTransform(type,fields,number) : { type };
  }
  try {
    return parseMathLayer(spec);
  } catch (error) {
    if (error instanceof GradflowError) throw new GradflowError(error.message, { blockId: block.id });
    throw error;
  }
}

/** Preview helpers use sample axes and implicit batch, just like the graph blocks. */
export function mathPython(block: AstBlock, expr: (b: AstBlock | null) => string): string | undefined {
  const type = block.type.slice('gradflow_'.length);
  const arg = (key: string, fallback: string | number = 0) => {
    const raw = block.inputs?.[key] as { block?: AstBlock; shadow?: AstBlock } | undefined;
    const value = raw?.block ?? raw?.shadow;
    return value ? expr(value) : JSON.stringify(fallback);
  };
  const bool = (key: string, fallback = false) => checked(block, key, fallback) ? 'True' : 'False';
  const field = (key: string, fallback: string) => JSON.stringify(block.fields?.[key] ?? fallback);
  if (isTransformType(type)) {
    const {inputs,fields}=transforms[type];
    const args=[...Object.entries(fields).map(([k,v])=>[k,field(k,v[0])]),
      ...Object.entries(inputs).map(([k,v])=>[k,arg(k,v)])];
    return transformLabels[type].replace(/ /g,'')+'('+args.map(([k,v])=>k.toLowerCase()+'='+v).join(', ')+')';
  }
  const axis = arg('AXIS', type === 'op_softmax' || type === 'op_reduce' ? -1 : 0);
  switch (type) {
    case 'op_parameter': return 'Parameter(' + field('NAME', 'W') + ', shape=' + arg('SHAPE', 'in, 8') +
      ', init=' + field('INIT', 'xavier') + ', value=' + arg('VALUE') + ', seed=' + arg('SEED') +
      ', trainable=' + bool('TRAINABLE', true) + ')';
    case 'op_binary': return 'BroadcastOp(' + field('OP', 'add') + ')';
    case 'op_matmul': return 'BatchMatMul()';
    case 'op_where': return 'Where()';
    case 'op_stop': return 'StopGradient()';
    case 'op_scale': return 'Scale(' + arg('FACTOR', 0.5) + ')';
    case 'op_permute': return 'Permute(' + arg('ORDER', '1, 0') + ')';
    case 'op_broadcast': return 'Broadcast(' + arg('SHAPE', '2, in') + ')';
    case 'op_reduce': return 'Reduce(' + field('OP', 'mean') + ', axis=' + axis + ', keepdims=' + bool('KEEP') + ')';
    case 'op_slice': return 'Slice(axis=' + axis + ', start=' + arg('START') + ', size=' + arg('SIZE', 1) + ')';
    case 'op_masked_softmax': return 'MaskedSoftmax(causal=' + bool('CAUSAL') + ')';
    case 'op_gather': case 'op_stack': case 'op_softmax': case 'op_expand': case 'op_squeeze':
      return mathLabels[type] + '(axis=' + axis + ')';
  }
}
