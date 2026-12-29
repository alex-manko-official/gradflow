/** Extra layers shared by Sequential, functional graphs, the inspector and model files.
 * Shapes use channels last and omit the leading batch axis. */
import * as tf from '@tensorflow/tfjs-core';
import * as tfl from '@tensorflow/tfjs-layers';
import { GradflowError, isDictionary, toNumber, type Dictionary, type Value } from './ir';
import { checkedSize } from './tensor';
import { codeOf, parseFormula, runFormula, type FormulaCode } from './formula';
import type { AstBlock } from './interpreter';
import { createMathLayer, isMathLayer, mathLabels, mathLayout, mathPython, mathValue,
  parseMathLayer, type MathLayer } from './mathLayers';
import { createSpatialLayer, isSpatialLayer, spatialLabels, spatialLayout, spatialPython, spatialValue,
  parseSpatialLayer, type SpatialLayer } from './spatialLayers';

type Padding = 'valid' | 'same';
type Convolution = {
  type: 'conv1d' | 'conv2d';
  filters: number;
  kernel: number;
  stride: number;
  padding: Padding;
  bias: boolean;
};
type Pool = {
  type: 'maxpool1d' | 'maxpool2d' | 'avgpool1d' | 'avgpool2d';
  size: number;
  stride: number;
  padding: Padding;
};
type Recurrent = { type: 'rnn' | 'lstm' | 'gru'; units: number; returnSequences: boolean };
type Attention = { type: 'attention' | 'self_attention' } | { type: 'multihead_attention'; heads: number };
type Custom = { type: 'formula_activation'; formula: FormulaCode } |
  { type: 'masked_attention'; heads: number; causal: boolean } | { type: 'masked_mean' };
export type AdvancedLayer =
  | Convolution | Pool | Recurrent | Attention | Custom | MathLayer | SpatialLayer
  | { type: 'embedding'; vocab: number; dim: number }
  | { type: 'globalavgpool1d' | 'globalavgpool2d' | 'positional_encoding' | 'layernorm' };

const labels: Record<AdvancedLayer['type'], string> = {
  ...mathLabels, ...spatialLabels,
  formula_activation: 'Custom activation', masked_attention: 'Masked attention', masked_mean: 'Masked mean',
  conv1d: 'Conv1D', conv2d: 'Conv2D', maxpool1d: 'MaxPool1D', maxpool2d: 'MaxPool2D',
  avgpool1d: 'AvgPool1D', avgpool2d: 'AvgPool2D', globalavgpool1d: 'GlobalAvgPool1D',
  globalavgpool2d: 'GlobalAvgPool2D', rnn: 'RNN', lstm: 'LSTM', gru: 'GRU',
  embedding: 'Embedding', layernorm: 'LayerNorm', positional_encoding: 'PositionalEncoding',
  attention: 'Attention', self_attention: 'SelfAttention', multihead_attention: 'MultiHeadAttention',
};

export function isAdvancedLayer(v: unknown): v is AdvancedLayer {
  return typeof v === 'object' && v !== null && 'type' in v &&
    typeof v.type === 'string' && Object.hasOwn(labels, v.type);
}

export function advancedName(l: AdvancedLayer): string {
  const name = labels[l.type];
  switch (l.type) {
    case 'op_parameter': return name + '(' + l.name + (l.trainable ? '' : ', frozen') + ')';
    case 'op_binary': case 'op_reduce': return name + '(' + l.op + ')';
    case 'conv1d': case 'conv2d':
      return `${name}(${l.filters}, k=${l.kernel}, s=${l.stride}, ${l.padding}${l.bias ? '' : ', no bias'})`;
    case 'maxpool1d': case 'maxpool2d': case 'avgpool1d': case 'avgpool2d':
      return `${name}(${l.size}, s=${l.stride}, ${l.padding})`;
    case 'rnn': case 'lstm': case 'gru':
      return `${name}(${l.units}, ${l.returnSequences ? 'sequence' : 'last'})`;
    case 'embedding': return `Embedding(${l.vocab}, ${l.dim})`;
    case 'masked_attention': return `Masked attention(${l.heads}${l.causal ? ', causal' : ''})`;
    case 'multihead_attention': return `MultiHeadAttention(${l.heads})`;
    default: return name;
  }
}

function ensure(condition: unknown, message: string, hint?: string): asserts condition {
  if (!condition) throw new GradflowError(message, { hint });
}

/** Rebuild a canonical object from the whitelist. Unknown config is never forwarded to TF.js. */
export function parseAdvancedLayer(raw: unknown): AdvancedLayer {
  ensure(isAdvancedLayer(raw) && !Array.isArray(raw), 'Unknown advanced layer.');
  if (isMathLayer(raw)) return parseMathLayer(raw);
  if (isSpatialLayer(raw)) return parseSpatialLayer(raw);
  const source: Record<string, unknown> = raw;
  const type = raw.type;
  const name = labels[type];
  const integer = (key: string, limit: number): number => {
    const n = source[key];
    ensure(typeof n === 'number' && Number.isInteger(n) && n > 0 && n <= limit,
      `${name} needs a whole number between 1 and ${limit} for ${key}.`);
    return n;
  };
  const bool = (key: string): boolean => {
    const value = source[key];
    ensure(typeof value === 'boolean', `Invalid ${key} in ${name}.`);
    return value;
  };
  const padding = (): Padding => {
    const v = source.padding;
    ensure(v === 'same' || v === 'valid', 'Padding must be same or valid.');
    return v;
  };
  let result: AdvancedLayer;
  switch (type) {
    case 'formula_activation': result = { type, formula: parseFormula(source.formula, 'activation') }; break;
    case 'masked_attention': result = { type, heads: integer('heads', 128), causal: bool('causal') }; break;
    case 'conv1d': case 'conv2d':
      result = { type, filters: integer('filters', 4096), kernel: integer('kernel', 512),
        stride: integer('stride', 512), padding: padding(), bias: bool('bias') };
      break;
    case 'maxpool1d': case 'maxpool2d': case 'avgpool1d': case 'avgpool2d':
      result = { type, size: integer('size', 512), stride: integer('stride', 512), padding: padding() };
      break;
    case 'rnn': case 'lstm': case 'gru':
      result = { type, units: integer('units', 4096), returnSequences: bool('returnSequences') };
      break;
    case 'embedding':
      result = { type, vocab: integer('vocab', 65536), dim: integer('dim', 4096) };
      break;
    case 'multihead_attention':
      result = { type, heads: integer('heads', 128) };
      break;
    default: result = { type };
  }
  ensure(Object.keys(source).length === Object.keys(result).length &&
    Object.keys(result).every(k => Object.hasOwn(source, k)), `Unexpected fields for ${name}.`);
  return result;
}

interface Weight { name: string; shape: number[] }
const count = (shape: number[]) => shape.reduce((a, b) => a * b, 1);

/** Infer weights in the same order used by Layer.weights, including recurrent gates. */
function layout(layer: AdvancedLayer, inputs: number[][]) {
  const l = parseAdvancedLayer(layer);
  if (isMathLayer(l)) return mathLayout(l, inputs);
  if (isSpatialLayer(l)) return spatialLayout(l, inputs);
  const name = labels[l.type];
  if (l.type === 'masked_attention' || l.type === 'masked_mean') {
    ensure(inputs.length === 2 || (l.type === 'masked_attention' && inputs.length === 4),
      name + ' needs [sequence, mask]' + (l.type === 'masked_attention' ? ' or [query, key, value, mask].' : '.'));
  } else {
    ensure(inputs.length === 1 || ((l.type === 'attention' || l.type === 'multihead_attention') && inputs.length === 3),
      `${name} expects ${l.type === 'attention' || l.type === 'multihead_attention' ? 'one sequence or three inputs (Q, K, V)' : 'one input'}.`);
  }
  for (const shape of inputs) {
    ensure(Array.isArray(shape) && shape.length > 0 && shape.every(n => Number.isInteger(n) && n > 0) &&
      count(shape) <= 65536, `${name} needs positive input dimensions and up to 65,536 values per sample.`);
  }
  const input = inputs[0];
  const width = input.at(-1)!;
  const steps = input[0];
  const weights: Weight[] = [];
  let shape = input.slice();
  let cost = 0;
  const weight = (name: string, ...shape: number[]) => weights.push({ name, shape });
  const sequence = () => ensure(input.length === 2, `${name} expects [steps, features] for each sample.`,
    'Reshape a flat row to [steps, 1] or embed a sequence of token IDs.');
  switch (l.type) {
    case 'conv1d': case 'conv2d':
    case 'maxpool1d': case 'maxpool2d': case 'avgpool1d': case 'avgpool2d':
    case 'globalavgpool1d': case 'globalavgpool2d': {
      const axes = l.type.endsWith('1d') ? 1 : 2;
      ensure(input.length === axes + 1,
        `${name} expects ${axes === 1 ? '[steps, channels]' : '[height, width, channels]'} for each sample.`,
        'Use Reshape to put channels last. A grayscale image has one channel.');
      if (!('stride' in l)) {
        shape = [width];
        cost = count(input);
        break;
      }
      const size = 'kernel' in l ? l.kernel : l.size;
      const spatial = input.slice(0, -1).map(n =>
        l.padding === 'same' ? Math.ceil(n / l.stride) : Math.floor((n - size) / l.stride) + 1);
      ensure(spatial.every(n => n > 0), `${name} window is larger than the input.`,
        'Reduce the window size or use same padding.');
      const filters = 'filters' in l ? l.filters : width;
      shape = [...spatial, filters];
      cost = count(shape) * size ** axes;
      if ('filters' in l) {
        cost *= width;
        weight('kernel', ...Array(axes).fill(size), width, filters);
        if (l.bias) weight('bias', filters);
      }
      break;
    }
    case 'rnn': case 'gru': case 'lstm': {
      sequence();
      ensure(steps <= 1024, `${name} supports up to 1,024 time steps per sample.`);
      const gateWidth = l.units * (l.type === 'gru' ? 3 : l.type === 'lstm' ? 4 : 1);
      weight('kernel', width, gateWidth);
      weight('recurrent_kernel', l.units, gateWidth);
      weight('bias', gateWidth);
      shape = l.returnSequences ? [steps, l.units] : [l.units];
      cost = steps * (width + l.units) * gateWidth;
      break;
    }
    case 'embedding':
      ensure(input.length === 1, 'Embedding expects a list of token IDs per sample.');
      weight('embeddings', l.vocab, l.dim);
      shape = [steps, l.dim];
      break;
    case 'layernorm':
      weight('gamma', width);
      weight('beta', width);
      cost = count(input) * 2;
      break;
    case 'positional_encoding':
      sequence();
      break;
    case 'formula_activation':
      if (l.formula.includes('weight')) weight('coefficient', width);
      cost = count(input) * l.formula.length;
      break;
    case 'masked_mean':
      sequence();
      ensure(inputs[1].length === 1 && inputs[1][0] === steps, 'Masked mean needs one mask value per step.');
      shape = [width];
      break;
    case 'masked_attention': case 'attention': case 'self_attention': case 'multihead_attention': {
      sequence();
      const [, key = input, value = input] = l.type === 'masked_attention' ? inputs.slice(0, -1) : inputs;
      if (l.type === 'masked_attention') {
        const mask = inputs.at(-1)!;
        ensure((mask.length === 1 && mask[0] === key[0]) ||
          (mask.length === 2 && mask[0] === steps && mask[1] === key[0]),
          'Use a mask shaped [batch, keys] or [batch, queries, keys].');
      }
      ensure(key.length === 2 && value.length === 2 && key[0] === value[0],
        'Attention needs key and value sequences with the same number of steps.');
      const heads = l.type === 'multihead_attention' || l.type === 'masked_attention' ? l.heads : 1;
      if(width%heads!==0){
        const valid=Array.from({length:Math.min(width,128)},(_,i)=>i+1).filter(n=>width%n===0);
        throw new GradflowError('The query width must be divisible by the number of attention heads. Width '+width+' supports '+valid.join(', ')+'.');
      }
      ensure(steps * key[0] * heads <= 1_000_000, 'Attention needs too many scores. Shorten the sequences or use fewer heads. For images, try larger patches or window attention.');
      if (l.type === 'attention') {
        ensure(width === key[1], 'Attention needs the same query and key width.');
        shape = [steps, value[1]];
      } else {
        for (const [prefix, dims] of [['query', input], ['key', key], ['value', value], ['output', input]] as const) {
          weight(prefix + '_kernel', dims[1], width);
          weight(prefix + '_bias', width);
          cost += dims[0] * dims[1] * width;
        }
      }
      cost += steps * key[0] * (width + shape[1]);
      break;
    }
  }
  const params = weights.reduce((n, w) => n + count(w.shape), 0);
  ensure(params <= 5_000_000, `${name} exceeds 5,000,000 parameters.`);
  ensure(count(shape) <= 65536, `${name} exceeds 65,536 output values per sample.`);
  ensure(cost <= 50_000_000, `${name} requires too many operations. Use a smaller input or layer.`);
  return { shape, params, weights, cost };
}

export function advancedShape(layer: AdvancedLayer, inputs: number[][]): { shape: number[]; params: number } {
  const { shape, params } = layout(layer, inputs);
  return { shape, params };
}

export function advancedWeights(layer: AdvancedLayer, inputs: number[][]): Weight[] {
  return layout(layer, inputs).weights;
}

export function advancedCost(layer: AdvancedLayer, inputs: number[][]): number {
  return layout(layer, inputs).cost;
}

type Extra = Attention | Custom | Extract<AdvancedLayer, { type: 'embedding' }> | { type: 'positional_encoding' };

function validateGate(mask: tf.Tensor) {
  const data = mask.dataSync();
  ensure(data.every(n => n === 0 || n === 1), 'Use a binary mask. 1 keeps a token, 0 hides it.');
  return data;
}

/** Masks are non-trainable inputs. Expand once for the current batch, independent of the value tape. */
function attentionGate(mask: tf.Tensor, queries: number, keys: number, heads: number, causal: boolean, self: boolean) {
  const batch = mask.shape[0];
  const flat = validateGate(mask);
  const values = new Float32Array(checkedSize([batch, heads, queries, keys]));
  const active = new Float32Array(batch * queries);
  for (let b = 0; b < batch; b++) {
    const start = b * heads * queries * keys;
    for (let q = 0; q < queries; q++) {
      if (self && mask.rank === 2 && !flat[b * keys + q]) continue;
      const base = (mask.rank === 2 ? b : b * queries + q) * keys;
      for (let k = 0; k < keys && (!causal || k <= q); k++) {
        if (!flat[base + k]) continue;
        values[start + q * keys + k] = 1;
        active[b * queries + q] = 1;
      }
    }
    for (let h = 1; h < heads; h++) {
      values.copyWithin(start + h * queries * keys, start, start + queries * keys);
    }
  }
  return { gate: tf.tensor3d(values, [batch * heads, queries, keys]), active: tf.tensor3d(active, [batch, queries, 1]) };
}

function attention(q: tf.Tensor, k: tf.Tensor, v: tf.Tensor, heads: number, gate?: tf.Tensor): tf.Tensor {
  const [batch, length, width] = q.shape as [number, number, number];
  const valueWidth = v.shape[2]!;
  // Flatten the batch and head axes so the batched matmuls never broadcast.
  const split = (x: tf.Tensor) => {
    const [, time, dim] = x.shape as [number, number, number];
    const shaped = tf.reshape(x, [batch, time, heads, dim / heads]);
    return tf.reshape(tf.transpose(shaped, [0, 2, 1, 3]), [batch * heads, time, dim / heads]);
  };
  const scores = tf.matMul(split(q), split(k), false, true);
  const scaled = tf.mul(scores, 1 / Math.sqrt(width / heads));
  const distribution = gate
    ? tf.mul(gate, tf.softmax(tf.where(tf.cast(gate, 'bool'), scaled, tf.fill(scaled.shape, -1e30)), -1))
    : tf.softmax(scaled, -1);
  const mixed = tf.matMul(distribution, split(v));
  const joined = tf.transpose(tf.reshape(mixed, [batch, heads, length, valueWidth / heads]), [0, 2, 1, 3]);
  return tf.reshape(joined, [batch, length, valueWidth]);
}

/** Gradflow model files reconstruct these operations from the whitelisted spec.
 * Native tfjs checkpoints and arbitrary custom layer deserialization are unused. */
class SequenceLayer extends tfl.layers.Layer {
  static className = 'GradflowSequence';
  private readonly variables = new Map<string, tfl.LayerVariable>();
  private positions?: Float32Array;

  constructor(private readonly spec: Extra) { super({}); }

  private plan(raw: tfl.Shape | tfl.Shape[]) {
    const shapes = (Array.isArray(raw[0]) ? raw : [raw]) as tfl.Shape[];
    const batch = shapes[0][0];
    const info = layout(this.spec, shapes.map(s => s.slice(1) as number[]));
    return { ...info, batch };
  }

  override computeOutputShape(raw: tfl.Shape | tfl.Shape[]): tfl.Shape {
    const { shape, batch } = this.plan(raw);
    return [batch, ...shape];
  }

  override build(raw: tfl.Shape | tfl.Shape[]) {
    const { weights, shape } = this.plan(raw);
    for (const w of weights) {
      const init = w.name.endsWith('_bias') ? tfl.initializers.zeros()
        : w.name === 'coefficient' ? tfl.initializers.ones()
        : w.name === 'embeddings' ? tfl.initializers.randomUniform({ minval: -0.05, maxval: 0.05 })
        : tfl.initializers.glorotUniform({});
      this.variables.set(w.name, this.addWeight(w.name, w.shape, 'float32', init));
    }
    if (this.spec.type === 'positional_encoding') {
      const [steps, width] = shape;
      this.positions = new Float32Array(steps * width);
      for (let t = 0; t < steps; t++) {
        for (let i = 0; i < width; i++) {
          const phase = t / Math.pow(10000, 2 * Math.floor(i / 2) / width);
          this.positions[t * width + i] = i % 2 === 0 ? Math.sin(phase) : Math.cos(phase);
        }
      }
    }
    this.built = true;
  }

  private project(x: tf.Tensor, key: string) {
    const kernel = this.variables.get(key + '_kernel')!.read();
    const bias = this.variables.get(key + '_bias')!.read();
    const [batch, time, width] = x.shape as [number, number, number];
    const flat = tf.reshape(x, [batch * time, width]);
    return tf.reshape(tf.add(tf.matMul(flat, kernel), bias), [batch, time, bias.shape[0]]);
  }

  override call(inputs: tf.Tensor | tf.Tensor[]): tf.Tensor {
    const args = Array.isArray(inputs) ? inputs : [inputs];
    const [q, k = q, v = q] = args;
    const spec = this.spec;
    return tf.tidy(() => {
      switch (spec.type) {
        case 'formula_activation': return runFormula(spec.formula, { x: q, weight: this.variables.get('coefficient')?.read() });
        case 'masked_mean': {
          validateGate(k);
          const mask = tf.expandDims(k, -1);
          return tf.div(tf.sum(tf.mul(q, mask), 1), tf.maximum(tf.sum(mask, 1), 1));
        }
        case 'masked_attention': {
          const self = args.length === 2;
          const keys = self ? q : k, values = self ? q : v;
          const { gate, active } = attentionGate(args.at(-1)!, q.shape[1]!, keys.shape[1]!, spec.heads, spec.causal, self);
          const mixed = attention(this.project(q, 'query'), this.project(keys, 'key'), this.project(values, 'value'),
            spec.heads, gate);
          // Also suppress the trainable output bias when all keys for a query are masked.
          return tf.mul(this.project(mixed, 'output'), active);
        }
        case 'embedding': {
          const ids = q.dataSync();
          for (let i = 0; i < ids.length; i++) {
            ensure(Number.isInteger(ids[i]) && ids[i] >= 0 && ids[i] < spec.vocab,
              `Token ID ${ids[i]} is outside the vocabulary. Use whole numbers from 0 to ${spec.vocab - 1}.`);
          }
          return tf.gather(this.variables.get('embeddings')!.read(), tf.cast(q, 'int32'));
        }
        case 'positional_encoding':
          return tf.add(q, tf.tensor(this.positions!, q.shape.slice(1), 'float32'));
        case 'attention':
          return attention(q, k, v, 1);
        case 'self_attention': case 'multihead_attention': {
          const heads = spec.type === 'multihead_attention' ? spec.heads : 1;
          const values = attention(this.project(q, 'query'), this.project(k, 'key'), this.project(v, 'value'), heads);
          return this.project(values, 'output');
        }
      }
    });
  }
}

/** Input rank and parameter limits are checked by advancedShape before graph construction. */
export function createAdvancedLayer(layer: AdvancedLayer): tfl.layers.Layer {
  const l = parseAdvancedLayer(layer);
  if (isMathLayer(l)) return createMathLayer(l);
  if (isSpatialLayer(l)) return createSpatialLayer(l);
  switch (l.type) {
    case 'conv1d': case 'conv2d': {
      const config = {
        filters: l.filters, kernelSize: l.kernel, strides: l.stride,
        padding: l.padding, useBias: l.bias, dataFormat: 'channelsLast' as const,
      };
      return l.type === 'conv1d' ? tfl.layers.conv1d(config) : tfl.layers.conv2d(config);
    }
    case 'maxpool1d': case 'avgpool1d': case 'maxpool2d': case 'avgpool2d': {
      const config = { poolSize: l.size, strides: l.stride, padding: l.padding, dataFormat: 'channelsLast' as const };
      if (l.type === 'maxpool1d') return tfl.layers.maxPooling1d(config);
      if (l.type === 'avgpool1d') return tfl.layers.avgPooling1d(config);
      return l.type === 'maxpool2d' ? tfl.layers.maxPooling2d(config) : tfl.layers.avgPooling2d(config);
    }
    case 'globalavgpool1d': return tfl.layers.globalAveragePooling1d();
    case 'globalavgpool2d': return tfl.layers.globalAveragePooling2d({ dataFormat: 'channelsLast' });
    case 'rnn': case 'gru': case 'lstm': {
      const config = { units: l.units, returnSequences: l.returnSequences, recurrentInitializer: 'glorotUniform' as const };
      if (l.type === 'rnn') return tfl.layers.simpleRNN(config);
      const gated = { ...config, recurrentActivation: 'sigmoid' as const };
      return l.type === 'lstm' ? tfl.layers.lstm(gated) : tfl.layers.gru(gated);
    }
    case 'layernorm': return tfl.layers.layerNormalization({ axis: -1, epsilon: 1e-5 });
    case 'positional_encoding': return new SequenceLayer({ type: l.type });
    case 'masked_attention': case 'masked_mean': case 'formula_activation':
    case 'embedding': case 'attention': case 'self_attention': case 'multihead_attention':
      return new SequenceLayer(l);
  }
}

const textBlocks = new Set(['gradflow_tokenize', 'gradflow_vocabulary', 'gradflow_encode_tokens', 'gradflow_vocab_size']);

export function isAdvancedBlock(type: string): boolean {
  return textBlocks.has(type) || (type.startsWith('gradflow_') && Object.hasOwn(labels, type.slice('gradflow_'.length)));
}

type Input = (name: string, fallback?: Value) => Value;

/** Lowercase Unicode words. Apostrophes within words survive, punctuation between them does not. */
function words(value: unknown): string[] {
  ensure(typeof value === 'string', 'Tokenization needs text.');
  ensure(value.length <= 1_000_000, 'Split large texts into shorter samples before tokenization.');
  return value.normalize('NFKC').toLowerCase().match(/[\p{L}\p{M}\p{N}]+(?:['’][\p{L}\p{M}\p{N}]+)*/gu) ?? [];
}

function vocabulary(value: Value): Dictionary {
  ensure(isDictionary(value) && value.get('<pad>') === 0 && value.get('<unk>') === 1,
    'Connect a vocabulary built from training text.');
  ensure(value.size <= 65536, 'The vocabulary is too large for Embedding.');
  const seen = new Set<number>();
  for (const id of value.values()) {
    ensure(typeof id === 'number' && Number.isInteger(id) && id >= 0 && id < value.size && !seen.has(id),
      'Vocabulary IDs must be unique and consecutive starting at 0.');
    seen.add(id);
  }
  return value;
}

function textValue(block: AstBlock, input: Input): Value {
  if (block.type === 'gradflow_tokenize') return words(input('TEXT'));
  if (block.type === 'gradflow_vocab_size') return vocabulary(input('VOCABULARY')).size;
  const raw = input('TEXTS');
  const rows = Array.isArray(raw) ? raw : [raw];
  ensure(rows.length > 0 && rows.every(s => typeof s === 'string'), 'Use a string or a non-empty list of text samples.');
  let length = 0;
  for (const row of rows) {
    length += (row as string).length;
    ensure(length <= 4_194_304, 'Use a smaller batch of text samples.');
  }
  if (block.type === 'gradflow_vocabulary') {
    const result: Dictionary = new Map([['<pad>', 0], ['<unk>', 1]]);
    for (const row of rows) for (const token of words(row)) {
      if (result.has(token)) continue;
      ensure(result.size < 65536, 'A vocabulary supports up to 65,534 distinct words.');
      result.set(token, result.size);
    }
    return result;
  }
  const vocab = vocabulary(input('VOCABULARY'));
  const width = toNumber(input('LENGTH', 8), block.id, 'sequence length');
  ensure(Number.isInteger(width) && width >= 1 && width <= 65536, 'Use a whole sequence length from 1 to 65,536.');
  const shape = [rows.length, width];
  const data = new Int32Array(checkedSize(shape, block.id));
  rows.forEach((row, i) => {
    const tokens = words(row);
    for (let j = 0; j < Math.min(width, tokens.length); j++) data[i * width + j] = (vocab.get(tokens[j]) ?? 1) as number;
  });
  return { kind: 'tensor', dtype: 'int32', shape, data };
}

function defaults(type: string, key: string): number {
  switch (key) {
    case 'KERNEL': return 3;
    case 'STRIDE': return type.includes('pool') ? 2 : 1;
    case 'SIZE': case 'HEADS': return 2;
    case 'VOCAB': return 32;
    default: return 8;
  }
}

export function advancedValue(block: AstBlock, input: Input): Value {
  if (textBlocks.has(block.type)) {
    try { return textValue(block, input); }
    catch (error) {
      if (error instanceof GradflowError) throw new GradflowError(error.message, { blockId: block.id, hint: error.hint });
      throw error;
    }
  }
  const type = block.type.slice('gradflow_'.length);
  if (Object.hasOwn(mathLabels, type)) return mathValue(block, input);
  if (Object.hasOwn(spatialLabels, type)) return spatialValue(block, input);
  const number = (key: string) => toNumber(input(key, defaults(type, key)), block.id, key.toLowerCase());
  const fields = block.fields;
  const padding = fields?.PADDING ?? (type.includes('pool') ? 'valid' : 'same');
  let spec: unknown;
  switch (type) {
    case 'conv1d': case 'conv2d':
      spec = { type, filters: number('FILTERS'), kernel: number('KERNEL'), stride: number('STRIDE'),
        padding, bias: String(fields?.BIAS ?? true).toUpperCase() === 'TRUE' };
      break;
    case 'maxpool1d': case 'maxpool2d': case 'avgpool1d': case 'avgpool2d':
      spec = { type, size: number('SIZE'), stride: number('STRIDE'), padding };
      break;
    case 'rnn': case 'lstm': case 'gru':
      spec = { type, units: number('UNITS'), returnSequences: fields?.RETURN === 'sequence' };
      break;
    case 'embedding': spec = { type, vocab: number('VOCAB'), dim: number('DIM') }; break;
    case 'multihead_attention': spec = { type, heads: number('HEADS') }; break;
    case 'masked_attention': spec = { type, heads: number('HEADS'), causal: String(fields?.CAUSAL).toUpperCase() === 'TRUE' }; break;
    case 'formula_activation': spec = { type, formula: codeOf(input('FORMULA'), 'activation', block.id) }; break;
    default: spec = { type };
  }
  try {
    return parseAdvancedLayer(spec);
  } catch (error) {
    if (error instanceof GradflowError) throw new GradflowError(error.message, { blockId: block.id, hint: error.hint });
    throw error;
  }
}

/** Some PyTorch modules require adapters to preserve Gradflow's channels-last
 * ordering, return only the chosen sequence output, or pass Q/K/V separately. */
export function advancedPython(block: AstBlock, expr: (b: AstBlock | null) => string): string | undefined {
  if (!isAdvancedBlock(block.type)) return undefined;
  const type = block.type.slice('gradflow_'.length);
  if (Object.hasOwn(mathLabels, type)) return mathPython(block, expr);
  if (Object.hasOwn(spatialLabels, type)) return spatialPython(block, expr);
  const arg = (key: string) => {
    const raw = block.inputs?.[key] as { block?: AstBlock; shadow?: AstBlock } | undefined;
    const value = raw?.block ?? raw?.shadow;
    return value ? expr(value) : String(defaults(type, key));
  };
  const padding = JSON.stringify(block.fields?.PADDING === 'same' ||
    (!block.fields?.PADDING && type.startsWith('conv')) ? 'same' : 'valid');
  switch (type) {
    case 'tokenize': return `tokenize(${arg('TEXT')})`;
    case 'formula_activation': {
      const code = arg('FORMULA');
      return /\bweight\b/.test(code) ? `ParametricActivation(lambda x, weight: ${code}, init=1)` : `Elementwise(lambda x: ${code})`;
    }
    case 'masked_mean': return 'MaskedMean(dim=1)';
    case 'masked_attention': return `MaskedAttention(d_model, ${arg('HEADS')}, causal=${String(block.fields?.CAUSAL).toUpperCase() === 'TRUE' ? 'True' : 'False'})`;
    case 'vocabulary': return `build_vocabulary(${arg('TEXTS')}, pad=0, unknown=1)`;
    case 'vocab_size': return `len(${arg('VOCABULARY')})`;
    case 'encode_tokens': return `encode_tokens(${arg('TEXTS')}, ${arg('VOCABULARY')}, length=${arg('LENGTH')}).long()`;
    case 'conv1d': case 'conv2d': {
      const cls = type === 'conv1d' ? 'LazyConv1d' : 'LazyConv2d';
      const bias = String(block.fields?.BIAS ?? true).toUpperCase() === 'TRUE' ? 'True' : 'False';
      return `channels_last(nn.${cls}(${arg('FILTERS')}, ${arg('KERNEL')}, stride=${arg('STRIDE')}, bias=${bias}), padding=${padding})`;
    }
    case 'maxpool1d': case 'maxpool2d': case 'avgpool1d': case 'avgpool2d':
      return `channels_last(nn.${labels[type].slice(0, -1)}d(${arg('SIZE')}, stride=${arg('STRIDE')}), padding=${padding})`;
    case 'globalavgpool1d': return 'global_mean(dim=1)';
    case 'globalavgpool2d': return 'global_mean(dim=(1, 2))';
    case 'rnn': case 'lstm': case 'gru':
      return `sequence_output(nn.${labels[type]}(input_size, ${arg('UNITS')}, batch_first=True), return_sequences=${block.fields?.RETURN === 'sequence' ? 'True' : 'False'})`;
    case 'embedding': return `nn.Embedding(${arg('VOCAB')}, ${arg('DIM')})`;
    case 'layernorm': return 'nn.LayerNorm(d_model)';
    case 'positional_encoding': return 'SinusoidalPositionEncoding(d_model)';
    case 'attention': return 'ScaledDotProductAttention()';
    case 'self_attention': case 'multihead_attention':
      return `attention_output(nn.MultiheadAttention(d_model, ${type === 'self_attention' ? '1' : arg('HEADS')}, batch_first=True))`;
  }
}
