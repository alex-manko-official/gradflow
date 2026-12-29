import * as tf from '@tensorflow/tfjs-core';
import type { LayersModel } from '@tensorflow/tfjs-layers';
import { classNamesOf, evaluationInputs, evaluationTarget, targetTensor } from './engine';
import { objective } from './objectives';
import { asArray, type Batches } from './graph';
import { GradflowError, isModel, isTensor, layerName, type LayerSpec, type Model, type Tensor } from './ir';
import { connections, nativeInput, networkLayers, outputActivation } from './nativeNetwork';
import { createTensor } from './tensor';
import { graphMask } from './mathLayers';
import { windowAttentionMap } from './visionLayers';
export * from './imageInspection';

export interface ProbeOptions {
  /** Zero-based row within the batch. All returned examples keep a leading size of one. */
  sample?: number;
  /** When supplied, differentiate the sum of the sample losses over all outputs. */
  targets?: Batches;
  /** Without targets, select the zero-based output and flattened unit to differentiate. */
  output?: number;
  unit?: number;
  gradients?: boolean;
  /** Differentiate the active objective with respect to the selected image input. */
  imageGradient?: number;
  /** Preview hiding a single head on a decomposed value product (no weight writes). */
  muteProduct?: { layer:number; head:number };
  blockId?: string;
}

export interface ProbeWeight {
  name: string;
  value: Tensor;
  trainable: boolean;
  gradient?: Tensor;
}

export interface ProbeLayer {
  index: number;
  name: string;
  activation: Tensor;
  /** [1, heads, queries, keys], after applying padding and causal masks. */
  attention?: Tensor;
  attentionMask?: Tensor;
  attentionCausal?: boolean;
  /** Local windows are kept sparse. Axis 0 is window number, not sample. */
  windowAttention?: Tensor;
  weights: ProbeWeight[];
}

export interface ModelProbe {
  sample: number;
  inputs: Tensor[];
  /** Prediction probabilities for classification, raw outputs for regression. */
  outputs: Tensor[];
  inputGradient?: Tensor;
  targets?: Tensor[];
  loss?: number;
  objective: string;
  layers: ProbeLayer[];
}

function snapshot(t: tf.Tensor): Tensor {
  return createTensor(t.dataSync(), t.shape);
}

function sampleBatch(batch: Batches, row: number, rows: number, id?: string): Tensor[] {
  return asArray(batch).map(t => {
    if (!isTensor(t) || !rows || t.shape[0] !== rows) {
      throw new GradflowError('Use input and target tensors with the same number of samples.', { blockId: id });
    }
    const width = t.data.length / rows;
    return { ...t, shape: [1, ...t.shape.slice(1)], data: t.data.slice(row * width, (row + 1) * width),
      ...(t.lossMask && { lossMask: t.lossMask.slice(row * width, (row + 1) * width) }) };
  });
}

/** Recompute the distribution before value mixing from the very same query and key
 * activations and kernel snapshots. No new layers, hooks or optimizer variables. */
function attentionOf(spec: LayerSpec, data: Tensor[], weights: ProbeWeight[]): Tensor | undefined {
  if (spec.type !== 'attention' && spec.type !== 'self_attention' &&
      spec.type !== 'multihead_attention' && spec.type !== 'masked_attention') return;
  const masked = spec.type === 'masked_attention';
  const self = data.length === (masked ? 2 : 1);
  const heads = 'heads' in spec ? spec.heads : 1;
  const q = data[0], k = self ? q : data[1];
  const queries = q.shape[1], keys = k.shape[1];
  const project = (x: Tensor, name: string) => {
    const get = (suffix: string) => nativeInput(weights.find(w => w.name === name + suffix)!.value);
    const flat = tf.reshape(nativeInput(x), [x.shape[1], x.shape[2]]);
    const projected = spec.type === 'attention' ? flat : tf.add(tf.matMul(flat, get('_kernel')), get('_bias'));
    return tf.transpose(tf.reshape(projected, [x.shape[1], heads, -1]), [1, 0, 2]);
  };
  const query = project(q, 'query'), key = project(k, 'key');
  const scores = tf.mul(tf.matMul(query, key, false, true), 1 / Math.sqrt(query.shape[2]!));
  if (!masked) return snapshot(tf.expandDims(tf.softmax(scores), 0));

  const mask = data.at(-1)!;
  const perQuery = mask.shape.length === 3;
  const allowed = new Float32Array(queries * keys);
  for (let i = 0; i < queries; i++) {
    if (self && !perQuery && !mask.data[i]) continue;
    for (let j = 0; j < keys && (!spec.causal || j <= i); j++) {
      allowed[i * keys + j] = mask.data[(perQuery ? i * keys : 0) + j];
    }
  }
  const gate = tf.tile(tf.tensor3d(allowed, [1, queries, keys]), [heads, 1, 1]);
  const maskedScores = tf.where(tf.cast(gate, 'bool'), scores, tf.fill(scores.shape, -1e30));
  // An entirely masked query has no attention, including when all scores tie.
  return snapshot(tf.expandDims(tf.mul(tf.softmax(maskedScores), gate), 0));
}

function argmax(t: Tensor) {
  let index = 0;
  for (let i = 1; i < t.data.length; i++) if (t.data[i] > t.data[index]) index = i;
  return index;
}

/** Execute the real layers in inference mode, once, with a read-only gradient
 * tape. No references to TF.js tensors survive the enclosing tidy scope. */
export function probeModel(model: Model, inputs: Batches, options: ProbeOptions = {}): ModelProbe {
  const { sample = 0, output = 0, blockId: id, gradients = true } = options;
  const fail = (message: string): never => { throw new GradflowError(message, { blockId: id }); };
  if (!isModel(model) || !model.compile || !model.native ||
      (model.status !== 'trained' && model.status !== 'compiled')) return fail('Train or load the model before inspecting a sample.');
  const native = model.native as LayersModel;
  const compile = model.compile;
  const graph = connections(model);
  const layers = networkLayers(native);
  const rows = asArray(inputs)[0]?.shape?.[0] ?? 0;
  if (!Number.isInteger(sample) || sample < 0 || sample >= rows) return fail('Choose an existing sample in the input batch.');
  if (!Number.isInteger(output) || output < 0 || output >= graph.outputs.length) return fail('Choose an existing model output.');
  const lossAt = (i: number) => compile.headLosses?.[i] ?? compile.loss;
  const activated = (i: number) => !!outputActivation(model.layers[graph.outputs[i]]);
  // During an epoch callback a fitted network is still marked compiled.
  const view: Model = { ...model, status: 'trained' };
  const xs = evaluationInputs(view, sampleBatch(inputs, sample, rows, id), id);
  const image = options.imageGradient;
  if (image !== undefined && (!Number.isInteger(image) || xs[image]?.shape.length !== 4))
    return fail('Choose an image input to inspect pixel gradients.');
  const labels = options.targets !== undefined ? sampleBatch(options.targets, sample, rows, id) : undefined;
  if (labels && labels.length !== graph.outputs.length) return fail('Supply one target tensor for each model output.');
  const ys = labels?.map((t, i) => evaluationTarget(view, xs[0], t, i, id));
  const size = (lossAt(output) === 'bce' ? 2 : 1) *
    native.outputs[output].shape.slice(1).reduce<number>((n, dim) => n * dim!, 1);
  if (!ys && options.unit !== undefined && (!Number.isInteger(options.unit) || options.unit < 0 || options.unit >= size)) {
    return fail('Choose a unit within the selected output.');
  }

  const result: ModelProbe = { sample, inputs: xs, outputs: [], targets: ys, layers: [], objective: '' };
  try {
    tf.tidy(() => {
      const sources = xs.map(nativeInput);
      const targets = ys?.map((t, i) => targetTensor(t, lossAt(i),
        (model.headClasses?.[i] ?? model.classNames)?.length || 1, native.outputs[i].shape.slice(1) as number[], id));
      const trainable = new Set(native.trainableWeights.map(w => w.read() as tf.Variable));
      const slots = new Map<tf.Variable, ProbeWeight>();
      // Preserve the model's application order and the native order within each layer.
      const weights = layers.map(layer => layer.weights.map(w => {
        const tensor = w.read() as tf.Variable;
        const existing = slots.get(tensor);
        if (existing) return existing;
        const slot = { name: w.originalName.split('/').at(-1)!, trainable: trainable.has(tensor), value: snapshot(tensor) };
        slots.set(tensor, slot);
        return slot;
      }));
      const forward = (): tf.Scalar => {
        const values: tf.Tensor[] = [];
        layers.forEach((layer, i) => {
          const args = graph.parents[i].map(n => n < 0 ? sources[-n - 1] : values[n]);
          let value = layer.apply(args.length === 1 ? args[0] : args, { training: false }) as tf.Tensor;
          if(options.muteProduct?.layer===i){
            const head=options.muteProduct.head, heads=value.rank===4?value.shape[1]!:1;
            if(!['op_matmul','attention'].includes(model.layers[i].type)||!Number.isInteger(head)||head<0||head>=heads)
              return fail('Choose a head of an attention product.');
            const keep=new Float32Array(heads).fill(1);
            keep[head]=0;
            value=tf.mul(value,tf.tensor(keep,value.rank===4?[1,heads,1,1]:[1]));
          }
          values.push(value);
          result.layers.push({ index: i, name: layerName(model.layers[i]), weights: weights[i], activation: snapshot(value) });
        });
        const raw = graph.outputs.map(i => values[i]);
        const predictions = raw.map((t, i) => {
          if (lossAt(i) === 'crossentropy') return activated(i) ? t : tf.softmax(t);
          if (lossAt(i) === 'bce') {
            const p = activated(i) ? t : tf.sigmoid(t);
            return tf.concat([tf.sub(1, p), p], -1);
          }
          return t;
        });
        result.outputs = predictions.map((t, i) => {
          const value = snapshot(t);
          return lossAt(i) === 'crossentropy' || lossAt(i) === 'bce'
            ? { ...value, classNames: classNamesOf(model, t.shape.at(-1), i) } : value;
        });
        if (targets) {
          result.objective = targets.length > 1 ? 'Total sample loss' : 'Sample loss';
          return objective(model, targets, raw);
        }
        const prediction = result.outputs[output];
        const unit = options.unit ?? argmax(prediction);
        const label = prediction.classNames?.[unit % prediction.classNames.length];
        result.objective = 'Output ' + (output + 1) + (label !== undefined ? ' · P(' + label + ')' :
          prediction.data.length > 1 ? ' · unit ' + (unit + 1) : '');
        return tf.reshape(tf.slice(tf.reshape(predictions[output], [-1]), [unit], [1]), []) as tf.Scalar;
      };

      // Restrict the tape to parameters feeding the objective. Other outputs can
      // have an independent, disconnected branch whose derivative is exactly zero.
      const connected = new Set<number>();
      const visit = (n: number) => {
        if (n < 0 || connected.has(n)) return;
        connected.add(n);
        graph.parents[n].forEach(visit);
      };
      if (targets) graph.outputs.forEach(visit);
      else visit(graph.outputs[output]);
      const variables = [...new Set([...connected].flatMap(i =>
        layers[i].trainableWeights.map(w => w.read() as tf.Variable)))];
      if (gradients && (variables.length || image!==undefined)) {
        // TensorFlow's engine accepts both model variables and the input in a
        // single tape. Disconnected inputs/branches have an exact zero derivative.
        const sourcesToWatch = image===undefined ? variables : [...variables,sources[image]];
        const {value,grads:derivatives}=tf.engine().gradients(forward,sourcesToWatch,undefined,true);
        const grads = new Map(variables.map((v,i)=>[v,derivatives[i]]));
        if(image!==undefined){
          const dx=derivatives[variables.length];
          result.inputGradient=dx?snapshot(dx):createTensor(new Float32Array(xs[image].data.length),[...xs[image].shape]);
        }
        if (targets) result.loss = value.dataSync()[0];
        for (const [variable, slot] of slots) {
          if (!slot.trainable) continue;
          const gradient = grads.get(variable);
          slot.gradient = gradient ? snapshot(gradient) : createTensor(new Float32Array(variable.size), variable.shape);
        }
      } else {
        const value = forward();
        if (targets) result.loss = value.dataSync()[0];
        if (gradients) for (const [variable, slot] of slots) {
          if (slot.trainable) slot.gradient = createTensor(new Float32Array(variable.size), variable.shape);
        }
      }
      if (targets && !Number.isFinite(result.loss)) fail('The sample loss is not finite.');
      result.layers.forEach((layer, i) => {
        const args = graph.parents[i].map(n => n < 0 ? xs[-n - 1] : result.layers[n].activation);
        const spec = model.layers[i];
        if(spec.type==='window_attention')layer.windowAttention=snapshot(windowAttentionMap(
          nativeInput(args[0]),spec,weights[i].map(w=>nativeInput(w.value))));
        const attention = attentionOf(spec, args, weights[i]);
        if (attention) layer.attention = attention;
        // A custom attention block already exposes its exact probabilities as the
        // left operand of its value product. Preserve masks and head dimensions.
        if (model.layers[i].type === 'op_matmul' && layer.activation.shape.length === args[0].shape.length) {
          const scores = model.layers[graph.parents[i][0]];
          const a = args[0];
          if (scores?.type === 'op_masked_softmax' || (scores?.type === 'op_softmax' &&
              (scores.axis === -1 || scores.axis === a.shape.length - 2))) {
            if (a.shape.length === 3) layer.attention = { ...a, shape: [1, 1, ...a.shape.slice(1)] };
            if (a.shape.length === 4) layer.attention = a;
            if (layer.attention && scores.type === 'op_masked_softmax') {
              const parent = graph.parents[graph.parents[i][0]][1];
              const mask = parent < 0 ? xs[-parent - 1] : result.layers[parent].activation;
              layer.attentionMask = snapshot(graphMask(nativeInput(mask), layer.attention.shape.slice(1), scores.causal));
              layer.attentionCausal = scores.causal;
            }
          }
        }
      });
    });
    return result;
  } catch (e) {
    if (e instanceof GradflowError) throw e;
    throw new GradflowError('Could not inspect this sample. ' + (e as Error).message, { blockId: id });
  }
}
