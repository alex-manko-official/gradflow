import * as tf from '@tensorflow/tfjs-core';
import * as tfl from '@tensorflow/tfjs-layers';
import { createAdvancedLayer, isAdvancedLayer } from './advancedLayers';
import { asArray, inferLayer, type Batches } from './graph';
import { GradflowError, type LayerSpec, type Model, type Tensor, type Value } from './ir';
import { checkedSize, createTensor } from './tensor';
import { weightLinks, checkWeightLink } from './components';

const order = new WeakMap<tfl.LayersModel, tfl.layers.Layer[]>();
export function networkLayers(native: tfl.LayersModel) {
  return order.get(native) ?? native.layers;
}

/** TF counts every symbolic application, but a model releases each unique layer once. */
export function disposeNetwork(native: tfl.LayersModel): void {
  const built = order.get(native);
  const { refCountAfterDispose } = native.dispose();
  if (!built || refCountAfterDispose !== 0) return;
  for (const [i, layer] of built.entries()) {
    if (built.indexOf(layer) !== i) layer.dispose();
  }
  order.delete(native);
}

export function connections(model: Model) {
  return model.graph ?? {
    inputs: [model.inputShape ?? [model.inputDim!]],
    parents: model.layers.map((_, i) => [i - 1]),
    outputs: [model.layers.length - 1],
  };
}

/** Classification losses, prediction and the sample probe must agree on logits vs probabilities. */
export function outputActivation(spec: LayerSpec) {
  if (spec.type === 'op_softmax' || spec.type === 'op_masked_softmax') return 'softmax';
  return spec.type === 'activation' ? spec.name : undefined;
}

function nativeLayer(spec: LayerSpec, shape: number[], first: boolean) {
  const options = first ? { inputShape: shape } : {};
  switch (spec.type) {
    case 'linear': return tfl.layers.dense({ units: spec.units, ...options });
    case 'dense': return tfl.layers.dense({ units: spec.units, activation: spec.activation, ...options });
    case 'activation': return spec.name === 'leaky_relu' ? tfl.layers.leakyReLU({ alpha: 0.01, ...options }) :
      tfl.layers.activation({ activation: spec.name, ...options });
    case 'batchnorm': return tfl.layers.batchNormalization({ axis: -1, momentum: 0.9, epsilon: 1e-5, ...options });
    case 'dropout': return tfl.layers.dropout({ rate: spec.rate, ...options });
    case 'flatten': return shape.length === 1 ? tfl.layers.reshape({ targetShape: shape, ...options }) : tfl.layers.flatten(options);
    case 'reshape': return tfl.layers.reshape({ targetShape: spec.shape, ...options });
    case 'merge':
      if (spec.op === 'concat') return tfl.layers.concatenate({ axis: spec.axis < 0 ? spec.axis + shape.length + 1 : spec.axis + 1 });
      if (spec.op === 'subtract') return new Difference({});
      return tfl.layers[spec.op]({});
    default: return createAdvancedLayer(spec);
  }
}

class Difference extends tfl.layers.Layer {
  static className = 'BranchDifference';
  computeOutputShape(shapes: tfl.Shape[]) { return shapes[0]; }
  call(inputs: tf.Tensor[]) { return tf.sub(inputs[0], inputs[1]); }
}

export function wireModel(model: Model, classes: number, blockId?: string): tfl.LayersModel {
  const graph = connections(model);
  const links = weightLinks(model);
  const symbolic = !!model.graph || !!links || model.layers.some(l => isAdvancedLayer(l));
  const specs = model.layers.map((l, i): LayerSpec => l.type === 'dense' && !model.graph && i === model.layers.length - 1
    ? { type: 'linear', units: model.compile!.loss === 'crossentropy' ? classes : 1 } : l);
  const shapes: number[][] = [], incoming: number[][][] = [];
  let parameters = 0;
  // Validate every shape before TF allocates any trainable variables.
  specs.forEach((spec, i) => {
    const sources = graph.parents[i].map(n => n < 0 ? graph.inputs[-n - 1] : shapes[n]);
    const id = model.layerIds?.[i] ?? blockId;
    const { shape, params } = inferLayer(spec, sources, id);
    incoming.push(sources);
    if (checkWeightLink(links, i, specs, incoming, id) === undefined) {
      // Frozen parameters occupy memory too, but are omitted from trainable parameter counts.
      parameters += spec.type === 'op_parameter' ? checkedSize(shape, id) : params;
    }
    if (checkedSize(shape, id) > 1_000_000 || parameters > 5_000_000) {
      throw new GradflowError('This network is too large for the browser. Reduce the layer width or input size.', { blockId: id });
    }
    shapes.push(shape);
  });
  graph.outputs.forEach((index, i) => {
    const loss = model.compile!.headLosses?.[i] ?? model.compile!.loss;
    const width = loss === 'crossentropy' ? model.headClasses?.[i]?.length || classes : 1;
    const result = shapes[index];
    const last = specs[index];
    const activation = outputActivation(last);
    if (loss === 'crossentropy' && last.type === 'op_softmax' && last.axis !== -1 && last.axis !== result.length - 1) {
      throw new GradflowError('CrossEntropy needs Softmax along the last axis (−1).', { blockId: model.layerIds?.[index] ?? blockId });
    }
    if (activation && ((loss === 'bce' && activation !== 'sigmoid') ||
        (loss === 'crossentropy' && activation !== 'softmax'))) {
      throw new GradflowError('Output ' + (i + 1) + ' needs logits or a final ' + (loss === 'bce' ? 'Sigmoid.' : 'Softmax.'), {
        blockId: model.layerIds?.[index] ?? blockId,
        hint: 'Use the Dense output directly or change the final activation.',
      });
    }
    const classification = loss === 'bce' || loss === 'crossentropy';
    if (classification ? result.at(-1) !== width : !model.graph && (result.length !== 1 || result[0] !== width)) {
      throw new GradflowError('Output ' + (i + 1) + ' needs [' + width + '], got [' + result + '].', {
        blockId: model.layerIds?.[index] ?? blockId, hint: 'Use Flatten or global pooling before the final Dense layer.',
      });
    }
  });
  if (!symbolic) {
    const seq = tfl.sequential();
    try {
      specs.forEach((l, i) => seq.add(nativeLayer(l, incoming[i][0], !i)));
      return seq;
    } catch (e) {
      if (seq.layers.length) seq.dispose();
      throw e;
    }
  }
  const sources = graph.inputs.map(shape => tfl.input({ shape }));
  const built: tfl.layers.Layer[] = [];
  const values: tfl.SymbolicTensor[] = [];
  try {
    specs.forEach((l, i) => {
      const source = links?.[i];
      const layer = source != null && source !== i ? built[source] : nativeLayer(l, incoming[i][0], false);
      built.push(layer);
      const parents = graph.parents[i].map(n => n < 0 ? sources[-n - 1] : values[n]);
      values.push(layer.apply(parents.length === 1 ? parents[0] : parents) as tfl.SymbolicTensor);
    });
    const native = tfl.model({ inputs: sources, outputs: graph.outputs.map(i => values[i]) });
    order.set(native, built);
    return native;
  } catch (e) {
    for (const layer of built) {
      try { layer.dispose(); } catch { /* not yet built */ }
    }
    throw new GradflowError('Could not connect layer ' + built.length + '. ' + (e as Error).message,
      { blockId: model.layerIds?.[built.length - 1] ?? blockId });
  }
}

export function checkBatches(model: Model, xs: Tensor[], id?: string) {
  const { inputs, parents } = connections(model);
  if (inputs.length !== xs.length) throw new GradflowError('This model needs ' + inputs.length + ' input tensors in order.', { blockId: id });
  for (const [i, x] of xs.entries()) {
    if (x.shape[0] !== xs[0].shape[0] || !x.shape[0] || !x.data.every(Number.isFinite)) {
      throw new GradflowError('Use the same nonzero batch size and finite numbers in each input.', { blockId: id });
    }
    if (x.shape.slice(1).join() !== inputs[i].join()) {
      if (inputs[i].length === 1 && x.shape.length === 2) {
        throw new GradflowError('The model expects ' + inputs[i][0] + ' features per row, got ' + x.shape[1] + '.', { blockId: id });
      }
      throw new GradflowError('Input ' + (i + 1) + ' expects [batch, ' + inputs[i] + '], got [' + x.shape + '].', { blockId: id });
    }
  }
  model.layers.forEach((layer, i) => {
    const source = parents[i][0];
    if (layer.type === 'embedding' && source < 0) {
      const x = xs[-source - 1];
      if (!x.data.every(n => Number.isInteger(n) && n >= 0 && n < layer.vocab)) {
        throw new GradflowError('Embedding requires token indices from 0 to ' + (layer.vocab - 1) + '.', { blockId: model.layerIds?.[i] ?? id });
      }
    }
  });
}

export function nativeInput(x: Tensor): tf.Tensor {
  return tf.tensor(x.data, [...x.shape], 'float32');
}

function requireTrained(model: Model, blockId?: string) {
  if (model.status !== 'trained' || !model.native) throw new GradflowError('Train or load the model first.', { blockId });
  return model.native as tfl.LayersModel;
}

export function layerData(model: Model, number: number, key: string, id: string, xs?: Batches): Tensor {
  const native = requireTrained(model, id);
  const layers = networkLayers(native);
  const index = number - 1;
  const layer = layers[index];
  if (!Number.isInteger(index) || !layer) throw new GradflowError('Choose a layer from 1 to ' + layers.length + '.', { blockId: id });
  if (xs) {
    // Eager inference in a tidy scope avoids a second model owning the same layer variables.
    const inputs = asArray(xs);
    checkBatches(model, inputs, id);
    const { parents } = connections(model);
    const activation = tf.tidy(() => {
      const sources = inputs.map(nativeInput);
      const values: tf.Tensor[] = [];
      for (let i = 0; i <= index; i++) {
        const args = parents[i].map(n => n < 0 ? sources[-n - 1] : values[n]);
        values.push(layers[i].apply(args.length === 1 ? args[0] : args, { training: false }) as tf.Tensor);
      }
      return values[index];
    });
    try {
      checkedSize(activation.shape, id);
      return createTensor(activation.dataSync(), activation.shape);
    } finally { activation.dispose(); }
  }
  const slot = key === 'weights' ? layer.weights[0] :
    layer.weights.find(w => w.originalName.split('/').at(-1) === key);
  if (!slot) throw new GradflowError('Layer ' + number + ' has no ' + key + '.', {
    blockId: id, hint: 'Available parameters: ' + (layer.weights.map(w => w.originalName.split('/').at(-1)).join(', ') || 'none'),
  });
  const tensor = slot.read();
  return createTensor(tensor.dataSync(), tensor.shape);
}
