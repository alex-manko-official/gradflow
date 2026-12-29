/**
 * Gradflow engine: creates and trains neural networks with TensorFlow.js.
 * Callers must ensure a tfjs backend is registered
 * (the app imports @tensorflow/tfjs; tests import tfjs-backend-cpu).
 */
import * as tf from '@tensorflow/tfjs-core';
import * as tfl from '@tensorflow/tfjs-layers';
import {
  GradflowError,
  isDataset,
  isLayerSpec,
  isLayerGroup,
  isModel,
  isTensor,
  layerName,
  type Activation,
  type CompileSpec,
  type Dataset,
  type LayerSpec,
  type LossName,
  type Model,
  type Report,
  type Tensor,
  type Value,
} from './ir';
import { checkedSize, createTensor, numRows } from './tensor';
import { parseFormula, runFormula, type FormulaCode } from './formula';
import { alignPaddedInputs } from './sequenceBatch';
import { splitDataset } from './datasets';
import { StopSignal } from './ir';
import { asArray, type Batches } from './graph';
import { inspectModel } from './network';
import { controlledFit, scoreBatch } from './objectives';
import { fitNetwork, totalLoss, validationOrder, type EpochInfo } from './training';
import { clearManualState } from './manual';
import { checkBatches, connections, nativeInput, networkLayers, wireModel, disposeNetwork, outputActivation } from './nativeNetwork';

let idCounter = 0;
const nextId = (prefix: string) => `${prefix}-${++idCounter}`;

export function newModel(): Model {
  return {
    kind: 'model',
    id: nextId('model'),
    layers: [],
    compile: null,
    status: 'empty',
  };
}

/** Kept for older workspaces. New programs use an explicit linear layer. */
export function denseLayer(units: unknown, activation: string = 'relu'): LayerSpec {
  const n = Math.trunc(Number(units));
  if (!Number.isFinite(n) || n < 1 || n > 4096) {
    throw new GradflowError(`Dense layer needs a number of units between 1 and 4096, got ${String(units)}`, {
      hint: 'Try Dense 8 or Dense 32.',
    });
  }
  const act = normaliseActivation(activation);
  return { type: 'dense', units: n, activation: act };
}

function normaliseActivation(a: string): Activation {
  const s = String(a).toLowerCase().replace(/[\s_-]/g, '');
  const map: Record<string, Activation> = {
    relu: 'relu',
    tanh: 'tanh',
    sigmoid: 'sigmoid',
    linear: 'linear',
    none: 'linear',
  };
  if (!Object.hasOwn(map, s)) {
    throw new GradflowError(`Unknown activation "${a}"`, { hint: 'Use relu, tanh, sigmoid or linear.' });
  }
  return map[s];
}

export function dropoutLayer(rate: unknown): LayerSpec {
  const r = Number(rate);
  if (!Number.isFinite(r) || r < 0 || r >= 1) {
    throw new GradflowError(`Dropout rate must be between 0 and 1 (exclusive), got ${String(rate)}`, {
      hint: 'Try 0.2 for 20% dropout.',
    });
  }
  return { type: 'dropout', rate: r };
}

export function flattenLayer(): LayerSpec {
  return { type: 'flatten' };
}

export function reshapeLayer(shape: unknown): LayerSpec {
  const dims = Array.isArray(shape) ? shape.map(Number) : String(shape).split(/[,×x\s]+/).filter(Boolean).map(Number);
  if (dims.length === 0 || dims.some((d) => !Number.isSafeInteger(d) || d < 1)) {
    throw new GradflowError(`Reshape needs a list of positive sizes like [2, 2], got ${String(shape)}`);
  }
  return { type: 'reshape', shape: dims };
}

export function addLayer(model: Model, layer: unknown, blockId?: string): Model {
  if (!isModel(model)) throw new GradflowError('The first slot of "add layer" must be a model');
  if (isLayerGroup(layer)) {
    if (model.layers.length + layer.layers.length > 256) {
      throw new GradflowError('A network can contain up to 256 layers after expanding components.', { blockId });
    }
    for (const [i, spec] of layer.layers.entries()) {
      addLayer(model, spec, layer.layerIds[i] ?? blockId);
      const key = layer.weightGroups[i];
      if (key) {
        model.weightGroups ??= Array(model.layers.length).fill(null);
        model.weightGroups![model.layers.length - 1] = key;
      }
    }
    return model;
  }
  if (!isLayerSpec(layer)) {
    throw new GradflowError('Connect a layer such as Dense, ReLU or Dropout to the layer socket.');
  }
  if (model.graph) throw new GradflowError('Apply layers to the branch before creating a functional model.', { blockId });
  if (model.layers.length >= 256) throw new GradflowError('A network can contain up to 256 layers.', { blockId });
  (model.layerIds ??= Array(model.layers.length).fill(undefined)).push(blockId);
  model.weightGroups?.push(null);
  model.layers.push(layer);
  model.inputShape = undefined;
  model.compile = null;
  model.inputDim = undefined;
  model.featureNames = undefined;
  model.classNames = undefined;
  model.status = 'draft';
  disposeModel(model);
  return model;
}

export function compileModel(
  model: Model,
  optimizer: string,
  lr: unknown,
  loss: string,
  classes?: number,
  formula?: FormulaCode,
): Model {
  if (!isModel(model)) throw new GradflowError('compile needs a model in its first slot');
  if (model.layers.length === 0) {
    throw new GradflowError('Cannot compile an empty model', { hint: 'Add a Dense layer first.' });
  }
  const opt = String(optimizer).toLowerCase().trim() as CompileSpec['optimizer'];
  if (opt !== 'sgd' && opt !== 'adam' && opt !== 'rmsprop' && opt !== 'adamw') {
    throw new GradflowError(`Unknown optimiser "${optimizer}"`, { hint: 'Use SGD, Adam, AdamW or RMSprop.' });
  }
  const learningRate = Number(lr);
  if (!Number.isFinite(learningRate) || learningRate <= 0) {
    throw new GradflowError(`Learning rate must be a positive number, got ${String(lr)}`, {
      hint: 'A good start is 0.01.',
    });
  }
  const lossNameRaw = String(loss).toLowerCase().replace(/[\s_-]/g, '');
  let lossName: CompileSpec['loss'];
  if (lossNameRaw === 'mse' || lossNameRaw === 'meansquarederror' || lossNameRaw === 'meansquared') lossName = 'mse';
  else if (lossNameRaw === 'crossentropy' || lossNameRaw === 'crossentropyloss' || lossNameRaw === 'ce') lossName = 'crossentropy';
  else if (lossNameRaw === 'bce' || lossNameRaw === 'binarycrossentropy') lossName = 'bce';
  else if (lossNameRaw === 'mae' || lossNameRaw === 'meanabsoluteerror') lossName = 'mae';
  else if (lossNameRaw === 'huber') lossName = 'huber';
  else if (lossNameRaw === 'custom') lossName = 'custom';
  else throw new GradflowError(`Unknown loss "${loss}"`, { hint: 'Use MSE, MAE, Huber, BCE or CrossEntropy.' });

  if (lossName === 'crossentropy' && classes !== undefined && classes < 2) {
    throw new GradflowError('Cross-entropy classification needs at least 2 classes', {
      hint: 'Train on a dataset with 2+ classes.',
    });
  }

  if (!model.graph) validateOutput(model.layers, lossName);
  model.compile = { optimizer: opt, lr: learningRate, loss: lossName,
    ...(lossName === 'custom' && { customLoss: parseFormula(formula, 'loss') }) };
  model.classNames = undefined;
  model.status = 'compiled';
  delete model.warmStart;
  disposeModel(model);
  return model;
}

/** Release the run's tfjs resources while retaining the last inspector snapshot. */
export function disposeModel(model: Model): void {
  const native = model.native as tfl.LayersModel | undefined;
  if (native && typeof native.dispose === 'function') {
    try {
      // tfjs-layers does not own an optimizer passed in by the caller.
      try {
        native.optimizer?.dispose();
      } finally {
        disposeNetwork(native);
      }
    } catch {
      /* already disposed */
    }
  }
  model.native = undefined;
}

/** Validate tensor shapes before handing them to tfjs, with friendly messages. */
export function validateTrainingInputs(
  x: Tensor,
  y: Tensor,
  loss: LossName,
  blockId?: string,
  flexible = false,
): { classes: number } {
  if (x.shape.length < 2) {
    throw new GradflowError(`Training inputs need [batch, ...features], got [${x.shape.join(', ')}]`, {
      blockId,
      hint: 'Use the "features of dataset" block to get inputs.',
    });
  }
  const rows = x.shape[0];
  if (!rows || !x.shape[1]) throw new GradflowError('Use at least one row and one feature.', { blockId });
  const yRows = y.shape[0];
  if (x.shape[0] !== yRows) {
    throw new GradflowError(
      `Number of inputs (${x.shape[0]}) does not match number of labels (${yRows})`,
      { blockId, hint: 'Use features and labels from the same split (train or test).' },
    );
  }
  if (!x.data.every(Number.isFinite) || !y.data.every(Number.isFinite)) {
    throw new GradflowError('Inputs and targets must contain only finite numbers.', { blockId });
  }
  if (y.lossMask) {
    if (loss !== 'mse' && loss !== 'mae') {
      throw new GradflowError('A numeric target mask needs MSE or MAE. For class labels use the classification mask.', { blockId });
    }
    if (y.lossMask.length !== y.data.length || !y.lossMask.every(v => v === 0 || v === 1)) {
      throw new GradflowError('The numeric target mask must cover every target value with 0 or 1.', { blockId });
    }
  }
  if (flexible && loss !== 'bce' && loss !== 'crossentropy') return { classes: 1 };
  if (loss === 'bce') {
    if (!y.data.every(v => v === 0 || v === 1 || v === -1)) {
      throw new GradflowError('BCE needs binary labels (0 or 1) or -1 to ignore.', { blockId, hint: 'Use CrossEntropy for more than two classes.' });
    }
    return { classes: 2 };
  }
  if (loss !== 'crossentropy') {
    if (!((y.shape.length === 1) || (y.shape.length === 2 && y.shape[1] === 1))) {
      throw new GradflowError(`Targets must be one number per row, got [${y.shape.join(', ')}]`, {
        blockId,
        hint: 'Use a 1-D tensor of targets, e.g. a column of numbers.',
      });
    }
    return { classes: 1 };
  }
  let maxLabel = 0;
  for (let i = 0; i < y.data.length; i++) {
    const v = Number(y.data[i]);
    if (!Number.isInteger(v) || v < -1) {
      throw new GradflowError(`Labels must be integers ≥ 0 (class indices) or -1 to ignore, found ${v}`, { blockId });
    }
    if (v > maxLabel) maxLabel = v;
  }
  return { classes: maxLabel + 1 };
}

export function validateOutput(layers: LayerSpec[], loss: LossName, classes?: number, blockId?: string): void {
  if (!layers.some(l => l.type === 'linear' || l.type === 'dense' ||
    (l.type === 'op_parameter' && l.trainable) || (l.type === 'formula_activation' && l.formula.includes('weight')))) {
    throw new GradflowError('The model needs at least one Dense layer, trainable parameter or trainable activation.', { blockId });
  }
  const last = layers.at(-1)!;
  const activation = outputActivation(last);
  const output = activation ? layers.at(-2) : last;
  if (loss === 'crossentropy' || loss === 'bce') {
    const expected = loss === 'bce' ? 'sigmoid' : 'softmax';
    if (activation && activation !== expected) {
      throw new GradflowError(`${loss === 'bce' ? 'BCE' : 'CrossEntropy'} needs logits or a final ${expected}.`, {
        blockId, hint: 'Remove the last activation or move it before the output Dense layer.',
      });
    }
  } else if (activation === 'softmax') {
    throw new GradflowError('Softmax with a single regression output is always 1.', { blockId, hint: 'Remove the final Softmax.' });
  }
  // Old compound Dense blocks automatically chose an output size. Only a
  // *terminal* legacy block has this behaviour. New Dense blocks never resize.
  if (last.type === 'dense') return;
  if (output?.type === 'linear' || output?.type === 'dense') {
    const expected = loss === 'crossentropy' ? classes : 1;
    if ((expected !== undefined && output.units !== expected) || (loss === 'crossentropy' && output.units < 2)) {
      throw new GradflowError(`The output Dense has ${output.units} units. This loss needs ${expected ?? 'at least 2'}.`, {
        blockId, hint: loss === 'crossentropy' ? 'Use one unit per class.' : 'Use Dense(1) to predict one number per sample.',
      });
    }
  }
}

function makeOptimizer(c: CompileSpec): tf.Optimizer {
  switch (c.optimizer) {
    // Decoupled decay runs in freezeScope with the actual epoch rate, once per
    // update, so group overrides, accumulation and frozen coordinates agree.
    case 'adam': case 'adamw': return tf.train.adam(c.lr);
    case 'sgd': return tf.train.sgd(c.lr);
    case 'rmsprop': return tf.train.rmsprop(c.lr, 0.99);
  }
}

function hasOutputActivation(model: Model, index = 0): boolean {
  return !!outputActivation(model.layers[connections(model).outputs[index]]);
}

export function lossFunction(loss: LossName, activated: boolean, formula?: FormulaCode):
  'meanSquaredError' | 'meanAbsoluteError' | 'binaryCrossentropy' | 'categoricalCrossentropy' |
  ((y: tf.Tensor, pred: tf.Tensor) => tf.Tensor) {
  switch (loss) {
    case 'custom': {
      const code = parseFormula(formula, 'loss');
      return (target, pred) => runFormula(code, { pred, target });
    }
    case 'mse': return 'meanSquaredError';
    case 'mae': return 'meanAbsoluteError';
    case 'huber': return (y, pred) => tf.losses.huberLoss(y, pred, undefined, 1, tf.Reduction.NONE);
    case 'bce': return activated ? 'binaryCrossentropy' :
      (y, logits) => tf.losses.sigmoidCrossEntropy(y, logits, undefined, 0, tf.Reduction.NONE);
    case 'crossentropy': return activated ? 'categoricalCrossentropy' :
      (y, logits) => tf.losses.softmaxCrossEntropy(y, logits, undefined, 0, tf.Reduction.NONE);
  }
}

function binaryLogitAccuracy(y: tf.Tensor, logits: tf.Tensor): tf.Tensor {
  return tf.cast(tf.equal(tf.greater(logits, 0), tf.greater(y, 0.5)), 'float32');
}

export function buildCompiled(model: Model, classes: number, blockId?: string): tfl.LayersModel {
  const c = model.compile!;
  const seq = wireModel(model, classes, blockId);
  const optimizer = makeOptimizer(c);
  try {
    const losses = connections(model).outputs.map((n, i) => lossFunction(
      c.headLosses?.[i] ?? c.loss, !!outputActivation(model.layers[n]), c.customLoss));
    seq.compile({
      optimizer,
      // TF.js resolves each loss separately, including a mix of built-ins and functions.
      loss: losses.length === 1 ? losses[0] : losses as Parameters<tfl.LayersModel['compile']>[0]['loss'],
      metrics: losses.length > 1 ? [] : c.loss === 'crossentropy' ? ['accuracy'] :
        c.loss === 'bce' ? [hasOutputActivation(model) ? 'accuracy' : binaryLogitAccuracy] : [],
    });
    return seq;
  } catch (e) {
    optimizer.dispose();
    disposeNetwork(seq);
    throw e;
  }
}

/** Names relative to each layer stay stable across runs and TF.js-generated IDs. */
export interface ModelWeight {
  layer: number;
  name: string;
  shape: number[];
  values: Float32Array;
}

export function weightSlots(seq: tfl.LayersModel) {
  const layers = networkLayers(seq);
  return layers.flatMap((layer, index) => layers.indexOf(layer) !== index ? [] : layer.weights.map(variable => ({
    layer: index,
    name: variable.originalName.split('/').at(-1)!,
    variable,
  })));
}

/** Reading a layer variable borrows the live tensor. The model still owns it. */
export async function readModelWeights(model: Model): Promise<ModelWeight[]> {
  if (!model.native || model.status !== 'trained') throw new GradflowError('Train the model before saving it.');
  return Promise.all(weightSlots(model.native as tfl.LayersModel).map(async ({ layer, name, variable }) => {
    const tensor = variable.read();
    if (tensor.dtype !== 'float32') throw new GradflowError('Only float32 model weights can be saved.');
    const values = new Float32Array(await tensor.data());
    return { layer, name, shape: tensor.shape.slice(), values };
  }));
}

/** Build a fresh local Sequential from validated Gradflow layers. The original
 * model remains usable if even the very last tensor cannot be assigned. */
export function installModelWeights(model: Model, weights: ModelWeight[], blockId?: string): void {
  if (!model.compile || !model.inputDim) throw new GradflowError('Missing model settings.', { blockId });
  const classes = model.classNames?.length ?? 1;
  if (!model.graph) validateOutput(model.layers, model.compile.loss, classes, blockId);
  const seq = buildCompiled(model, classes, blockId);
  try {
    const slots = weightSlots(seq);
    if (slots.length !== weights.length) throw new GradflowError('Unexpected number of weight tensors.', { blockId });
    slots.forEach(({ layer, name, variable }, i) => {
      const saved = weights[i];
      if (saved.layer !== layer || saved.name !== name || variable.dtype !== 'float32' ||
          saved.shape.length !== variable.shape.length || saved.shape.some((n, d) => n !== variable.shape[d])) {
        throw new GradflowError(`Weight ${name} of layer ${layer + 1} does not match the model.`, { blockId });
      }
      tf.tidy(() => { variable.write(tf.tensor(saved.values, saved.shape, 'float32')); });
    });
  } catch (error) {
    disposeModel({ ...model, native: seq });
    throw error;
  }
  disposeModel(model);
  model.native = seq;
  model.status = 'trained';
}

export interface TrainOptions {
  imageLoader?: import('./imageLoader').ImageLoader;
  onBatch?: (batch:number,total:number)=>void;
  splitSeed?: number;
  /** Continue a fitted model, including its optimizer slots and epoch history. */
  resume?: boolean;
  epochs: number;
  batchSize: number;
  blockId?: string;
  label?: string;
  classes?: string[];
  onEpoch?: (epoch: number, loss: number, acc: number, info: EpochInfo) => void;
  beforeEpochReport?: (model: Model, epoch: number, info: EpochInfo) => void | Promise<void>;
  onCheckpoint?: (name: string, epoch: number) => Promise<void>;
  /** Called before each epoch; return 'stop' to abort gracefully (keeps partial history). */
  shouldContinue?: () => boolean | Promise<boolean>;
}

function checkTargetShape(y: Tensor, loss: LossName, shape: number[], id?: string) {
  const expected = [y.shape[0], ...shape.slice(0, -1)];
  if (y.shape.join() !== expected.join() && !(loss === 'bce' && y.shape.join() === [...expected, 1].join())) {
    throw new GradflowError('Classification targets need [' + expected + '] class IDs, got [' + y.shape + '].', {
      blockId: id, hint: 'Use one class ID per sample, token or pixel. The final output axis contains the class scores.',
    });
  }
}

export function targetTensor(y: Tensor, loss: LossName, classes: number, shape: number[], id?: string): tf.Tensor {
  if (loss === 'crossentropy' || loss === 'bce') {
    checkTargetShape(y, loss, shape, id);
    const full = [y.shape[0], ...shape];
    checkedSize(full, id);
    if (loss === 'bce') return tf.tensor(y.data, full, 'float32');
    // Ignored IDs map to all-zero one-hot rows. Normalize by valid positions only.
    return tf.tidy(() => tf.reshape(tf.oneHot(tf.tensor1d(Int32Array.from(y.data), 'int32'), classes), full));
  }
  const actual = y.shape.length === 1 ? [1] : y.shape.slice(1);
  if (shape.join() !== actual.join()) throw new GradflowError('Regression targets need [batch, ' + shape + '], got [' + y.shape + '].', { blockId: id });
  // Keep the mask beside its values through gathering, shuffling and validation splits.
  // Axis 1 is internal and removed before comparing targets with outputs.
  const full = [y.shape[0], ...shape];
  if (y.lossMask) return tf.tidy(() => tf.stack([
    tf.tensor(y.data, full, 'float32'), tf.tensor(y.lossMask!, full, 'float32'),
  ], 1));
  return tf.tensor(y.data, full, 'float32');
}

function alignLabels(y: Tensor, names: string[] | undefined, blockId?: string): Tensor {
  if (!names?.length || !y.classNames?.length || y.classNames.every((name, i) => name === names[i])) return y;
  const outputs = new Map(names.map((name, i) => [name, i]));
  const labels = y.classNames.map(name => outputs.get(name));
  const data = Int32Array.from(y.data, index => {
    if (index === -1) return -1;
    const label = labels[index];
    if (label === undefined) throw new GradflowError('A label refers to an unknown class.', { blockId });
    return label;
  });
  return { ...y, data, classNames: names };
}

export async function trainModel(
  model: Model,
  inputs: Batches,
  labels: Batches,
  opts: TrainOptions,
): Promise<Report> {
  const xx = alignPaddedInputs(model, asArray(inputs), opts.blockId), yy = asArray(labels).slice();
  const x = xx[0], y = yy[0];
  const id = opts.blockId;
  if (!x || !y) throw new GradflowError('Connect inputs and targets.', { blockId: id });
  if (!isModel(model)) throw new GradflowError('train needs a model', { blockId: opts.blockId });
  const epochs = Math.trunc(opts.epochs);
  const batchSize = Math.trunc(opts.batchSize);
  if (!Number.isFinite(epochs) || epochs < 1 || epochs > 2000) {
    throw new GradflowError(`Number of epochs must be between 1 and 2000, got ${String(opts.epochs)}`, {
      blockId: opts.blockId,
    });
  }
  if (!Number.isFinite(batchSize) || batchSize < 1) {
    throw new GradflowError(`Batch size must be at least 1, got ${String(opts.batchSize)}`, {
      blockId: opts.blockId,
    });
  }
  if (!model.compile) {
    throw new GradflowError('The model is not compiled yet', {
      blockId: opts.blockId,
      hint: 'Add a "compile model … optimiser … loss …" block before training.',
    });
  }
  const c = model.compile;
  const resume = opts.resume === true;
  if (opts.imageLoader) {
    if (model.training?.validation) throw new GradflowError('Set validation on the image loader instead of the model.', {blockId:id});
    if (c.loss !== 'crossentropy' || (model.graph && (model.graph.inputs.length !== 1 || model.graph.outputs.length !== 1)))
      throw new GradflowError('Train from images needs one image input and a single cross-entropy classifier.', {blockId:id});
    if (resume && (model.classNames?.length !== opts.imageLoader.classes.length ||
        model.classNames.some((name,i)=>name!==opts.imageLoader!.classes[i])))
      throw new GradflowError('Restore the original class names and order in the image loader.', {blockId:id});
  }
  const warm = resume && model.warmStart;
  if (resume) {
    if (!model.native || model.status !== 'trained' || (!warm && (!model.history || !model.trainedEpoch))) {
      throw new GradflowError('Resume needs a trained model with its optimizer and epoch history.', {
        blockId: id, hint: 'Use Load model with a training snapshot, or run Train first. Weights alone contain no epoch history.',
      });
    }
    checkBatches(model, xx, id);
    checkFeatureOrder(model, x, id);
    yy.forEach((target, i) => {
      const names = model.headClasses?.[i] ?? (i === 0 ? model.classNames : undefined);
      yy[i] = alignLabels(target, names, id);
    });
  }
  const outputs = model.graph?.outputs ?? [model.layers.length - 1];
  if (yy.length !== outputs.length) throw new GradflowError('Connect one target tensor for each of the ' + outputs.length + ' outputs.', { blockId: id });
  const lossAt = (i: number) => c.headLosses?.[i] ?? c.loss;
  const inputShape = model.graph?.inputs[0] ?? x.shape.slice(1);
  let inspection: ReturnType<typeof inspectModel> | undefined;
  const headClasses = yy.map((target, i) => {
    const loss = lossAt(i);
    const checked = validateTrainingInputs(x, target, loss, id, !!model.graph);
    const names = resume ? model.headClasses?.[i] ?? (i === 0 ? model.classNames : undefined)
      : target.classNames ?? (i === 0 ? opts.classes ?? x.classNames : undefined);
    if (resume && names?.length && checked.classes > names.length) {
      throw new GradflowError('Resume targets include an unknown class.', { blockId: id });
    }
    let classes = loss === 'crossentropy' ? Math.max(checked.classes, names?.length ?? 0) : checked.classes;
    if (loss === 'crossentropy' && (target.shape.length > 1 || target.data.includes(-1))) {
      inspection ??= inspectModel({ ...model, inputShape });
      const shape = inspection.layers[outputs[i]].output;
      if (shape) {
        checkTargetShape(target, loss, shape, id);
        const width = shape.at(-1)!;
        if (classes > width) throw new GradflowError('A class ID exceeds the ' + width + ' output classes.', { blockId: id });
        classes = width;
      }
    }
    if (classes > 4096) throw new GradflowError('This model supports up to 4096 classes.', { blockId: id });
    if (loss === 'crossentropy' && classes < 2) throw new GradflowError('Cross-entropy needs at least 2 classes in the labels', { blockId: id });
    if (loss === 'crossentropy') checkedSize([...target.shape, classes], id);
    if (classes < 2) return [];
    return names?.length === classes ? names.slice() : Array.from({ length: classes }, (_, j) => 'class ' + j);
  });
  const classes = headClasses[0].length || 1;
  if (!model.graph) validateOutput(model.layers, c.loss, classes, id);
  checkBatches({ ...model, inputShape }, xx, id);
  if (!resume) {
    disposeModel(model);
    model.history = undefined;
    model.trainedEpoch = undefined;
    model.status = 'compiled';
    model.classNames = headClasses[0].length ? headClasses[0] : undefined;
    model.headClasses = outputs.length > 1 ? headClasses : undefined;
    model.inputShape = inputShape.slice();
    model.inputDim = checkedSize(inputShape, id);
    model.featureNames = x.featureNames?.length && x.featureNames.length === model.inputDim ? x.featureNames.slice() : undefined;
  }
  const owned: tf.Tensor[] = [];
  const own = (t: tf.Tensor) => { owned.push(t); return t; };
  try {
    const seq = resume ? model.native as tfl.LayersModel : buildCompiled(model, classes, id);
    model.native = seq;
    const convert = (t: Tensor, i: number) => own(targetTensor(t, lossAt(i), headClasses[i].length || 1,
      seq.outputs[i].shape.slice(1) as number[], id));
    let xs = xx.map(t => own(nativeInput(t)));
    let ys = yy.map(convert);
    let validation: [tf.Tensor[], tf.Tensor[]] | undefined;
    const holdout = model.training?.validation;
    if (typeof holdout === 'number') {
      const n = x.shape[0];
      if (n < 2) throw new GradflowError('Validation needs at least two samples.', { blockId: id });
      const count = Math.min(n - 1, Math.max(1, Math.round(n * holdout)));
      const order = validationOrder(model.training!, n, resume, opts.splitSeed);
      const subset = (from: number, to: number) => {
        const indices = own(tf.tensor1d(order.slice(from, to), 'int32'));
        return (t: tf.Tensor) => own(tf.gather(t, indices));
      };
      const val = subset(0, count), fit = subset(count, n);
      validation = [xs.map(val), ys.map(val)];
      xs = xs.map(fit);
      ys = ys.map(fit);
    } else if (holdout) {
      const vx = alignPaddedInputs(model, asArray(holdout.x), id), vy = asArray(holdout.y);
      checkBatches(model, vx, id);
      checkFeatureOrder(model, vx[0], id);
      if (vy.length !== yy.length) throw new GradflowError('Provide validation targets for every output.', { blockId: id });
      validation = [vx.map(t => own(nativeInput(t))), vy.map((t, i) => {
        const aligned = alignLabels(t, headClasses[i], id);
        const info = validateTrainingInputs(vx[0], aligned, lossAt(i), id, !!model.graph);
        if (info.classes > (headClasses[i].length || 1)) throw new GradflowError('Unknown validation class.', { blockId: id });
        return convert(aligned, i);
      })];
    }
    const label = opts.label ?? 'model · ' + model.layers.map(layerName).join(' → ');
    delete model.warmStart;
    const report = await fitNetwork(model, seq, xs, ys, { ...opts, label, resume: resume && !warm }, validation);
    if (resume) clearManualState(model);
    if (report.epochs) model.status = 'trained';
    else disposeModel(model);
    return report;
  } catch (e) {
    // A canceled checkpoint write happens after a complete epoch.
    if (e instanceof StopSignal && model.trainedEpoch && model.history) {
      model.status = 'trained';
      throw e;
    }
    disposeModel(model);
    if (e instanceof GradflowError || e instanceof StopSignal) throw e;
    throw new GradflowError('Training failed: ' + (e as Error).message, { blockId: id });
  } finally { tf.dispose(owned); }
}

function checkFeatureOrder(model: Model, x: Tensor, blockId?: string): void {
  if (model.featureNames && x.featureNames &&
      (x.featureNames.length !== model.featureNames.length ||
       x.featureNames.some((name, i) => name !== model.featureNames![i]))) {
    throw new GradflowError('Input feature names or column order differ from training.', {
      blockId, hint: 'Use the same feature columns in the same order as the training data.',
    });
  }
}

export function outputTensors(model: Model, value: Batches, blockId?: string, normalize = false): tf.Tensor[] {
  const xs = alignPaddedInputs(model, asArray(value), blockId);
  if (!model.compile) throw new GradflowError('The model is not compiled yet', { blockId });
  if (!model.native || model.status !== 'trained') {
    throw new GradflowError('The model has not been trained yet', { blockId, hint: 'Run the train block or load a saved model first.' });
  }
  checkBatches(model, xs, blockId);
  checkFeatureOrder(model, xs[0], blockId);
  const seq = model.native as tfl.LayersModel;
  for (const out of seq.outputs) checkedSize([xs[0].shape[0], ...out.shape.slice(1) as number[]], blockId);
  return tf.tidy(() => {
    const raw = seq.predict(xs.map(nativeInput)) as tf.Tensor | tf.Tensor[];
    return asArray(raw).map((out, i) => {
      if (!normalize) return out;
      const loss = model.compile!.headLosses?.[i] ?? model.compile!.loss;
      const activation = hasOutputActivation(model, i);
      if (loss === 'crossentropy') return activation ? out : tf.softmax(out);
      if (loss === 'bce') {
        const p = activation ? out : tf.sigmoid(out);
        return tf.concat([tf.sub(1, p), p], -1);
      }
      return out;
    });
  });
}

export function evalPredict(model: Model, x: Batches, blockId?: string): tf.Tensor2D {
  const [out, ...rest] = outputTensors(model, x, blockId);
  tf.dispose(rest);
  return out as tf.Tensor2D;
}

export function predictHeads(model: Model, value: Batches, blockId?: string): Tensor[] {
  const results = outputTensors(model, value, blockId, true);
  try {
    return results.map((out, i) => ({
      ...createTensor(out.dataSync(), out.shape),
      classNames: model.headClasses?.[i] ?? model.classNames,
    }));
  } finally { tf.dispose(results); }
}

export function hasStructuredOutput(model: Model): boolean {
  const native = model.native as tfl.LayersModel | undefined;
  return !!native && native.outputs.some(t => t.shape.length > 2);
}

/** Numeric regression results stay in the target's units. */
export function regressionValues(model: Model, x: Batches, blockId?: string): number[] {
  if (model.compile?.loss === 'crossentropy' || model.compile?.loss === 'bce') {
    throw new GradflowError('Use probabilities for a classification model.', { blockId });
  }
  const out = evalPredict(model, x, blockId);
  try {
    return Array.from(out.dataSync(), Number);
  } finally {
    out.dispose();
  }
}

function requireClassifier(model: Model, blockId?: string, head = 0): void {
  if (!Number.isInteger(head) || head < 0 || head >= (model.graph?.outputs.length ?? 1)) {
    throw new GradflowError('Choose an output from 1 to ' + (model.graph?.outputs.length ?? 1) + '.', { blockId });
  }
  const loss = model.compile?.headLosses?.[head] ?? model.compile?.loss;
  if (loss && loss !== 'crossentropy' && loss !== 'bce') {
    throw new GradflowError('This block needs a classification model.', {
      blockId, hint: model.graph?.outputs.length && model.graph.outputs.length > 1
        ? 'Select a classification output in Inside the network.'
        : 'Use predict for numeric predictions or loss for regression error.',
    });
  }
}

export function probabilities(model: Model, x: Batches, blockId?: string, head = 0): number[][] {
  requireClassifier(model, blockId, head);
  const outputs = outputTensors(model, x, blockId, true);
  try {
    const out = outputs[head];
    return tf.tidy(() => tf.reshape(out, [-1, out.shape.at(-1)!]).arraySync() as number[][]);
  } finally { tf.dispose(outputs); }
}

export function classNamesOf(model: Model, count?: number, head = 0): string[] {
  const fromModel = model.headClasses?.[head] ?? model.classNames;
  const n = count ?? fromModel?.length ?? 2;
  if (fromModel && fromModel.length >= n) return fromModel.slice(0, n);
  return Array.from({ length: n }, (_, i) => `class ${i}`);
}

export function evaluateAccuracy(model: Model, x: Batches, y: Tensor, blockId?: string, head = 0): number {
  requireClassifier(model, blockId, head);
  const xs = evaluationInputs(model, x, blockId);
  y = evaluationTarget(model, xs[0], y, head, blockId);
  const probs = probabilities(model, xs, blockId, head);
  let correct = 0, count = 0;
  for (let r = 0; r < probs.length; r++) {
    if (y.data[r] === -1) continue;
    count++;
    let best = 0;
    for (let c = 1; c < probs[r].length; c++) if (probs[r][c] > probs[r][best]) best = c;
    if (best === Number(y.data[r])) correct++;
  }
  return count ? correct / count : 0;
}

export function evaluationInputs(model: Model, x: Batches, blockId?: string): Tensor[] {
  if (!isModel(model) || !model.compile || !model.native || model.status !== 'trained') {
    throw new GradflowError('Train the model before evaluating it.', { blockId });
  }
  const xs = alignPaddedInputs(model, asArray(x), blockId);
  if (!xs.every(isTensor)) throw new GradflowError('Evaluation needs input tensors.', { blockId });
  checkBatches(model, xs, blockId);
  checkFeatureOrder(model, xs[0], blockId);
  return xs;
}

export function evaluationTarget(model: Model, x: Tensor, y: Tensor, head: number, blockId?: string): Tensor {
  if (!isTensor(y)) throw new GradflowError('Evaluation needs a target tensor for each output.', { blockId });
  const loss = model.compile!.headLosses?.[head] ?? model.compile!.loss;
  const names = model.headClasses?.[head] ?? model.classNames;
  const aligned = alignLabels(y, names, blockId);
  const { classes } = validateTrainingInputs(x, aligned, loss, blockId, !!model.graph);
  const width = names?.length || 1;
  if (classes > width) throw new GradflowError('A label refers to an unknown class.', { blockId });
  if (loss === 'crossentropy' || loss === 'bce') {
    // Timeline captures deliberately retain the topology without native weights.
    const native = model.native as tfl.LayersModel | undefined;
    const shape = native ? native.outputs[head].shape.slice(1) as number[]
      : inspectModel(model).layers[connections(model).outputs[head]].output;
    if (shape) checkTargetShape(aligned, loss, shape, blockId);
    checkedSize([aligned.data.length, width], blockId);
  }
  return aligned;
}

/** Use the same loss functions for reporting and fitting, including stable logits. */
export function evaluateLoss(model: Model, x: Batches, y: Batches, blockId?: string): number {
  const xs = evaluationInputs(model, x, blockId);
  const ys = asArray(y);
  const seq = model.native as tfl.LayersModel;
  if (ys.length !== seq.outputs.length) {
    throw new GradflowError('Provide one target tensor for each of the ' + seq.outputs.length + ' outputs.', { blockId });
  }
  return tf.tidy(() => {
    const targets = ys.map((t, i) => {
      const aligned = evaluationTarget(model, xs[0], t, i, blockId);
      const loss = model.compile!.headLosses?.[i] ?? model.compile!.loss;
      const classes = (model.headClasses?.[i] ?? model.classNames)?.length || 1;
      return targetTensor(aligned, loss, classes, seq.outputs[i].shape.slice(1) as number[], blockId);
    });
    const inputs = xs.map(nativeInput);
    return controlledFit(model, seq, targets) ? scoreBatch(model, seq, inputs, targets).loss : totalLoss(seq, inputs, targets);
  });
}

export function confusionMatrix(model: Model, x: Batches, y: Tensor, numClasses?: number, blockId?: string, head = 0): number[][] {
  requireClassifier(model, blockId, head);
  const xs = evaluationInputs(model, x, blockId);
  y = evaluationTarget(model, xs[0], y, head, blockId);
  const probs = probabilities(model, xs, blockId, head);
  const k = numClasses ?? (probs[0]?.length ?? 2);
  if (k !== probs[0].length) {
    throw new GradflowError(`Expected ${probs[0].length} classes in the confusion matrix, got ${k}.`, { blockId });
  }
  checkedSize([k, k], blockId);
  const m: number[][] = Array.from({ length: k }, () => Array(k).fill(0));
  for (let r = 0; r < probs.length; r++) {
    if (y.data[r] === -1) continue;
    let best = 0;
    for (let c = 1; c < probs[r].length; c++) if (probs[r][c] > probs[r][best]) best = c;
    m[y.data[r]][best]++;
  }
  return m;
}

/** High-level helper used by tests and demos: train a model on a dataset. */
export async function quickTrain(dataset: Dataset, opts: {
  layers: LayerSpec[];
  optimizer?: CompileSpec['optimizer'];
  lr?: number;
  loss?: CompileSpec['loss'];
  epochs?: number;
  batchSize?: number;
  testFraction?: number;
  onEpoch?: (epoch: number, loss: number, acc: number) => void;
  shouldContinue?: () => boolean | Promise<boolean>;
}): Promise<{
  model: Model;
  report: Report;
  trainAcc: number;
  testAcc: number;
}> {
  if (!isDataset(dataset)) throw new GradflowError('quickTrain needs a dataset');
  const { train, test } = splitDataset(dataset, opts.testFraction ?? 0.2, () => 0.5);
  const x = featuresTensor(train);
  const y = labelsTensor(train);
  const model = newModel();
  for (const l of opts.layers) addLayer(model, l);
  compileModel(model, opts.optimizer ?? 'adam', opts.lr ?? 0.01, opts.loss ?? 'crossentropy', dataset.classes.length);
  const report = await trainModel(model, x, y, {
    epochs: opts.epochs ?? 60,
    batchSize: opts.batchSize ?? 16,
    onEpoch: opts.onEpoch,
    shouldContinue: opts.shouldContinue,
    classes: dataset.classes,
    label: dataset.name,
  });
  const classification = model.compile?.loss === 'crossentropy' || model.compile?.loss === 'bce';
  const testAcc = classification ? evaluateAccuracy(model, featuresTensor(test), labelsTensor(test)) : NaN;
  const trainAcc = classification ? evaluateAccuracy(model, x, y) : NaN;
  return { model, report, trainAcc, testAcc };
}

export function featuresTensor(ds: Dataset): Tensor {
  const shape = [ds.features.length, ...(ds.sampleShape ?? [ds.featureNames.length])];
  checkedSize(shape);
  const flat: number[] = [];
  for (const row of ds.features) for (const v of row) flat.push(v);
  return {
    kind: 'tensor',
    dtype: 'float32',
    shape,
    data: new Float32Array(flat),
    featureNames: ds.featureNames.slice(),
    classNames: ds.classes.slice(),
  };
}

export function labelsTensor(ds: Dataset): Tensor {
  if (ds.classes.length === 0) return createTensor(ds.labels, [ds.labels.length]);
  return {
    kind: 'tensor',
    dtype: 'int32',
    shape: [ds.labels.length],
    data: new Int32Array(ds.labels),
    classNames: ds.classes.slice(),
  };
}

export function shapeOfValue(v: Value): string {
  if (isTensor(v)) return `[${v.shape.join(', ')}]`;
  if (isDataset(v)) return `${v.features.length} rows × ${v.featureNames.length} features`;
  if (isModel(v)) return `${v.layers.length} layers`;
  return '';
}
