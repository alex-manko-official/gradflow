/**
 * Gradflow engine: creates and trains neural networks with TensorFlow.js.
 * Everything else in the core package is framework-free; this is the only file
 * that imports tfjs. Callers must ensure a tfjs backend is registered
 * (the app imports @tensorflow/tfjs; tests import tfjs-backend-cpu).
 */
import * as tf from '@tensorflow/tfjs-core';
import * as tfl from '@tensorflow/tfjs-layers';
import {
  GradflowError,
  isDataset,
  isModel,
  isTensor,
  layerName,
  type CompileSpec,
  type Dataset,
  type LayerSpec,
  type Model,
  type Report,
  type Tensor,
  type Value,
} from './ir';
import { numCols, numRows } from './tensor';
import { splitDataset } from './datasets';

// Make sure the layers API is initialized on the shared tf object.
// (tfjs-layers registers itself on @tensorflow/tfjs-core when imported.)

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

function normaliseActivation(a: string): LayerSpec extends { activation: infer A } ? A : never {
  const s = String(a).toLowerCase().replace(/[\s_-]/g, '');
  const map: Record<string, 'relu' | 'tanh' | 'sigmoid' | 'linear'> = {
    relu: 'relu',
    tanh: 'tanh',
    sigmoid: 'sigmoid',
    linear: 'linear',
    none: 'linear',
  };
  if (!(s in map)) {
    throw new GradflowError(`Unknown activation "${a}"`, { hint: 'Use relu, tanh, sigmoid or linear.' });
  }
  return map[s] as never;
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
  const dims = Array.isArray(shape) ? shape.map((n) => Math.trunc(Number(n))) : String(shape).split(/[,×x\s]+/).filter(Boolean).map((n) => Math.trunc(Number(n)));
  if (dims.length === 0 || dims.some((d) => !Number.isFinite(d) || d < 1)) {
    throw new GradflowError(`Reshape needs a list of positive sizes like [2, 2], got ${String(shape)}`);
  }
  return { type: 'reshape', shape: dims };
}

export function addLayer(model: Model, layer: unknown): Model {
  if (!isModel(model)) throw new GradflowError('The first slot of "add layer" must be a model');
  if (!isLayerSpec(layer)) {
    throw new GradflowError('The second slot of "add layer" must be a layer block (Dense, Dropout, Flatten, Reshape)');
  }
  model.layers.push(layer);
  model.status = 'draft';
  disposeNative(model);
  return model;
}

function isLayerSpec(v: unknown): v is LayerSpec {
  return typeof v === 'object' && v !== null && typeof (v as LayerSpec).type === 'string' && !('kind' in (v as object));
}

export function compileModel(
  model: Model,
  optimizer: string,
  lr: unknown,
  loss: string,
  blocks = 1,
): Model {
  if (!isModel(model)) throw new GradflowError('compile needs a model in its first slot');
  if (model.layers.length === 0) {
    throw new GradflowError('Cannot compile an empty model', { hint: 'Add a Dense layer first.' });
  }
  const opt = String(optimizer).toLowerCase().trim() as CompileSpec['optimizer'];
  if (opt !== 'sgd' && opt !== 'adam') {
    throw new GradflowError(`Unknown optimiser "${optimizer}"`, { hint: 'Use SGD or Adam.' });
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
  else throw new GradflowError(`Unknown loss "${loss}"`, { hint: 'Use MSE or Cross-entropy.' });

  if (lossName === 'crossentropy' && blocks < 2) {
    throw new GradflowError('Cross-entropy classification needs at least 2 classes', {
      hint: 'Train on a dataset with 2+ classes.',
    });
  }

  model.compile = { optimizer: opt, lr: learningRate, loss: lossName };
  model.status = 'compiled';
  disposeNative(model);
  return model;
}

function disposeNative(model: Model): void {
  const native = model.native as { dispose?: () => void } | undefined;
  if (native && typeof native.dispose === 'function') {
    try {
      native.dispose();
    } catch {
      /* already disposed */
    }
  }
  model.native = undefined;
}

/** Validate tensor shapes before handing them to tfjs, with friendly messages. */
function validateTrainingInputs(
  x: Tensor,
  y: Tensor,
  loss: CompileSpec['loss'] | undefined,
  blockId?: string,
): { classes: number } {
  if (x.shape.length !== 2) {
    throw new GradflowError(`Training inputs must be a 2-D tensor [rows, features], got [${x.shape.join(', ')}]`, {
      blockId,
      hint: 'Use the "features of dataset" block to get inputs.',
    });
  }
  const rows = x.shape[0];
  const yRows = y.shape[0];
  if (x.shape[0] !== yRows) {
    throw new GradflowError(
      `Number of inputs (${x.shape[0]}) does not match number of labels (${yRows})`,
      { blockId, hint: 'Use features and labels from the same split (train or test).' },
    );
  }
  if (loss === 'mse') {
    // Regression targets: one number per row, shape [n] or [n, 1].
    if (!((y.shape.length === 1) || (y.shape.length === 2 && y.shape[1] === 1))) {
      throw new GradflowError(`Regression targets must be one number per row, got [${y.shape.join(', ')}]`, {
        blockId,
        hint: 'Use a 1-D tensor of targets, e.g. a column of numbers.',
      });
    }
    return { classes: 1 };
  }
  if (y.shape.length !== 1) {
    throw new GradflowError(`Training labels must be a 1-D tensor [rows] of class indices, got [${y.shape.join(', ')}]`, {
      blockId,
      hint: 'Use the "labels of dataset" block.',
    });
  }
  let maxLabel = 0;
  for (let i = 0; i < y.data.length; i++) {
    const v = Number(y.data[i]);
    if (!Number.isInteger(v) || v < 0) {
      throw new GradflowError(`Labels must be integers ≥ 0 (class indices), found ${v}`, { blockId });
    }
    if (v > maxLabel) maxLabel = v;
  }
  return { classes: maxLabel + 1 };
}

function buildCompiled(model: Model, inputDim: number, numClasses: number, blockId?: string, training = false): tfl.Sequential {
  if (!model.compile) {
    throw new GradflowError('The model is not compiled yet', {
      blockId,
      hint: 'Add a "compile model … optimiser … loss …" block before training or evaluating.',
    });
  }
  if (model.layers.length === 0) {
    throw new GradflowError('The model has no layers', { blockId, hint: 'Add at least one Dense layer.' });
  }
  // Infer input shape from the first layer.
  const first = model.layers[0];
  let inputShape: number[] = [inputDim];
  if (first.type === 'reshape') {
    const total = first.shape.reduce((a, b) => a * b, 1);
    if (total !== inputDim) {
      throw new GradflowError(`Reshape [${first.shape.join(', ')}] needs ${total} values, input has ${inputDim}`, {
        blockId,
      });
    }
    inputShape = first.shape.slice();
  }

  const seq = tfl.sequential();
  let current: number | null = inputDim;
  model.layers.forEach((layer, index) => {
    const isFirst = index === 0;
    if (layer.type === 'dense') {
      const isLast = index === model.layers.length - 1;
      let units = layer.units;
      let act: string = layer.activation;
      if (isLast) {
        if (model.compile!.loss === 'crossentropy') {
          // Last Dense layer = output layer: softmax over classes.
          units = numClasses;
          act = 'softmax';
        } else {
          // Regression: one output, linear.
          units = 1;
          act = 'linear';
        }
      }
      const cfg: Record<string, unknown> = { units, activation: act };
      if (isFirst) cfg.inputShape = inputShape;
      seq.add(tfl.layers.dense(cfg as never));
      current = units;
    } else if (layer.type === 'dropout') {
      if (isFirst) throw new GradflowError('Dropout cannot be the first layer', { blockId });
      seq.add(tfl.layers.dropout({ rate: layer.rate }));
    } else if (layer.type === 'flatten') {
      if (isFirst) seq.add(tfl.layers.flatten({ inputShape: inputShape }));
      else seq.add(tfl.layers.flatten());
      current = null;
    } else if (layer.type === 'reshape') {
      if (isFirst) {
        // Reshape as first layer is handled by inputShape; nothing to add.
        seq.add(tfl.layers.reshape({ targetShape: layer.shape, inputShape: inputShape }));
      } else {
        seq.add(tfl.layers.reshape({ targetShape: layer.shape }));
      }
      current = layer.shape.reduce((a, b) => a * b, 1);
    }
  });

  const c = model.compile;
  const opt =
    c.optimizer === 'adam'
      ? tf.train.adam(c.lr)
      : tf.train.sgd(c.lr);
  seq.compile({
    optimizer: opt,
    loss: c.loss === 'crossentropy' ? 'sparseCategoricalCrossentropy' : 'meanSquaredError',
    metrics: c.loss === 'crossentropy' ? ['accuracy'] : [],
  });
  return seq;
}

export interface TrainOptions {
  epochs: number;
  batchSize: number;
  blockId?: string;
  label?: string;
  classes?: string[];
  onEpoch?: (epoch: number, loss: number, acc: number) => void;
  /** Called before each epoch; return 'stop' to abort gracefully (keeps partial history). */
  shouldContinue?: () => boolean | Promise<boolean>;
}

function toIntLabels(y: Tensor): tf.Tensor1D {
  // tfjs-layers sparse categorical metrics call tf.floor on the labels,
  // which requires float32 in this version.
  return tf.tensor1d(Array.from(y.data, Number), 'float32');
}

export async function trainModel(
  model: Model,
  x: Tensor,
  y: Tensor,
  opts: TrainOptions,
): Promise<Report> {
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
  const { classes } = validateTrainingInputs(x, y, model.compile.loss, opts.blockId);
  // For cross-entropy we need at least 2 classes; also the last Dense must exist.
  if (model.compile.loss === 'crossentropy' && classes < 2) {
    throw new GradflowError('Cross-entropy needs at least 2 classes in the labels', {
      blockId: opts.blockId,
      hint: 'Use a classification dataset such as Iris, XOR or Spiral.',
    });
  }
  const last = [...model.layers].reverse().find((l) => l.type === 'dense');
  if (!last) {
    throw new GradflowError('The model needs at least one Dense layer', { blockId: opts.blockId });
  }

  disposeNative(model);
  if (opts.classes) model.classNames = opts.classes.slice();
  const inputDim = x.shape[1];
  let seq: tfl.Sequential;
  try {
    seq = buildCompiled(model, inputDim, classes, opts.blockId);
  } catch (e) {
    if (e instanceof GradflowError) throw e;
    throw new GradflowError(`Could not build the model: ${(e as Error).message}`, { blockId: opts.blockId });
  }
  model.native = seq;

  const xs = tf.tensor2d(Array.from(x.data, Number), [x.shape[0], inputDim], 'float32');
  const ys = model.compile.loss === 'crossentropy' ? toIntLabels(y) : tf.tensor2d(Array.from(y.data, Number), [y.shape[0], 1], 'float32');

  const losses: number[] = [];
  const accs: number[] = [];
  const label = opts.label ?? `model · ${model.layers.map(layerName).join(' → ')}`;
  let completed = 0;
  // A fresh training run always resets the model to "not yet trained" on failure.
  model.status = 'compiled';

  try {
    for (let epoch = 0; epoch < epochs; epoch++) {
      if (opts.shouldContinue && !(await opts.shouldContinue())) break;
      const history = await seq.fit(xs, ys as tf.Tensor, {
        epochs: 1,
        batchSize: Math.min(batchSize, numRows(x)),
        shuffle: true,
        verbose: 0,
      });
      const loss = Number(history.history['loss']?.[0] ?? NaN);
      const accRaw = history.history['acc'] ?? history.history['accuracy'];
      const acc = accRaw ? Number(accRaw[0]) : NaN;
      losses.push(loss);
      accs.push(acc);
      completed = epoch + 1;
      opts.onEpoch?.(completed, loss, acc);
    }
  } catch (e) {
    if (e instanceof GradflowError) throw e;
    throw new GradflowError(`Training failed: ${(e as Error).message}`, { blockId: opts.blockId });
  } finally {
    xs.dispose();
    ys.dispose();
  }

  model.status = 'trained';
  return {
    kind: 'report',
    losses,
    accs,
    epochs: completed,
    label,
    classes: opts.classes,
  };
}

export function evalPredict(model: Model, x: Tensor, blockId?: string): tf.Tensor2D {
  if (!isModel(model)) throw new GradflowError('Expected a model', { blockId });
  if (!isTensor(x)) throw new GradflowError('Expected a tensor of inputs', { blockId });
  if (x.shape.length !== 2) {
    throw new GradflowError(`Inputs must be a 2-D tensor [rows, features], got [${x.shape.join(', ')}]`, {
      blockId,
      hint: 'Use the "features of dataset" block.',
    });
  }
  if (!model.compile) {
    throw new GradflowError('The model is not compiled yet', { blockId });
  }
  // A model must be (re)trained after its architecture or compile settings change.
  if (!model.native || model.status !== 'trained') {
    throw new GradflowError('The model has not been trained yet', {
      blockId,
      hint: 'Run the "train model …" block first.',
    });
  }
  const seq = model.native as tfl.Sequential;
  const xs = tf.tensor2d(Array.from(x.data, Number), [x.shape[0], x.shape[1]], 'float32');
  try {
    const out = seq.predict(xs) as tf.Tensor;
    // Detach from the tidy scope of predict so callers own the memory.
    const detached = tf.clone(out);
    out.dispose();
    return detached as tf.Tensor2D;
  } finally {
    xs.dispose();
  }
}

export function probabilities(model: Model, x: Tensor, blockId?: string): number[][] {
  const out = evalPredict(model, x, blockId);
  try {
    const [rows, cols] = out.shape;
    const data = Array.from(out.dataSync(), Number);
    const result: number[][] = [];
    for (let r = 0; r < rows; r++) {
      const row = data.slice(r * cols, r * cols + cols);
      if (row.length > 1) {
        const sum = row.reduce((a, b) => a + b, 0) || 1;
        result.push(row.map((v) => v / sum));
      } else {
        result.push([row[0]]);
      }
    }
    return result;
  } finally {
    out.dispose();
  }
}

export function classNamesOf(model: Model, count?: number): string[] {
  const fromModel = model.classNames;
  const n = count ?? fromModel?.length ?? 2;
  if (fromModel && fromModel.length >= n) return fromModel.slice(0, n);
  return Array.from({ length: n }, (_, i) => `class ${i}`);
}

export function evaluateAccuracy(model: Model, x: Tensor, y: Tensor, blockId?: string): number {
  if (!isTensor(y) || y.shape.length !== 1) {
    throw new GradflowError('accuracy labels must be a 1-D tensor of class indices', { blockId });
  }
  if (numRows(x) !== y.shape[0]) {
    throw new GradflowError(`Input rows (${numRows(x)}) do not match label count (${y.shape[0]})`, {
      blockId,
      hint: 'Use the same split for inputs and labels.',
    });
  }
  const probs = probabilities(model, x, blockId);
  let correct = 0;
  for (let r = 0; r < probs.length; r++) {
    let best = 0;
    for (let c = 1; c < probs[r].length; c++) if (probs[r][c] > probs[r][best]) best = c;
    if (probs[r].length === 1) {
      // Regression output: treat as "correct" if within 0.5 of target.
      if (Math.abs(probs[r][0] - Number(y.data[r])) <= 0.5) correct++;
    } else if (best === Number(y.data[r])) correct++;
  }
  return probs.length === 0 ? 0 : correct / probs.length;
}

export function evaluateLoss(model: Model, x: Tensor, y: Tensor, blockId?: string): number {
  if (!model.compile) throw new GradflowError('The model is not compiled yet', { blockId });
  if (!isModel(model)) throw new GradflowError('Expected a model', { blockId });
  const probs = probabilities(model, x, blockId);
  const n = probs.length;
  if (n === 0) return NaN;
  if (model.compile.loss === 'mse') {
    let sum = 0;
    for (let r = 0; r < n; r++) {
      const target = Number(y.data[r]);
      const err = probs[r][0] - target;
      sum += err * err;
    }
    return sum / n;
  }
  // Cross-entropy (averaged)
  let sum = 0;
  for (let r = 0; r < n; r++) {
    const cls = Math.trunc(Number(y.data[r]));
    const p = Math.max(1e-9, probs[r][cls] ?? 1e-9);
    sum += -Math.log(p);
  }
  return sum / n;
}

export function confusionMatrix(model: Model, x: Tensor, y: Tensor, numClasses?: number, blockId?: string): number[][] {
  const probs = probabilities(model, x, blockId);
  const k = numClasses ?? (probs[0]?.length ?? 2);
  const m: number[][] = Array.from({ length: k }, () => Array(k).fill(0));
  for (let r = 0; r < probs.length; r++) {
    let best = 0;
    for (let c = 1; c < probs[r].length; c++) if (probs[r][c] > probs[r][best]) best = c;
    const actual = Math.trunc(Number(y.data[r]));
    if (actual >= 0 && actual < k) m[actual][Math.min(best, k - 1)]++;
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
  const testAcc = evaluateAccuracy(model, featuresTensor(test), labelsTensor(test));
  const trainAcc = evaluateAccuracy(model, x, y);
  return { model, report, trainAcc, testAcc };
}

export function featuresTensor(ds: Dataset): Tensor {
  const shape = [ds.features.length, ds.featureNames.length];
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
