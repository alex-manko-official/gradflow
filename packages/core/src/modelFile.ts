/**
 * The topology version distinguishes sequential and extended models.
 * An optional trainingState ties optimizer slots to a specific fitted epoch.
 * No TF.js topology or external URIs are loaded.
 */
import { canonicalFormat } from './compatibility';
import type { LayersModel } from '@tensorflow/tfjs-layers';
import { installOptimizer, optimizerShapes, optimizerState } from './optimizerState';
import { manualState, restoreManualState } from './manual';
import { decodeFrozen, encodeFrozen, validateFrozen } from './freeze';
import { MAX_HISTORY_EPOCHS, monitors, type Schedule, type TrainingPlan } from './training';
import {
  ACTIVATIONS, LOSSES, OPTIMIZERS, EidovelError, isModel,
  type Activation, type ActivationName, type CompileSpec, type LayerSpec,
  type LossName, type Model, type OptimizerName,
} from './ir';
import { parseFormula } from './formula';
import {
  compileModel, disposeModel, installModelWeights, newModel, readModelWeights, type ModelWeight,
} from './engine';
import { inspectModel } from './network';
import { checkWeightLink, weightLinks } from './components';
import { isAdvancedLayer, parseAdvancedLayer, advancedWeights, advancedCost } from './advancedLayers';
import { imageShape, MAX_IMAGE_VALUES } from './tensor';
import { validateGraph, inputSize } from './graph';
import { connections } from './nativeNetwork';

export const MODEL_FILE_MAX_BYTES = 32 * 1024 * 1024;
const MAX_WEIGHTS = 5_000_000;
const MAX_LAYERS = 256;
const MAX_WIDTH = 65_536;
const MAX_UNITS = 4096;
const MAX_RANK = 5;
const MAX_ACTIVATIONS = 1_000_000;
const MAX_MULTIPLIES = 50_000_000;
const ENCODING = 'base64-f32le';
type Format = 'eidovel.model' | 'eidovel.weights';
type Json = Record<string, unknown>;
type WeightInfo = Omit<ModelWeight, 'values'>;

function check(ok: unknown, message: string): asserts ok {
  if (!ok) throw new EidovelError(message);
}

function object(value: unknown): Json {
  check(value && typeof value === 'object' && !Array.isArray(value), 'Expected a JSON object in the Eidovel file.');
  return value as Json;
}

function fields(data: Json, ...names: string[]) {
  check(Object.keys(data).length === names.length && names.every(k => Object.hasOwn(data, k)),
    'Missing or unexpected fields in the Eidovel file.');
}

function dimension(value: unknown, max = MAX_WIDTH): number {
  check(typeof value === 'number' && Number.isInteger(value) && value >= 1 && value <= max,
    `Expected a whole dimension between 1 and ${max}.`);
  return value;
}

function layersOf(value: unknown): LayerSpec[] {
  check(Array.isArray(value) && value.length > 0 && value.length <= MAX_LAYERS,
    `A model file must have 1–${MAX_LAYERS} layers.`);
  return value.map((entry): LayerSpec => {
    const l = object(entry);
    switch (l.type) {
      case 'linear':
        fields(l, 'type', 'units');
        return { type: 'linear', units: dimension(l.units, MAX_UNITS) };
      case 'dense':
        fields(l, 'type', 'units', 'activation');
        check(typeof l.activation === 'string' && ['relu', 'tanh', 'sigmoid', 'linear'].includes(l.activation),
          'Unknown legacy Dense activation.');
        return { type: 'dense', units: dimension(l.units, MAX_UNITS), activation: l.activation as Activation };
      case 'activation':
        fields(l, 'type', 'name');
        check(typeof l.name === 'string' && Object.hasOwn(ACTIVATIONS, l.name), 'Unknown activation layer.');
        return { type: 'activation', name: l.name as ActivationName };
      case 'batchnorm':
      case 'flatten':
        fields(l, 'type');
        return { type: l.type };
      case 'dropout':
        fields(l, 'type', 'rate');
        check(typeof l.rate === 'number' && l.rate >= 0 && l.rate < 1, 'Invalid Dropout rate.');
        return { type: 'dropout', rate: l.rate };
      case 'reshape':
        fields(l, 'type', 'shape');
        check(Array.isArray(l.shape) && l.shape.length >= 1 && l.shape.length <= MAX_RANK,
          `Reshape needs 1–${MAX_RANK} dimensions per sample.`);
        return { type: 'reshape', shape: l.shape.map(n => dimension(n)) };
      case 'merge':
        fields(l, 'type', 'op', 'axis');
        check(typeof l.op === 'string' && ['add','subtract','multiply','average','concat'].includes(l.op) &&
          typeof l.axis === 'number' && Number.isSafeInteger(l.axis), 'Invalid branch merge.');
        return { type: 'merge', op: l.op as Extract<LayerSpec, {type:'merge'}>['op'], axis: l.axis };
      default:
        if (isAdvancedLayer(l)) return parseAdvancedLayer(l);
        throw new EidovelError('Unsupported layer in the Eidovel model file.');
    }
  });
}

function compileOf(value: unknown): CompileSpec {
  const c = object(value);
  fields(c, 'optimizer', 'lr', 'loss', ...(c.headLosses === undefined ? [] : ['headLosses']),
    ...(c.lossWeights === undefined ? [] : ['lossWeights']),
    ...(c.loss === 'custom' ? ['customLoss'] : []));
  if (c.headLosses !== undefined) {
    check(Array.isArray(c.headLosses) && c.headLosses[0] === c.loss &&
      c.headLosses.every(n => typeof n === 'string' && Object.hasOwn(LOSSES, n)), 'Invalid output losses.');
  }
  check(typeof c.optimizer === 'string' && Object.hasOwn(OPTIMIZERS, c.optimizer), 'Unknown optimizer.');
  check(typeof c.loss === 'string' && (c.loss === 'custom' || Object.hasOwn(LOSSES, c.loss)), 'Unknown loss function.');
  check(typeof c.lr === 'number' && Number.isFinite(c.lr) && c.lr > 0, 'Invalid learning rate.');
  if (c.lossWeights !== undefined) {
    check(Array.isArray(c.lossWeights) && c.lossWeights.every(w => Number.isFinite(w) && w >= 0), 'Invalid loss weights.');
  }
  return { optimizer: c.optimizer as OptimizerName, lr: c.lr, loss: c.loss as LossName,
    ...(c.lossWeights && { lossWeights: c.lossWeights as number[] }),
    ...(c.loss === 'custom' && { customLoss: parseFormula(c.customLoss, 'loss') }),
    ...(c.headLosses ? { headLosses: c.headLosses as LossName[] } : {}) };
}

function namesOf(value: unknown, limit: number): string[] {
  check(Array.isArray(value) && value.length <= limit &&
    value.every(s => typeof s === 'string' && s.length <= 1024), 'Invalid feature or class names.');
  return value.slice();
}

function task(loss: LossName) {
  return loss === 'crossentropy' || loss === 'bce' ? loss : 'regression';
}

/** Includes non-parametric layers so same-sized models using different activations are distinguishable. */
function signature(layers: LayerSpec[]): string {
  return layers.map(l => {
    switch (l.type) {
      case 'linear': return 'linear:' + l.units;
      case 'dense': return 'dense:' + l.units + ':' + l.activation;
      case 'activation': return 'activation:' + l.name;
      case 'reshape': return 'reshape:' + l.shape.join('x');
      case 'dropout': return 'dropout:' + l.rate;
      default: return isAdvancedLayer(l) || l.type === 'merge' ? JSON.stringify(l) : l.type;
    }
  }).join('|');
}

const product = (shape: number[]) => shape.reduce((a, b) => a * b, 1);

/** Infer every allocation before decoding bytes or constructing a native network.
 * Dense after Reshape can multiply work even if its own kernel is tiny. */
function weightPlan(model: Model): WeightInfo[] {
  const classes = model.classNames?.length ?? 0;
  const mode = task(model.compile!.loss);
  check(mode === 'crossentropy' ? classes >= 2 : mode === 'bce' ? classes === 2 : classes === 0,
    'Class names do not match the model objective.');
  const plan: WeightInfo[] = [];
  let total = 0;
  let activations = 0;
  let multiplies = 0;
  const info = inspectModel(model);
  const graph = connections(model);
  const links = weightLinks(model);
  const sources = graph.parents.map(refs => refs.map(n => n < 0 ? graph.inputs[-n - 1] : info.layers[n].output!));
  for (const [layer, spec] of model.layers.entries()) {
    const shared = checkWeightLink(links, layer, model.layers, sources) !== undefined;
    const { input, output } = info.layers[layer];
    check(input && output, 'Missing input or output dimensions.');
    const n = product(output);
    const limit = spec.type==='patchify'||spec.type==='grid_to_tokens'||spec.type==='unpatchify'||imageShape(output) ? MAX_IMAGE_VALUES : MAX_WIDTH;
    check(Number.isSafeInteger(n) && n <= limit, 'An intermediate shape is too large for a model file.');
    activations += n;
    check(activations <= MAX_ACTIVATIONS, 'The total activation size exceeds the model limit.');
    if (spec.type === 'reshape') check(product(input) === n, 'Reshape changes the number of values.');
    const features = input.at(-1)!;
    const add = (name: string, shape: number[]) => {
      if (shared) return;
      total += product(shape);
      check(total <= MAX_WEIGHTS, `Files support up to ${MAX_WEIGHTS} float32 weights.`);
      plan.push({ layer, name, shape });
    };
    if (spec.type === 'dense' || spec.type === 'linear') {
      multiplies += features * n;
      check(multiplies <= MAX_MULTIPLIES, 'The model requires too many operations per sample.');
      const units = output.at(-1)!;
      add('kernel', [features, units]);
      add('bias', [units]);
    } else if (isAdvancedLayer(spec)) {
      const inputs = graph.parents[layer].map(n => n < 0 ? graph.inputs[-n - 1] : info.layers[n].output!);
      multiplies += advancedCost(spec, inputs);
      check(multiplies <= MAX_MULTIPLIES, 'The model requires too many operations per sample.');
      for (const w of advancedWeights(spec, inputs)) add(w.name, w.shape);
    } else if (spec.type === 'batchnorm') {
      for (const name of ['gamma', 'beta', 'moving_mean', 'moving_variance']) add(name, [features]);
    }
  }
  const losses = model.compile!.headLosses;
  check(!losses || losses.length === graph.outputs.length, 'Wrong number of output losses.');
  check(!model.compile!.lossWeights || model.compile!.lossWeights.length === graph.outputs.length, 'Wrong number of loss weights.');
  check(!model.headClasses || model.headClasses.length === graph.outputs.length, 'Wrong number of class sets.');
  graph.outputs.forEach((index, i) => {
    const shape = info.layers[index]?.output;
    const type = task(losses?.[i] ?? model.compile!.loss);
    const count = model.headClasses?.[i]?.length ?? classes;
    check(type === 'crossentropy' ? count >= 2 : type === 'bce' ? count === 2 : count === 0, 'Invalid output classes.');
    if (model.graph && type === 'regression') return;
    check((type !== 'regression' || shape?.length === 1) && shape?.at(-1) === (type === 'crossentropy' ? count : 1),
      'Output width does not match the saved classes or loss.');
  });
  return plan;
}

function checkValues(values: Float32Array, name: string) {
  check(values.every(Number.isFinite), 'Model weights must be finite.');
  if (name === 'moving_variance') check(values.every(v => v >= 0), 'Negative BatchNorm variance.');
}

function encode(weight: ModelWeight): string {
  const { values, name } = weight;
  checkValues(values, name);
  // 6,144 floats produce a multiple of three bytes, so only the last chunk needs padding.
  const chunks: string[] = [];
  for (let i = 0; i < values.length; i += 6144) {
    const size = Math.min(6144, values.length - i);
    const bytes = new Uint8Array(size * 4);
    const view = new DataView(bytes.buffer);
    for (let j = 0; j < size; j++) view.setFloat32(j * 4, values[i + j], true);
    chunks.push(btoa(String.fromCharCode(...bytes)));
  }
  return chunks.join('');
}

function decode(data: unknown, info: WeightInfo): Float32Array {
  const bytes = product(info.shape) * 4;
  check(typeof data === 'string' && data.length === 4 * Math.ceil(bytes / 3), 'Wrong weight byte count.');
  const values = new Float32Array(bytes / 4);
  const buffer = new DataView(new ArrayBuffer(4));
  let index = 0;
  for (let i = 0; i < data.length; i += 32768) {
    const chunk = data.slice(i, i + 32768);
    let raw: string;
    try {
      raw = atob(chunk);
    } catch {
      throw new EidovelError('Invalid base64 weight data.');
    }
    check(btoa(raw) === chunk && raw.length % 4 === 0, 'Invalid base64 weight padding.');
    for (let j = 0; j < raw.length; j += 4) {
      for (let k = 0; k < 4; k++) buffer.setUint8(k, raw.charCodeAt(j + k));
      values[index++] = buffer.getFloat32(0, true);
    }
  }
  check(index === values.length, 'Incomplete weight tensor.');
  checkValues(values, info.name);
  return values;
}

function checkWeight(value: unknown, info: WeightInfo) {
  const w = object(value);
  check(w.layer === info.layer && w.name === info.name && Array.isArray(w.shape) &&
    w.shape.length === info.shape.length && w.shape.every((n, i) => n === info.shape[i]),
    `Mismatched weight ${info.name} in layer ${info.layer + 1}.`);
  return w;
}

function checkFileSize(text: string) {
  check(typeof text === 'string' && text.length <= MODEL_FILE_MAX_BYTES &&
    new TextEncoder().encode(text).length <= MODEL_FILE_MAX_BYTES, 'A Eidovel model file may be at most 32 MiB.');
}

function explain(error: unknown, blockId?: string): never {
  if (error instanceof EidovelError) {
    throw new EidovelError(error.message, { blockId: blockId ?? error.blockId, hint: error.hint });
  }
  throw new EidovelError('Could not process the Eidovel model file.', {
    blockId, hint: 'Use an intact model or weights file saved by Eidovel.',
  });
}

function metadata(input: unknown, features: unknown, classes: unknown, shape?: unknown) {
  const limit=Array.isArray(shape)&&shape.every(v=>Number.isSafeInteger(v)&&v>0)&&imageShape(shape)?MAX_IMAGE_VALUES:MAX_WIDTH;
  const inputDim = dimension(input,limit);
  const featureNames = namesOf(features, limit);
  const classNames = namesOf(classes, MAX_UNITS);
  check(!featureNames.length || featureNames.length === inputDim, 'Feature names do not match the input width.');
  return { inputDim, featureNames, classNames };
}

const encodeSlots = (slots: Float32Array[]) =>
  slots.map((values, layer) => encode({ layer, name: 'slot', values, shape: [values.length] }));

function decodeSlots(slots: unknown, shapes: number[][]) {
  check(Array.isArray(slots) && slots.length === shapes.length, 'Invalid number of optimizer slots.');
  return shapes.map((shape, layer) => decode(slots[layer], { layer, name: 'slot', shape }));
}

async function saveOptimizer(model: Model) {
  const { iterations, slots } = await optimizerState(model.native as LayersModel);
  return { optimizer: model.compile!.optimizer, iterations, slots: encodeSlots(slots) };
}

async function loadOptimizer(model: Model, state: Json) {
  const seq = model.native as LayersModel;
  check(state.optimizer === model.compile!.optimizer, 'Optimizer state does not match this model.');
  await installOptimizer(seq, {
    iterations: dimension(state.iterations, 0x7fffffff),
    slots: decodeSlots(state.slots, optimizerShapes(seq)),
  });
}

async function saveTraining(model: Model) {
  const { validation, validationSeed, schedule, stopping, clipNorm, accumulate, layerRates,
    weightDecay, layerDecay, labelSmoothing, warmup, onecycle, stages } = model.training ?? {};
  return {
    epoch: model.trainedEpoch, history: model.history, ...await saveOptimizer(model),
    // Explicit validation tensors and output file destinations belong to the program.
    validation: typeof validation === 'number' ? validation : undefined,
    validationSeed: typeof validation === 'number' ? validationSeed : undefined,
    schedule, stopping, clipNorm, accumulate, layerRates, weightDecay, layerDecay, labelSmoothing, warmup, onecycle, stages,
  };
}

async function loadTraining(model: Model, value: unknown) {
  const s = object(value), h = object(s.history);
  const epochs = dimension(h.epochs, MAX_HISTORY_EPOCHS);
  const epoch = dimension(s.epoch, epochs);
  check(h.kind === 'report' && typeof h.label === 'string' && typeof h.earlyStopped === 'boolean' &&
    s.optimizer === model.compile!.optimizer, 'Training state does not match this model.');
  const series = (x: unknown, optional = false, missing = false): number[] => {
    check(Array.isArray(x) && (x.length === epochs || (optional && x.length <= epochs)), 'Invalid history length.');
    return x.map(n => {
      if (n === null && missing) return NaN;
      check(typeof n === 'number' && Number.isFinite(n), 'Invalid training metric.');
      return n;
    });
  };
  model.history = {
    kind: 'report', losses: series(h.losses), accs: series(h.accs, false, true), epochs,
    label: h.label, classes: model.classNames, validationLosses: series(h.validationLosses, true, true),
    validationAccs: series(h.validationAccs, true, true), learningRates: series(h.learningRates),
    bestEpoch: dimension(h.bestEpoch, epochs), earlyStopped: h.earlyStopped,
  };
  check(model.history.validationLosses!.length === model.history.validationAccs!.length &&
    model.history.learningRates!.every(x => x >= 0), 'Invalid validation history or learning rates.');
  const plan: TrainingPlan = {};
  if (s.clipNorm !== undefined) {
    check(typeof s.clipNorm === 'number' && Number.isFinite(s.clipNorm) && s.clipNorm >= 0, 'Invalid gradient norm limit.');
    plan.clipNorm = s.clipNorm;
  }
  if (s.accumulate !== undefined) plan.accumulate = dimension(s.accumulate, Number.MAX_SAFE_INTEGER);
  if (s.layerRates !== undefined) {
    const links = weightLinks(model);
    const rates = s.layerRates;
    check(Array.isArray(rates) && rates.length === model.layers.length &&
      rates.every((v, i) => Number.isFinite(v) && v >= 0 && v === rates[links?.[i] ?? i]), 'Invalid layer learning rates.');
    plan.layerRates = rates.slice();
  }
  if (s.weightDecay !== undefined) {
    check(typeof s.weightDecay === 'number' && Number.isFinite(s.weightDecay) && s.weightDecay >= 0, 'Invalid weight decay.');
    plan.weightDecay = s.weightDecay;
  }
  if (s.layerDecay !== undefined) {
    const links = weightLinks(model);
    const decay = s.layerDecay;
    check(Array.isArray(decay) && decay.length === model.layers.length &&
      decay.every((v, i) => (v === null || (Number.isFinite(v) && v >= 0)) && v === decay[links?.[i] ?? i]), 'Invalid group decay.');
    plan.layerDecay = decay.slice();
  }
  if (s.labelSmoothing !== undefined) {
    check(typeof s.labelSmoothing === 'number' && s.labelSmoothing >= 0 && s.labelSmoothing < 1, 'Invalid label smoothing.');
    plan.labelSmoothing = s.labelSmoothing;
  }
  if (s.warmup !== undefined) {
    const {mode, epochs} = object(s.warmup);
    check(mode === 'linear' || mode === 'cosine', 'Invalid warmup.');
    plan.warmup = {mode, epochs: dimension(epochs, Number.MAX_SAFE_INTEGER)};
  }
  if (s.onecycle !== undefined) {
    const {period, percent} = object(s.onecycle);
    const length = dimension(period, Number.MAX_SAFE_INTEGER);
    check(!plan.warmup && s.schedule === undefined && s.stages === undefined && length >= 3 &&
      typeof percent === 'number' && percent > 0 && percent < 100, 'Invalid OneCycle schedule.');
    plan.onecycle = {period: length, percent};
  }
  if (s.stages !== undefined) {
    check(s.schedule === undefined && Array.isArray(s.stages) && s.stages.length > 0 && s.stages.length <= 64,
      'Invalid learning rate stages.');
    let start = 1;
    plan.stages = s.stages.map(stage => {
      const {mode, epochs, factor} = object(stage);
      check((mode === 'linear' || mode === 'cosine' || mode === 'constant' || mode === 'exponential') &&
        typeof factor === 'number' && Number.isFinite(factor) && factor >= 0 &&
        (mode !== 'exponential' || (start > 0 && factor > 0)), 'Invalid learning rate stage.');
      start = factor;
      return {mode, epochs: dimension(epochs, Number.MAX_SAFE_INTEGER), factor};
    });
  }
  if (s.validation !== undefined) {
    check(typeof s.validation === 'number' && s.validation > 0 && s.validation < 1, 'Invalid validation split.');
    plan.validation = s.validation;
    if (s.validationSeed !== undefined) {
      check(typeof s.validationSeed === 'number' && Number.isInteger(s.validationSeed) &&
        s.validationSeed >= 0 && s.validationSeed <= 0xffffffff, 'Invalid validation seed.');
      plan.validationSeed = s.validationSeed;
    }
  }
  const monitorOf = (name: unknown) => {
    const monitor = monitors.find(m => m === name);
    check(monitor, 'Invalid training monitor.');
    return monitor;
  };
  if (s.schedule !== undefined) {
    const { kind, factor, period, minimum, monitor } = object(s.schedule);
    check(typeof kind === 'string' && ['plateau', 'exponential', 'cosine', 'step'].includes(kind) &&
      typeof factor === 'number' && factor > 0 && factor <= 1 &&
      typeof minimum === 'number' && minimum >= 0 && minimum <= model.compile!.lr, 'Invalid learning rate schedule.');
    plan.schedule = { kind: kind as Schedule['kind'], factor, period: dimension(period, Number.MAX_SAFE_INTEGER),
      minimum, monitor: monitorOf(monitor) };
  }
  if (s.stopping !== undefined) {
    const { monitor, restore, patience, delta } = object(s.stopping);
    check(typeof restore === 'boolean' && typeof delta === 'number' && delta >= 0 && Number.isFinite(delta),
      'Invalid early stopping settings.');
    plan.stopping = { monitor: monitorOf(monitor), restore, patience: dimension(patience, Number.MAX_SAFE_INTEGER), delta };
  }
  await loadOptimizer(model, s);
  model.training = Object.keys(plan).length ? plan : undefined;
  model.trainedEpoch = epoch;
}

async function save(model: Model, format: Format, blockId?: string): Promise<string> {
  try {
    check(isModel(model) && model.status === 'trained' && model.native && model.compile,
      'Train or load the model before saving it.');
    const meta = metadata(model.inputDim, model.featureNames ?? [], model.classNames ?? [],model.inputShape);
    const layers = layersOf(model.layers);
    const compile = compileOf(model.compile);
    const plan = weightPlan({ ...model, layers, compile });
    const tensors = await readModelWeights(model);
    check(tensors.length === plan.length, 'Unexpected number of weight tensors.');
    const weights = plan.map((info, i) => {
      checkWeight(tensors[i], info);
      return { ...info, data: encode(tensors[i]) };
    });
    const details = format === 'eidovel.model' ? { layers, compile, frozen: encodeFrozen(model),
      layerIds: model.layerIds?.some(Boolean) ? model.layerIds : undefined,
      layerSteps: model.graph && model.layerSteps?.some(Boolean) ? model.layerSteps : undefined,
      warmStart: model.warmStart || undefined }
      : { signature: signature(layers), task: task(compile.loss) };
    const links = weightLinks(model);
    const extended = links || model.graph || model.layers.some(isAdvancedLayer) || (model.inputShape?.length ?? 0) > 1;
    const topology = extended ? {
      ...(links && { weightLinks: links }),
      inputShape: model.inputShape ?? [meta.inputDim], graph: model.graph ?? null,
      headClasses: model.headClasses ?? null, objectives: compile.headLosses ?? [compile.loss],
    } : {};
    const trainingState = format === 'eidovel.model' && model.history && model.trainedEpoch
      ? await saveTraining(model) : undefined;
    const saved = format === 'eidovel.model' ? manualState(model) : undefined;
    const customStep = saved?.state ? { step: saved.step, slots: encodeSlots(saved.state) } : undefined;
    const optimizerStep = format === 'eidovel.model' && !trainingState && (model.native as LayersModel).optimizer.iterations
      ? await saveOptimizer(model) : undefined;
    const text = JSON.stringify({ format, version: extended ? 2 : 1, encoding: ENCODING,
      ...meta, ...topology, ...details, weights, trainingState, customStep, optimizerStep });
    checkFileSize(text);
    return text;
  } catch (error) {
    explain(error, blockId);
  }
}

function parseFile(text: string, format: Format): Json {
  checkFileSize(text);
  // A small string of nested arrays or millions of empty objects can expand
  // dramatically in JSON.parse. V1 only nests as far as weights[i].shape.
  let depth = 0;
  let separators = 0;
  let quoted = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted && c === '\\') i++;
    else if (c === '"') quoted = !quoted;
    else if (!quoted) {
      if (c === '[' || c === '{') check(++depth <= 4, 'Model JSON is nested too deeply.');
      if (c === ']' || c === '}') depth--;
      if (c === ',') check(++separators <= 100_000 + MAX_HISTORY_EPOCHS * 5, 'Too many items in the model file.');
    }
  }
  let value: unknown;
  try {
    value = JSON.parse(text);
  } catch {
    throw new EidovelError('This is not valid JSON.');
  }
  const file = object(value);
  check(canonicalFormat(file.format) === format, `Choose a .${format}.json file.`);
  check(file.version === 1 || file.version === 2, 'Unsupported Eidovel model file version.');
  check(file.encoding === ENCODING, 'Unsupported model weight encoding.');
  const details = format === 'eidovel.model' ? ['layers', 'compile'] : ['signature', 'task'];
  if (format === 'eidovel.model' && file.layerIds !== undefined) details.push('layerIds');
  if (format === 'eidovel.model' && file.version === 2 && file.layerSteps !== undefined) details.push('layerSteps');
  if (format === 'eidovel.model' && file.warmStart !== undefined) details.push('warmStart');
  if (format === 'eidovel.model' && file.trainingState !== undefined) details.push('trainingState');
  if (format === 'eidovel.model' && file.frozen !== undefined) details.push('frozen');
  if (format === 'eidovel.model' && file.customStep !== undefined) details.push('customStep');
  if (format === 'eidovel.model' && file.optimizerStep !== undefined && file.trainingState === undefined) details.push('optimizerStep');
  if (file.version === 2) details.push('inputShape', 'graph', 'headClasses', 'objectives');
  if (file.version === 2 && file.weightLinks !== undefined) details.push('weightLinks');
  fields(file, 'format', 'version', 'encoding', 'inputDim', 'featureNames', 'classNames', ...details, 'weights');
  return file;
}

function checkTarget(target: Model, candidate: Model, file: Json) {
  check(file.signature === signature(candidate.layers), 'Incompatible layers or activations in the weights file.');
  check(file.task === task(candidate.compile!.loss), 'The weights and model are for different prediction tasks.');
  if (target.inputDim !== undefined) check(target.inputDim === candidate.inputDim, 'The model expects a different input width.');
  if (target.classNames) check(target.classNames.length === candidate.classNames?.length &&
    target.classNames.every((name, i) => name === candidate.classNames?.[i]), 'Class names or their order differ.');
  if (target.featureNames) check(target.featureNames.length === candidate.featureNames?.length &&
    target.featureNames.every((name, i) => name === candidate.featureNames?.[i]), 'Feature names or their order differ.');
}

async function restore(text: string, format: Format, target?: Model, blockId?: string): Promise<Model> {
  const candidate = newModel();
  try {
    if (format === 'eidovel.weights') {
      check(isModel(target) && target.compile && (target.status === 'compiled' || target.status === 'trained'),
        'Compile a model before loading its weights.');
    }
    const file = parseFile(text, format);
    const meta = metadata(file.inputDim, file.featureNames, file.classNames,file.version===2?file.inputShape:undefined);
    const c = compileOf(target ? target.compile : file.compile);
    candidate.layers.push(...layersOf(target ? target.layers : file.layers));
    if (file.layerIds !== undefined) {
      check(Array.isArray(file.layerIds) && file.layerIds.length === candidate.layers.length &&
        file.layerIds.every(v => v === null || (typeof v === 'string' && v.length <= 1024)), 'Invalid layer references.');
      candidate.layerIds = file.layerIds.map(id => id ?? undefined);
    }
    if (file.version === 2) {
      if (file.layerSteps !== undefined) {
        check(file.graph && Array.isArray(file.layerSteps) && file.layerSteps.length === candidate.layers.length &&
          file.layerSteps.every(n => n === null || (Number.isInteger(n) && n >= 1 && n <= 256)), 'Invalid sequence steps.');
        candidate.layerSteps = file.layerSteps.slice();
      }
      if (file.weightLinks !== undefined) {
        const links = file.weightLinks;
        check(Array.isArray(links) && links.length === candidate.layers.length && links.some(n => n !== null) &&
          links.every((n, i) => n === null || (Number.isInteger(n) && n >= 0 && n <= i && links[n] === n)),
          'Invalid shared weight references.');
        candidate.weightGroups = links.map(n => n === null ? null : 'saved:' + n);
      }
      check(Array.isArray(file.inputShape), 'Missing input dimensions.');
      candidate.inputShape = inputSize(file.inputShape);
      check(product(candidate.inputShape) === meta.inputDim, 'Input dimensions do not match the file.');
      if (file.graph !== null) {
        candidate.graph = validateGraph(file.graph, candidate.layers);
        check(candidate.graph.inputs[0].join() === candidate.inputShape.join(), 'Unexpected first input shape.');
      }
      const heads = candidate.graph?.outputs.length ?? 1;
      if (file.headClasses !== null) {
        check(Array.isArray(file.headClasses) && file.headClasses.length === heads, 'Invalid output labels.');
        candidate.headClasses = file.headClasses.map(v => namesOf(v, MAX_UNITS));
        check(JSON.stringify(candidate.headClasses[0]) === JSON.stringify(meta.classNames), 'Output labels do not match.');
      } else check(heads === 1, 'Missing output metadata.');
      check(JSON.stringify(file.objectives) === JSON.stringify(c.headLosses ?? [c.loss]), 'Output losses do not match.');
    } else {
      check(!c.headLosses && !candidate.layers.some(l => isAdvancedLayer(l) || l.type === 'merge'), 'Use a version 2 file for this network.');
      candidate.inputShape = [meta.inputDim];
    }
    if (target) {
      check(JSON.stringify(target.graph) === JSON.stringify(candidate.graph), 'The branch connections do not match.');
      check(JSON.stringify(weightLinks(target)) === JSON.stringify(weightLinks(candidate)), 'Shared weight connections do not match.');
      if (target.inputShape) check(target.inputShape.join() === candidate.inputShape.join(), 'The input shapes do not match.');
    }
    compileModel(candidate, c.optimizer, c.lr, c.loss, undefined, c.customLoss);
    candidate.compile = c;
    candidate.inputDim = meta.inputDim;
    if (meta.classNames.length) candidate.classNames = meta.classNames;
    if (meta.featureNames.length) candidate.featureNames = meta.featureNames;
    if (target) checkTarget(target, candidate, file);

    const plan = weightPlan(candidate);
    const entries = file.weights;
    check(Array.isArray(entries) && entries.length === plan.length, 'Unexpected number of weight tensors.');
    const weights = plan.map((info, i) => {
      const w = checkWeight(entries[i], info);
      fields(w, 'layer', 'name', 'shape', 'data');
      return { ...info, values: decode(w.data, info) };
    });
    installModelWeights(candidate, weights, blockId);
    if (file.warmStart !== undefined) {
      check(file.warmStart === true && !file.trainingState, 'Invalid transfer starting point.');
      candidate.warmStart = true;
    }
    if (file.frozen !== undefined) decodeFrozen(candidate, file.frozen);
    if (target?.frozen) validateFrozen({ ...candidate, frozen: target.frozen });
    if (file.trainingState !== undefined) await loadTraining(candidate, file.trainingState);
    if (file.optimizerStep !== undefined) await loadOptimizer(candidate, object(file.optimizerStep));
    if (file.customStep !== undefined) {
      const step = object(file.customStep);
      const seq = candidate.native as LayersModel;
      const shapes = [...new Set(seq.trainableWeights.map(w => w.read()))].map(t => t.shape);
      restoreManualState(candidate, { step: dimension(step.step, Number.MAX_SAFE_INTEGER),
        state: decodeSlots(step.slots, shapes) });
    }
    if (!target) return candidate;

    // Commit only after every tensor is validated and installed. Keep the
    // target's identity, optimizer choice and references held by other blocks.
    disposeModel(target);
    target.native = candidate.native;
    target.history = undefined;
    target.trainedEpoch = undefined;
    delete target.warmStart;
    target.inputDim = candidate.inputDim;
    target.inputShape = candidate.inputShape;
    target.headClasses = candidate.headClasses;
    target.classNames = candidate.classNames;
    target.featureNames = candidate.featureNames;
    target.status = 'trained';
    return target;
  } catch (error) {
    disposeModel(candidate);
    explain(error, blockId);
  }
}

export function serializeModel(model: Model, blockId?: string): Promise<string> {
  return save(model, 'eidovel.model', blockId);
}

export async function restoreModel(text: string, blockId?: string): Promise<Model> {
  return restore(text, 'eidovel.model', undefined, blockId);
}

export function serializeWeights(model: Model, blockId?: string): Promise<string> {
  return save(model, 'eidovel.weights', blockId);
}

export async function restoreWeights(model: Model, text: string, blockId?: string): Promise<Model> {
  return restore(text, 'eidovel.weights', model, blockId);
}
