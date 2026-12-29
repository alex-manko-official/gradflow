import * as tf from '@tensorflow/tfjs-core';
import type { LayersModel } from '@tensorflow/tfjs-layers';
import { GradflowError, isDataset, isModel, isReport, isTensor, toNumber,
  type Model, type Report, type Value, type Dataset } from './ir';
import { batches, type Batches } from './graph';
import { seededRandom, shuffleDataset } from './datasets';
import type { AstBlock } from './interpreter';
import type { TrainOptions } from './engine';
import { checkFileName } from './files';
import { installOptimizer, optimizerState, type OptimizerState } from './optimizerState';
import { freezeScope, validateFrozen } from './freeze';
import { weightLinks } from './components';
import { controlledFit, controlledEpoch, scoreBatch } from './objectives';
import { streamEpoch } from './streamFit';

export const MAX_HISTORY_EPOCHS = 100_000;

export const monitors = ['val_loss', 'val_acc', 'loss', 'acc'] as const;
type Monitor = typeof monitors[number];
export type Schedule = { kind: 'step' | 'exponential' | 'plateau' | 'cosine'; factor: number; period: number; minimum: number; monitor: Monitor };
export type Ramp = 'linear' | 'cosine';
export type Stage = {mode: Ramp | 'constant' | 'exponential'; epochs: number; factor: number};
export interface TrainingPlan {
  labelSmoothing?: number;
  weightDecay?: number;
  /** null entries inherit the global decay, including the default for AdamW. */
  layerDecay?: (number | null)[];
  warmup?: { mode: Ramp; epochs: number };
  onecycle?: { period: number; percent: number };
  stages?: Stage[];
  clipNorm?: number;
  accumulate?: number;
  layerRates?: number[];
  validationSeed?: number;
  validation?: { x: Batches; y: Batches } | number;
  stopping?: { monitor: Monitor; patience: number; delta: number; restore: boolean };
  checkpoint?: { monitor: Monitor; name: string };
  schedule?: Schedule;
}

type Input = (name: string, fallback?: Value) => Value;

/** Reuse the same held-out rows on Resume without storing all row indices. */
export function validationOrder(plan: TrainingPlan, count: number, resume: boolean, seed?: number): Int32Array {
  if (!resume || plan.validationSeed === undefined) plan.validationSeed = seed ?? Math.floor(Math.random() * 0x100000000);
  const random = seededRandom(plan.validationSeed);
  const order = Int32Array.from({ length: count }, (_, i) => i);
  for (let i = count - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [order[i], order[j]] = [order[j], order[i]];
  }
  return order;
}

export function configureTraining(block: AstBlock, input: Input) {
  const { id, type, fields } = block;
  const fail = (message: string): never => { throw new GradflowError(message, { blockId: id }); };
  const model = input('MODEL');
  if (!isModel(model)) return fail('Connect the model you want to train.');
  const plan = model.training ??= {} as TrainingPlan;
  const monitor = String(fields?.MONITOR ?? 'val_loss') as Monitor;
  if (!monitors.includes(monitor)) fail('Choose a training or validation metric.');
  const num = (name: string, fallback: number) => toNumber(input(name, fallback), id, name.toLowerCase());
  const count = (name: string, fallback: number) => {
    const n = num(name, fallback);
    return Number.isInteger(n) && n >= 1 ? n : fail('Choose a positive whole number of epochs.');
  };
  const nonNegative = (name: string, fallback: number) => {
    const n = num(name, fallback);
    return Number.isFinite(n) && n >= 0 ? n : fail('Choose a non-negative ' + name.toLowerCase() + '.');
  };
  if (type === 'gradflow_fit_weight') {
    if (!model.compile) return fail('Compile the model before setting output loss weights.');
    const width = model.graph?.outputs.length ?? 1;
    const index = num('INDEX', 1);
    if (!Number.isInteger(index) || index < 1 || index > width) fail('Choose an output from 1 to ' + width + '.');
    const lossWeights = model.compile.lossWeights?.slice() ?? Array<number>(width).fill(1);
    lossWeights[index - 1] = nonNegative('WEIGHT', 1);
    model.compile = { ...model.compile, lossWeights };
  } else if (type === 'gradflow_fit_gradient') {
    const steps = num('ACCUMULATE', 1);
    if (!Number.isSafeInteger(steps) || steps < 1) fail('Accumulate a positive whole number of batches.');
    plan.clipNorm = nonNegative('CLIP', 1);
    plan.accumulate = steps;
  } else if (type === 'gradflow_fit_smoothing') {
    const amount = nonNegative('AMOUNT', 0.05);
    if (amount >= 1) fail('Label smoothing needs a fraction from 0 to less than 1.');
    if (model.compile && !(model.compile.headLosses ?? [model.compile.loss]).some(v => v === 'bce' || v === 'crossentropy'))
      fail('Use label smoothing with cross-entropy or binary classification.');
    plan.labelSmoothing = amount;
  } else if (type === 'gradflow_fit_decay') {
    plan.weightDecay = nonNegative('DECAY', 0.01);
  } else if (type === 'gradflow_fit_warmup') {
    const mode = String(fields?.MODE ?? 'linear');
    if (mode !== 'linear' && mode !== 'cosine') return fail('Choose linear or cosine warmup.');
    disallowCycle(plan, id);
    plan.warmup = {mode, epochs: count('EPOCHS', 3)};
  } else if (type === 'gradflow_fit_onecycle') {
    const period = count('PERIOD', 20), percent = num('PERCENT', 30);
    if (period < 3 || !(percent > 0 && percent < 100)) fail('OneCycle needs at least 3 epochs and a peak strictly between 0 and 100 percent.');
    if (plan.warmup || plan.stages) fail('OneCycle already includes warmup and decay. Clear other stages first.');
    delete plan.schedule;
    plan.onecycle = {period, percent};
  } else if (type === 'gradflow_fit_stage') {
    disallowCycle(plan, id);
    const mode = String(fields?.MODE ?? 'cosine');
    if (!['linear','cosine','constant','exponential'].includes(mode)) fail('Choose a supported schedule stage.');
    const factor = nonNegative('FACTOR', 0.1);
    if ((plan.stages?.length ?? 0) >= 64) fail('Use up to 64 learning rate stages.');
    if (mode === 'exponential' && (!factor || plan.stages?.at(-1)?.factor === 0)) fail('Exponential stages need positive starting and ending rates.');
    const stages = plan.stages ??= [];
    stages.push({mode: mode as Stage['mode'], epochs: count('EPOCHS', 5), factor});
    delete plan.schedule;
  } else if (type === 'gradflow_fit_group' || type === 'gradflow_fit_group_decay') {
    const first = num('FIRST', 1), last = num('LAST', 1);
    const count = model.layers.length;
    if (!Number.isInteger(first) || !Number.isInteger(last) || first < 1 || first > last || last > count) {
      fail('Choose a range from layer 1 to ' + count + ' in order.');
    }
    const links = weightLinks(model);
    const selected = new Set<number>();
    for (let i = first - 1; i < last; i++) selected.add(links?.[i] ?? i);
    if (type === 'gradflow_fit_group_decay') {
      const decay = nonNegative('DECAY', 0);
      const groups = plan.layerDecay ?? Array<number | null>(count).fill(null);
      plan.layerDecay = groups.map((v, i) => selected.has(links?.[i] ?? i) ? decay : v);
    } else {
      const scale = nonNegative('SCALE', 0.1);
      const rates = plan.layerRates ?? Array<number>(count).fill(1);
      plan.layerRates = rates.map((v, i) => selected.has(links?.[i] ?? i) ? scale : v);
    }
  } else if (type === 'gradflow_fit_validation') {
    const percent = num('PERCENT', 20);
    if (percent <= 0 || percent >= 100) fail('Choose a validation percentage between 0 and 100.');
    plan.validation = percent / 100;
  } else if (type === 'gradflow_fit_holdout') {
    plan.validation = { x: batches(input('X'), id), y: batches(input('Y'), id) };
  } else if (type === 'gradflow_fit_stopping') {
    const delta = num('DELTA', 0.001);
    if (delta < 0) fail('Minimum improvement cannot be negative.');
    plan.stopping = { monitor, patience: count('PATIENCE', 10), delta, restore: String(fields?.RESTORE ?? true).toUpperCase() === 'TRUE' };
  } else if (type === 'gradflow_fit_checkpoint') {
    const name = checkFileName(input('FILE', 'best_model'), id);
    if (!name) fail('Name the best model file.');
    plan.checkpoint = { name, monitor };
  } else if (type === 'gradflow_fit_reset') {
    model.training = undefined;
    if (model.compile?.lossWeights) {
      const { lossWeights, ...compile } = model.compile;
      model.compile = compile;
    }
  } else {
    const kind = type.slice('gradflow_fit_'.length) as Schedule['kind'];
    if (!['step', 'exponential', 'plateau', 'cosine'].includes(kind)) fail('Unknown learning rate schedule.');
    const factor = num('FACTOR', 0.5), minimum = num('MINIMUM', 0);
    if (factor <= 0 || factor > 1 || minimum < 0) fail('Use a factor above 0 and at most 1, and a non-negative minimum rate.');
    plan.schedule = { kind, factor, minimum, period: count('PERIOD', 5), monitor };
    delete plan.onecycle;
    delete plan.stages;
  }
}

function disallowCycle(plan: TrainingPlan, id: string) {
  if (plan.onecycle) throw new GradflowError('OneCycle is already a complete schedule. Clear it before adding stages.', {blockId:id});
}

/** Epochs are zero-based, including on Resume. The compile rate is the peak for
 * OneCycle and the reference for stage factors. No schedule depends on fit length. */
export function scheduledRate(plan: TrainingPlan, initial: number, epoch: number, plateauRate = initial) {
  const {warmup, onecycle, stages, schedule} = plan;
  const cosine = (t: number) => (1 - Math.cos(Math.PI * t)) / 2;
  if (onecycle) {
    const last = onecycle.period - 1;
    const peak = Math.max(1, Math.min(last - 1, Math.round(onecycle.percent * last / 100)));
    if (epoch <= peak) return initial * (1 + 24 * cosine(epoch / peak)) / 25;
    const t = Math.min(1, (epoch - peak) / (last - peak));
    return initial * (1 - (1 - 1 / 250000) * cosine(t));
  }
  if (warmup && epoch < warmup.epochs) {
    const t = (epoch + 1) / warmup.epochs;
    return initial * (warmup.mode === 'cosine' ? cosine(t) : t);
  }
  let i = epoch - (warmup?.epochs ?? 0);
  if (stages) {
    let from = 1;
    for (const stage of stages) {
      const {mode, epochs, factor} = stage;
      if (i < epochs) {
        const t = (i + 1) / epochs;
        if (mode === 'constant') return initial * factor;
        if (mode === 'exponential') return initial * from ** (1 - t) * factor ** t;
        return initial * (from + (factor - from) * (mode === 'cosine' ? cosine(t) : t));
      }
      from = factor;
      i -= epochs;
    }
    return initial * from;
  }
  if (!schedule) return initial;
  const {kind, factor, period, minimum} = schedule;
  if (kind === 'plateau') return Math.max(minimum, plateauRate);
  if (kind === 'cosine') return minimum + (initial - minimum) * (1 - cosine(Math.min(i / period, 1)));
  return Math.max(minimum, initial * factor ** (kind === 'step' ? Math.floor(i / period) : i));
}

/** Keep test rows completely separate from validation and fitting. */
export function splitThree(ds: Dataset, validation: number, test: number, id?: string, random = Math.random) {
  if (validation <= 0 || test <= 0 || validation + test >= 100 || ds.features.length < 3) {
    throw new GradflowError('Use positive validation and test percentages totaling less than 100, with at least three rows.', { blockId: id });
  }
  // Reserve one randomly chosen sample per class for training even for tiny datasets.
  const data = shuffleDataset(ds, random);
  const seen = new Set<number>();
  const train: number[] = [], remaining: number[] = [];
  data.labels.forEach((v, i) => {
    if (ds.classes.length && !seen.has(v)) { seen.add(v); train.push(i); }
    else remaining.push(i);
  });
  const n = data.labels.length;
  const v = Math.max(1, Math.round(n * validation / 100));
  const t = Math.max(1, Math.round(n * test / 100));
  if (t + v > remaining.length || t + v >= n) {
    throw new GradflowError('Too few training rows. Reduce the validation or test percentage.', { blockId: id });
  }
  const take = (rows: number[]): Dataset => ({
    ...ds, features: rows.map(i => data.features[i].slice()), labels: rows.map(i => data.labels[i]),
  });
  return { kind: 'split' as const, train: shuffleDataset(take([...train, ...remaining.slice(t + v)]), random),
    validation: take(remaining.slice(0, v)), test: take(remaining.slice(v, v + t)) };
}

export function trainingValue(block: AstBlock, input: Input, last?: Report, random = Math.random): Value {
  const { id, type } = block;
  if (type === 'gradflow_mask_numeric') {
    const targets = input('TARGETS'), mask = input('MASK');
    if (!isTensor(targets) || !isTensor(mask) || !mask.shape.length || !mask.data.length ||
      mask.shape.some((size, i) => size !== targets.shape[i])) {
      throw new GradflowError('Use a numeric target mask with the same leading axes, e.g. [batch, patches] for [batch, patches, pixels].', { blockId: id });
    }
    if (!mask.data.every(n => n === 0 || n === 1)) {
      throw new GradflowError('Use 1 to count the error and 0 to ignore it.', { blockId: id });
    }
    const lossMask = new Uint8Array(targets.data.length);
    const stride = lossMask.length / mask.data.length;
    for (let i = 0; i < mask.data.length; i++) lossMask.fill(mask.data[i], i * stride, (i + 1) * stride);
    if (targets.lossMask) lossMask.forEach((v, i) => { lossMask[i] = v * targets.lossMask![i]; });
    return { ...targets, lossMask };
  }
  if (type === 'gradflow_mask_targets') {
    const targets = input('TARGETS'), mask = input('MASK');
    if (!isTensor(targets) || !isTensor(mask) || targets.shape.join() !== mask.shape.join()) {
      throw new GradflowError('Use target and mask tensors with matching shapes.', { blockId: id });
    }
    if (!mask.data.every(n => n === 0 || n === 1)) {
      throw new GradflowError('Use 1 to keep a target and 0 to ignore it.', { blockId: id });
    }
    const data = targets.data.slice();
    for (let i = 0; i < data.length; i++) if (!mask.data[i]) data[i] = -1;
    return { ...targets, data };
  }
  if (type === 'gradflow_three_way') {
    const ds = input('DATASET');
    if (!isDataset(ds)) throw new GradflowError('Connect a dataset to split.', { blockId: id });
    return splitThree(ds, toNumber(input('VALIDATION', 15), id), toNumber(input('TEST', 15), id), id, random);
  }
  const report = input('REPORT', last ?? null);
  if (!isReport(report)) throw new GradflowError('Train a model to get its history.', { blockId: id });
  const metric = String(block.fields?.METRIC ?? 'loss');
  if (type === 'gradflow_best_epoch') return report.bestEpoch ?? report.epochs;
  const data = metric === 'val_loss' ? report.validationLosses : metric === 'val_acc' ? report.validationAccs
    : metric === 'lr' ? report.learningRates : metric === 'acc' ? report.accs : report.losses;
  if (!data?.length || !data.every(Number.isFinite)) {
    throw new GradflowError('This metric was not recorded.', { blockId: id,
      hint: 'Use validation data for validation metrics. Accuracy needs classification.' });
  }
  return type === 'gradflow_final_metric' ? data.at(-1)! : data.slice();
}

export interface EpochInfo {
  valLoss: number;
  valAcc: number;
  rate: number;
}

function improved(value: number, previous: number | undefined, monitor: Monitor, delta = 0) {
  return previous === undefined || (monitor.endsWith('acc') ? value > previous + delta : value < previous - delta);
}

function setRate(optimizer: tf.Optimizer, rate: number) {
  const opt = optimizer as tf.Optimizer & { setLearningRate?: (rate: number) => void; learningRate: number };
  if (opt.setLearningRate) opt.setLearningRate(rate);
  else opt.learningRate = rate;
}

export function totalLoss(seq: LayersModel, xs: tf.Tensor[], ys: tf.Tensor[]): number {
  return tf.tidy(() => {
    const scores = seq.evaluate(xs, ys);
    if (!Array.isArray(scores)) return scores.dataSync()[0];
    // TF.js 4.x emits one running sum per output, followed by the individual
    // losses. The last running sum is the quantity minimized during fitting.
    const total = scores.length === 2 * ys.length ? ys.length - 1 : 0;
    return scores[total].dataSync()[0];
  });
}

export async function fitNetwork(
  model: Model, seq: LayersModel, xs: tf.Tensor[], ys: tf.Tensor[], opts: TrainOptions,
  validation?: [tf.Tensor[], tf.Tensor[]],
): Promise<Report> {
  const plan = model.training ?? {};
  const { stopping, schedule, checkpoint } = plan;
  const epochs = Math.trunc(opts.epochs), batchSize = Math.min(Math.trunc(opts.batchSize), xs[0].shape[0]!);
  const prior = opts.resume ? model.history : undefined;
  const start = opts.resume ? model.trainedEpoch ?? 0 : 0;
  const prefix = (series?: number[]) => series?.slice(0, start) ?? [];
  const validationLosses = prefix(prior?.validationLosses), validationAccs = prefix(prior?.validationAccs);
  const learningRates = prefix(prior?.learningRates);
  const losses = prefix(prior?.losses), accs = prefix(prior?.accs);
  const hasValidation = !!validation || !!opts.imageLoader?.counts.validation;
  if (hasValidation && validationLosses.length < start) {
    while (validationLosses.length < start) { validationLosses.push(NaN); validationAccs.push(NaN); }
  }
  const initial = model.compile!.lr;
  const controlled = controlledFit(model, seq, ys, validation?.[1]);
  const notify = async (epoch: number, info: EpochInfo) => {
    if (!opts.beforeEpochReport) return;
    const previous = model.status;
    model.status = 'trained';
    try { await opts.beforeEpochReport(model, epoch, info); }
    finally { model.status = previous; }
  };
  let plateauRate = initial, stalled = 0, plateau = 0, bestEpoch = 0, earlyStopped = false;
  let best: number | undefined, patienceBest: number | undefined, saved: number | undefined, plateauBest: number | undefined;
  let bestWeights: tf.Tensor[] = [];
  let bestOptimizer: OptimizerState | undefined;
  const fail = (message: string): never => { throw new GradflowError(message, { blockId: opts.blockId }); };
  if (start + epochs > MAX_HISTORY_EPOCHS) fail('Training history is limited to 100,000 epochs.');
  if (checkpoint && !opts.onCheckpoint) fail('Saving a checkpoint needs a file destination.');
  const monitored = stopping?.monitor ?? checkpoint?.monitor ?? (hasValidation ? 'val_loss' : 'loss');
  for (const m of [monitored, checkpoint?.monitor, schedule?.kind === 'plateau' ? schedule.monitor : undefined]) {
    if (m?.startsWith('val') && !hasValidation) fail('Add validation data before training or monitor a training metric.');
    if (m?.endsWith('acc') && (!model.classNames || ys.length > 1)) fail('Accuracy needs a single classification output. Monitor loss instead.');
  }
  if (schedule && schedule.minimum > initial) fail('The minimum rate exceeds the starting learning rate.');
  const history = (): Report => ({ kind: 'report', losses, accs, epochs: losses.length,
    label: opts.label ?? 'Training', classes: model.classNames, validationLosses, validationAccs,
    learningRates, bestEpoch, earlyStopped });
  const adjustPlateau = (measure: number) => {
    if (schedule?.kind !== 'plateau' || !Number.isFinite(measure)) return;
    if (improved(measure, plateauBest, schedule.monitor)) { plateauBest = measure; plateau = 0; }
    else if (++plateau >= schedule.period) { plateauRate = Math.max(schedule.minimum, plateauRate * schedule.factor); plateau = 0; }
  };
  // Replay schedule decisions using the portion of history that produced these weights.
  for (let i = 0; i < start; i++) {
    const metrics = { loss: losses[i], acc: accs[i], val_loss: validationLosses[i], val_acc: validationAccs[i] };
    const score = metrics[monitored];
    if (Number.isFinite(score) && improved(score, best, monitored)) { best = score; bestEpoch = i + 1; }
    if (schedule?.kind === 'plateau' && i >= (plan.warmup?.epochs ?? 0)) adjustPlateau(metrics[schedule.monitor]);
  }
  try {
    validateFrozen(model);
    if (!opts.resume) await notify(0, { valLoss: NaN, valAcc: NaN, rate: scheduledRate(plan, initial, 0) });
    if (start && stopping?.restore) {
      // Earlier best weights are only available if that is the epoch we restored.
      bestEpoch = start;
      const last = { loss: losses, acc: accs, val_loss: validationLosses, val_acc: validationAccs }[monitored][start - 1];
      best = Number.isFinite(last) ? last : undefined;
      patienceBest = best;
      bestWeights = seq.getWeights().map(w => w.clone());
      bestOptimizer = await optimizerState(seq);
    }
    for (let i = start; i < start + epochs; i++) {
      if (opts.shouldContinue && !(await opts.shouldContinue())) break;
      const rate = scheduledRate(plan, initial, i, plateauRate);
      if (!Number.isFinite(Math.fround(rate))) fail('The scheduled learning rate is too large.');
      if (schedule || plan.stages || plan.warmup || plan.onecycle || i === start) setRate(seq.optimizer, rate);
      const guard = freezeScope(model, seq);
      let loss: number, acc: number, valLoss = NaN, valAcc = NaN;
      try {
        if (opts.imageLoader) {
          ({loss,acc}=await streamEpoch(opts.imageLoader,model,seq,i,'train',opts.blockId,opts.onBatch));
          if (hasValidation) ({loss:valLoss,acc:valAcc}=await streamEpoch(opts.imageLoader,model,seq,i,'validation',opts.blockId));
        } else if (controlled) {
          ({ loss, acc } = controlledEpoch(model, seq, xs, ys, batchSize, opts.blockId));
          if (validation) ({ loss: valLoss, acc: valAcc } = scoreBatch(model, seq, ...validation, batchSize));
        } else {
          const result = await seq.fit(xs, ys, { epochs: 1, batchSize, shuffle: true, verbose: 0,
            ...(validation && ys.length === 1 && { validationData: validation }) });
          const logs = result.history;
          loss = Number(logs.loss?.[0]);
          valLoss = validation && ys.length > 1 ? totalLoss(seq, ...validation) : Number(logs.val_loss?.[0]);
          const metric = ys.length === 1 && model.classNames ? seq.metricsNames[1] : undefined;
          acc = metric ? Number(logs[metric]?.[0]) : NaN;
          valAcc = metric ? Number(logs['val_' + metric]?.[0]) : NaN;
        }
      } finally { guard?.release(); }
      if (!Number.isFinite(loss) || (hasValidation && !Number.isFinite(valLoss))) fail('Training loss is not finite. Lower the learning rate or scale the inputs.');
      losses.push(loss);
      accs.push(acc);
      learningRates.push(rate);
      if (hasValidation) { validationLosses.push(valLoss); validationAccs.push(valAcc); }
      const metrics = { loss, acc, val_loss: valLoss, val_acc: valAcc };
      const score = metrics[monitored];
      if (!Number.isFinite(score)) fail('The selected metric is unavailable.');
      // Minimum improvement controls patience only. Keep the actual best weights.
      if (improved(score, best, monitored)) {
        best = score;
        bestEpoch = i + 1;
        if (stopping?.restore) {
          tf.dispose(bestWeights);
          bestWeights = seq.getWeights().map(w => w.clone());
          bestOptimizer = await optimizerState(seq);
        }
      }
      if (improved(score, patienceBest, monitored, stopping?.delta)) {
        patienceBest = score;
        stalled = 0;
      } else stalled++;
      model.history = history();
      model.trainedEpoch = i + 1;
      if (checkpoint && !Number.isFinite(metrics[checkpoint.monitor])) fail('The checkpoint metric is unavailable.');
      if (checkpoint && improved(metrics[checkpoint.monitor], saved, checkpoint.monitor)) {
        saved = metrics[checkpoint.monitor];
        model.status = 'trained';
        try { await opts.onCheckpoint!(checkpoint.name, i + 1); }
        finally { model.status = 'compiled'; }
      }
      if (schedule?.kind === 'plateau' && i >= (plan.warmup?.epochs ?? 0)) adjustPlateau(metrics[schedule.monitor]);
      const info = { valLoss, valAcc, rate: learningRates[i] };
      await notify(i + 1, info);
      opts.onEpoch?.(i + 1, loss, acc, info);
      if (stopping && stalled >= stopping.patience) { earlyStopped = true; break; }
    }
    if (bestWeights.length && bestOptimizer && bestEpoch !== losses.length) {
      const guard = freezeScope(model, seq);
      try { seq.setWeights(bestWeights); guard?.restore(); }
      finally { guard?.release(); }
      await installOptimizer(seq, bestOptimizer);
      model.trainedEpoch = bestEpoch;
    }
  } finally { tf.dispose(bestWeights); }
  model.history = history();
  return model.history;
}
