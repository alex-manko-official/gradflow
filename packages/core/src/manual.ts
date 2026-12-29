import * as tf from '@tensorflow/tfjs-core';
import type { LayersModel } from '@tensorflow/tfjs-layers';
import { objective } from './objectives';
import { inspectModel } from './network';
import type { AstBlock } from './interpreter';
import {
  GradflowError, isModel, isTensor, toNumber, type Model, type Tensor, type Value,
} from './ir';
import { checkedSize, createTensor } from './tensor';
import { asArray, batches } from './graph';
import { checkBatches, connections, nativeInput } from './nativeNetwork';
import {
  buildCompiled, disposeModel, evaluationInputs, evaluationTarget, targetTensor, validateOutput, validateTrainingInputs,
} from './engine';
import { codeOf, parseFormula, runFormula, type FormulaCode } from './formula';
import { alignPaddedInputs, sequenceBatch } from './sequenceBatch';
import { freezeScope } from './freeze';

type Input = (name: string, fallback?: Value) => Value;
type Slots = { gradients?: Float32Array[]; state?: Float32Array[]; step: number; loss?: number };
/** CPU snapshots are independent of tf.tidy and never keep a disposed network alive. */
const tape = new WeakMap<LayersModel, Slots>();
export interface ManualState { step: number; state?: Float32Array[] }

export function clearManualState(model: Model): void {
  if (model.native) tape.delete(model.native as LayersModel);
}

/** Snapshot only the custom optimizer. Gradients belong to the batch that created them. */
export function manualState(model: Model): ManualState | undefined {
  const slots = model.native ? tape.get(model.native as LayersModel) : undefined;
  if (!slots || !slots.state) return;
  return { step: slots.step, state: slots.state.map(values => values.slice()) };
}

export function restoreManualState(model: Model, saved: ManualState): void {
  if (!model.native || model.status !== 'trained' || !Number.isSafeInteger(saved.step) || saved.step < 1) {
    fail('Invalid custom optimizer step or model.');
  }
  const net = model.native as LayersModel;
  const params = variables(net);
  if (!saved.state || saved.state.length !== params.length ||
    !saved.state.every((a, i) => a instanceof Float32Array && a.length === params[i].size && a.every(Number.isFinite))) {
    fail('The custom optimizer state must match every trainable parameter.');
  }
  tape.set(net, { step: saved.step, state: saved.state.map(values => values.slice()) });
}
const statements = new Set([
  'gradflow_backward', 'gradflow_optimizer_step', 'gradflow_formula_step', 'gradflow_set_parameter', 'gradflow_zero_grad',
]);
const reporters = new Set([
  'gradflow_formula_arg', 'gradflow_formula_unary', 'gradflow_formula_binary', 'gradflow_formula_at',
  'gradflow_loss_custom', 'gradflow_parameter_count', 'gradflow_parameter', 'gradflow_batch_loss',
  'gradflow_pad_sequences', 'gradflow_sequence_lengths', 'gradflow_sequence_mask',
]);
export const isManualStatement = (type: string) => statements.has(type);
export const isManualReporter = (type: string) => reporters.has(type);

function fail(message: string, blockId?: string): never { throw new GradflowError(message, { blockId }); }

function variables(net: LayersModel) {
  // Shared layers may have several graph paths. Differentiate and update the underlying variable once.
  return Array.from(new Set(net.trainableWeights.map(w => w.read() as tf.Variable)));
}

function initialize(m: Model, xs: Tensor[], ys: Tensor[], id: string) {
  const shape = m.graph?.inputs[0] ?? xs[0].shape.slice(1);
  checkBatches({ ...m, inputShape: shape }, xs, id);
  const c = m.compile!;
  const inspection = inspectModel({ ...m, inputShape: shape });
  const names = ys.map((target, i) => {
    const loss = c.headLosses?.[i] ?? c.loss;
    const { classes } = validateTrainingInputs(xs[0], target, loss, id, !!m.graph);
    if (loss !== 'bce' && loss !== 'crossentropy') return [];
    const labels = target.classNames ?? (i === 0 ? xs[0].classNames : undefined);
    const output = connections(m).outputs[i];
    const width = loss === 'bce' ? 2 : Math.max(classes, labels?.length ?? 0, inspection.layers[output].output?.at(-1) ?? 0);
    if (width < 2 || width > 4096) fail('Use 2 to 4096 classes for this output.', id);
    return labels?.length === width ? labels.slice() : Array.from({ length: width }, (_, j) => 'class ' + j);
  });
  const count = names[0].length || 1;
  if (!m.graph) validateOutput(m.layers, c.loss, count, id);
  const candidate: Model = {
    ...m, inputDim: checkedSize(shape, id), inputShape: shape.slice(),
    featureNames: xs[0].featureNames?.slice(), classNames: names[0].length ? names[0] : undefined,
    headClasses: names.length > 1 ? names : undefined,
  };
  const native = buildCompiled(candidate, count, id);
  Object.assign(m, candidate, { native, status: 'trained' });
}

function snapshot(v: tf.Tensor, id: string): Float32Array {
  const data = Float32Array.from(v.dataSync());
  if (!data.every(Number.isFinite)) fail('Non-finite value. Check the formula domain or lower the learning rate.', id);
  return data;
}

/** One forward/backward pass over the connected mini-batch. No optimizer step is implicit. */
function backward(model: Model, rawX: Value, rawY: Value, id: string) {
  const xs = alignPaddedInputs(model, asArray(batches(rawX, id)), id);
  const labels = asArray(batches(rawY, id));
  if (labels.length !== connections(model).outputs.length) fail('Connect a target tensor for each output.', id);
  const fresh = !model.native;
  if (fresh) initialize(model, xs, labels, id);
  const net = model.native as LayersModel;
  const previous = tape.get(net) ?? { step: 0 };
  previous.gradients = undefined;
  previous.loss = undefined;
  let guard: ReturnType<typeof freezeScope>;
  try {
    evaluationInputs(model, xs, id);
    guard = freezeScope(model, net);
    const params = variables(net);
    if (!params.length) fail('This model has no trainable parameters.', id);
    const c = model.compile!;
    tf.tidy(() => {
      const inputs = xs.map(nativeInput);
      const ys = labels.map((target, i) => {
        const y = evaluationTarget(model, xs[0], target, i, id);
        return targetTensor(y, c.headLosses?.[i] ?? c.loss, (model.headClasses?.[i] ?? model.classNames)?.length || 1,
          net.outputs[i].shape.slice(1) as number[], id);
      });
      const { value, grads } = tf.variableGrads(() => {
        const out = asArray(net.apply(inputs.length === 1 ? inputs[0] : inputs, { training: true }) as tf.Tensor | tf.Tensor[]);
        return objective(model, ys, out);
      }, params);
      const loss = snapshot(value, id)[0];
      const gradients = params.map(p => {
        const g = grads[p.name];
        if (!g) fail('A parameter has no gradient. Check the path from the formula to the output.', id);
        return snapshot(guard?.gradient(p.name, g) ?? g, id);
      });
      tape.set(net, { ...previous, loss, gradients });
    });
  } catch (e) {
    if (fresh) {
      guard?.release();
      guard = undefined;
      disposeModel(model);
      model.status = 'compiled';
    }
    throw e;
  } finally {
    // A training-mode forward pass can change BatchNorm running statistics.
    try { guard?.restore(); }
    finally { guard?.release(); }
  }
}

function invalidateHistory(model: Model) {
  model.history = undefined;
  model.trainedEpoch = undefined;
}

function apply(model: Model, id: string, rule?: { update: FormulaCode; state: FormulaCode; lr: number }) {
  const net = model.native as LayersModel;
  const guard = freezeScope(model, net);
  try { applyStep(model, id, net, guard, rule); }
  finally { guard?.release(); }
}

function applyStep(model: Model, id: string, net: LayersModel, guard: ReturnType<typeof freezeScope>,
  rule?: { update: FormulaCode; state: FormulaCode; lr: number }) {
  const slots = tape.get(net);
  if (!slots?.gradients) fail('Compute gradients on a fresh batch before taking a step.', id);
  const params = variables(net);
  const gradients = slots.gradients;
  if (!rule) {
    tf.tidy(() => {
      net.optimizer.applyGradients(params.map((p, i) => ({ name: p.name, tensor: tf.tensor(gradients[i], p.shape) })));
    });
    slots.state = undefined;
    slots.step = 0;
  } else {
    // All proposals must be finite before changing even one parameter.
    const clipped = guard && model.training?.clipNorm ? tf.tidy(() => {
      const list = params.map((weight, i) => guard.gradient(weight.name, tf.tensor(gradients[i], weight.shape)));
      return guard.clip(list).map(g => snapshot(g, id));
    }) : gradients;
    const next = params.map((weight, i) => tf.tidy(() => {
      const grad = tf.tensor(clipped[i], weight.shape);
      const state = slots.state ? tf.tensor(slots.state[i], weight.shape) : tf.zerosLike(weight);
      const args = { weight, grad, state, lr: tf.scalar(rule.lr), step: tf.scalar(slots.step + 1) };
      const full = (x: tf.Tensor) => x.rank ? x : tf.mul(tf.onesLike(weight), x);
      const fresh = full(runFormula(rule.state, args));
      const proposed = full(runFormula(rule.update, { ...args, state: fresh }));
      const scaled = guard?.scaleUpdate(weight.name, weight, proposed, rule.lr) ?? proposed;
      return {
        data: snapshot(guard?.protect(weight.name, scaled) ?? scaled, id),
        state: snapshot(guard?.protect(weight.name, fresh, state) ?? fresh, id),
      };
    }));
    tf.tidy(() => params.forEach((p, i) => p.assign(tf.tensor(next[i].data, p.shape))));
    slots.state = next.map(n => n.state);
    slots.step++;
  }
  slots.gradients = undefined;
  invalidateHistory(model);
}

function indexOf(input: Input, length: number, id: string) {
  const n = toNumber(input('INDEX', 1), id, 'parameter index');
  if (!Number.isInteger(n) || n < 1 || n > length) fail('Choose a parameter from 1 to ' + length + '.', id);
  return n - 1;
}

function execute(block: AstBlock, input: Input, track?: (model: Model) => void): Value {
  const { type, id, fields } = block;
  const formula = (slot: string) => codeOf(input(slot), 'expression', id);
  const expression = (code: unknown): Value => ({ kind: 'formula', code: parseFormula(code, 'expression', id) });
  switch (type) {
    case 'gradflow_formula_arg': return expression([fields?.ARG ?? 'x']);
    case 'gradflow_formula_unary': return expression([...formula('A'), fields?.OP ?? 'square']);
    case 'gradflow_formula_binary': return expression([...formula('A'), ...formula('B'), fields?.OP ?? 'mul']);
    case 'gradflow_loss_custom': return { kind: 'loss', name: 'custom', formula: codeOf(input('FORMULA'), 'loss', id) };
    case 'gradflow_formula_at': {
      const code = codeOf(input('FORMULA'), 'activation', id);
      const arg = input('X');
      if (!isTensor(arg) && typeof arg !== 'number') fail('Use a number or tensor as x.', id);
      const result = tf.tidy(() => {
        const x = isTensor(arg) ? nativeInput(arg) : tf.scalar(arg);
        const fn = (x: tf.Tensor) => runFormula(code, { x, weight: tf.scalar(1) });
        const value = fields?.MODE === 'grad' ? tf.grad(fn)(x) : fn(x);
        return snapshot(value, id);
      });
      return isTensor(arg) ? createTensor(result, [...arg.shape]) : result[0];
    }
    case 'gradflow_sequence_lengths': case 'gradflow_sequence_mask': case 'gradflow_pad_sequences':
      return sequenceBatch(type, input('ROWS'), toNumber(input('WIDTH', 0), id), id);
  }
  const m = input('MODEL');
  if (!isModel(m) || !m.compile) fail('Compile the model before working with its parameters.', id);
  if (type === 'gradflow_backward') {
    track?.(m);
    backward(m, input('X'), input('Y'), id);
    return undefined;
  }
  if (!m.native) fail('Compute gradients or train first so the model has parameters.', id);
  const net = m.native as LayersModel;
  const slots = tape.get(net);
  switch (type) {
    case 'gradflow_optimizer_step': apply(m, id); return undefined;
    case 'gradflow_formula_step': {
      const lr = toNumber(input('LR', m.compile.lr), id, 'learning rate');
      if (lr <= 0 || !Number.isFinite(Math.fround(lr))) fail('Choose a finite, positive learning rate.', id);
      const update = codeOf(input('UPDATE'), 'update', id);
      const state = codeOf(input('STATE', 0), 'state', id);
      if (!update.includes('grad') && !(update.includes('state') && state.includes('grad'))) {
        fail('Use the gradient in the weight update or in the state it reads.', id);
      }
      apply(m, id, { lr, update, state });
      return undefined;
    }
    case 'gradflow_zero_grad': if (slots) slots.gradients = undefined; return undefined;
    case 'gradflow_batch_loss': return slots?.loss ?? fail('Compute gradients to read the batch loss.', id);
  }
  const params = variables(net);
  if (type === 'gradflow_parameter_count') return params.length;
  const i = indexOf(input, params.length, id);
  const parameter = params[i];
  if (type === 'gradflow_set_parameter') {
    const value = input('VALUE');
    if (!isTensor(value) || value.shape.join() !== parameter.shape.join() || !value.data.every(Number.isFinite)) {
      fail('Use a finite tensor shaped [' + parameter.shape.join(', ') + '].', id);
    }
    tf.tidy(() => parameter.assign(nativeInput(value)));
    tape.delete(net);
    invalidateHistory(m);
    return undefined;
  }
  switch (fields?.KEY) {
    case 'name': return parameter.name;
    case 'gradient': {
      const grad = slots?.gradients?.[i];
      if (!grad) fail('Compute gradients before reading them. Each optimizer step consumes its gradients.', id);
      return createTensor(grad, parameter.shape);
    }
    case 'state': return createTensor(slots?.state?.[i] ?? new Float32Array(parameter.size), parameter.shape);
    default: return createTensor(parameter.dataSync(), parameter.shape);
  }
}

export function manualValue(block: AstBlock, input: Input, track?: (model: Model) => void): Value {
  try { return execute(block, input, track); }
  catch (error) {
    if (error instanceof GradflowError && error.blockId) throw error;
    throw new GradflowError((error as Error).message, { blockId: block.id });
  }
}
