import * as tf from '@tensorflow/tfjs-core';
import type { LayersModel } from '@tensorflow/tfjs-layers';
import { weightSlots } from './engine';
import { GradflowError, type Model } from './ir';
import { connections, networkLayers } from './nativeNetwork';

type Mask = Record<string, number[]>;
type Slots = ReturnType<typeof weightSlots>;
const MAX_ELEMENTS = 5_000_000;
const MAX_SLOTS = 4096;
function check(ok: unknown, detail: string): asserts ok {
  if (!ok) throw new GradflowError('Invalid frozen parameters. ' + detail);
}

function checkMask(mask: Mask | undefined, slots?: Slots) {
  if (mask === undefined) return;
  check(mask && typeof mask === 'object' && !Array.isArray(mask), 'Expected a weight selection.');
  let count = 0;
  for (const [key, values] of Object.entries(mask)) {
    const n = Number(key);
    check(Number.isSafeInteger(n) && String(n) === key && n >= 0 && n < (slots?.length ?? MAX_SLOTS),
      'Choose a weight tensor in this network.');
    check(Array.isArray(values) && (count += values.length) <= MAX_ELEMENTS, 'Too many selected elements.');
    const limit = slots ? slots[n].variable.read().size : MAX_ELEMENTS;
    const visited = new Uint8Array(slots ? limit : 0);
    for (const value of values) {
      check(Number.isSafeInteger(value) && value >= 0 && value < limit, 'Index outside weight tensor ' + n + '.');
      if (slots) {
        check(!visited[value], 'Repeated index in weight tensor ' + n + '.');
        visited[value] = 1;
      }
    }
  }
}

function current(model: Model) {
  return model.native ? weightSlots(model.native as LayersModel) : undefined;
}

/** Use the same slot order as model files and the inspector. Shared variables occur only once. */
export function validateFrozen(model: Model): void {
  if (model.frozen) checkMask(model.frozen, current(model));
}
export function clearFrozen(model: Model): void { delete model.frozen; }
export function isFrozen(model: Model, weight: number, index: number): boolean {
  return model.frozen?.[weight]?.includes(index) ?? false;
}

/** Pre-build selections are bounded here and checked against actual shapes at the first update. */
export function setFrozen(model: Model, weight: number, indices: readonly number[], frozen = true): void {
  const slots = current(model);
  check(Number.isSafeInteger(weight) && weight >= 0 && weight < (slots?.length ?? MAX_SLOTS),
    'Choose a weight tensor in this network.');
  const size = slots?.[weight].variable.read().size ?? MAX_ELEMENTS;
  check(Array.isArray(indices) && indices.length <= MAX_ELEMENTS, 'Choose flat element indices.');
  const marked = new Set(model.frozen?.[weight] ?? []);
  for (const index of indices) {
    check(Number.isSafeInteger(index) && index >= 0 && index < size, 'Index outside weight tensor ' + weight + '.');
    if (frozen) marked.add(index);
    else marked.delete(index);
  }
  const next = { ...model.frozen };
  if (marked.size) next[weight] = Array.from(marked).sort((a,b) => a - b);
  else delete next[weight];
  checkMask(next, slots);
  if (Object.keys(next).length) model.frozen = next;
  else clearFrozen(model);
}

interface Lock {
  variable: Slots[number]['variable'];
  original: tf.Tensor;
  mask: tf.Tensor;
}

/** A disabled head can share an encoder with other heads. Only protect weights
 * unreachable from all enabled outputs, including buffers updated on forward. */
function disabledLayers(model: Model, net: LayersModel) {
  const weights = model.compile?.lossWeights;
  if (!weights?.includes(0)) return;
  const { outputs, parents } = connections(model);
  const seen = new Set<number>();
  const visit = (n: number) => {
    if (n < 0 || seen.has(n)) return;
    seen.add(n);
    parents[n].forEach(visit);
  };
  outputs.forEach((n, i) => { if (weights[i]) visit(n); });
  const layers = networkLayers(net);
  const enabled = new Set([...seen].map(i => layers[i]));
  return layers.map(layer => !enabled.has(layer));
}

/** One scope per fit epoch or manual operation. No masks or snapshots are kept on the GPU between calls. */
export function freezeScope(model: Model, net: LayersModel) {
  const { clipNorm, layerRates, layerDecay, weightDecay } = model.training ?? {};
  const globalDecay = weightDecay ?? (model.compile?.optimizer === 'adamw' ? 0.01 : 0);
  const disabled = disabledLayers(model, net);
  if (!model.frozen && !layerRates && !clipNorm && !disabled && !layerDecay && !globalDecay) return;
  const slots = weightSlots(net);
  checkMask(model.frozen, slots);
  const locked = new Map<string, Lock>();
  const rates = new Map<string, { variable: Slots[number]['variable']; scale: number }>();
  const decays = new Map<string, { variable: Slots[number]['variable']; decay: number; explicit: boolean }>();
  const dispose = () => {
    for (const { original, mask } of locked.values()) { original.dispose(); mask.dispose(); }
    locked.clear();
  };
  try {
    for (const [key, { layer, variable }] of slots.entries()) {
      const indices = model.frozen?.[key];
      const scale = disabled?.[layer] ? 0 : layerRates?.[layer] ?? 1;
      const tensor = variable.read() as tf.Variable;
      if (scale > 0 && variable.trainable) {
        if (scale !== 1) rates.set(tensor.name, { variable, scale });
        const decay = layerDecay?.[layer] ?? globalDecay;
        if (decay) decays.set(tensor.name, { variable, decay, explicit: layerDecay?.[layer] != null || weightDecay !== undefined });
      }
      if (scale && !indices?.length) continue;
      const bits = new Uint8Array(tensor.size);
      if (!scale) bits.fill(1);
      else if (indices) for (const n of indices) bits[n] = 1;
      const snapshot = tf.tidy(() => ({ original: tensor.clone(), mask: tf.tensor(bits, tensor.shape, 'bool') }));
      locked.set(tensor.name, { variable, ...snapshot });
    }
  } catch (e) { dispose(); throw e; }

  function protect(name: string, value: tf.Tensor, original?: tf.Tensor) {
    const lock = locked.get(name);
    return lock ? tf.where(lock.mask, original ?? lock.original, value) : value;
  }
  function gradient(name: string, value: tf.Tensor) {
    return locked.has(name) ? protect(name, value, tf.zerosLike(value)) : value;
  }
  function clip(grads: tf.Tensor[]) {
    if (!clipNorm) return grads;
    const norm = tf.sqrt(tf.addN(grads.map(g => tf.sum(tf.square(g)))));
    const factor = tf.div(clipNorm, tf.maximum(clipNorm, norm));
    return grads.map(g => tf.mul(g, factor));
  }
  function scaleUpdate(name: string, before: tf.Tensor, after: tf.Tensor, customRate?: number) {
    // Formula updates own their optimizer. Apply explicit decay settings only.
    const slot = decays.get(name);
    if (customRate !== undefined && slot?.explicit) after = tf.sub(after, tf.mul(before, customRate * slot.decay));
    const scale = rates.get(name)?.scale;
    return scale === undefined ? after : tf.add(before, tf.mul(tf.sub(after, before), scale));
  }
  function restore() {
    tf.tidy(() => {
      for (const { variable, mask, original } of locked.values()) {
        variable.write(tf.where(mask, original, variable.read()));
      }
    });
  }

  // TF.js calls applyGradients once per mini-batch. Mask the incoming gradient and
  // restore the exact values afterwards, including AdamW decay, momentum and BN buffers.
  // Patch only this optimizer instance and restore its original method even if fitting fails.
  const optimizer = net.optimizer;
  const descriptor = Object.getOwnPropertyDescriptor(optimizer, 'applyGradients');
  const apply = optimizer.applyGradients;
  optimizer.applyGradients = function (grads) {
    tf.tidy(() => {
      const list = Array.isArray(grads) ? grads : Object.entries(grads).map(([name, tensor]) => ({ name, tensor }));
      const values = clip(list.map(({ name, tensor }) => gradient(name, tensor)));
      // Scaling gradients would cancel under Adam's normalization. Scale the
      // resulting parameter deltas instead, including decoupled weight decay.
      const previous = [...rates.entries()].map(([name, { variable }]) => ({ name, variable, before: variable.read().clone() }));
      try {
        const lr = (this as tf.Optimizer & {learningRate?: number}).learningRate ?? model.compile!.lr;
        for (const { name } of list) {
          const slot = decays.get(name);
          if (slot) slot.variable.write(tf.mul(slot.variable.read(), 1 - lr * slot.decay));
        }
        apply.call(this, list.map(({ name }, i) => ({ name, tensor: values[i] })));
        for (const { variable, before, name } of previous) {
          variable.write(scaleUpdate(name, before, variable.read()));
        }
      }
      finally { restore(); }
    });
  };
  return {
    gradient, protect, restore, clip, scaleUpdate,
    release() {
      if (descriptor) Object.defineProperty(optimizer, 'applyGradients', descriptor);
      else Reflect.deleteProperty(optimizer, 'applyGradients');
      dispose();
    },
  };
}

/** A bit per element avoids JSON arrays with millions of numeric entries. */
export function encodeFrozen(model: Model): Record<string, string> | undefined {
  if (!model.frozen || !Object.keys(model.frozen).length) return;
  const slots = current(model);
  check(slots, 'Build the network before saving a selection.');
  checkMask(model.frozen, slots);
  const result: Record<string, string> = {};
  for (const [key, values] of Object.entries(model.frozen)) {
    if (!values.length) continue;
    const bits = new Uint8Array(Math.ceil(slots[Number(key)].variable.read().size / 8));
    for (const value of values) bits[value >> 3] |= (1 << (value & 7));
    let binary = '';
    for (let i = 0; i < bits.length; i += 8192) binary += String.fromCharCode(...bits.subarray(i, i + 8192));
    result[key] = btoa(binary);
  }
  return Object.keys(result).length ? result : undefined;
}

export function decodeFrozen(model: Model, raw: unknown): void {
  const slots = current(model);
  check(slots && raw && typeof raw === 'object' && !Array.isArray(raw), 'Expected a saved selection.');
  const result: Mask = {};
  for (const [key, encoded] of Object.entries(raw)) {
    const n = Number(key);
    check(Number.isSafeInteger(n) && n >= 0 && n < slots.length && String(n) === key, 'Unknown weight slot.');
    const size = slots[n].variable.read().size;
    const bytes = Math.ceil(size / 8);
    check(typeof encoded === 'string' && encoded.length === Math.ceil(bytes / 3) * 4, 'Invalid mask size.');
    let data: string;
    try { data = atob(encoded); }
    catch { throw new GradflowError('Invalid frozen parameter encoding.'); }
    check(data.length === bytes && btoa(data) === encoded, 'Invalid mask encoding.');
    const indices: number[] = [];
    for (let i = 0; i < data.length; i++) {
      const bits = data.charCodeAt(i);
      if (!bits) continue;
      for (let j = 0; j < 8; j++) if (bits & (1 << j)) {
        const index = i * 8 + j;
        check(index < size, 'A saved index is outside the tensor.');
        indices.push(index);
      }
    }
    check(indices.length, 'Empty selection for weight ' + n + '.');
    result[key] = indices;
  }
  check(Object.keys(result).length, 'Empty selection.');
  checkMask(result, slots);
  model.frozen = result;
}
