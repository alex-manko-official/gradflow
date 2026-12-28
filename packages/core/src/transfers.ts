import type { LayersModel } from '@tensorflow/tfjs-layers';
import { installModelWeights, weightSlots } from './engine';
import { validateFrozen } from './freeze';
import { GradflowError, type Model } from './ir';

export interface TransferSlot {
  /** Layer numbers are zero-based, like ModelWeight.layer. */
  layer: number;
  name: string;
  shape: number[];
  sourceLayer?: number;
  sourceShape?: number[];
  match?: 'block' | 'position';
  copied: number;
  total: number;
}

export interface TransferReport {
  slots: TransferSlot[];
  copied: number;
  total: number;
}

function slotsOf(model: Model) {
  if (!model.native || model.status !== 'trained' || !model.compile) {
    throw new GradflowError('Train, load or initialize each model before comparing weights.');
  }
  return weightSlots(model.native as LayersModel);
}

/** Offset in a second row-major buffer, or -1 if outside the intersection.
 * Matching by coordinate keeps channels aligned when either width changes. */
function translate(index: number, shape: number[], other: number[]) {
  let offset = 0, stride = 1;
  for (let d = shape.length - 1; d >= 0; d--) {
    const coordinate = index % shape[d];
    if (coordinate >= other[d]) return -1;
    offset += coordinate * stride;
    stride *= other[d];
    index = Math.floor(index / shape[d]);
  }
  return offset;
}

function plan(source: Model, target: Model, overlap: boolean) {
  const available = slotsOf(source), current = slotsOf(target);
  validateFrozen(target);
  const from = source.layerIds ?? [], to = target.layerIds ?? [];
  const common = to.some(id => id && from.includes(id));
  const slots = current.map(({ layer, name, variable }, index): TransferSlot => {
    const shape = variable.read().shape.slice();
    const slot: TransferSlot = { layer, name, shape, copied: 0, total: variable.read().size };
    const id = to[layer];
    // Map the nth application of a component to its nth source application.
    // Once there is a shared identity, avoid guessing for newly inserted blocks.
    let sourceLayer = layer;
    if (common && id) {
      const occurrence = to.slice(0, layer).filter(v => v === id).length;
      sourceLayer = from.flatMap((v, i) => v === id ? [i] : [])[occurrence] ?? -1;
    }
    if (source.layers[sourceLayer]?.type !== target.layers[layer].type) return slot;
    const origin = available.find(w => w.layer === sourceLayer && w.name === name);
    if (!origin) return slot;
    slot.sourceLayer = sourceLayer;
    slot.match = common && id ? 'block' : 'position';
    const other = slot.sourceShape = origin.variable.read().shape.slice();
    if (shape.length !== other.length || (!overlap && shape.join() !== other.join())) return slot;
    slot.copied = shape.reduce((n, width, i) => n * Math.min(width, other[i]), 1);
    for (const frozen of target.frozen?.[index] ?? []) {
      if (translate(frozen, shape, other) !== -1) slot.copied--;
    }
    return slot;
  });
  const report: TransferReport = { slots, copied: 0, total: 0 };
  for (const slot of slots) { report.copied += slot.copied; report.total += slot.total; }
  return { report, available, current };
}

/** Compare without reading parameter buffers or changing either model. */
export function inspectTransfer(source: Model, target: Model, overlap = false): TransferReport {
  return plan(source, target, overlap).report;
}

/** Commit a fresh network only after preparing all tensors. Preserve target-only
 * values and locks. Optimizer state and epoch metrics belong to the old weights. */
export function transferWeights(source: Model, target: Model, overlap = false): TransferReport {
  if (source === target || source.native === target.native) throw new GradflowError('Choose a separate source model.');
  const { report, available, current } = plan(source, target, overlap);
  if (!report.copied) throw new GradflowError('No matching unfrozen parameters to copy.');
  const weights = report.slots.map(({ layer, name, shape, sourceLayer, sourceShape, copied }, i) => {
    const original = current[i].variable.read().dataSync();
    const values = Float32Array.from(original);
    if (copied && sourceShape) {
      const from = available.find(w => w.layer === sourceLayer && w.name === name)!.variable.read().dataSync();
      if (shape.join() === sourceShape.join()) values.set(from);
      else {
        for (let j = 0; j < values.length; j++) {
          const index = translate(j, shape, sourceShape);
          if (index >= 0) values[j] = from[index];
        }
      }
      for (const j of target.frozen?.[i] ?? []) values[j] = original[j];
    }
    if (!values.every(Number.isFinite)) throw new GradflowError('Use finite parameter values in both models.');
    return { layer, name, shape, values };
  });
  installModelWeights(target, weights);
  target.trainedEpoch = undefined;
  target.history = undefined;
  target.warmStart = true;
  return report;
}
