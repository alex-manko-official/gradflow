/** Model blocks share the same layer specs as the low-level, programmatic API. */
import type { AstBlock } from './interpreter';
import {
  ACTIVATIONS, LOSSES, OPTIMIZERS, GradflowError, isLayerGroup, isLayerSpec, isModel, isOptimizer, isLoss, layerName, toNumber,
  type ActivationName, type LossName, type Model, type OptimizerName, type Value,
} from './ir';
import { inferLayer } from './graph';
import { weightLinks } from './components';
import { isAdvancedLayer } from './advancedLayers';
import { addLayer, compileModel, newModel } from './engine';

type Input = (name: string, fallback?: Value) => Value;

const networkBlockTypes = new Set([
  'gradflow_linear', 'gradflow_batchnorm', 'gradflow_sequential',
  ...Object.keys(ACTIVATIONS).map(key => 'gradflow_' + key),
  ...Object.keys(OPTIMIZERS).map(key => 'gradflow_optimizer_' + key),
  ...Object.keys(LOSSES).map(key => 'gradflow_loss_' + key),
]);

export function isNetworkBlock(type: string): boolean {
  return networkBlockTypes.has(type);
}

export function sequentialCount(block: AstBlock): number {
  const count = Number(block.fields?.COUNT ?? block.extraState?.count ?? 3);
  if (!Number.isInteger(count) || count < 0 || count > 64) {
    throw new GradflowError('Sequential needs between 0 and 64 layers.', { blockId: block.id });
  }
  return count;
}

export function newNetworkValue(block: AstBlock, input: Input): Value | undefined {
  const blockId = block.id;
  if (!isNetworkBlock(block.type)) return undefined;
  const key = block.type.slice('gradflow_'.length);
  if (key === 'linear') {
    const units = toNumber(input('UNITS', 8), blockId, 'units');
    if (!Number.isInteger(units) || units < 1 || units > 4096) {
      throw new GradflowError('Dense needs a whole number of units between 1 and 4096.', { blockId });
    }
    return { type: 'linear', units };
  }
  if (key === 'batchnorm') return { type: 'batchnorm' };
  if (key === 'sequential') {
    const model = newModel();
    const count = sequentialCount(block);
    for (let i = 0; i < count; i++) {
      const layer = input('LAYER' + i);
      if (!isLayerSpec(layer) && !isLayerGroup(layer)) {
        throw new GradflowError(`Sequential needs a layer in slot ${i + 1}.`, {
          blockId, hint: 'Connect a layer or reduce the number of slots.',
        });
      }
      const slot = block.inputs?.['LAYER' + i];
      const source = slot && !Array.isArray(slot) && ('block' in slot ? slot.block : 'type' in slot ? slot : null);
      addLayer(model, layer, source ? source.id : blockId);
    }
    return model;
  }
  if (key.startsWith('optimizer_')) {
    const name = key.slice('optimizer_'.length) as OptimizerName;
    const lr = toNumber(input('LR', 0.01), blockId, 'learning rate');
    if (!Number.isFinite(lr) || lr <= 0) throw new GradflowError('Learning rate must be positive.', { blockId, hint: 'Try 0.01.' });
    return { kind: 'optimizer', name, lr };
  }
  if (key.startsWith('loss_')) return { kind: 'loss', name: key.slice(5) as LossName };
  return { type: 'activation', name: key as ActivationName };
}

export function compileNetwork(block: AstBlock, input: Input): Model {
  const blockId = block.id;
  const model = input('MODEL');
  const optimizer = input('OPTIMIZER');
  const loss = input('LOSS');
  if (!isModel(model)) throw new GradflowError('Compile needs a model.', { blockId, hint: 'Use Sequential or a model variable.' });
  if (!isOptimizer(optimizer)) throw new GradflowError('Compile needs an optimizer.', { blockId, hint: 'Connect Adam, AdamW, SGD or RMSprop.' });
  if (Array.isArray(loss)) {
    if (!model.graph || loss.length !== model.graph.outputs.length || !loss.every(isLoss)) {
      throw new GradflowError('Use one loss for each model output in order.', { blockId });
    }
    if (loss.some(l => l.name === 'custom')) throw new GradflowError('Use a single custom loss for all numeric outputs.', { blockId });
    compileModel(model, optimizer.name, optimizer.lr, loss[0].name);
    model.compile = { ...model.compile!, headLosses: loss.map(l => l.name) };
    return model;
  }
  if (!isLoss(loss)) throw new GradflowError('Compile needs a loss function.', { blockId, hint: 'Try CrossEntropy for classes or MSE for numbers.' });
  try {
    return compileModel(model, optimizer.name, optimizer.lr, loss.name, undefined, loss.formula);
  } catch (error) {
    if (error instanceof GradflowError) throw new GradflowError(error.message, { blockId, hint: error.hint });
    throw error;
  }
}

export function isRegression(model: Model): boolean {
  const loss = model.compile?.loss;
  return loss === 'mse' || loss === 'huber' || loss === 'mae' || loss === 'custom';
}

export interface ModelInspection {
  layers: { parents?: number[]; blockId?: string; name: string; input: number[] | null; output: number[] | null; params: number | null }[];
  /** Trainable parameters only. Running BatchNorm statistics are buffers. */
  params: number | null;
  optimizer?: string;
  loss?: string;
  lr?: number;
}

/** Infer as much as possible even before fitting, with the batch dimension omitted. */
export function inspectModel(model: Model): ModelInspection {
  let shape: number[] | null = model.inputShape ?? (model.inputDim ? [model.inputDim] : null);
  const layers: ModelInspection['layers'] = [];
  const links = weightLinks(model);
  for (const [i, layer] of model.layers.entries()) {
    const parents = model.graph?.parents[i];
    const sources: number[][] = parents ? parents.map(n => n < 0 ? model.graph!.inputs[-n - 1] : layers[n].output!) : shape ? [shape] : [];
    const input: number[] | null = sources[0] ?? null;
    shape = input;
    let params: number | null = 0;
    let name = layerName(layer);
    const features: number | undefined = shape?.at(-1);
    if (isAdvancedLayer(layer) || layer.type === 'merge') {
      if (shape) {
        const inferred = inferLayer(layer, sources, model.layerIds?.[i]);
        params = inferred.params;
        shape = inferred.shape;
      } else {
        params = null;
      }
    } else if (layer.type === 'linear' || layer.type === 'dense') {
      const legacyOutput = !model.graph && layer.type === 'dense' && i === model.layers.length - 1 && model.compile;
      const units = legacyOutput ? (model.compile?.loss === 'crossentropy' ? model.classNames?.length : 1) : layer.units;
      if (legacyOutput) name = `Dense(${units ?? '?'}, auto)`;
      params = units && features ? (features + 1) * units : null;
      shape = units ? [...(shape?.slice(0, -1) ?? []), units] : null;
    } else if (layer.type === 'batchnorm') {
      params = features ? 2 * features : null;
    } else if (layer.type === 'reshape') {
      shape = [...layer.shape];
    } else if (layer.type === 'flatten' && shape) {
      shape = [shape.reduce((a, b) => a * b, 1)];
    }
    const owner = links?.[i];
    if (owner != null && owner !== i) {
      name += ' · shared #' + (owner + 1);
      params = 0;
    }
    layers.push({ name, input, output: shape, params, ...(parents && { parents }), ...(model.layerIds?.[i] && { blockId: model.layerIds[i] }) });
  }
  const params = layers.reduce<number | null>((sum, l) => sum === null || l.params === null ? null : sum + l.params, 0);
  const c = model.compile;
  return { layers, params, ...(c && { optimizer: OPTIMIZERS[c.optimizer], loss: (c.headLosses ?? [c.loss]).map(l => l === 'custom' ? 'Custom loss' : LOSSES[l]).join(' · '), lr: c.lr }) };
}
