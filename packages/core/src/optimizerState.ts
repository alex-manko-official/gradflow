import * as tf from '@tensorflow/tfjs-core';
import type { LayersModel } from '@tensorflow/tfjs-layers';
import { GradflowError } from './ir';

export interface OptimizerState {
  iterations: number;
  slots: Float32Array[];
}

/** TensorFlow creates the iteration scalar and borrows the remaining variables. */
export async function optimizerState(seq: LayersModel): Promise<OptimizerState> {
  const [iteration, ...slots] = await seq.optimizer.getWeights();
  try {
    return {
      iterations: (await iteration.tensor.data())[0],
      slots: await Promise.all(slots.map(async ({ tensor }) => new Float32Array(await tensor.data()))),
    };
  } finally { iteration.tensor.dispose(); }
}

/** Slot order is part of tfjs's optimizer getWeights/setWeights contract.
 * Rebuild names from the current network. TF.js-generated names change across loads.
 */
export function optimizerShapes(seq: LayersModel): number[][] {
  if (seq.optimizer.getClassName() === 'SGD') return [];
  const shapes = seq.trainableWeights.map(w => w.shape as number[]);
  return [...shapes, ...shapes]; // Adam/AdamW first + second moments, RMSprop running squares + momentum.
}

export async function installOptimizer(seq: LayersModel, snapshot: OptimizerState): Promise<void> {
  const shapes = optimizerShapes(seq);
  if (snapshot.slots.length !== shapes.length || !Number.isSafeInteger(snapshot.iterations) ||
      snapshot.iterations < 1 || snapshot.iterations > 0x7fffffff) {
    throw new GradflowError('Invalid optimizer state.');
  }
  const weights = [{ name: 'iter', tensor: tf.scalar(snapshot.iterations, 'int32') as tf.Tensor }];
  const previous = await seq.optimizer.getWeights();
  try {
    shapes.forEach((shape, i) => {
      const variable = seq.trainableWeights[i % seq.trainableWeights.length];
      const name = variable.name + (i < shapes.length / 2 ? '/m' : '/v');
      weights.push({ name, tensor: tf.tensor(snapshot.slots[i], shape, 'float32') });
    });
    await seq.optimizer.setWeights(weights);
    // Replacing optimizer slots leaves the old variables owned by the caller.
    previous.slice(1).forEach(({ tensor }) => tensor.dispose());
  } finally {
    previous[0].tensor.dispose();
    weights.forEach(({ tensor }) => tensor.dispose());
  }
}
