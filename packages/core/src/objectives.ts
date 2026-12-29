import * as tf from '@tensorflow/tfjs-core';
import { metrics, type LayersModel } from '@tensorflow/tfjs-layers';
import { asArray } from './graph';
import { GradflowError, type LossName, type Model } from './ir';
import { connections, outputActivation } from './nativeNetwork';
import { lossFunction } from './engine';

const lossAt = (model: Model, i: number) => model.compile!.headLosses?.[i] ?? model.compile!.loss;
const activated = (model: Model, i: number) => !!outputActivation(model.layers[connections(model).outputs[i]]);
const classification = (loss: LossName) => loss === 'crossentropy' || loss === 'bce';

function valid(y: tf.Tensor, loss: LossName) {
  return loss === 'crossentropy' ? tf.sum(y, -1) : tf.cast(tf.greaterEqual(y, 0), 'float32');
}

function perPosition(y: tf.Tensor, prediction: tf.Tensor, loss: LossName, probabilities: boolean, smoothing: number) {
  if (loss === 'crossentropy') {
    // TF.js logSoftmax has a rank-2 gradient on some backends.
    const flat = tf.reshape(prediction, [-1, prediction.shape.at(-1)!]);
    const log = probabilities ? tf.log(tf.clipByValue(flat, 1e-7, 1)) : tf.logSoftmax(flat);
    // Ignored class IDs are all-zero rows. Distribute mass only on active rows.
    const labels = smoothing ? tf.add(tf.mul(y, 1 - smoothing),
      tf.mul(tf.sum(y, -1, true), smoothing / flat.shape[1]!)) : y;
    return tf.neg(tf.sum(tf.mul(tf.reshape(labels, flat.shape), log), -1));
  }
  const hard = tf.maximum(y, 0);
  const labels = smoothing ? tf.add(tf.mul(hard, 1 - smoothing), smoothing / 2) : hard;
  const values = probabilities ? metrics.binaryCrossentropy(labels, prediction)
    : tf.losses.sigmoidCrossEntropy(labels, prediction, undefined, 0, tf.Reduction.NONE);
  return tf.mul(tf.reshape(values, [-1]), tf.reshape(valid(y, loss), [-1]));
}

/** One scalar objective for fitting, validation, probes and manual differentiation.
 * A microbatch can use the number of valid positions in its whole update window. */
export function objective(model: Model, targets: tf.Tensor[], predictions: tf.Tensor[], counts?: number[]): tf.Scalar {
  return tf.addN(predictions.map((pred, i) => {
    const y = targets[i], loss = lossAt(model, i), weight = model.compile!.lossWeights?.[i] ?? 1;
    const active = activated(model, i);
    if (!weight) return tf.mul(tf.sum(pred), 0);
    if (classification(loss)) {
      const n = counts ? Math.max(1, counts[i]) : tf.maximum(1, tf.sum(valid(y, loss)));
      return tf.mul(tf.div(tf.sum(perPosition(y, pred, loss, active, model.training?.labelSmoothing ?? 0)), n), weight);
    }
    if (y.rank > pred.rank) {
      const [target, mask] = tf.unstack(y, 1);
      const n = counts ? Math.max(1, counts[i]) : tf.maximum(1, tf.sum(mask));
      const delta = tf.sub(pred, target);
      const error = loss === 'mse' ? tf.square(delta) : tf.abs(delta);
      return tf.mul(tf.div(tf.sum(tf.mul(error, mask)), n), weight);
    }
    const fn = lossFunction(loss, active, model.compile!.customLoss);
    const values = typeof fn === 'string' ? metrics[fn](y, pred) : fn(y, pred);
    return tf.mul(tf.mean(values), counts ? weight * y.shape[0]! / counts[i] : weight);
  })) as tf.Scalar;
}

function forward(seq: LayersModel, xs: tf.Tensor[]) {
  return asArray(seq.apply(xs.length === 1 ? xs[0] : xs, { training: true }) as tf.Tensor | tf.Tensor[]);
}

export function scoreBatch(model: Model, net: LayersModel, xs: tf.Tensor[], ys: tf.Tensor[], batchSize = 32) {
  return tf.tidy(() => {
    // Keep intermediate activations bounded even for a long validation split.
    const predictions = asArray(net.predict(xs, { batchSize }));
    const loss = objective(model, ys, predictions).dataSync()[0];
    const kind = lossAt(model, 0);
    if (ys.length !== 1 || !classification(kind)) return { loss, acc: NaN };
    const y = ys[0], pred = predictions[0];
    const mask = valid(y, kind);
    const correct = kind === 'bce' ? tf.equal(tf.greater(y, 0.5), tf.greater(pred, activated(model, 0) ? 0.5 : 0))
      : tf.equal(tf.argMax(y, -1), tf.argMax(pred, -1));
    const hits = tf.sum(tf.mul(mask, tf.cast(correct, 'float32')));
    return { loss, acc: tf.div(hits, tf.maximum(1, tf.sum(mask))).dataSync()[0] };
  });
}

/** Default fits retain the TF.js training path. Structured labels need reductions
 * over positions instead of rows, including when a whole row is padding. */
export function controlledFit(model: Model, net: LayersModel, ys: tf.Tensor[], validation?: tf.Tensor[]) {
  if (model.training?.labelSmoothing || model.compile!.lossWeights || (model.training?.accumulate ?? 1) > 1) return true;
  const needsMask = (y: tf.Tensor, i: number) => {
    const kind = lossAt(model, i);
    if (!classification(kind)) return y.rank > net.outputs[i].shape.length;
    return y.rank > 2 || tf.tidy(() => tf.min(valid(y, kind)).dataSync()[0] === 0);
  };
  return ys.some(needsMask) || validation?.some(needsMask);
}

/** Accumulate gradients before optimizer moments, clipping, decay or learning rate
 * multipliers. Each head has its own denominator, including the final short window. */
export function controlledEpoch(model: Model, net: LayersModel, xs: tf.Tensor[], ys: tf.Tensor[], batchSize: number, id?: string) {
  const params = [...new Set(net.trainableWeights.map(w => w.read() as tf.Variable))];
  if (!params.length) throw new GradflowError('This model has no trainable parameters.', { blockId: id });
  const n = xs[0].shape[0]!;
  const order = tf.util.createShuffledIndices(n);
  const windowSize = batchSize * Math.min(n, model.training?.accumulate ?? 1);
  const perRow = ys.map((y, i) => {
    const loss = lossAt(model, i);
    if (!classification(loss) && y.rank === net.outputs[i].shape.length) return;
    return tf.tidy(() => {
      const mask = classification(loss) ? valid(y, loss) : tf.unstack(y, 1)[1];
      return tf.sum(tf.reshape(mask, [n, -1]), 1).dataSync();
    });
  });
  let updated = false;
  for (let from = 0; from < n; from += windowSize) {
    const end = Math.min(n, from + windowSize);
    const counts = perRow.map(rows => {
      if (!rows) return end - from;
      let total = 0;
      for (let j = from; j < end; j++) total += rows[order[j]];
      return total;
    });
    if (!counts.some((count, i) => count && (model.compile!.lossWeights?.[i] ?? 1) > 0)) continue;
    let sums: tf.Tensor[] | undefined;
    try {
      for (let i = from; i < end; i += batchSize) {
        const previous = sums;
        sums = tf.tidy(() => {
          const index = tf.tensor1d(Int32Array.from(order.subarray(i, Math.min(end, i + batchSize))), 'int32');
          const inputs = xs.map(x => tf.gather(x, index));
          const labels = ys.map(y => tf.gather(y, index));
          const { grads } = tf.variableGrads(() => objective(model, labels, forward(net, inputs), counts), params);
          return params.map((p, k) => {
            const g = grads[p.name];
            if (!g) throw new GradflowError('A parameter has no gradient. Check its path to the output.', { blockId: id });
            return previous ? tf.add(previous[k], g) : g;
          });
        });
        if (previous) tf.dispose(previous);
      }
      net.optimizer.applyGradients(params.map((p, k) => ({ name: p.name, tensor: sums![k] })));
      updated = true;
    } finally { if (sums) tf.dispose(sums); }
  }
  if (!updated) throw new GradflowError('Training needs at least one enabled output with an unmasked target.', { blockId: id });
  return scoreBatch(model, net, xs, ys, batchSize);
}
