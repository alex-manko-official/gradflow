import { GradflowError, isTensor, type Model, type Tensor, type Value } from './ir';
import { checkedSize, createTensor } from './tensor';

export function sequenceBatch(type: string, value: Value, size: number, id?: string): Tensor {
  const fail = (message: string): never => { throw new GradflowError(message, { blockId: id }); };
  if (!Number.isInteger(size) || size < 0 || size > 65536) fail('Width must be 0 (longest sequence) or up to 65,536.');
  const mask = type === 'gradflow_sequence_mask';
  const lengths = type === 'gradflow_sequence_lengths';
  const rows = isTensor(value) && value.shape.length === 1 && mask ? Array.from(value.data) : value;
  if (!Array.isArray(rows) || !rows.length) return fail(mask ? 'Provide a vector of sequence lengths.' : 'Use a list of numeric lists.');
  let width = 0;
  const counts = rows.map(row => {
    if (!mask && !Array.isArray(row)) return fail('Each sequence should be a list of numbers.');
    const n = mask ? row : (row as number[]).length;
    if (typeof n !== 'number' || !Number.isInteger(n) || n < 0 || n > 65536) return fail('Use lengths from 0 to 65,536.');
    width = Math.max(width, n);
    return n;
  });
  if (lengths) return createTensor(counts, [counts.length], 'int32');
  if (size && width > size) fail('A sequence exceeds the requested width. Increase it or use 0 for automatic padding.');
  width = size || width;
  if (!width) fail('Specify a positive width when every sequence is empty.');
  const result = new Float32Array(checkedSize([rows.length, width], id));
  rows.forEach((row, i) => {
    const start = i * width;
    if (mask) result.fill(1, start, start + counts[i]);
    else (row as number[]).forEach((value, j) => {
      if (typeof value !== 'number' || !Number.isFinite(Math.fround(value))) fail('Pad sequences requires finite numeric elements.');
      result[start + j] = value;
    });
  });
  return { kind: 'tensor', dtype: 'float32', shape: [rows.length, width], data: result };
}

/** A masked graph declares an upper bound. Shorter batches may arrive trimmed to their
 * own longest sequence. Expand only an unambiguous (sequence, padding mask) pair. */
export function alignPaddedInputs(model: Model, xs: Tensor[], id?: string): Tensor[] {
  const graph = model?.graph;
  if (!graph || graph.inputs.length !== xs.length || !xs.every(isTensor)) return xs;
  const result = xs.slice();
  function source(ref: number) {
    while (ref >= 0) {
      const layer = model.layers[ref];
      if (!['embedding','positional_encoding','activation','formula_activation','linear','layernorm','dropout','masked_attention'].includes(layer.type)) return;
      ref = graph!.parents[ref][0];
    }
    return -ref - 1;
  }
  for (const [i, layer] of model.layers.entries()) {
    if (layer.type !== 'masked_attention' && layer.type !== 'masked_mean') continue;
    const parents = graph.parents[i];
    if (parents.length !== 2 || parents[1] >= 0) continue;
    const seq = source(parents[0]);
    const mask = -parents[1] - 1;
    if (seq === undefined || graph.inputs[mask].length !== 1) continue;
    const limit = graph.inputs[mask][0], width = xs[seq].shape[1];
    if (width >= limit || !width || graph.inputs[seq][0] !== limit || xs[mask].shape[1] !== width) continue;
    for (const n of [seq, mask]) {
      const x = xs[n];
      if (x.shape.slice(2).join() !== graph.inputs[n].slice(1).join()) continue;
      const shape = [x.shape[0], ...graph.inputs[n]];
      const count = checkedSize(shape, id);
      const data = x.dtype === 'int32' ? new Int32Array(count) : new Float32Array(count);
      const stride = x.data.length / x.shape[0];
      for (let b = 0; b < x.shape[0]; b++) data.set(x.data.subarray(b * stride, (b + 1) * stride), b * count / x.shape[0]);
      result[n] = { ...x, shape, data };
    }
  }
  return result;
}
