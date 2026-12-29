import { canonicalFormat } from './compatibility';
import type { LayersModel } from '@tensorflow/tfjs-layers';
import { EidovelError, type Tensor } from './ir';
import { disposeModel, evaluationTarget, type ModelWeight } from './engine';
import { MODEL_FILE_MAX_BYTES, restoreModel } from './modelFile';
import { checkBatches } from './nativeNetwork';
import { WeightTimeline, type WeightFrame, type WeightTrace } from './timeline';

export const HISTORY_FILE_MAX_BYTES = 112 * 1024 * 1024;
const MAX_WEIGHTS = 48 * 1024 * 1024;
const MAX_SAMPLES = 2 * 1024 * 1024;
const littleEndian = new Uint8Array(new Uint32Array([1]).buffer)[0] === 1;
type Json = Record<string, unknown>;

function check(ok: unknown, message: string): asserts ok {
  if (!ok) throw new EidovelError('History archive: ' + message);
}
function object(value: unknown, keys: string): Json {
  const fields = keys.split(' ');
  check(value && typeof value === 'object' && !Array.isArray(value) &&
    fields.length === Object.keys(value).length && fields.every(k => Object.hasOwn(value,k)), 'missing or unexpected fields.');
  return value as Json;
}
function integer(value: unknown, min = 0): number {
  check(typeof value === 'number' && Number.isSafeInteger(value) && value >= min, 'invalid step, epoch or dimension.');
  return value;
}
function metric(value: unknown, accuracy = false): number | undefined {
  if (value === null || value === undefined || Number.isNaN(value)) return;
  check(typeof value === 'number' && Number.isFinite(value) && (!accuracy || value >= 0 && value <= 1),
    'invalid frame metric.');
  return value;
}

/** Check UTF-8 bytes and the structural budget before JSON.parse expands the document.
 * The checkpoint is a string and gets its own limits and schema validation in restoreModel. */
function checkText(text: string) {
  check(typeof text === 'string' && text.length <= HISTORY_FILE_MAX_BYTES, 'file exceeds 112 MiB.');
  let bytes = text.length, depth = 0, items = 0, quoted = false, escaped = false;
  for (let i=0; i<text.length; i++) {
    const c = text.charCodeAt(i);
    if (c >= 128) {
      if (c < 2048) bytes++;
      else if (c >= 0xd800 && c <= 0xdbff && text.charCodeAt(i+1) >= 0xdc00 && text.charCodeAt(i+1) <= 0xdfff) {
        bytes += 2; i++;
      } else bytes += 2;
    }
    if (escaped) escaped = false;
    else if (quoted && c === 92) escaped = true;
    else if (c === 34) quoted = !quoted;
    else if (!quoted) {
      if (c === 91 || c === 123) check(++depth <= 4, 'excessive JSON depth.');
      if (c === 93 || c === 125) depth--;
      if (c === 44) check(++items <= 12000, 'excessive JSON item count.');
    }
  }
  check(bytes <= HISTORY_FILE_MAX_BYTES, 'file exceeds 112 MiB.');
}

function swap(bytes: Uint8Array) {
  for (let i=0; i<bytes.length; i+=4) {
    const a=bytes[i], b=bytes[i+1];
    bytes[i]=bytes[i+3]; bytes[i+1]=bytes[i+2]; bytes[i+2]=b; bytes[i+3]=a;
  }
}
function encode(data: Float32Array | Int32Array | Uint8Array): string {
  check(data.every(Number.isFinite), 'non-finite sample or weight.');
  let bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  if (!littleEndian && !(data instanceof Uint8Array)) { bytes = bytes.slice(); swap(bytes); }
  const chunks: string[] = [];
  for (let i=0; i<bytes.length; i+=24576) chunks.push(btoa(String.fromCharCode(...bytes.subarray(i,i+24576))));
  return chunks.join('');
}
function decode(data: unknown, bytes: number, byteMask = false): ArrayBuffer {
  check(typeof data === 'string' && data.length === Math.ceil(bytes/3)*4, 'wrong byte count.');
  const result = new Uint8Array(bytes);
  let offset = 0;
  for (let i=0; i<data.length; i+=32768) {
    const chunk = data.slice(i,i+32768);
    let raw: string;
    try { raw = atob(chunk); }
    catch { throw new EidovelError('History archive: invalid base64.'); }
    check(btoa(raw) === chunk && offset + raw.length <= bytes, 'invalid base64 padding.');
    for (let j=0; j<raw.length; j++) result[offset++] = raw.charCodeAt(j);
  }
  check(offset === bytes, 'truncated data.');
  if (!littleEndian && !byteMask) swap(result);
  return result.buffer;
}

function frameSize(layout: ModelWeight[], count: number) {
  const bytes = layout.reduce((n,w)=>n+w.values.byteLength,0);
  check(count > 0 && count <= 1001 && count * layout.length <= 550000 && bytes * count <= MAX_WEIGHTS,
    'history exceeds 1,001 frames, 550,000 tensors or 48 MiB of weights.');
  return bytes;
}
function sampleBytes(value: unknown) {
  check(Array.isArray(value) && value.length >= 1 && value.length <= 7 && integer(value[0],1) <= 64,
    'expected 1 to 64 sample rows.');
  let count = 4;
  for (const dim of value) {
    count *= integer(dim,1);
    check(count <= MAX_SAMPLES, 'sample data exceeds 2 MiB.');
  }
  return count;
}

/** The current weights occur once, inside the original portable checkpoint. The
 * other frames use concatenated little-endian float32 in that same slot order. */
export function packTimeline(trace: WeightTrace): string {
  const { current, checkpoint } = trace;
  check(current && trace.frames.includes(current) && checkpoint && checkpoint.length <= MODEL_FILE_MAX_BYTES,
    'save a checkpoint for the current frame before exporting.');
  const frameBytes = frameSize(current.weights, trace.frames.length);
  let remaining = MAX_SAMPLES;
  const sample = (tensor: Tensor) => {
    const bytes = sampleBytes(tensor.shape);
    check(bytes === tensor.data.byteLength && (remaining -= bytes) >= 0, 'sample data exceeds 2 MiB.');
    if (tensor.lossMask) check(tensor.lossMask.length === tensor.data.length &&
      tensor.lossMask.every(v => v === 0 || v === 1) && (remaining -= tensor.lossMask.byteLength) >= 0, 'invalid mask or samples exceed 2 MiB.');
    return { dtype:tensor.dtype, shape:tensor.shape, data:encode(tensor.data),
      ...(tensor.lossMask && {mask:encode(tensor.lossMask)}) };
  };
  const frames = trace.frames.map(frame => {
    let data: string | null = null;
    if (frame !== current) {
      check(frame.weights.length === current.weights.length, 'inconsistent weight count.');
      const flat = new Float32Array(frameBytes/4);
      let offset = 0;
      frame.weights.forEach((w,i) => {
        const slot = current.weights[i];
        check(w.layer === slot.layer && w.name === slot.name && w.shape.join() === slot.shape.join() &&
          w.values.length === slot.values.length, 'inconsistent weight layout.');
        flat.set(w.values,offset);
        offset += w.values.length;
      });
      data = encode(flat);
    }
    return { epoch:integer(frame.epoch), loss:metric(frame.loss) ?? null, accuracy:metric(frame.accuracy,true) ?? null, data };
  });
  const result = JSON.stringify({
    format:'eidovel.history', version:1, name:trace.name, kind:trace.kind, stride:trace.stride,
    step:trace.step, current:current.epoch, checkpoint, frames,
    inputs:trace.inputs.map(sample), targets:trace.targets?.map(sample) ?? [],
  });
  checkText(result);
  return result;
}

export async function unpackTimeline(text: string): Promise<WeightTrace> {
  checkText(text);
  let raw: unknown;
  try { raw = JSON.parse(text); }
  catch { throw new EidovelError('History archive: invalid JSON.'); }
  const file = object(raw,'format version name kind stride step current checkpoint frames inputs targets');
  check(canonicalFormat(file.format) === 'eidovel.history' && file.version === 1, 'choose a .eidovel.history.json file.');
  check(typeof file.name === 'string' && file.name.length <= 1024, 'invalid trace name.');
  check(file.kind === 'epoch' || file.kind === 'step', 'unknown trace type.');
  check(typeof file.checkpoint === 'string' && file.checkpoint.length <= MODEL_FILE_MAX_BYTES, 'invalid checkpoint.');
  check(Array.isArray(file.frames) && file.frames.length >= 1 && file.frames.length <= 1001, 'invalid frame count.');
  check(Array.isArray(file.inputs) && Array.isArray(file.targets) &&
    file.inputs.length <= 64 && file.targets.length <= 64, 'too many sample tensors.');
  const current = integer(file.current), stride = integer(file.stride,1), step = integer(file.step);
  const model = await restoreModel(file.checkpoint);
  try {
    const trace = new WeightTimeline().finish(model,file.name);
    const layout = trace.current!.weights;
    const bytes = frameSize(layout,file.frames.length);
    check(file.kind === 'step' ? step === current : step === 0 &&
      (model.trainedEpoch === undefined || model.trainedEpoch === current), 'checkpoint epoch mismatch.');
    let last = -1;
    const frames: WeightFrame[] = file.frames.map(rawFrame => {
      const row = object(rawFrame,'epoch loss accuracy data');
      const epoch = integer(row.epoch);
      check(epoch > last, 'frames must be ordered and unique.');
      last = epoch;
      let weights = layout;
      if (epoch === current) check(row.data === null, 'current frame must use the checkpoint.');
      else {
        const flat = new Float32Array(decode(row.data,bytes));
        check(flat.every(Number.isFinite), 'non-finite weights.');
        let offset = 0;
        weights = layout.map(w=>{
          const values = flat.subarray(offset,offset+w.values.length);
          offset += values.length;
          check(w.name !== 'moving_variance' || values.every(v=>v>=0), 'negative BatchNorm variance.');
          return { ...w, values };
        });
      }
      return { epoch, weights, loss:metric(row.loss), accuracy:metric(row.accuracy,true) };
    });
    const active = frames.find(f=>f.epoch===current);
    check(active, 'missing checkpoint frame.');
    let remaining = MAX_SAMPLES;
    const sample = (value: unknown): Tensor => {
      const masked = !!value && typeof value === 'object' && Object.hasOwn(value, 'mask');
      const row = object(value,masked ? 'dtype shape data mask' : 'dtype shape data');
      check(row.dtype === 'int32' || row.dtype === 'float32', 'unknown sample type.');
      const bytes = sampleBytes(row.shape);
      check((remaining -= bytes) >= 0, 'sample data exceeds 2 MiB.');
      const buffer = decode(row.data,bytes);
      const data = row.dtype === 'float32' ? new Float32Array(buffer) : new Int32Array(buffer);
      check(data.every(Number.isFinite), 'non-finite samples.');
      if (masked) check((remaining -= data.length) >= 0, 'sample data exceeds 2 MiB.');
      const lossMask = masked ? new Uint8Array(decode(row.mask,data.length,true)) : undefined;
      check(!lossMask || lossMask.every(v => v === 0 || v === 1), 'invalid target mask.');
      return { kind:'tensor', shape:row.shape as number[], dtype:row.dtype, data, ...(lossMask && {lossMask}) };
    };
    const inputs = file.inputs.map(sample), targets = file.targets.map(sample);
    const outputs = (model.native as LayersModel).outputs;
    if (inputs.length) {
      checkBatches(model,inputs);
      check(targets.length === 0 || targets.length === outputs.length, 'incorrect target count.');
      targets.forEach((target,i)=>{
        evaluationTarget(model,inputs[0],target,i);
        const loss = model.compile!.headLosses?.[i] ?? model.compile!.loss;
        if (loss !== 'crossentropy' && loss !== 'bce') {
          const shape = target.shape.length === 1 ? [1] : target.shape.slice(1);
          check(shape.join() === outputs[i].shape.slice(1).join(), 'incorrect target shape.');
        }
      });
    } else check(!targets.length, 'targets without inputs.');
    return {
      ...trace, kind:file.kind, stride, step, frames, current:active, inputs,
      targets:targets.length ? targets : undefined, checkpoint:file.checkpoint,
    };
  } finally { disposeModel(model); }
}
