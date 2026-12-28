import { GradflowError, formatShape, isTensor, toNumber, type Tensor, type Value } from './ir';
import { checkedSize } from './tensor';

export type ImageInput = (name: string, fallback?: Value) => Value;

export function dimension(value: Value, label: string, blockId: string): number {
  const size = toNumber(value, blockId, label);
  if (!Number.isSafeInteger(size) || size <= 0) {
    throw new GradflowError(`Use a positive whole number for ${label}.`, { blockId });
  }
  return size;
}

function readImage(value: Value, blockId: string) {
  if (!isTensor(value) || value.shape.length < 2 || value.shape.length > 4) {
    throw new GradflowError('Use an image [height, width, channels] or an image batch [count, height, width, channels].', { blockId });
  }
  const batched = value.shape.length === 4;
  const [height, width, channels = 1] = value.shape.slice(batched ? 1 : 0);
  const count = batched ? value.shape[0] : 1;
  if (![1, 3, 4].includes(channels) || checkedSize(value.shape, blockId) !== value.data.length) {
    throw new GradflowError(`Expected grayscale, RGB or RGBA pixels, got ${formatShape(value.shape)}.`, { blockId });
  }
  let scale = value.dtype === 'int32' ? 255 : 1;
  for (const n of value.data) {
    if (!Number.isFinite(n) || n < 0 || n > 255) {
      throw new GradflowError('Image values must be finite numbers from 0 to 1 or 0 to 255.', { blockId });
    }
    if (n > 1) scale = 255;
  }
  return { count, height, width, channels, batched, scale, tensor: value };
}

type Image = ReturnType<typeof readImage>;

function output(image: Image, shape: number[], blockId: string, unit = false): Tensor {
  const size = checkedSize(shape, blockId);
  const dtype = unit ? 'float32' : image.tensor.dtype;
  const data = dtype === 'int32' ? new Int32Array(size) : new Float32Array(size);
  const classNames = image.tensor.classNames;
  return { kind: 'tensor', dtype, shape, data, ...(classNames && { classNames }) };
}

/** Backward affine sampling in pixel-center coordinates. Edges clamp on resize, rotation pads in black. */
function spatial(image: Image, op: string, input: ImageInput, id: string, random: () => number): Tensor {
  const { count, height: h, width: w, channels: c, tensor, batched } = image;
  const width = op === 'resize' ? dimension(input('WIDTH', 32), 'width', id) : w;
  const height = op === 'resize' ? dimension(input('HEIGHT', 32), 'height', id) : h;
  const out = output(image, [...(batched ? [count] : []), height, width, c], id);
  const maxAngle = op === 'rotate' ? toNumber(input('DEGREES', 15), id, 'rotation') : 0;
  if (maxAngle < 0 || maxAngle > 180) throw new GradflowError('Use a rotation from 0 to 180 degrees.', { blockId: id });
  const keep = op === 'crop' ? toNumber(input('PERCENT', 85), id, 'crop') / 100 : 1;
  if (!(keep > 0 && keep <= 1)) throw new GradflowError('Keep more than 0% and at most 100% of each side.', { blockId: id });
  const ch = Math.max(1, Math.round(h * keep));
  const cw = Math.max(1, Math.round(w * keep));
  const data = tensor.data;
  let dst = 0;
  for (let b = 0; b < count; b++) {
    const angle = maxAngle ? (2 * random() - 1) * maxAngle * Math.PI / 180 : 0;
    const cos = Math.cos(angle), sin = Math.sin(angle);
    const top = ch === h ? 0 : Math.floor(random() * (h - ch + 1));
    const left = cw === w ? 0 : Math.floor(random() * (w - cw + 1));
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const dx = (x + 0.5) * cw / width - cw / 2;
        const dy = (y + 0.5) * ch / height - ch / 2;
        const sx = cos * dx + sin * dy + (cw - 1) / 2;
        const sy = cos * dy - sin * dx + (ch - 1) / 2;
        if (angle && (sx < -0.5 || sy < -0.5 || sx > cw - 0.5 || sy > ch - 0.5)) {
          dst += c;
          continue;
        }
        const u = Math.max(0, Math.min(cw - 1, sx));
        const v = Math.max(0, Math.min(ch - 1, sy));
        const x0 = Math.floor(u), y0 = Math.floor(v);
        const a = u - x0, d = v - y0;
        const nw = ((b * h + top + y0) * w + left + x0) * c;
        const ne = x0 + 1 < cw ? nw + c : nw;
        const stride = y0 + 1 < ch ? w * c : 0;
        for (let k = 0; k < c; k++) {
          const upper = (1 - a) * data[nw + k] + a * data[ne + k];
          const lower = (1 - a) * data[nw + stride + k] + a * data[ne + stride + k];
          const pixel = (1 - d) * upper + d * lower;
          out.data[dst++] = out.dtype === 'int32' ? Math.round(pixel) : pixel;
        }
      }
    }
  }
  return out;
}

export function imageOp(
  op: string, input: ImageInput, id: string, fields: Record<string, unknown> = {}, random = Math.random,
): Tensor {
  const image = readImage(input(op === 'from_tensor' ? 'TENSOR' : 'IMAGE'), id);
  const { width, height, count, channels, batched, tensor, scale } = image;
  const pixels = width * height;
  const sample = pixels * channels;
  const shape = [height, width, channels];
  const full = batched ? [count, ...shape] : shape;
  const { data } = tensor;

  if (op === 'to_tensor') return { ...tensor, shape: [count, ...shape] };
  if (op === 'from_tensor') {
    const i = toNumber(input('INDEX', 0), id, 'image index');
    if (!Number.isSafeInteger(i) || i < 0 || i >= count) {
      throw new GradflowError(`Image index ${i} is out of range. Use 0 through ${count - 1}.`, { blockId: id });
    }
    return { ...tensor, shape, data: data.slice(i * sample, (i + 1) * sample) };
  }
  if (op === 'normalize') {
    const out = output(image, full, id, true);
    for (let i = 0; i < data.length; i++) out.data[i] = data[i] / scale;
    return out;
  }
  if (op === 'grayscale') {
    const out = output(image, [...full.slice(0, -1), 1], id);
    for (let i = 0; i < out.data.length; i++) {
      const p = i * channels;
      const gray = channels === 1 ? data[p] : 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
      out.data[i] = out.dtype === 'int32' ? Math.round(gray) : gray;
    }
    return out;
  }
  if (op === 'rotate' || op === 'resize' || op === 'crop') return spatial(image, op, input, id, random);

  const defaultPercent = op === 'flip' ? 50 : op === 'brightness' ? 15 : 5;
  const fraction = toNumber(input('PERCENT', defaultPercent), id, 'percentage') / 100;
  if (fraction < 0 || fraction > 1) throw new GradflowError('Use a percentage from 0 to 100.', { blockId: id });
  const out = output(image, full, id);
  for (let b = 0; b < count; b++) {
    const offset = b * sample;
    if (op === 'flip') {
      const flip = random() < fraction;
      const vertical = fields.AXIS === 'vertical';
      for (let y = 0; y < height; y++) {
        const v = flip && vertical ? height - 1 - y : y;
        for (let x = 0; x < width; x++) {
          const u = flip && !vertical ? width - 1 - x : x;
          const source = offset + (v * width + u) * channels;
          const target = offset + (y * width + x) * channels;
          for (let k = 0; k < channels; k++) out.data[target + k] = data[source + k];
        }
      }
    } else {
      const delta = () => (2 * random() - 1) * fraction * scale;
      const exposure = op === 'brightness' ? delta() : 0;
      for (let i = offset; i < offset + sample; i++) {
        const shift = channels === 4 && i % 4 === 3 ? 0 : op === 'noise' ? delta() : exposure;
        const pixel = Math.max(0, Math.min(scale, data[i] + shift));
        out.data[i] = out.dtype === 'int32' ? Math.round(pixel) : pixel;
      }
    }
  }
  return out;
}
