import { GradflowError, isDictionary, isTensor, type Dictionary, type Tensor, type Value } from './ir';
import { MAX_IMAGE_PIXELS, checkedSize } from './tensor';

export interface PairRequest {
  kind: 'pairs';
  blockId: string;
  width: number;
  height: number;
  channels: 'gray' | 'rgb';
  mask: 'binary' | 'ids';
}

export interface PixelFrame {
  width: number;
  height: number;
  data: Uint8ClampedArray;
}

export function checkPairSize(request: PairRequest, count: number) {
  const { width, height, blockId } = request;
  const channels = request.channels === 'rgb' ? 3 : 1;
  const pixels = checkedSize([count, height, width], blockId);
  checkedSize([count, height, width, channels], blockId);
  if (width * height > MAX_IMAGE_PIXELS) {
    throw new GradflowError('Use up to 65,536 pixels per image. Try 224 × 224 for RGB.', { blockId });
  }
  return { channels, pixels };
}

/** Keep the image order. Masks can be selected in any order. Exact basenames
 * take priority, including when the image itself ends in "_mask". */
export function matchImagePairs<T extends { name: string }>(images: T[], masks: T[], blockId?: string) {
  const fail = (message: string): never => { throw new GradflowError(message, { blockId }); };
  const names = new Map<string, T>(), matched = new Map<string, T>();
  const stem = (file: T) => file.name.replace(/\.[^.]+$/, '').trim().normalize('NFC').toLowerCase();
  if (!images.length || !masks.length) fail('Choose at least one image and its PNG mask.');
  for (const file of images) {
    if (!/\.(jpe?g|png)$/i.test(file.name)) fail('Choose PNG or JPEG images.');
    const key = stem(file);
    if (!key || names.has(key)) fail('Use a unique filename for every image. Check ' + file.name + '.');
    names.set(key, file);
  }
  for (const file of masks) {
    if (!/\.png$/i.test(file.name)) fail('Use lossless PNG masks so class IDs stay exact.');
    const raw = stem(file);
    const key = names.has(raw) ? raw : raw.replace(/[-_]mask$/, '');
    if (!names.has(key)) fail('No matching image for ' + file.name + '. Use the image name or add _mask.');
    if (matched.has(key)) fail('More than one mask matches ' + names.get(key)!.name + '.');
    matched.set(key, file);
  }
  return Array.from(names, ([key, image]) => {
    const mask = matched.get(key) ?? fail('Missing PNG mask for ' + image.name + '.');
    return { image, mask };
  });
}

/** Both rasters sample exactly the same source pixel center. Never interpolate
 * class IDs. Fully transparent mask pixels are excluded from loss and accuracy. */
export async function loadImagePairs<T extends { name: string }>(
  request: PairRequest, images: T[], masks: T[],
  read: (file: T, isMask: boolean) => Promise<PixelFrame>,
): Promise<Dictionary> {
  const pairs = matchImagePairs(images, masks, request.blockId);
  const count = pairs.length;
  const { width, height, blockId } = request;
  const { channels, pixels } = checkPairSize(request, count);
  const features = new Float32Array(pixels * channels), labels = new Int32Array(pixels);
  let largest = -1;
  for (const [index, pair] of pairs.entries()) {
    const image = await read(pair.image, false);
    const mask = await read(pair.mask, true);
    const w = image.width, h = image.height;
    if (mask.width !== w || mask.height !== h) {
      throw new GradflowError(pair.image.name + ' and ' + pair.mask.name + ' need the same original width and height.', { blockId });
    }
    if (!Number.isSafeInteger(w) || !Number.isSafeInteger(h) || w < 1 || h < 1 ||
        image.data.length !== w * h * 4 || mask.data.length !== w * h * 4) {
      throw new GradflowError('Expected complete RGBA pixels for ' + pair.image.name + ' and its mask.', { blockId });
    }
    for (let y = 0; y < height; y++) {
      const row = Math.floor((y + 0.5) * h / height);
      for (let x = 0; x < width; x++) {
        const col = Math.floor((x + 0.5) * w / width);
        const src = (row * w + col) * 4, dst = (index * height + y) * width + x;
        const alpha = image.data[src + 3] / 255;
        if (channels === 1) {
          const gray = image.data[src] * 0.299 + image.data[src + 1] * 0.587 + image.data[src + 2] * 0.114;
          features[dst] = gray / 255 * alpha + (1 - alpha);
        } else {
          for (let c = 0; c < 3; c++) features[3 * dst + c] = image.data[src + c] / 255 * alpha + (1 - alpha);
        }
        const level = mask.data[src];
        if (!mask.data[src + 3]) labels[dst] = -1;
        else {
          if (mask.data[src + 3] !== 255 || mask.data[src + 1] !== level || mask.data[src + 2] !== level) {
            throw new GradflowError('Use opaque grayscale pixels or fully transparent areas in ' + pair.mask.name + '.', { blockId });
          }
          labels[dst] = request.mask === 'binary' ? Number(level > 0) : level;
          largest = Math.max(largest, labels[dst]);
        }
      }
    }
  }
  if (largest < 0) throw new GradflowError('All mask pixels are transparent. Label at least one pixel.', { blockId });
  const targets: Tensor = { kind: 'tensor', dtype: 'int32', shape: [count, height, width], data: labels,
    classNames: Array.from({ length: Math.max(2, largest + 1) }, (_, i) => 'class ' + i) };
  const inputs: Tensor = { kind: 'tensor', dtype: 'float32', shape: [count, height, width, channels], data: features };
  return new Map<string, Value>([['images', inputs], ['masks', targets], ['names', pairs.map(p => p.image.name)]]);
}

export function pairedTensor(value: Value, mode: 'images' | 'masks', blockId?: string, request?: PairRequest): Tensor {
  const images = isDictionary(value) && value.get('images');
  const masks = isDictionary(value) && value.get('masks');
  if (!isTensor(images) || !isTensor(masks) || images.shape.length !== 4 || ![1, 3].includes(images.shape[3]) ||
      images.shape.slice(0, 3).join() !== masks.shape.join() ||
      (request && images.shape.slice(1).join() !== [request.height, request.width, request.channels === 'rgb' ? 3 : 1].join())) {
    throw new GradflowError('Choose paired images and matching segmentation masks.', { blockId });
  }
  return mode === 'masks' ? masks : images;
}
