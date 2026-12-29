import digits from './data/digits.txt?raw';
import type { AstBlock } from './interpreter';
import { GradflowError, isDataset, isTensor, isDictionary, toNumber, type Dataset, type Tensor, type Value } from './ir';
import { MAX_IMAGE_PIXELS, checkedSize } from './tensor';
import { dimension, imageOp, type ImageInput } from './imageOps';
import { checkPairSize, pairedTensor, type PairRequest } from './imagePairs';
export { loadImagePairs, matchImagePairs, type PairRequest, type PixelFrame } from './imagePairs';

import { imageLoader, validateLoader, partitions, type LoaderRequest, type Partition } from './imageLoader';
import { augmentImage, pairedAugment, type Augmentation } from './augmentation';
import { seededRandom } from './datasets';
export * from './imageLoader';
export * from './augmentation';

export type ImageRequest =
  | LoaderRequest
  | PairRequest
  | { kind: 'image' | 'camera'; blockId: string }
  | { kind: 'dataset'; blockId: string; width: number; height: number };

export interface ImageHost {
  onImages?: (request: ImageRequest) => Promise<Value>;
}

const operations = new Set([
  'loader', 'loader_batch', 'loader_field', 'loader_count', 'augment', 'augment_pairs',
  'load', 'camera', 'dataset', 'digits', 'resize', 'grayscale', 'to_tensor', 'from_tensor',
  'normalize', 'rotate', 'flip', 'crop', 'brightness', 'noise', 'pairs', 'pair_data',
]);

export function isImageBlock(type: string): boolean {
  return type === 'gradflow_train_loader' || (type.startsWith('gradflow_image_') && operations.has(type.slice('gradflow_image_'.length)));
}

/** Balanced subset of the UCI Optical Digits training data. See data/DIGITS.md. */
export function loadDigits(): Dataset {
  const samples = digits.trim().split(/\r?\n/);
  const featureNames = Array.from({ length: 64 }, (_, i) => `pixel_${Math.floor(i / 8)}_${i % 8}`);
  return {
    kind: 'dataset', id: 'digits', name: 'Digits', sampleShape: [8, 8, 1],
    classes: Array.from('0123456789'), featureNames,
    labels: samples.map(s => Number(s[0])),
    features: samples.map(s => Array.from(s.slice(1), pixel => Number.parseInt(pixel, 17) / 16)),
  };
}

export interface ImageGroup {
  label: string;
  images: Tensor[];
}

function checkDatasetSize(width: number, height: number, count: number, blockId?: string) {
  checkedSize([count, height, width, 3], blockId);
  if (width * height > MAX_IMAGE_PIXELS) {
    throw new GradflowError('Use up to 65,536 pixels per RGB sample. Try 32 × 32 or 224 × 224.', { blockId });
  }
}

/** A labeled collection stores one normalized RGB row per sample. */
export function imageDataset(groups: ImageGroup[], width: number, height: number, blockId?: string): Dataset {
  const classes = groups.map(group => group.label.trim());
  if (classes.length < 2 || classes.some(name => !name) || new Set(classes).size !== classes.length) {
    throw new GradflowError('Use at least two classes with distinct, non-empty names.', { blockId });
  }
  if (groups.some(group => !group.images.length)) throw new GradflowError('Add images to each class.', { blockId });
  const count = groups.reduce((sum, group) => sum + group.images.length, 0);
  const sampleShape = [height, width, 3];
  checkDatasetSize(width, height, count, blockId);
  const labels: number[] = [];
  const features: number[][] = [];
  for (const [label, group] of groups.entries()) {
    for (const image of group.images) {
      if (image.shape.length !== 3 || sampleShape.some((n, i) => image.shape[i] !== n)) {
        throw new GradflowError(`Each example must be an RGB image of size ${width} × ${height}.`, { blockId });
      }
      const normalized = imageOp('normalize', () => image, blockId ?? '');
      features.push(Array.from(normalized.data));
      labels.push(label);
    }
  }
  const featureNames = Array.from({ length: width * height * 3 }, (_, i) => 'pixel_' + i);
  return { kind: 'dataset', id: 'images', name: 'Images', sampleShape, classes, features, labels, featureNames };
}

async function requestImages(request: ImageRequest, host: ImageHost): Promise<Value> {
  const { blockId } = request;
  if (!host.onImages) throw new GradflowError('Open this program in Studio to choose images.', { blockId });
  const value = await host.onImages(request);
  if (request.kind === 'loader') {
    imageLoader(value,blockId);
  } else if (request.kind === 'pairs') {
    pairedTensor(value, 'images', blockId, request);
  } else if (request.kind === 'dataset') {
    if (!isDataset(value) || !value.sampleShape) throw new GradflowError('Choose a labeled set of images.', { blockId });
  } else if (!isTensor(value) || value.shape.length !== 3) {
    throw new GradflowError('Choose a single image.', { blockId });
  }
  return value;
}

export function evalImageBlock(block: AstBlock, input: ImageInput, host: ImageHost): Value | Promise<Value> {
  const { type, id } = block;
  const op = type.slice('gradflow_image_'.length);
  if (!isImageBlock(type)) throw new GradflowError('Unknown image operation.', { blockId: id });
  if (op === 'digits') return loadDigits();
  const number = (key:string,fallback:number)=>toNumber(input(key,fallback), id, key.toLowerCase());
  if (op === 'loader') {
    const request:LoaderRequest = {kind:'loader',blockId:id,
      width: dimension(input('WIDTH',32),'width',id),height:dimension(input('HEIGHT',32),'height',id),
      batch:dimension(input('BATCH',16),'batch',id),seed:number('SEED',42),cache:number('CACHE',32),
      validation:number('VALIDATION',0),test:number('TEST',0),shuffle:String(block.fields?.SHUFFLE??'TRUE').toUpperCase()==='TRUE'};
    validateLoader(request);
    return requestImages(request,host);
  }
  if(op==='loader_batch'||op==='loader_count'){
    const loader=imageLoader(input('LOADER'),id);
    const part=String(block.fields?.PART??'train') as Partition;
    if(!partitions.includes(part))throw new GradflowError('Choose a loader split.',{blockId:id});
    if(op==='loader_count')return loader.batches(part);
    return loader.read(part,number('INDEX',0),number('EPOCH',0))
      .then(({images,labels,distributions})=>new Map<string,Value>([['images',images],['labels',labels],['distributions',distributions]]));
  }
  if(op==='loader_field'){
    const batch=input('DATA');
    const key=String(block.fields?.KEY??'images');
    const value=isDictionary(batch)&&batch.get(key);
    if(!isTensor(value))throw new GradflowError('Connect a batch from the image loader.',{blockId:id});
    return value;
  }
  if(op==='augment'||op==='augment_pairs'){
    const step={kind:String(block.fields?.OP??(op==='augment'?'jitter':'flip')) as Augmentation,amount:number('AMOUNT',25)};
    const seed=number('SEED',0);
    const random=seed?seededRandom(seed):Math.random;
    return op==='augment'?augmentImage(input('IMAGE'),step,id,random):pairedAugment(input('PAIRS'),step,id,random);
  }
  if (op === 'pair_data') return pairedTensor(input('PAIRS'), block.fields?.MODE === 'masks' ? 'masks' : 'images', id);
  if (op === 'pairs') {
    const request: PairRequest = {
      kind: 'pairs', blockId: id,
      width: dimension(input('WIDTH', 32), 'width', id),
      height: dimension(input('HEIGHT', 32), 'height', id),
      channels: block.fields?.CHANNELS === 'rgb' ? 'rgb' : 'gray',
      mask: block.fields?.MASK === 'ids' ? 'ids' : 'binary',
    };
    checkPairSize(request, 1);
    return requestImages(request, host);
  }
  if (op === 'load' || op === 'camera') {
    return requestImages({ kind: op === 'load' ? 'image' : 'camera', blockId: id }, host);
  }
  if (op === 'dataset') {
    const width = dimension(input('WIDTH', 16), 'width', id);
    const height = dimension(input('HEIGHT', 16), 'height', id);
    checkDatasetSize(width, height, 2, id);
    return requestImages({ kind: 'dataset', width, height, blockId: id }, host);
  }
  return imageOp(op, input, id, block.fields);
}

export function imagePython(block: AstBlock, expr: (b: AstBlock | null) => string): string | undefined {
  if (!isImageBlock(block.type)) return undefined;
  const arg = (key: string, fallback = 'None') => {
    const input = block.inputs?.[key];
    if (!input) return fallback;
    const value = Array.isArray(input) ? input[0] : 'type' in input ? input : input.block ?? input.shadow;
    return value ? expr(value as AstBlock) : fallback;
  };
  const x = arg('IMAGE');
  switch (block.type.slice('gradflow_image_'.length)) {
    case 'digits': return 'load_dataset("Digits")';
    case 'loader': return 'choose_image_loader(width=' + arg('WIDTH','32') + ', height=' + arg('HEIGHT','32') +
      ', batch_size=' + arg('BATCH','16') + ', seed=' + arg('SEED','42') + ', cache=' + arg('CACHE','32') +
      ', validation=' + arg('VALIDATION','0') + '/100, test=' + arg('TEST','0') + '/100, shuffle=' +
      (String(block.fields?.SHUFFLE).toUpperCase()==='FALSE'?'False':'True') + ')';
    case 'loader_count': return 'len(' + arg('LOADER') + '[' + JSON.stringify(block.fields?.PART??'train') + '])';
    case 'loader_batch': return arg('LOADER') + '.batch(' + JSON.stringify(block.fields?.PART??'train') +
      ', index=' + arg('INDEX','0') + ', epoch=' + arg('EPOCH','0') + ')';
    case 'loader_field': return arg('DATA') + '[' + JSON.stringify(block.fields?.KEY??'images') + ']';
    case 'augment': case 'augment_pairs': {
      const pairs = block.type.endsWith('_pairs');
      return (pairs?'augment_pairs(':'augment(') + arg(pairs?'PAIRS':'IMAGE') + ', ' +
        JSON.stringify(block.fields?.OP??(pairs?'flip':'jitter')) + ', amount=' + arg('AMOUNT','25') +
        ', seed=' + arg('SEED','0') + ')';
    }
    case 'load': return 'choose_image(mode="RGB")';
    case 'camera': return 'capture_frame()';
    case 'pairs': return `choose_image_pairs(width=${arg('WIDTH', '32')}, height=${arg('HEIGHT', '32')}, ` +
      `channels="${block.fields?.CHANNELS === 'rgb' ? 'rgb' : 'gray'}", mask="${block.fields?.MASK === 'ids' ? 'ids' : 'binary'}", resize="nearest")`;
    case 'pair_data': return arg('PAIRS') + (block.fields?.MODE === 'masks' ? '["masks"]' : '["images"]');
    case 'dataset': return `choose_labeled_images(width=${arg('WIDTH', '16')}, height=${arg('HEIGHT', '16')})`;
    case 'resize': return `resize_image(${x}, width=${arg('WIDTH', '32')}, height=${arg('HEIGHT', '32')})`;
    case 'grayscale': return `grayscale(${x})`;
    case 'normalize': return `normalize_pixels(${x})`;
    case 'to_tensor': return `image_batch(${x})`;
    case 'from_tensor': return `image_batch(${arg('TENSOR')})[${arg('INDEX', '0')}]`;
    case 'flip':
      return `random_flip(${x}, axis="${block.fields?.AXIS === 'vertical' ? 'vertical' : 'horizontal'}", p=${arg('PERCENT', '50')} / 100)`;
    case 'rotate': return `random_rotation(${x}, degrees=${arg('DEGREES', '15')})`;
    case 'crop': return `random_resized_crop(${x}, keep=${arg('PERCENT', '85')} / 100)`;
    case 'brightness': return `random_brightness(${x}, amount=${arg('PERCENT', '15')} / 100)`;
    case 'noise': return `uniform_noise(${x}, amount=${arg('PERCENT', '5')} / 100)`;
  }
}
