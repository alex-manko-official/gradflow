import * as Blockly from 'blockly';
import { augmentations, spatialAugmentations } from '@gradflow/core';
import type { CategoryDef } from './blocks';

const images = '#366F9A';
const augmentation = '#438378';
const image = () => ({ type: 'input_value', name: 'IMAGE', check: 'Tensor' });
const number = (name: string) => ({ type: 'input_value', name, check: 'Number' });

const loader = () => ({ type:'input_value', name:'LOADER', check:'Dictionary' });
const part = () => ({ type:'field_dropdown', name:'PART', options:[['train','train'],['validation','validation'],['test','test']] });
const imageDefs = [
  {
    type:'gradflow_image_loader', message0:'image loader · width %1 height %2 batch %3 validation %4 %% test %5 %% seed %6 cache %7 shuffle %8',
    args0:[...['WIDTH','HEIGHT','BATCH','VALIDATION','TEST','SEED','CACHE'].map(number),{type:'field_checkbox',name:'SHUFFLE',checked:true}],
    output:'Dictionary',inputsInline:false,
    tooltip:'Choose class folders in Files, inspect images and set training transforms. Save this loader in a variable. Cache is the number of decoded images to keep, limited to 8 MiB.',
  },
  {
    type:'gradflow_train_loader',message0:'%1 %2 from images %3 epochs %4',previousStatement:null,nextStatement:null,
    args0:[{type:'field_dropdown',name:'MODE',options:[['train','train'],['resume','resume']]},
      {type:'input_value',name:'MODEL',check:'Model'},loader(),number('EPOCHS')],
    tooltip:'Fit a cross-entropy classifier one batch at a time. Holdouts are read without random augmentation. Resume keeps optimizer and epoch history.',
  },
  {
    type:'gradflow_image_loader_count',message0:'%1 batches in %2',args0:[part(),loader()],output:'Number',
    tooltip:'Count batches in this split, including the final short batch.',
  },
  {
    type:'gradflow_image_loader_batch',message0:'%1 batch %2 epoch %3 from %4',args0:[part(),number('INDEX'),number('EPOCH'),loader()],output:'Dictionary',
    tooltip:'Read one batch. Epoch and batch indices start at zero. Training order and transforms depend on the seed and epoch.',
  },
  {
    type:'gradflow_image_loader_field',message0:'%1 of image batch %2',
    args0:[{type:'field_dropdown',name:'KEY',options:[['images','images'],['class IDs before mixing','labels'],['class distributions','distributions']]},
      {type:'input_value',name:'DATA',check:'Dictionary'}],output:'Tensor',
    tooltip:'Inspect augmented pixels, original class IDs or the distributions used for MixUp and CutMix.',
  },
  {
    type:'gradflow_image_augment_pairs',message0:'%1 on image pairs %2 amount %3 seed %4',
    args0:[{type:'field_dropdown',name:'OP',options:spatialAugmentations.map(k=>[augmentations[k],k])},
      {type:'input_value',name:'PAIRS',check:'Dictionary'},number('AMOUNT'),number('SEED')],output:'Dictionary',
    tooltip:'Transform images and segmentation masks with the same pixel map. Rotation uses degrees. Crop keeps a percentage. Seed 0 is random.',
  },
  {
    type: 'gradflow_image_digits', message0: 'Digits · 8 × 8', output: 'Dataset',
    tooltip: '800 handwritten digits from UCI. Each sample has shape [8, 8, 1], scaled from 0 to 1.',
  },
  {
    type: 'gradflow_image_load', message0: 'load image · PNG / JPEG', output: 'Tensor',
    tooltip: 'Choose a local PNG or JPEG when the program runs. Returns RGB pixels from 0 to 255.',
  },
  {
    type: 'gradflow_image_camera', message0: 'take photo with camera', output: 'Tensor',
    tooltip: 'Wait for you to start the camera and take a photo. The camera stops after capture.',
  },
  {
    type: 'gradflow_image_dataset', message0: 'labeled images width %1 height %2',
    args0: [number('WIDTH'), number('HEIGHT')], output: 'Dataset',
    tooltip: 'Name classes and choose PNG or JPEG files. Each image becomes a resized RGB sample scaled to 0–1.',
  },
  {
    type: 'gradflow_image_pairs', message0: 'paired %1 images and %2 masks width %3 height %4',
    args0: [
      { type: 'field_dropdown', name: 'CHANNELS', options: [['grayscale', 'gray'], ['RGB', 'rgb']] },
      { type: 'field_dropdown', name: 'MASK', options: [['binary', 'binary'], ['class ID', 'ids']] },
      number('WIDTH'), number('HEIGHT'),
    ], output: 'Dictionary',
    tooltip: 'Choose photos and matching PNG masks. Save the pairs in a variable. Both use the same nearest-neighbor resize.',
  },
  {
    type: 'gradflow_image_pair_data', message0: '%1 of image pairs %2',
    args0: [
      { type: 'field_dropdown', name: 'MODE', options: [['images', 'images'], ['masks', 'masks']] },
      { type: 'input_value', name: 'PAIRS', check: 'Dictionary' },
    ], output: 'Tensor',
    tooltip: 'Get normalized image inputs or one class ID per pixel. Transparent pixels are marked −1 to ignore.',
  },
  {
    type: 'gradflow_image_resize', message0: 'resize %1 width %2 height %3',
    args0: [image(), number('WIDTH'), number('HEIGHT')], output: 'Tensor',
    tooltip: 'Use bilinear interpolation to resize each image to this width and height.',
  },
  {
    type: 'gradflow_image_grayscale', message0: 'convert %1 to grayscale',
    args0: [image()], output: 'Tensor', tooltip: 'Combine red, green and blue into one brightness channel.',
  },
  {
    type: 'gradflow_image_normalize', message0: 'normalize pixels of %1',
    args0: [image()], output: 'Tensor', tooltip: 'Scale byte pixels to 0–1. Already normalized float pixels stay the same.',
  },
  {
    type: 'gradflow_image_to_tensor', message0: 'image %1 to tensor batch',
    args0: [image()], output: 'Tensor', tooltip: 'Add a batch dimension [1, height, width, channels] for prediction.',
  },
  {
    type: 'gradflow_image_from_tensor', message0: 'tensor %1 to image at index %2',
    args0: [{ type: 'input_value', name: 'TENSOR', check: 'Tensor' }, number('INDEX')], output: 'Tensor',
    tooltip: 'Extract one image. Tensor indices start at 0. For a single image use index 0.',
  },
];
const augmentDefs = [
  {
    type:'gradflow_image_augment',message0:'%1 on %2 amount %3 seed %4',
    args0:[{type:'field_dropdown',name:'OP',options:Object.entries(augmentations).filter(([k])=>!['flip','rotate','crop','brightness','noise'].includes(k))
      .sort(([a],[b])=>a==='jitter'?-1:b==='jitter'?1:0).map(([v,k])=>[k,v])},image(),number('AMOUNT'),number('SEED')],
    tooltip:'Choose percentage strength or area. Channel standardization is per image. Seed 0 samples a new transformation.',
  },
  {
    type: 'gradflow_image_rotate', message0: 'randomly rotate %1 up to ± %2 °',
    args0: [image(), number('DEGREES')], tooltip: 'Rotate around the center in either direction and fill exposed corners with black.',
  },
  {
    type: 'gradflow_image_flip', message0: 'randomly flip %1 %2 chance %3 %%',
    args0: [image(), {
      type: 'field_dropdown', name: 'AXIS', options: [['horizontally', 'horizontal'], ['vertically', 'vertical']],
    }, number('PERCENT')], tooltip: 'Decide separately for each image. Use 100% to always flip.',
  },
  {
    type: 'gradflow_image_crop', message0: 'randomly crop %1 keep %2 %%',
    args0: [image(), number('PERCENT')], tooltip: 'Keep this percentage of each side at a random position and resize back to the original dimensions.',
  },
  {
    type: 'gradflow_image_brightness', message0: 'vary brightness of %1 by ± %2 %%',
    args0: [image(), number('PERCENT')], tooltip: 'Add a random brightness shift to each image, as a percentage of the pixel range.',
  },
  {
    type: 'gradflow_image_noise', message0: 'add pixel noise to %1 up to ± %2 %%',
    args0: [image(), number('PERCENT')], tooltip: 'Add independent uniform noise to each color channel. Pixel values stay in range.',
  },
];

export const IMAGE_CATEGORIES: CategoryDef[] = [
  { id: 'images', label: 'Images', colour: images, hint: 'PNG, JPEG, camera, Digits and pixel conversion', blocks: imageDefs.map(d => d.type) },
  { id: 'augmentation', label: 'Augmentation', colour: augmentation, hint: 'Random changes to images and batches', blocks: augmentDefs.map(d => d.type) },
];

export function defineImageBlocks() {
  const defs = [
    ...imageDefs.map(def => ({ ...def, colour: images })),
    ...augmentDefs.map(def => ({ ...def, colour: augmentation, output: 'Tensor' })),
  ];
  Blockly.defineBlocksWithJsonArray(defs.filter(def => !Blockly.Blocks[def.type]));
}

export function imageShadow(type: string, name: string): Blockly.serialization.blocks.State | undefined {
  const num = (NUM: number) => ({ type: 'math_number', fields: { NUM } });
  if (name === 'WIDTH' || name === 'HEIGHT') return num(type === 'gradflow_image_dataset' ? 16 : 32);
  if (name === 'INDEX' || name === 'TEST' || name === 'VALIDATION' || name === 'EPOCH') return num(0);
  if (name === 'EPOCHS') return num(10);
  if (name === 'BATCH') return num(16);
  if (name === 'CACHE') return num(32);
  if (name === 'SEED') return num(type==='gradflow_image_loader'?42:0);
  if (name === 'AMOUNT') return num(25);
  if (name === 'DEGREES') return num(15);
  if (name === 'PERCENT') {
    const defaults: Record<string, number> = {
      gradflow_image_flip: 50, gradflow_image_crop: 85, gradflow_image_brightness: 15, gradflow_image_noise: 5,
    };
    if (defaults[type] !== undefined) return num(defaults[type]);
  }
}
