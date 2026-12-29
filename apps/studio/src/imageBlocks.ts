import * as Blockly from 'blockly';
import type { CategoryDef } from './blocks';

const images = '#366F9A';
const augmentation = '#438378';
const image = () => ({ type: 'input_value', name: 'IMAGE', check: 'Tensor' });
const number = (name: string) => ({ type: 'input_value', name, check: 'Number' });

const imageDefs = [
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
  if (name === 'INDEX') return num(0);
  if (name === 'DEGREES') return num(15);
  if (name === 'PERCENT') {
    const defaults: Record<string, number> = {
      gradflow_image_flip: 50, gradflow_image_crop: 85, gradflow_image_brightness: 15, gradflow_image_noise: 5,
    };
    if (defaults[type] !== undefined) return num(defaults[type]);
  }
}
