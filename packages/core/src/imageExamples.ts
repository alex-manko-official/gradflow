import type { ExampleInfo } from './examples';
import type { AstBlock, WorkspaceState } from './interpreter';

/** Each example is an ordinary editable stack. It uses the same image and training blocks as the palette. */
export function imageExample(digits: boolean): WorkspaceState {
  let seq = 0;
  const prefix = digits ? 'digits' : 'photos';
  const names = new Set<string>();
  const variable = (name: string) => {
    names.add(name);
    return { id: prefix + '_' + name };
  };
  const make = (
    type: string, inputs: Record<string, AstBlock> = {}, fields: Record<string, unknown> = {},
  ): AstBlock => ({
    type, fields, id: prefix + '_' + (++seq),
    inputs: Object.fromEntries(Object.entries(inputs).map(([key, block]) => [key, { block }])),
  });
  const num = (NUM: number) => make('math_number', {}, { NUM });
  const text = (TEXT: string) => make('text', {}, { TEXT });
  const get = (name: string) => make('variables_get', {}, { VAR: variable(name) });
  const set = (name: string, VALUE: AstBlock) => make('gradflow_set', { VALUE }, { NAME: variable(name) });
  const show = (VALUE: AstBlock) => make('gradflow_show', { VALUE });
  const features = (name: string) => make('gradflow_features', { DATASET: get(name) });
  const labels = (name: string) => make('gradflow_labels', { DATASET: get(name) });
  const part = (PART: string) => make('gradflow_split_part', { SPLIT: get('split') }, { PART });
  const size = () => ({ WIDTH: num(16), HEIGHT: num(16) });
  const statements = [make('gradflow_when_clicked')];

  if (digits) {
    statements.push(
      set('data', make('gradflow_image_digits')),
      set('split', make('gradflow_split', { DATASET: get('data'), PERCENT: num(20) })),
      set('training', part('train')),
      set('testing', part('test')),
    );
  } else {
    statements.push(set('training', make('gradflow_image_dataset', size())));
  }
  const units = digits ? num(10) :
    make('gradflow_list_length', { LIST: make('gradflow_classes', { DATASET: get('training') }) });
  const layers = [
    make('gradflow_conv2d', { FILTERS: num(6), KERNEL: num(3), STRIDE: num(1) }, { PADDING: 'same', BIAS: true }),
    make('gradflow_relu'),
    make('gradflow_maxpool2d', { SIZE: num(2), STRIDE: num(2) }, { PADDING: 'valid' }),
    make('gradflow_flatten'),
    make('gradflow_linear', { UNITS: units }),
  ];
  const network = make('gradflow_sequential', Object.fromEntries(layers.map((layer, i) => ['LAYER' + i, layer])),
    { COUNT: layers.length });
  network.extraState = { count: layers.length };
  statements.push(
    set('model', network),
    make('gradflow_compile_network', {
      MODEL: get('model'), OPTIMIZER: make('gradflow_optimizer_adam', { LR: num(digits ? 0.02 : 0.01) }),
      LOSS: make('gradflow_loss_crossentropy'),
    }),
    make('gradflow_train', {
      MODEL: get('model'), X: features('training'), Y: labels('training'),
      EPOCHS: num(digits ? 4 : 10), BATCH: num(digits ? 32 : 8),
    }),
  );

  if (digits) {
    statements.push(
      show(text('Test accuracy')),
      show(make('gradflow_accuracy', { MODEL: get('model'), X: features('testing'), Y: labels('testing') })),
      set('sample', make('gradflow_image_from_tensor', { TENSOR: features('testing'), INDEX: num(0) })),
      show(text('Expected digit')),
      show(make('gradflow_tensor_get', { TENSOR: labels('testing'), INDICES: num(0) })),
    );
  } else {
    statements.push(
      show(make('gradflow_classes', { DATASET: get('training') })),
      set('photo', make('gradflow_image_load')),
      set('sample', make('gradflow_image_normalize', {
        IMAGE: make('gradflow_image_resize', { IMAGE: get('photo'), ...size() }),
      })),
    );
  }
  statements.push(
    make('gradflow_visual_image', {
      TITLE: text(digits ? 'Test digit' : 'New photo'), IMAGE: get('sample'), INDEX: num(0),
    }, { SCALE: 'unit' }),
    show(make('gradflow_predict', {
      MODEL: get('model'), X: make('gradflow_image_to_tensor', { IMAGE: get('sample') }),
    })),
  );
  for (let i = 1; i < statements.length; i++) statements[i - 1].next = { block: statements[i] };
  return {
    blocks: { languageVersion: 0, blocks: [{ ...statements[0], x: 40, y: 40 } as AstBlock] },
    variables: Array.from(names, name => ({ name, ...variable(name) })),
  };
}

export const IMAGE_EXAMPLES: ExampleInfo[] = [
  {
    id: 'digits-cnn', name: 'Digits CNN · handwritten numbers',
    blurb: 'Train on 8 × 8 digits, measure accuracy on held-out images and inspect one prediction.',
    workspace: () => imageExample(true),
  },
  {
    id: 'image-classifier', name: 'Image Classifier · your photos',
    blurb: 'Add labeled PNG or JPEG files in Files. Train a small CNN and classify a new photo.',
    workspace: () => imageExample(false),
  },
];
