import * as Blockly from 'blockly';
import type { CategoryDef } from './blocks';

const cnn = '#705A9E';
const sequence = '#476D9A';
const attention = '#805178';
const textColour = '#437C70';
const number = (name: string) => ({ type: 'input_value', name, check: 'Number' });
const padding = (first: 'valid' | 'same') => ({
  type: 'field_dropdown', name: 'PADDING',
  options: first === 'same' ? [['same', 'same'], ['valid', 'valid']] : [['valid', 'valid'], ['same', 'same']],
});

function layer(type: string, message0: string, args0: object[], tooltip: string, colour: string, inputsInline = true) {
  return { type: 'gradflow_' + type, message0, args0, tooltip, colour, inputsInline, output: 'Layer' };
}

const convolution = [1, 2].flatMap(rank => {
  const shape = rank === 1 ? '[steps, channels]' : '[height, width, channels]';
  const pool = (kind: 'max' | 'avg') => layer(
    kind + 'pool' + rank + 'd', (kind === 'max' ? 'Max' : 'Avg') + 'Pool' + rank + 'D size %1 stride %2 padding %3',
    [number('SIZE'), number('STRIDE'), padding('valid')],
    `Take the ${kind === 'max' ? 'maximum' : 'average'} in each window of ${shape}. The channel count stays fixed.`,
    cnn, false,
  );
  return [
    layer('conv' + rank + 'd', `Conv${rank}D filters %1 kernel %2 stride %3 padding %4 bias %5`,
      [number('FILTERS'), number('KERNEL'), number('STRIDE'), padding('same'), { type: 'field_checkbox', name: 'BIAS', checked: true }],
      `Slide learned filters over ${shape}. Same padding keeps the spatial size at stride 1. Add an activation separately.`,
      cnn, false),
    pool('max'), pool('avg'),
    layer('globalavgpool' + rank + 'd', `GlobalAvgPool${rank}D`, [],
      `Average over ${rank === 1 ? 'time' : 'height and width'} to return one value per channel.`, cnn),
  ];
});

const recurrent = [
  layer('embedding', 'Embedding vocab %1 width %2', [number('VOCAB'), number('DIM')],
    'Look up a learned vector for each integer token. IDs start at 0 and must be smaller than the vocabulary size.', sequence, false),
  ...['RNN', 'LSTM', 'GRU'].map(name => layer(
    name.toLowerCase(), name + ' units %1 return %2',
    [number('UNITS'), { type: 'field_dropdown', name: 'RETURN', options: [['last output', 'last'], ['all steps', 'sequence']] }],
    'Read [steps, features]. Return the last output vector or the whole sequence for another sequence layer.',
    sequence, false,
  )),
];

const attentionDefs = [
  layer('masked_attention', 'Masked attention heads %1 causal %2', [
    number('HEADS'), { type: 'field_checkbox', name: 'CAUSAL', checked: false },
  ], 'Apply to a pair of sequence and mask, or a list of Q, K, V and mask. A 1 keeps a key. Causal mode hides future keys.', attention),
  layer('masked_mean', 'Masked mean', [], 'Apply to a pair of sequence and padding mask. Average only the visible positions.', attention),
  layer('layernorm', 'LayerNorm', [],
    'Normalize each feature vector along its last axis using a learned scale and offset.', attention),
  layer('positional_encoding', 'Positional encoding', [],
    'Add a fixed sinusoidal signal to each step so a model can distinguish token positions.', attention),
  layer('attention', 'Attention', [],
    'Scaled dot-product attention without projections. Use one sequence, or supply query, key and value in that order.', attention),
  layer('self_attention', 'SelfAttention', [],
    'Learn query, key, value and output projections for one sequence.', attention),
  layer('multihead_attention', 'MultiHeadAttention heads %1', [number('HEADS')],
    'Attend in parallel over a single sequence or separate Q, K and V. The query width must divide evenly into heads.',
    attention),
];

const texts = { type: 'input_value', name: 'TEXTS', check: ['String', 'Array'] };
const vocabulary = { type: 'input_value', name: 'VOCABULARY', check: 'Dictionary' };
const textDefs = [
  ...(['pad_sequences', 'sequence_lengths', 'sequence_mask'] as const).map(type => ({
    type: 'gradflow_' + type, output: 'Tensor',
    message0: type === 'sequence_lengths' ? 'sequence lengths of %1' :
      type === 'sequence_mask' ? 'mask from lengths %1 width %2' : 'pad sequences %1 width %2',
    args0: [{ type: 'input_value', name: 'ROWS', check: type === 'sequence_mask' ? ['Array','Tensor'] : 'Array' },
      ...(type === 'sequence_lengths' ? [] : [number('WIDTH')])],
    tooltip: type === 'sequence_lengths' ? 'Read each row length from a list of lists before padding.' :
      'Width 0 uses the longest row in this batch. The remaining positions receive zero.',
  })),
  {
    type: 'gradflow_tokenize', message0: 'tokenize %1', args0: [{ type: 'input_value', name: 'TEXT', check: 'String' }],
    output: 'Array', tooltip: 'Split text into lowercase words. Punctuation between words is ignored.',
  },
  {
    type: 'gradflow_vocabulary', message0: 'build vocabulary from %1', args0: [texts], output: 'Dictionary',
    tooltip: 'Use a list of training texts. Word IDs start at 2. Padding uses 0 and unknown words use 1.',
  },
  {
    type: 'gradflow_vocab_size', message0: 'vocabulary size %1', args0: [vocabulary], output: 'Number',
    tooltip: 'Connect this number to the vocabulary size of an Embedding layer.',
  },
  {
    type: 'gradflow_encode_tokens', message0: 'encode texts %1 vocabulary %2 length %3',
    args0: [texts, vocabulary, number('LENGTH')], output: 'Tensor', inputsInline: false,
    tooltip: 'Use the training vocabulary. Short samples get zeros on the right, long samples keep their first words.',
  },
].map(def => ({ ...def, colour: textColour }));

export const ADVANCED_CATEGORIES: CategoryDef[] = [
  { id: 'convolution', label: 'Convolution', hint: '1D and 2D filters and pooling', colour: cnn, blocks: convolution.map(b => b.type) },
  { id: 'text-data', label: 'Text data', hint: 'Tokenize text, build a vocabulary and encode words', colour: textColour, blocks: textDefs.map(b => b.type) },
  { id: 'recurrent', label: 'Sequences', hint: 'Token embeddings, RNN, LSTM and GRU', colour: sequence, blocks: recurrent.map(b => b.type) },
  { id: 'attention', label: 'Attention', hint: 'LayerNorm, position and attention heads', colour: attention, blocks: attentionDefs.map(b => b.type) },
];

export function defineAdvancedBlocks(): void {
  const defs = [...convolution, ...textDefs, ...recurrent, ...attentionDefs];
  Blockly.defineBlocksWithJsonArray(defs.filter(b => !Blockly.Blocks[b.type]));
}

export function advancedShadow(type: string, name: string): Blockly.serialization.blocks.State | undefined {
  if (!ADVANCED_CATEGORIES.some(cat => cat.blocks.includes(type))) return;
  if (name === 'TEXT' || name === 'TEXTS') return { type: 'text', fields: { TEXT: 'A good day' } };
  const defaults: Record<string, number> = {
    FILTERS: 8, KERNEL: 3, STRIDE: type.includes('pool') ? 2 : 1, SIZE: 2,
    VOCAB: 32, DIM: 8, UNITS: 8, HEADS: 2, LENGTH: 8, WIDTH: 0,
  };
  if (Object.hasOwn(defaults, name)) return { type: 'math_number', fields: { NUM: defaults[name] } };
}
