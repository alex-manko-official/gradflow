import { program } from './advancedExamples';
import type { ExampleInfo } from './examples';
import type { AstBlock } from './interpreter';

function graphProgram(prefix: string) {
  const p = program(prefix);
  const { op, get } = p;
  const pair = (a: string, b: string) => op('graph_pair', { A: get(a), B: get(b) });
  const apply = (LAYER: AstBlock, a: string, b?: string) =>
    op('graph_apply', { LAYER, SOURCE: b ? pair(a, b) : get(a) });
  return { ...p, pair, apply };
}

function denseFromScratch() {
  const { op, text, number, get, set, tensor, print, apply, train, predict, workspace } = graphProgram('scratch');
  const parameter = (name: string, shape: string) => apply(op('op_parameter', {
    SHAPE: text(shape), VALUE: number(0), SEED: number(0),
  }, { NAME: name, INIT: 'zeros', TRAINABLE: true }), 'features');
  return workspace(
    print(text('Learn y = x₁ + x₂ + 0.5. Both weights and the bias start at zero.')),
    set('samples', tensor([[-1,-1], [-1,1], [1,-1], [1,1], [0,0], [1,0], [-1,0], [0,1], [0,-1]])),
    set('targets', tensor([-1.5, 0.5, 0.5, 2.5, 0.5, 1.5, -0.5, 1.5, -0.5])),
    set('features', op('graph_input', { SHAPE: number(2) })),
    set('weights', parameter('W', 'in, 1')),
    set('bias', parameter('b', '1')),
    set('product', apply(op('op_matmul'), 'features', 'weights')),
    set('result', apply(op('op_binary', {}, { OP: 'add' }), 'product', 'bias')),
    set('model', op('graph_model', { INPUTS: get('features'), OUTPUTS: get('result') })),
    ...train('mse', 85, 9),
    print(text('For [0.5, 1] expect about 2. For [−1, 0.5] expect about 0. Try freezing the bias.')),
    predict(tensor([[0.5, 1], [-1, 0.5]])),
  );
}

function customAttention() {
  const { op, text, number, get, set, tensor, print, dense, pair, apply, train, predict, workspace } = graphProgram('custom_attn');
  return workspace(
    print(text('Find the majority token. Class 0 means more ones and class 1 means more twos. Zeros are padding.')),
    set('tokens', tensor([[1,0,0], [2,0,0], [1,1,0], [2,2,0], [1,2,1], [2,1,2], [2,1,1], [1,2,2]])),
    set('mask', tensor([[1,0,0], [1,0,0], [1,1,0], [1,1,0], [1,1,1], [1,1,1], [1,1,1], [1,1,1]])),
    set('samples', pair('tokens', 'mask')),
    set('targets', tensor([0,1,0,1,0,1,0,1])),
    set('words', op('graph_input', { SHAPE: number(3) })),
    set('visible', op('graph_input', { SHAPE: number(3) })),
    set('vectors', apply(op('embedding', { VOCAB: number(3), DIM: number(4) }), 'words')),
    set('query', apply(dense(4), 'vectors')),
    set('key', apply(dense(4), 'vectors')),
    set('value', apply(dense(4), 'vectors')),
    set('transposedKeys', apply(op('op_permute', { ORDER: text('1, 0') }), 'key')),
    set('scores', apply(op('op_matmul'), 'query', 'transposedKeys')),
    set('scaled', apply(op('op_scale', { FACTOR: number(0.5) }), 'scores')),
    set('probabilities', apply(op('op_masked_softmax', {}, { CAUSAL: false }), 'scaled', 'visible')),
    set('context', apply(op('op_matmul'), 'probabilities', 'value')),
    set('pooled', apply(op('masked_mean'), 'context', 'visible')),
    set('model', op('graph_model', { INPUTS: pair('words', 'visible'), OUTPUTS: apply(dense(2), 'pooled') })),
    ...train('crossentropy', 35, 8),
    print(text('Try [1,1,2] and [2,2,1]. The scale is 1/√4 because queries and keys have width 4.')),
    set('tokens', tensor([[1,1,2], [2,2,1]])),
    set('mask', tensor([[1,1,1], [1,1,1]])),
    predict(pair('tokens', 'mask')),
  );
}

export const MATH_EXAMPLES: ExampleInfo[] = [
  { id: 'dense-from-scratch', name: 'Dense from scratch', workspace: denseFromScratch,
    blurb: 'Train a matrix and a bias directly with MatMul and broadcast addition.' },
  { id: 'custom-attention', name: 'Custom Attention', workspace: customAttention,
    blurb: 'Build query, key and value projections, scale dot products and mask padding before combining values.' },
];
