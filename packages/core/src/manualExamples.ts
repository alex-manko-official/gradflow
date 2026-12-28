import type { ExampleInfo } from './examples';
import type { AstBlock } from './interpreter';
import { program } from './advancedExamples';

function manualTraining() {
  const { op, number, get, set, print, tensor, dense, sequential, predict, workspace } = program('manual');
  const model = () => ({ MODEL: get('model') });
  const arg = (ARG: string) => op('formula_arg', {}, { ARG });
  const unary = (OP: string, A: AstBlock) => op('formula_unary', { A }, { OP });
  const binary = (OP: string, A: AstBlock, B: AstBlock) => op('formula_binary', { A, B }, { OP });
  const backward = () => op('backward', { ...model(), X: get('samples'), Y: get('targets') });
  const loss = () => print(op('batch_loss', model()));
  const loop = backward();
  loop.next = { block: op('formula_step', {
    ...model(), LR: number(0.06),
    STATE: binary('add', binary('mul', number(0.5), arg('state')), arg('grad')),
    UPDATE: binary('sub', arg('weight'), binary('mul', arg('lr'), arg('state'))),
  }) };
  return workspace(
    set('samples', tensor([[-1], [-0.5], [0], [0.5], [1]])),
    set('targets', tensor([-1, -0.5, 0, 0.5, 1])),
    sequential(dense(4), op('formula_activation', {
      FORMULA: binary('mul', arg('x'), unary('sigmoid', arg('x'))),
    }), dense(1)),
    op('compile_network', { ...model(), OPTIMIZER: op('optimizer_sgd', { LR: number(0.06) }),
      LOSS: op('loss_custom', { FORMULA: unary('square', binary('sub', arg('pred'), arg('target'))) }),
    }),
    backward(), loss(),
    print(op('parameter', { ...model(), INDEX: number(1) }, { KEY: 'gradient' })),
    op('repeat', { TIMES: number(40), DO: loop }),
    backward(), loss(),
    predict(tensor([[0.75]])),
  );
}

function maskedAttention() {
  const { op, number, text, get, set, print, tensor, dense, train, predict, workspace } = program('masked');
  const rows = (items: number[][]) => op('parse_data', { TEXT: text(JSON.stringify(items)) }, { FORMAT: 'json' });
  const pair = (a: string, b: string) => op('graph_pair', { A: get(a), B: get(b) });
  const apply = (LAYER: AstBlock, SOURCE: AstBlock) => op('graph_apply', { LAYER, SOURCE });
  const batch = () => [
    set('lengths', op('sequence_lengths', { ROWS: get('sequences') })),
    set('tokens', op('pad_sequences', { ROWS: get('sequences'), WIDTH: number(0) })),
    set('mask', op('sequence_mask', { ROWS: get('lengths'), WIDTH: number(0) })),
    set('samples', pair('tokens', 'mask')),
  ];
  return workspace(
    set('sequences', rows([[1],[2],[1,1],[2,2],[1,1,1],[2,2,2]])), ...batch(), print(get('mask')),
    set('targets', tensor([0,1,0,1,0,1])),
    set('words', op('graph_input', { SHAPE: number(3) })),
    set('visible', op('graph_input', { SHAPE: number(3) })),
    set('vectors', apply(op('embedding', { VOCAB: number(3), DIM: number(4) }), get('words'))),
    set('attended', apply(op('masked_attention', { HEADS: number(2) }, { CAUSAL: true }), pair('vectors','visible'))),
    set('pooled', apply(op('masked_mean'), pair('attended','visible'))),
    set('model', op('graph_model', { INPUTS: pair('words','visible'), OUTPUTS: apply(dense(2), get('pooled')) })),
    ...train('crossentropy', 12, 6),
    set('sequences', rows([[2,2],[1]])), ...batch(), print(get('mask')), predict(get('samples')),
  );
}

export const MANUAL_EXAMPLES: ExampleInfo[] = [
  { id: 'manual-training', name: 'Manual training · momentum', workspace: manualTraining,
    blurb: 'Build SiLU and a squared loss, inspect a gradient and update the weights with your own momentum rule.' },
  { id: 'masked-attention', name: 'Masked attention · variable lengths', workspace: maskedAttention,
    blurb: 'Pad each batch to its longest sequence. Add causal attention and masked pooling, then predict on shorter rows.' },
];
