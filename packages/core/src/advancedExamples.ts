import type { ExampleInfo } from './examples';
import type { AstBlock, WorkspaceState } from './interpreter';

/** Every reference gets a fresh block ID and reuses the same variable ID. */
export function program(prefix: string) {
  let index = 0;
  const variables = new Set<string>();
  function block(type: string, inputs: Record<string, AstBlock> = {}, fields: Record<string, unknown> = {}): AstBlock {
    return {
      type, id: prefix + '_' + ++index, fields,
      inputs: Object.fromEntries(Object.entries(inputs).map(([name, value]) => [name, { block: value }])),
    };
  }
  const op = (type: string, args?: Record<string, AstBlock>, fields?: Record<string, unknown>) =>
    block('gradflow_' + type, args, fields);
  const number = (NUM: number) => block('math_number', {}, { NUM });
  const text = (TEXT: string) => block('text', {}, { TEXT });
  const variable = (name: string) => {
    variables.add(name);
    return { id: prefix + '_var_' + name };
  };
  const get = (name: string) => block('variables_get', {}, { VAR: variable(name) });
  const set = (name: string, VALUE: AstBlock) => op('set', { VALUE }, { NAME: variable(name) });
  const print = (VALUE: AstBlock) => op('show', { VALUE });
  const tensor = (rows: number[] | number[][]) =>
    op('tensor', { LIST: op('parse_data', { TEXT: text(JSON.stringify(rows)) }, { FORMAT: 'json' }) });
  const strings = (array: string[]) => ({
    ...block('lists_create_with', Object.fromEntries(array.map((value, i) => ['ADD' + i, text(value)]))),
    extraState: { itemCount: array.length },
  });
  const dense = (units: number) => op('linear', { UNITS: number(units) });
  const sequential = (...layers: AstBlock[]) => {
    const slots = Object.fromEntries(layers.map((l, i) => ['LAYER' + i, l]));
    const count = layers.length;
    return set('model', { ...op('sequential', slots, { COUNT: count }), extraState: { count } });
  };
  const train = (loss: 'crossentropy' | 'mse', epochs: number, batch: number) => [
    op('compile_network', {
      MODEL: get('model'), OPTIMIZER: op('optimizer_adam', { LR: number(0.03) }), LOSS: op('loss_' + loss),
    }),
    op('train', {
      MODEL: get('model'), X: get('samples'), Y: get('targets'), EPOCHS: number(epochs), BATCH: number(batch),
    }),
  ];
  const predict = (X: AstBlock) => print(op('predict', { MODEL: get('model'), X }));
  const workspace = (...steps: AstBlock[]): WorkspaceState => {
    const start = { ...op('when_clicked'), x: 40, y: 40 };
    let previous: AstBlock = start;
    for (const step of steps) {
      previous.next = { block: step };
      previous = step;
    }
    return {
      blocks: { languageVersion: 0, blocks: [start] },
      variables: [...variables].map(name => ({ name, ...variable(name) })),
    };
  };
  return { op, number, text, get, set, print, tensor, strings, dense, sequential, train, predict, workspace };
}

function timeSeries(): WorkspaceState {
  const { op, number, text, set, print, tensor, dense, sequential, train, predict, workspace } = program('time');
  return workspace(
    print(text('Learn a repeating wave. Each row gives three steps and the target gives the next step.')),
    set('samples', tensor([[0, 1, 0], [1, 0, -1], [0, -1, 0], [-1, 0, 1]])),
    set('targets', tensor([-1, 0, 1, 0])),
    sequential(
      op('reshape', { SHAPE: text('3, 1') }),
      op('lstm', { UNITS: number(8) }, { RETURN: 'last' }),
      dense(1),
    ),
    ...train('mse', 65, 4),
    print(text('Next value after 0, 1, 0. Expect a number near −1.')),
    predict(tensor([[0, 1, 0]])),
  );
}

function textClassification(): WorkspaceState {
  const { op, number, text, get, set, print, tensor, strings, dense, sequential, train, predict, workspace } = program('text');
  const encode = (TEXTS: AstBlock) => op('encode_tokens', { TEXTS, VOCABULARY: get('words'), LENGTH: number(3) });
  return workspace(
    print(text('Class 1 means like. Class 0 means hate.')),
    set('reviews', strings(['I like music', 'I hate music', 'We like rain', 'We hate rain', 'I like rain', 'I hate rain'])),
    set('words', op('vocabulary', { TEXTS: get('reviews') })),
    print(get('words')),
    set('samples', encode(get('reviews'))),
    set('targets', tensor([1, 0, 1, 0, 1, 0])),
    sequential(
      op('embedding', { VOCAB: op('vocab_size', { VOCABULARY: get('words') }), DIM: number(6) }),
      op('gru', { UNITS: number(8) }, { RETURN: 'last' }),
      dense(2),
    ),
    ...train('crossentropy', 35, 6),
    set('review', text('We like music')),
    print(op('tokenize', { TEXT: get('review') })),
    predict(encode(get('review'))),
  );
}

function attentionDemo(): WorkspaceState {
  const { op, number, text, set, print, tensor, dense, sequential, train, predict, workspace } = program('attention');
  return workspace(
    print(text('Where is token 1? Class 1 means first. Class 0 means last.')),
    set('samples', tensor([[1, 2], [2, 1], [1, 3], [3, 1], [1, 4], [4, 1]])),
    set('targets', tensor([1, 0, 1, 0, 1, 0])),
    sequential(
      op('embedding', { VOCAB: number(5), DIM: number(8) }),
      op('positional_encoding'),
      op('multihead_attention', { HEADS: number(2) }),
      op('layernorm'),
      op('globalavgpool1d'),
      dense(2),
    ),
    ...train('crossentropy', 55, 6),
    print(text('Compare [1, 2] and [2, 1]. Try removing positional encoding and running again.')),
    predict(tensor([[1, 2], [2, 1]])),
  );
}

export const ADVANCED_EXAMPLES: ExampleInfo[] = [
  {
    id: 'time-series', name: 'Time Series · LSTM', workspace: timeSeries,
    blurb: 'Forecast the next point in a repeating wave from three previous steps.',
  },
  {
    id: 'text-classification', name: 'Text Classification · Embedding + GRU', workspace: textClassification,
    blurb: 'Build a vocabulary from short reviews, encode each sentence and classify a new phrase.',
  },
  {
    id: 'attention-demo', name: 'Attention Demo · token order', workspace: attentionDemo,
    blurb: 'Use two attention heads to distinguish reversed sequences. Test what changes without positional encoding.',
  },
];
