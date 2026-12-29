import { program } from './advancedExamples';
import type { ExampleInfo } from './examples';
import type { AstBlock } from './interpreter';

function residual() {
  const { op, get, set, text, print, number, dense, workspace, train } = program('residual');
  const apply = (LAYER: AstBlock, SOURCE: AstBlock) => op('graph_apply', { LAYER, SOURCE });
  const input = () => op('module_port', {}, { INDEX: 1 });
  const project = (x: AstBlock) => apply(op('linear', { UNITS: op('module_width') }), x);
  const branch=set('correction',apply(op('tanh'),project(input())));
  const gate=set('gate',apply(op('sigmoid'),project(input())));
  branch.next={block:gate};
  const blend=op('graph_merge',{A:get('correction'),B:get('gate')},{OP:'multiply'});
  const strength=op('module_setting',{DEFAULT:number(1)},{KEY:'strength'});
  const definition = {
    ...op('module_define', {
      BODY: branch,
      RESULT: op('graph_merge', { A: input(), B: apply(op('op_scale',{FACTOR:strength}),blend) }, { OP: 'add' }),
    }, {
      NAME: 'Residual', INPUTS: 1, OUTPUTS: 1, DEFAULT_WIDTH: 0, LABELS: 'x', RETURNS: 'features',
      DESCRIPTION: 'Gate the correction with Sigmoid. Set strength to 0 to pass the input through unchanged.',
    }),
    x: 780, y: 40,
  };
  const use = (SOURCE: AstBlock) => op('module_call', { SOURCE, WIDTH: number(0) }, { NAME: 'Residual', WEIGHTS: 'own' });
  const state = workspace(
    print(text('Learn XOR with two residual blocks. Each block learns how much correction to add to its input.')),
    set('data', op('dataset', {}, { DATASET: 'XOR' })),
    set('samples', op('features', { DATASET: get('data') })),
    set('targets', op('labels', { DATASET: get('data') })),
    set('input', op('graph_input', { SHAPE: number(2) })),
    set('projection', apply(dense(8), get('input'))),
    set('first', use(get('projection'))),
    set('second', use(get('first'))),
    set('model', op('graph_model', { INPUTS: get('input'), OUTPUTS: apply(dense(2), get('second')) })),
    ...train('crossentropy', 40, 4),
    op('show_probs', { MODEL: get('model'), X: get('samples') }),
  );
  state.blocks!.blocks!.push(definition);
  return state;
}

function recurrent() {
  const { op, get, set, text, print, number, dense, workspace, tensor, train, predict } = program('cell');
  const apply = (LAYER: AstBlock, SOURCE: AstBlock) => op('graph_apply', { LAYER, SOURCE });
  const project = (INDEX: number) => apply(op('linear', { UNITS: op('module_width') }), op('module_port', {}, { INDEX }));
  const local = set('step features', project(1));
  local.next = { block: set('memory features', project(2)) };
  const definition = {
    ...op('module_define', {
      BODY: local,
      RESULT: apply(op('tanh'), op('graph_merge', { A: get('step features'), B: get('memory features') }, { OP: 'add' })),
    }, {
      NAME: 'Memory cell', INPUTS: 2, OUTPUTS: 1, DEFAULT_WIDTH: 6, LABELS: 'step, previous state',
      RETURNS: 'next state', DESCRIPTION: 'Combine this step with the previous hidden state.',
    }),
    x: 810, y: 40,
  };
  const state = workspace(
    print(text('Predict the next point of a wave. The same cell updates its memory at every time step.')),
    set('samples', tensor([[0, 1, 0], [1, 0, -1], [0, -1, 0], [-1, 0, 1]])),
    set('targets', tensor([-1, 0, 1, 0])),
    set('input', op('graph_input', { SHAPE: number(3) })),
    set('sequence', apply(op('reshape', { SHAPE: text('3, 1') }), get('input'))),
    set('memory', op('module_scan', { SOURCE: get('sequence'), WIDTH: number(6) }, {
      NAME: 'Memory cell', WEIGHTS: 'own', RETURN: 'last', DETACH: false,
    })),
    set('model', op('graph_model', { INPUTS: get('input'), OUTPUTS: apply(dense(1), get('memory')) })),
    ...train('mse', 45, 4),
    print(text('Next point after 0, 1, 0. The target is −1.')),
    predict(tensor([[0, 1, 0]])),
  );
  state.blocks!.blocks!.push(definition);
  return state;
}

export const MODULE_EXAMPLES: ExampleInfo[] = [
  {
    id: 'residual-module', name: 'Residual Module',
    blurb: 'Build a skip connection from two branches, then reuse the visual module twice on XOR.',
    workspace: residual,
  },
  {
    id: 'custom-rnn', name: 'Custom RNN',
    blurb: 'Design a recurrent cell from Dense, Add and Tanh. Share its weights across three time steps.',
    workspace: recurrent,
  },
];
