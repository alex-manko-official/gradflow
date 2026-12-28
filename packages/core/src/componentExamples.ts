import type { ExampleInfo } from './examples';
import type { AstBlock, WorkspaceState } from './interpreter';

function componentExample(shared: boolean): WorkspaceState {
  let index = 0;
  const variables = new Set<string>();
  const ref = (name: string) => {
    variables.add(name);
    return { id: 'component_' + name };
  };
  const b = (type: string, inputs: Record<string, AstBlock> = {}, fields: Record<string, unknown> = {}): AstBlock => ({
    type, id: 'c_' + ++index, fields, inputs: Object.fromEntries(Object.entries(inputs).map(([name, block]) => [name, { block }])),
  });
  const n = (NUM: number) => b('math_number', {}, { NUM });
  const v = (name: string) => b('variables_get', {}, { VAR: ref(name) });
  const set = (name: string, VALUE: AstBlock) => b('gradflow_set', { VALUE }, { NAME: ref(name) });
  const call = (units: number) => b('gradflow_component', { WIDTH: n(units) }, { NAME: 'Encoder', WEIGHTS: shared ? 'shared' : 'own' });
  const apply = (LAYER: AstBlock, SOURCE: AstBlock) => b('gradflow_graph_apply', { LAYER, SOURCE });
  const output = b('gradflow_linear', { UNITS: n(2) });
  const definition = {
    ...b('gradflow_component_define', {
      LAYER0: b('gradflow_linear', { UNITS: b('gradflow_component_width') }),
      LAYER1: b('gradflow_relu'),
    }, { NAME: 'Encoder', COUNT: 2, DEFAULT_WIDTH: 8 }),
    x: 660, y: 40, extraState: { count: 2 },
  };
  const start = { ...b('gradflow_when_clicked'), x: 40, y: 40 };
  const blocks: AstBlock[] = [start, set('data', b('gradflow_dataset', {}, { DATASET: 'XOR' }))];
  if (shared) {
    blocks.push(
      set('input', b('gradflow_graph_input', { SHAPE: n(2) })),
      set('raw', apply(call(8), v('input'))),
      set('squashed', apply(call(8), apply(b('gradflow_tanh'), v('input')))),
      set('joined', b('gradflow_graph_concat', { A: v('raw'), B: v('squashed'), AXIS: n(-1) })),
      set('model', b('gradflow_graph_model', { INPUTS: v('input'), OUTPUTS: apply(output, v('joined')) })),
    );
  } else {
    blocks.push(set('model', {
      ...b('gradflow_sequential', { LAYER0: call(8), LAYER1: call(4), LAYER2: output }, { COUNT: 3 }),
      extraState: { count: 3 },
    }));
  }
  blocks.push(
    b('gradflow_compile_network', {
      MODEL: v('model'), OPTIMIZER: b('gradflow_optimizer_adam', { LR: n(0.03) }), LOSS: b('gradflow_loss_crossentropy'),
    }),
    b('gradflow_train', {
      MODEL: v('model'), X: b('gradflow_features', { DATASET: v('data') }), Y: b('gradflow_labels', { DATASET: v('data') }),
      EPOCHS: n(32), BATCH: n(4),
    }),
    b('gradflow_show_probs', { MODEL: v('model'), X: b('gradflow_features', { DATASET: v('data') }) }),
  );
  blocks.slice(1).forEach((block, i) => { blocks[i].next = { block }; });
  return {
    blocks: { languageVersion: 0, blocks: [start, definition] },
    variables: Array.from(variables, name => ({ name, ...ref(name) })),
  };
}

export const COMPONENT_EXAMPLES: ExampleInfo[] = [
  {
    id: 'component-stack', name: 'Reusable layers',
    blurb: 'Use the same Dense and ReLU group twice. Each copy has its own width and learns separate weights.',
    workspace: () => componentExample(false),
  },
  {
    id: 'shared-encoder', name: 'Shared encoder',
    blurb: 'One encoder processes two views of the same input. Inspect the architecture to see the shared parameters.',
    workspace: () => componentExample(true),
  },
];
