import type { ExampleInfo } from './examples';
import type { AstBlock, WorkspaceState } from './interpreter';

type Inputs = Record<string, AstBlock>;

function build() {
  let index = 0;
  const variables = new Set<string>();
  const variable = (name: string) => {
    variables.add(name);
    return { id: 'v_' + name };
  };
  const b = (type: string, inputs: Inputs = {}, fields: Record<string, unknown> = {}): AstBlock => ({
    type, id: 'vis_' + ++index, fields,
    inputs: Object.fromEntries(Object.entries(inputs).map(([name, block]) => [name, { block }])),
  });
  const sequence = (...items: AstBlock[]) => {
    items.slice(1).forEach((block, i) => { items[i].next = { block }; });
    return items[0];
  };
  const workspace = (...items: AstBlock[]): WorkspaceState => {
    const start = { ...b('gradflow_when_clicked'), x: 40, y: 40, next: { block: sequence(...items) } };
    return {
      blocks: { languageVersion: 0, blocks: [start] },
      variables: Array.from(variables, name => ({ name, ...variable(name) })),
    };
  };
  const n = (NUM: number) => b('math_number', {}, { NUM });
  const t = (TEXT: string) => b('text', {}, { TEXT });
  const v = (name: string) => b('variables_get', {}, { VAR: variable(name) });
  const set = (name: string, VALUE: AstBlock) => b('gradflow_set', { VALUE }, { NAME: variable(name) });
  const plot = (kind: string, title: string, inputs: Inputs, fields: Record<string, unknown> = {}) =>
    b('gradflow_visual_' + kind, { TITLE: t(title), ...inputs }, fields);
  const list = (...values: number[]) => ({
    ...b('lists_create_with', Object.fromEntries(values.map((value, i) => ['ADD' + i, n(value)]))),
    extraState: { itemCount: values.length },
  });
  return { b, n, t, v, set, plot, list, workspace, sequence, variable };
}

function curves(): WorkspaceState {
  const { b, n, t, v, plot, sequence, workspace, variable } = build();
  const title = 'Two growth curves';
  const times = (A: AstBlock, B: AstBlock) => b('math_arithmetic', { A, B }, { OP: 'MULTIPLY' });
  return workspace(
    plot('style', title, { X_LABEL: t('Step'), Y_LABEL: t('Value') }, { COLOR: 'auto', GRID: 'on', LEGEND: 'on' }),
    b('gradflow_for', {
      FROM: n(0), TO: n(10), STEP: n(1),
      DO: sequence(
        plot('point', title, { SERIES: t('5 × x'), X: v('x'), Y: times(n(5), v('x')) }, { COLOR: '#3E6FA8' }),
        plot('point', title, { SERIES: t('x²'), X: v('x'), Y: times(v('x'), v('x')) }, { COLOR: '#B8537E' }),
        b('gradflow_wait', { SECONDS: n(0.1) }),
      ),
    }, { VAR: variable('x') }),
  );
}

function gallery(): WorkspaceState {
  const { b, n, t, v, set, plot, list, workspace } = build();
  return workspace(
    set('scores', list(2, 4, 3, 5, 6, 6, 9, 8)),
    plot('line', 'Scores over time', { SERIES: t('Score'), Y: v('scores') }, { COLOR: '#2F6F4E' }),
    plot('scatter', 'Practice and scores', {
      X: list(1, 3, 2, 4, 5, 4, 7, 6), Y: v('scores'), GROUPS: t('A,A,B,B,A,B,A,B'),
    }),
    plot('histogram', 'Score distribution', { VALUES: v('scores'), BINS: n(4) }),
    plot('bars', 'Rounds', { VALUES: v('scores'), LABELS: t('1,2,3,4,5,6,7,8') }),
    set('pixels', b('gradflow_tensor_random', { SHAPE: t('5, 5') })),
    plot('matrix', 'Pixel values', { MATRIX: v('pixels') }),
    plot('heatmap', 'Pixel intensity', { MATRIX: v('pixels') }),
    plot('image', 'Grayscale', { IMAGE: v('pixels'), INDEX: n(0) }, { SCALE: 'unit' }),
  );
}

export const VISUAL_EXAMPLES: ExampleInfo[] = [
  {
    id: 'live-curves', name: 'Live curves',
    blurb: 'Add two points at each step. Open Visuals and watch the curves meet.',
    workspace: curves,
  },
  {
    id: 'plot-gallery', name: 'Plot gallery',
    blurb: 'Compare seven views of two small datasets. Try the grid and inspect individual values.',
    workspace: gallery,
  },
];
