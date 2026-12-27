/**
 * Built-in example workspaces. They are plain Blockly workspace JSON, loaded
 * via Blockly.serialization.workspaces.load and saved the same way.
 */
import type { AstBlock, WorkspaceState } from './interpreter';

type Node = Record<string, unknown> & { type?: string; id?: string; next?: { block: Node } };

let counter = 0;
const id = (prefix: string) => `${prefix}_${++counter}`;
/** Names of variables referenced while building an example (declared in workspace.variables). */
let usedVars: Set<string>;

const blk = (block: Node): Node => ({ block });

function define(
  type: string,
  fields: Record<string, unknown>,
  inputs: Record<string, Node>,
  extra?: Record<string, unknown>,
): Node {
  return {
    type,
    id: id(type.replace(/^gradflow_/, '')),
    fields,
    inputs,
    ...(extra ? { extraState: extra } : {}),
  };
}

/** Chain an array of blocks into a `next` linked list (the first is returned). */
function chain(blocks: Node[]): Node {
  const cloned = blocks.map((b) => ({ ...b })) as Node[];
  for (let i = 0; i < cloned.length - 1; i++) {
    cloned[i].next = { block: cloned[i + 1] };
  }
  return cloned[0];
}

const varRef = (name: string): unknown => {
  usedVars.add(name);
  return { id: `v_${name}` };
};

/** A variable reporter block as an inline expression node. */
function v(name: string): Node {
  return blk({ type: 'variables_get', id: id('var'), fields: { VAR: varRef(name) as never } });
}

const numberExpr = (n: number): Node => blk({ type: 'math_number', id: id('num'), fields: { NUM: n } });

function statement(
  type: string,
  fields: Record<string, unknown> = {},
  inputs: Record<string, Node> = {},
  extra?: Record<string, unknown>,
): Node {
  const f = { ...fields };
  if (typeof f['NAME'] === 'string') f['NAME'] = varRef(f['NAME'] as string);
  return define(type, f, inputs, extra);
}

const hat = (body: Node): AstBlock =>
  ({
    type: 'gradflow_when_clicked',
    id: id('start'),
    x: 40,
    y: 40,
    next: { block: body },
  }) as unknown as AstBlock;

function workspace(blocks: AstBlock[]): WorkspaceState {
  const variables = [...usedVars].map((name) => ({ name, id: `v_${name}` }));
  return { blocks: { languageVersion: 0, blocks }, variables };
}

/* Reusable reporters */

const datasetExpr = (name: 'Iris' | 'XOR' | 'Spiral' | 'Blobs'): Node =>
  blk(statement('gradflow_dataset', { DATASET: name }));

const featuresOf = (datasetVar: string): Node =>
  blk(statement('gradflow_features', {}, { DATASET: v(datasetVar) }));

const labelsOf = (datasetVar: string): Node =>
  blk(statement('gradflow_labels', {}, { DATASET: v(datasetVar) }));

const modelVar = (): Node => v('model');

/* ------------------------------------------------------------------ */
/* Example 1 — XOR                                                     */
/* ------------------------------------------------------------------ */

export function xorExample(): WorkspaceState {
  counter = 0;
  usedVars = new Set();
  const data = statement('gradflow_set', { NAME: 'data' }, { VALUE: datasetExpr('XOR') });
  const model = statement('gradflow_set', { NAME: 'model' }, { VALUE: blk(statement('gradflow_new_model', {})) });
  const layer1 = statement('gradflow_add_layer', {}, {
    MODEL: modelVar(),
    LAYER: blk(statement('gradflow_dense', { ACTIVATION: 'relu' }, { UNITS: numberExpr(16) })),
  });
  const layer2 = statement('gradflow_add_layer', {}, {
    MODEL: modelVar(),
    LAYER: blk(statement('gradflow_dense', { ACTIVATION: 'linear' }, { UNITS: numberExpr(2) })),
  });
  const compile = statement(
    'gradflow_compile',
    { OPTIMIZER: 'adam', LOSS: 'crossentropy' },
    { MODEL: modelVar(), LR: numberExpr(0.03) },
  );
  const train = statement('gradflow_train', {}, {
    MODEL: modelVar(),
    X: featuresOf('data'),
    Y: labelsOf('data'),
    EPOCHS: numberExpr(400),
    BATCH: numberExpr(4),
  });
  const showLoss = statement('gradflow_show', {}, {
    VALUE: blk(statement('gradflow_final_loss', {})),
  });
  const showAcc = statement('gradflow_show', {}, {
    VALUE: blk(
      statement('gradflow_accuracy', {}, {
        MODEL: modelVar(),
        X: featuresOf('data'),
        Y: labelsOf('data'),
      }),
    ),
  });
  const showProbs = statement('gradflow_show_probs', {}, {
    MODEL: modelVar(),
    X: featuresOf('data'),
  });
  return workspace([hat(chain([data, model, layer1, layer2, compile, train, showLoss, showAcc, showProbs]))]);
}

/* ------------------------------------------------------------------ */
/* Example 2 — Iris                                                    */
/* ------------------------------------------------------------------ */

export function irisExample(): WorkspaceState {
  counter = 1000;
  usedVars = new Set();
  const data = statement('gradflow_set', { NAME: 'data' }, { VALUE: datasetExpr('Iris') });
  const split = statement('gradflow_set', { NAME: 'split' }, {
    VALUE: blk(statement('gradflow_split', {}, { DATASET: v('data'), PERCENT: numberExpr(20) })),
  });
  const trainPart = statement('gradflow_set', { NAME: 'trainSet' }, {
    VALUE: blk(statement('gradflow_split_part', { PART: 'train' }, { SPLIT: v('split') })),
  });
  const testPart = statement('gradflow_set', { NAME: 'testSet' }, {
    VALUE: blk(statement('gradflow_split_part', { PART: 'test' }, { SPLIT: v('split') })),
  });
  const model = statement('gradflow_set', { NAME: 'model' }, { VALUE: blk(statement('gradflow_new_model', {})) });
  const layer1 = statement('gradflow_add_layer', {}, {
    MODEL: modelVar(),
    LAYER: blk(statement('gradflow_dense', { ACTIVATION: 'relu' }, { UNITS: numberExpr(12) })),
  });
  const layer2 = statement('gradflow_add_layer', {}, {
    MODEL: modelVar(),
    LAYER: blk(statement('gradflow_dense', { ACTIVATION: 'linear' }, { UNITS: numberExpr(3) })),
  });
  const compile = statement(
    'gradflow_compile',
    { OPTIMIZER: 'adam', LOSS: 'crossentropy' },
    { MODEL: modelVar(), LR: numberExpr(0.01) },
  );
  const train = statement('gradflow_train', {}, {
    MODEL: modelVar(),
    X: featuresOf('trainSet'),
    Y: labelsOf('trainSet'),
    EPOCHS: numberExpr(80),
    BATCH: numberExpr(8),
  });
  const showTestAcc = statement('gradflow_show', {}, {
    VALUE: blk(
      statement('gradflow_accuracy', {}, {
        MODEL: modelVar(),
        X: featuresOf('testSet'),
        Y: labelsOf('testSet'),
      }),
    ),
  });
  const showConf = statement('gradflow_show', {}, {
    VALUE: blk(
      statement('gradflow_confusion', {}, {
        MODEL: modelVar(),
        X: featuresOf('testSet'),
        Y: labelsOf('testSet'),
      }),
    ),
  });
  const showProbs = statement('gradflow_show_probs', {}, {
    MODEL: modelVar(),
    X: featuresOf('testSet'),
  });
  return workspace([
    hat(chain([data, split, trainPart, testPart, model, layer1, layer2, compile, train, showTestAcc, showConf, showProbs])),
  ]);
}

/* ------------------------------------------------------------------ */
/* Example 3 — Regression (y = 2x + 1)                                  */
/* ------------------------------------------------------------------ */

function listNode(items: number[]): Node {
  return {
    type: 'lists_create_with',
    id: id('list'),
    extraState: { itemCount: items.length },
    inputs: Object.fromEntries(items.map((n, i) => [`ADD${i}`, numberExpr(n)])),
  };
}

function listOf(items: number[]): Node {
  return { block: listNode(items) };
}

/** A nested list of lists built with Blockly's built-in lists_create_with. */
function matrixOf(rows: number[][]): Node {
  return {
    block: {
      type: 'lists_create_with',
      id: id('matrix'),
      extraState: { itemCount: rows.length },
      inputs: Object.fromEntries(rows.map((row, r) => [`ADD${r}`, { block: listNode(row) }])),
    },
  };
}

export function regressionExample(): WorkspaceState {
  counter = 2000;
  usedVars = new Set();
  const xs = [[0], [1], [2], [3], [4], [5]];
  const ys = [[1], [3], [5], [7], [9], [11]];
  const setX = statement('gradflow_set', { NAME: 'xs' }, { VALUE: matrixOf(xs) });
  const setY = statement('gradflow_set', { NAME: 'ys' }, { VALUE: matrixOf(ys) });
  const model = statement('gradflow_set', { NAME: 'model' }, { VALUE: blk(statement('gradflow_new_model', {})) });
  const layer = statement('gradflow_add_layer', {}, {
    MODEL: modelVar(),
    LAYER: blk(statement('gradflow_dense', { ACTIVATION: 'linear' }, { UNITS: numberExpr(1) })),
  });
  const compile = statement(
    'gradflow_compile',
    { OPTIMIZER: 'sgd', LOSS: 'mse' },
    { MODEL: modelVar(), LR: numberExpr(0.02) },
  );
  const train = statement('gradflow_train', {}, {
    MODEL: modelVar(),
    X: blk(statement('gradflow_tensor', {}, { LIST: v('xs') })),
    Y: blk(statement('gradflow_tensor', {}, { LIST: v('ys') })),
    EPOCHS: numberExpr(400),
    BATCH: numberExpr(6),
  });
  const showLoss = statement('gradflow_show', {}, {
    VALUE: blk(statement('gradflow_final_loss', {})),
  });
  const showPred = statement('gradflow_show', {}, {
    VALUE: blk(
      statement('gradflow_predict', {}, {
        MODEL: modelVar(),
        X: blk(statement('gradflow_tensor', {}, { LIST: v('xs') })),
      }),
    ),
  });
  return workspace([hat(chain([setX, setY, model, layer, compile, train, showLoss, showPred]))]);
}

/* ------------------------------------------------------------------ */
/* Example 4 — Blank starter                                            */
/* ------------------------------------------------------------------ */

export function starterExample(): WorkspaceState {
  counter = 3000;
  usedVars = new Set();
  const hatBlock = { type: 'gradflow_when_clicked', id: id('start'), x: 40, y: 40 } as unknown as AstBlock;
  return workspace([hatBlock]);
}

export interface ExampleInfo {
  id: string;
  name: string;
  blurb: string;
  workspace: () => WorkspaceState;
}

export const EXAMPLES: ExampleInfo[] = [
  {
    id: 'starter',
    name: 'Empty program',
    blurb: 'A single "when ▶ clicked" block. Start from scratch.',
    workspace: starterExample,
  },
  {
    id: 'xor',
    name: 'XOR · 2 inputs, 1 hidden layer',
    blurb: 'The classic "one neuron cannot solve it" problem. Add a hidden layer, watch loss fall.',
    workspace: xorExample,
  },
  {
    id: 'iris',
    name: 'Iris · flower classification',
    blurb: 'Split the dataset, train a small network, check accuracy and the confusion matrix.',
    workspace: irisExample,
  },
  {
    id: 'regression',
    name: 'Linear regression · y = 2x + 1',
    blurb: 'No dataset: build the tensors by hand and train with MSE loss.',
    workspace: regressionExample,
  },
];
