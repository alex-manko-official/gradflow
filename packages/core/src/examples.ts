/**
 * Built-in example workspaces. They are plain Blockly workspace JSON, loaded
 * via Blockly.serialization.workspaces.load and saved the same way.
 */
import { CLUSTER_EXAMPLE, STUDY_EXAMPLES } from './studyExamples';
import { MODULE_EXAMPLES } from './moduleExamples';
import { WORKSHOP_EXAMPLES } from './workshopExamples';
import { VISION_EXAMPLES } from './visionExamples';
import { MATH_EXAMPLES } from './mathExamples';
import type { AstBlock, WorkspaceState } from './interpreter';
import { ADVANCED_EXAMPLES } from './advancedExamples';
import { MANUAL_EXAMPLES } from './manualExamples';
import { VISUAL_EXAMPLES } from './visualExamples';
import { IMAGE_EXAMPLES } from './imageExamples';
import { COMPONENT_EXAMPLES } from './componentExamples';
import type { ProgramFile } from './files';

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
    id: id(type.replace(/^eidovel_/, '')),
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
    type: 'eidovel_when_clicked',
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
  blk(statement('eidovel_dataset', { DATASET: name }));

const featuresOf = (datasetVar: string): Node =>
  blk(statement('eidovel_features', {}, { DATASET: v(datasetVar) }));

const labelsOf = (datasetVar: string): Node =>
  blk(statement('eidovel_labels', {}, { DATASET: v(datasetVar) }));

const modelVar = (): Node => v('model');

const stringExpr = (TEXT: string): Node => blk(define('text', { TEXT }, {}));
const dense = (units: number): Node => blk(statement('eidovel_linear', {}, { UNITS: numberExpr(units) }));
const layer = (LAYER: Node): Node => statement('eidovel_add_layer', {}, { MODEL: modelVar(), LAYER });
const print = (VALUE: Node): Node => statement('eidovel_show', {}, { VALUE });
const ask = (NAME: string, TYPE: string, question: string) =>
  statement('eidovel_ask', { NAME, TYPE }, { PROMPT: stringExpr(question) });

function sequential(layers: Node[]) {
  const count = layers.length;
  const inputs = Object.fromEntries(layers.map((l, i) => ['LAYER' + i, l]));
  return statement('eidovel_set', { NAME: 'model' }, {
    VALUE: blk(statement('eidovel_sequential', { COUNT: count }, inputs, { count })),
  });
}

function compileModelBlock(optimizer: string, lr: number, loss: string) {
  return statement('eidovel_compile_network', {}, {
    MODEL: modelVar(),
    OPTIMIZER: blk(statement('eidovel_optimizer_' + optimizer, {}, { LR: numberExpr(lr) })),
    LOSS: blk(statement('eidovel_loss_' + loss)),
  });
}

/* ------------------------------------------------------------------ */
/* Example 1 — XOR                                                     */
/* ------------------------------------------------------------------ */

export function xorExample(): WorkspaceState {
  counter = 0;
  usedVars = new Set();
  const data = statement('eidovel_set', { NAME: 'data' }, { VALUE: datasetExpr('XOR') });
  const model = statement('eidovel_set', { NAME: 'model' }, { VALUE: blk(statement('eidovel_new_model', {})) });
  const layer1 = layer(dense(16));
  const activation = layer(blk(statement('eidovel_relu')));
  const layer2 = layer(dense(2));
  const compile = compileModelBlock('adam', 0.03, 'crossentropy');
  const train = statement('eidovel_train', {}, {
    MODEL: modelVar(),
    X: featuresOf('data'),
    Y: labelsOf('data'),
    EPOCHS: numberExpr(400),
    BATCH: numberExpr(4),
  });
  const showLoss = statement('eidovel_show', {}, {
    VALUE: blk(statement('eidovel_final_loss', {})),
  });
  const showAcc = statement('eidovel_show', {}, {
    VALUE: blk(
      statement('eidovel_accuracy', {}, {
        MODEL: modelVar(),
        X: featuresOf('data'),
        Y: labelsOf('data'),
      }),
    ),
  });
  const showProbs = statement('eidovel_show_probs', {}, {
    MODEL: modelVar(),
    X: featuresOf('data'),
  });
  return workspace([hat(chain([data, model, layer1, activation, layer2, compile, train, showLoss, showAcc, showProbs]))]);
}

/* ------------------------------------------------------------------ */
/* Example 2 — Iris                                                    */
/* ------------------------------------------------------------------ */

export function irisExample(): WorkspaceState {
  counter = 1000;
  usedVars = new Set();
  const data = statement('eidovel_set', { NAME: 'data' }, { VALUE: datasetExpr('Iris') });
  const split = statement('eidovel_set', { NAME: 'split' }, {
    VALUE: blk(statement('eidovel_split', {}, { DATASET: v('data'), PERCENT: numberExpr(20) })),
  });
  const trainPart = statement('eidovel_set', { NAME: 'trainSet' }, {
    VALUE: blk(statement('eidovel_split_part', { PART: 'train' }, { SPLIT: v('split') })),
  });
  const testPart = statement('eidovel_set', { NAME: 'testSet' }, {
    VALUE: blk(statement('eidovel_split_part', { PART: 'test' }, { SPLIT: v('split') })),
  });
  const model = sequential([dense(12), blk(statement('eidovel_relu')), dense(3), blk(statement('eidovel_softmax'))]);
  const compile = compileModelBlock('adam', 0.01, 'crossentropy');
  const train = statement('eidovel_train', {}, {
    MODEL: modelVar(),
    X: featuresOf('trainSet'),
    Y: labelsOf('trainSet'),
    EPOCHS: numberExpr(80),
    BATCH: numberExpr(8),
  });
  const showTestAcc = statement('eidovel_show', {}, {
    VALUE: blk(
      statement('eidovel_accuracy', {}, {
        MODEL: modelVar(),
        X: featuresOf('testSet'),
        Y: labelsOf('testSet'),
      }),
    ),
  });
  const showConf = statement('eidovel_show', {}, {
    VALUE: blk(
      statement('eidovel_confusion', {}, {
        MODEL: modelVar(),
        X: featuresOf('testSet'),
        Y: labelsOf('testSet'),
      }),
    ),
  });
  const showProbs = statement('eidovel_show_probs', {}, {
    MODEL: modelVar(),
    X: featuresOf('testSet'),
  });
  return workspace([
    hat(chain([data, split, trainPart, testPart, model, compile, train, showTestAcc, showConf, showProbs])),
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
  const setX = statement('eidovel_set', { NAME: 'xs' }, { VALUE: matrixOf(xs) });
  const setY = statement('eidovel_set', { NAME: 'ys' }, { VALUE: matrixOf(ys) });
  const model = sequential([dense(1)]);
  const compile = compileModelBlock('sgd', 0.02, 'mse');
  const train = statement('eidovel_train', {}, {
    MODEL: modelVar(),
    X: blk(statement('eidovel_tensor', {}, { LIST: v('xs') })),
    Y: blk(statement('eidovel_tensor', {}, { LIST: v('ys') })),
    EPOCHS: numberExpr(400),
    BATCH: numberExpr(6),
  });
  const showLoss = statement('eidovel_show', {}, {
    VALUE: blk(statement('eidovel_final_loss', {})),
  });
  const showPred = statement('eidovel_show', {}, {
    VALUE: blk(
      statement('eidovel_predict', {}, {
        MODEL: modelVar(),
        X: blk(statement('eidovel_tensor', {}, { LIST: v('xs') })),
      }),
    ),
  });
  return workspace([hat(chain([setX, setY, model, compile, train, showLoss, showPred]))]);
}

/* ------------------------------------------------------------------ */
/* Example 4 — Blank starter                                            */
/* ------------------------------------------------------------------ */

export function starterExample(): WorkspaceState {
  counter = 3000;
  usedVars = new Set();
  const hatBlock = { type: 'eidovel_when_clicked', id: id('start'), x: 40, y: 40 } as unknown as AstBlock;
  return workspace([hatBlock]);
}

/** One trained network, many predictions. Use an outer list for the batch. */
export function interactiveExample(): WorkspaceState {
  counter = 4000;
  usedVars = new Set();
  const data = statement('eidovel_set', { NAME: 'data' }, { VALUE: datasetExpr('XOR') });
  const model = sequential([dense(16), blk(statement('eidovel_relu')), dense(2)]);
  const train = statement('eidovel_train', {}, {
    MODEL: modelVar(), X: featuresOf('data'), Y: labelsOf('data'), EPOCHS: numberExpr(400), BATCH: numberExpr(4),
  });
  const row = blk(statement('lists_create_with', {}, { ADD0: v('a'), ADD1: v('b') }, { itemCount: 2 }));
  const batch = blk(statement('lists_create_with', {}, { ADD0: row }, { itemCount: 1 }));
  const predict = blk(statement('eidovel_predict', {}, {
    MODEL: modelVar(), X: blk(statement('eidovel_tensor', {}, { LIST: batch })),
  }));
  const loop = statement('eidovel_forever', {}, {
    DO: blk(chain([
      ask('a', 'integer', 'First bit (0 or 1)'),
      ask('b', 'integer', 'Second bit (0 or 1)'),
      print(predict),
      ask('again', 'boolean', 'Try another pair?'),
      statement('eidovel_if', {}, { COND: v('again'), ELSE: blk(statement('eidovel_break')) }),
    ])),
  });
  return workspace([hat(chain([data, model, compileModelBlock('adam', 0.03, 'crossentropy'), train, loop]))]);
}

/** A small, interactive program without a model, useful for learning to step into a function. */
export function summaryExample(): WorkspaceState {
  counter = 5000;
  usedVars = new Set();
  const set = (NAME: string, VALUE: Node) => statement('eidovel_set', { NAME }, { VALUE });
  const size = () => blk(statement('eidovel_list_length', {}, { LIST: v('items') }));
  const add = statement('eidovel_change', { NAME: 'total' }, { VALUE: v('item') });
  const each = statement('eidovel_for_each', { VAR: varRef('item') }, { LIST: v('items'), DO: blk(add) });
  const result = blk(statement('eidovel_dict', { COUNT: '2' }, {
    KEY0: stringExpr('count'), VALUE0: size(),
    KEY1: stringExpr('sum'), VALUE1: v('total'),
  }, { count: 2 }));
  const fn = define('eidovel_define', { NAME: 'summarize', ARGC: '1', ARG0: varRef('items') }, {
    DO: blk(chain([set('total', numberExpr(0)), each, statement('eidovel_return', {}, { VALUE: result })])),
  }, { argc: 1 });
  const call = define('eidovel_call', { NAME: 'summarize', ARGC: '1' }, { ARG0: v('numbers') }, { argc: 1 });
  const main = chain([
    ask('numbers', 'list', 'Enter numbers, e.g. 3 4 5'),
    set('summary', blk(call)),
    print(v('summary')),
  ]);
  return workspace([hat(main), { ...fn, x: 680, y: 40 } as unknown as AstBlock]);
}

const assign = (NAME: string, VALUE: Node) => statement('eidovel_set', { NAME }, { VALUE });
const tensorOp = (op: string, inputs: Record<string, Node>) => blk(statement('eidovel_tensor_' + op, {}, inputs));
const range = (start: number, end: number, step = 1) => tensorOp('arange', {
  START: numberExpr(start), END: numberExpr(end), STEP: numberExpr(step),
});
const exportCsv = (name: string, VALUE: Node) =>
  statement('eidovel_write_file', { FORMAT: 'csv' }, { FILE: stringExpr(name), VALUE });

export function tensorMathExample(): WorkspaceState {
  counter = 6000;
  usedVars = new Set();
  return workspace([hat(chain([
    assign('values', range(0, 6)),
    assign('matrix', tensorOp('reshape', { TENSOR: v('values'), SHAPE: stringExpr('2, 3') })),
    print(v('matrix')),
    print(tensorOp('mean', { TENSOR: v('matrix'), AXIS: numberExpr(1) })),
    assign('transposed', tensorOp('transpose', { TENSOR: v('matrix'), AXIS: numberExpr(0), OTHER: numberExpr(1) })),
    assign('product', tensorOp('matmul', { A: v('matrix'), B: v('transposed') })),
    print(v('product')),
    exportCsv('product.csv', v('product')),
  ]))]);
}

const studyFile = {
  name: 'study.csv',
  text: 'hours,method,target\n2,solo,retry\n,group,pass\n1,solo,retry\n4,group,pass\n3,solo,pass\n2,group,retry\n',
};

/** Ordinary neural blocks can use the same test IDs, validation folds and template as Data. */
function neuralSubmission():WorkspaceState {
  counter=14500;
  usedVars=new Set();
  const read=(name:string)=>statement('eidovel_read_file',{NAME:name,FORMAT:'csv'},{FILE:stringExpr('digit-submission-'+name+'.csv')});
  const dataset=(name:string,part:string)=>assign(name,blk(statement('eidovel_dataset_from_table',{TASK:'classification'},{
    TABLE:blk(statement('eidovel_fold_rows',{PART:part,SPLIT:'Stratified',SEED:42,FOLDS:3,TARGET:'label',KEY:''},{
      TABLE:v('train'),INDEX:numberExpr(1),
    })),FEATURES:stringExpr('*'),TARGET:stringExpr('label'),
  })));
  const pixels=(A:Node)=>blk(statement('eidovel_tensor_binary',{OP:'div'},{A,B:numberExpr(255)}));
  const predict=blk(statement('eidovel_predict',{},{
    MODEL:modelVar(),X:pixels(blk(statement('eidovel_tensor',{},{LIST:blk(statement('eidovel_table_rows',{},{TABLE:v('test')}))}))),
  }));
  return workspace([hat(chain([
    read('train'),read('test'),read('sample'),
    dataset('learn','train'),dataset('holdout','validation'),
    sequential([dense(12),blk(statement('eidovel_relu')),dense(3),blk(statement('eidovel_softmax'))]),
    compileModelBlock('adam',.008,'crossentropy'),
    statement('eidovel_train',{},{
      MODEL:modelVar(),X:pixels(featuresOf('learn')),Y:labelsOf('learn'),EPOCHS:numberExpr(8),BATCH:numberExpr(8),
    }),
    print(blk(statement('eidovel_accuracy',{},{
      MODEL:modelVar(),X:pixels(featuresOf('holdout')),Y:labelsOf('holdout'),
    }))),
    assign('answers',blk(statement('eidovel_prediction_rows',{MODE:'Labels',AS:'Label',COLUMN:'ImageId'},{PREDICTIONS:predict}))),
    exportCsv('submission.csv',blk(statement('eidovel_submission',{COLUMN:'ImageId',MODE:'Labels'},{TABLE:v('answers'),OTHER:v('sample')}))),
  ]))]);
}

export function csvWorkshopExample(): WorkspaceState {
  counter = 7000;
  usedVars = new Set();
  const transform = (op: string, column: string) => assign('rows', blk(statement('eidovel_table_' + op, {}, {
    TABLE: v('rows'), COLUMNS: stringExpr(column),
  })));
  return workspace([hat(chain([
    statement('eidovel_read_file', { NAME: 'rows', FORMAT: 'csv' }, { FILE: stringExpr(studyFile.name) }),
    print(v('rows')),
    transform('mean_missing', 'hours'),
    transform('standardize', 'hours'),
    transform('one_hot', 'method'),
    assign('data', blk(statement('eidovel_dataset_from_table', { TASK: 'classification' }, {
      TABLE: v('rows'), FEATURES: stringExpr('*'), TARGET: stringExpr('target'),
    }))),
    print(v('data')),
    exportCsv('cleaned.csv', v('rows')),
  ]))]);
}

export function resumeExample(): WorkspaceState {
  counter = 16000;
  usedVars = new Set();
  const targets = () => ({ X: featuresOf('data'), Y: labelsOf('data'), BATCH: numberExpr(4) });
  return workspace([hat(chain([
    assign('data', datasetExpr('XOR')),
    sequential([dense(8), blk(statement('eidovel_tanh')), dense(2)]),
    compileModelBlock('adam', 0.03, 'crossentropy'),
    statement('eidovel_train', {}, { ...targets(), MODEL: modelVar(), EPOCHS: numberExpr(4) }),
    statement('eidovel_save_model', {}, { MODEL: modelVar(), FILE: stringExpr('epoch-4') }),
    statement('eidovel_load_model', { NAME: 'restored' }, { FILE: stringExpr('epoch-4.eidovel.model.json') }),
    statement('eidovel_resume', {}, { ...targets(), MODEL: v('restored'), EPOCHS: numberExpr(6) }),
    print(blk(statement('eidovel_epochs'))),
  ]))]);
}

export function saveReloadExample(): WorkspaceState {
  counter = 8000;
  usedVars = new Set();
  const column = (values: Node) => tensorOp('unsqueeze', { TENSOR: values, AXIS: numberExpr(1) });
  const predict = (name: string) => print(blk(statement('eidovel_predict', {}, { MODEL: v(name), X: v('x') })));
  return workspace([hat(chain([
    assign('x', column(range(0, 4))),
    assign('y', column(range(1, 9, 2))),
    sequential([dense(1)]),
    compileModelBlock('sgd', 0.08, 'mse'),
    statement('eidovel_train', {}, {
      MODEL: modelVar(), X: v('x'), Y: v('y'), EPOCHS: numberExpr(120), BATCH: numberExpr(4),
    }),
    predict('model'),
    statement('eidovel_save_model', {}, { MODEL: modelVar(), FILE: stringExpr('line') }),
    statement('eidovel_save_weights', {}, { MODEL: modelVar(), FILE: stringExpr('line') }),
    statement('eidovel_load_model', { NAME: 'restored' }, { FILE: stringExpr('line.eidovel.model.json') }),
    predict('restored'),
  ]))]);
}

const reporter = (op: string, inputs: Record<string, Node> = {}, fields: Record<string, unknown> = {}) =>
  blk(statement('eidovel_' + op, fields, inputs));
const connect = (LAYER: Node, source: string) => reporter('graph_apply', { LAYER, SOURCE: v(source) });
const pair = (A: Node, B: Node) => reporter('graph_pair', { A, B });
const startModel = (INPUTS: Node, OUTPUTS: Node) => assign('model', reporter('graph_model', { INPUTS, OUTPUTS }));
const fit = (X: Node, Y: Node, epochs: number, batch: number) => statement('eidovel_train', {}, {
  MODEL: modelVar(), X, Y, EPOCHS: numberExpr(epochs), BATCH: numberExpr(batch),
});
const metric = (METRIC: string) => reporter('metric_history', {}, { METRIC });

export function handWeightsExample(): WorkspaceState {
  counter = 18000;
  usedVars = new Set();
  return workspace([hat(chain([
    assign('source',reporter('graph_input',{SHAPE:stringExpr('2')})),
    assign('result',connect(dense(1),'source')),
    startModel(v('source'),v('result')),
    compileModelBlock('sgd',0.01,'mse'),
    print(stringExpr('Open Network → Neurons and click Initialize. Select each line and set the weights to 1 and −1.')),
    print(stringExpr('Select the output neuron and set its bias to 0. Use Edit input to test 5, 2. The result should be 3.')),
  ]))]);
}

export function dynamicNetworkExample(): WorkspaceState {
  counter = 16000;
  usedVars = new Set();
  return workspace([hat(chain([
    assign('data', datasetExpr('XOR')),
    ask('depth','integer','How many hidden layers? Try 1, 2 or 3.'),
    assign('model', reporter('new_model')),
    statement('eidovel_repeat',{},{
      TIMES:v('depth'), DO:blk(chain([layer(dense(12)),layer(reporter('tanh'))])),
    }),
    layer(reporter('linear',{UNITS:reporter('auto_size',{DATA:v('data')},{MODE:'output'})})),
    compileModelBlock('adam',0.03,'crossentropy'),
    fit(featuresOf('data'),labelsOf('data'),100,4),
    print(stringExpr('Open Network to inspect this run. Change the depth in Terminal and run again.')),
  ]))]);
}

export function residualExample(): WorkspaceState {
  counter = 9000;
  usedVars = new Set();
  return workspace([hat(chain([
    assign('data', datasetExpr('XOR')),
    assign('source', reporter('graph_input', { SHAPE: stringExpr('2') })),
    assign('hidden', connect(dense(12), 'source')),
    assign('active', connect(reporter('relu'), 'hidden')),
    assign('projection', connect(dense(2), 'active')),
    assign('skip', reporter('graph_merge', { A: v('projection'), B: v('source') }, { OP: 'add' })),
    startModel(v('source'), v('skip')),
    compileModelBlock('adam', 0.04, 'crossentropy'),
    fit(featuresOf('data'), labelsOf('data'), 120, 4),
    print(reporter('accuracy', { MODEL: modelVar(), X: featuresOf('data'), Y: labelsOf('data') })),
    statement('eidovel_visual_architecture', {}, { MODEL: modelVar() }),
  ]))]);
}

export function twoInputsExample(): WorkspaceState {
  counter = 10000;
  usedVars = new Set();
  const pick = (index: number) => reporter('tensor_slice', {
    TENSOR: featuresOf('data'), AXIS: numberExpr(1), START: numberExpr(index), END: numberExpr(index + 1), STEP: numberExpr(1),
  });
  const sum = reporter('tensor_binary', { A: v('a'), B: v('b') }, { OP: 'add' });
  const head = (index: number) => reporter('predict_head', { MODEL: modelVar(), INDEX: numberExpr(index), X: pair(v('a'), v('b')) });
  return workspace([hat(chain([
    assign('data', datasetExpr('XOR')),
    assign('a', pick(0)), assign('b', pick(1)),
    assign('left', reporter('graph_input', { SHAPE: stringExpr('1') })),
    assign('right', reporter('graph_input', { SHAPE: stringExpr('1') })),
    assign('both', reporter('graph_concat', { A: v('left'), B: v('right'), AXIS: numberExpr(-1) })),
    assign('hidden', connect(dense(12), 'both')),
    assign('shared', connect(reporter('tanh'), 'hidden')),
    assign('total', connect(dense(1), 'shared')),
    assign('different', connect(dense(2), 'shared')),
    startModel(pair(v('left'), v('right')), pair(v('total'), v('different'))),
    statement('eidovel_compile_network', {}, {
      MODEL: modelVar(), OPTIMIZER: reporter('optimizer_adam', { LR: numberExpr(0.04) }),
      LOSS: pair(reporter('loss_mse'), reporter('loss_crossentropy')),
    }),
    fit(pair(v('a'), v('b')), pair(sum, labelsOf('data')), 100, 4),
    assign('sums', head(1)), assign('probabilities', head(2)),
    statement('eidovel_visual_matrix', {}, { TITLE: stringExpr('Sum'), MATRIX: v('sums') }),
    statement('eidovel_visual_heatmap', {}, { TITLE: stringExpr('XOR probabilities'), MATRIX: v('probabilities') }),
    print(v('sums')), print(v('probabilities')),
    assign('xor_accuracy', reporter('accuracy_head', {
      MODEL: modelVar(), INDEX: numberExpr(2), X: pair(v('a'), v('b')), Y: labelsOf('data'),
    })),
  ]))]);
}

export function encoderDecoderExample(): WorkspaceState {
  counter = 14000;
  usedVars = new Set();
  const data = (rows: number[] | number[][]) => reporter('tensor', {
    LIST: reporter('parse_data', { TEXT: stringExpr(JSON.stringify(rows)) }, { FORMAT: 'json' }),
  });
  const embed = (name: string) => connect(reporter('embedding', { VOCAB: numberExpr(2), DIM: numberExpr(8) }), name);
  const skip = (a: string, b: string) => reporter('graph_merge', { A: v(a), B: v(b) }, { OP: 'add' });
  const batch = () => pair(v('bits'), v('positions'));
  return workspace([hat(chain([
    print(stringExpr('Read two bits. Position 0 asks for the first bit and position 1 asks for the second.')),
    assign('bits', data([[0,0],[0,0],[0,1],[0,1],[1,0],[1,0],[1,1],[1,1]])),
    assign('positions', data([[0],[1],[0],[1],[0],[1],[0],[1]])),
    assign('answers', data([0,0,0,1,1,0,1,1])),
    assign('source', reporter('graph_input', { SHAPE: stringExpr('2') })),
    assign('tokens', embed('source')),
    assign('ordered', connect(reporter('positional_encoding'), 'tokens')),
    assign('context', connect(reporter('self_attention'), 'ordered')),
    assign('encoded', skip('ordered', 'context')),
    assign('memory', connect(reporter('layernorm'), 'encoded')),
    assign('position', reporter('graph_input', { SHAPE: stringExpr('1') })),
    assign('query', embed('position')),
    assign('read', reporter('graph_attention', {
      LAYER: reporter('multihead_attention', { HEADS: numberExpr(2) }),
      Q: v('query'), K: v('memory'), V: v('memory'),
    })),
    assign('decoded', skip('query', 'read')),
    assign('normalized', connect(reporter('layernorm'), 'decoded')),
    assign('vector', connect(reporter('flatten'), 'normalized')),
    assign('result', connect(dense(2), 'vector')),
    startModel(pair(v('source'), v('position')), v('result')),
    compileModelBlock('adam', 0.015, 'crossentropy'),
    fit(batch(), v('answers'), 65, 8),
    assign('score', reporter('accuracy', { MODEL: modelVar(), X: batch(), Y: v('answers') })),
    print(stringExpr('Read [0, 1] twice. Compare the first and second positions in Visuals.')),
    assign('choices', reporter('predict', { MODEL: modelVar(), X: pair(data([[0,1],[0,1]]), data([[0],[1]])) })),
  ]))]);
}

export function overfittingExample(): WorkspaceState {
  counter = 11000;
  usedVars = new Set();
  const part = (PART: string) => assign(PART, reporter('split_part', { SPLIT: v('samples') }, { PART }));
  return workspace([hat(chain([
    assign('samples', reporter('three_way', { DATASET: datasetExpr('Iris'), VALIDATION: numberExpr(15), TEST: numberExpr(15) })),
    part('train'), part('validation'), part('test'),
    sequential([dense(32), reporter('relu'), dense(3)]),
    compileModelBlock('adam', 0.02, 'crossentropy'),
    statement('eidovel_fit_holdout', {}, { MODEL: modelVar(), X: featuresOf('validation'), Y: labelsOf('validation') }),
    statement('eidovel_fit_stopping', { MONITOR: 'val_loss', RESTORE: 'TRUE' },
      { MODEL: modelVar(), PATIENCE: numberExpr(6), DELTA: numberExpr(0) }),
    statement('eidovel_fit_checkpoint', { MONITOR: 'val_loss' },
      { MODEL: modelVar(), FILE: stringExpr('best_iris') }),
    fit(featuresOf('train'), labelsOf('train'), 60, 24),
    print(reporter('best_epoch')),
    print(reporter('accuracy', { MODEL: modelVar(), X: featuresOf('test'), Y: labelsOf('test') })),
  ]))]);
}

export function exploreExample(inside: boolean): WorkspaceState {
  counter = inside ? 12000 : 13000;
  usedVars = new Set();
  const blocks = [
    assign('data', datasetExpr('XOR')),
    sequential([dense(10), reporter('tanh'), dense(2)]),
    compileModelBlock('adam', 0.05, 'crossentropy'),
  ];
  if (!inside) blocks.push(statement('eidovel_fit_cosine', {}, {
    MODEL: modelVar(), PERIOD: numberExpr(60), MINIMUM: numberExpr(0.001),
  }));
  blocks.push(fit(featuresOf('data'), labelsOf('data'), 60, 4));
  if (inside) blocks.push(
    assign('weights', reporter('layer_values', { MODEL: modelVar(), INDEX: numberExpr(1) }, { KEY: 'weights' })),
    assign('activations', reporter('layer_activation', { MODEL: modelVar(), INDEX: numberExpr(2), X: featuresOf('data') })),
    statement('eidovel_visual_heatmap', {}, { TITLE: stringExpr('Dense weights'), MATRIX: v('weights') }),
    statement('eidovel_visual_histogram', {}, { TITLE: stringExpr('Weight distribution'),
      VALUES: tensorOp('flatten', { TENSOR: v('weights') }), BINS: numberExpr(6) }),
    statement('eidovel_visual_heatmap', {}, { TITLE: stringExpr('Tanh activations'), MATRIX: v('activations') }),
  );
  else blocks.push(
    statement('eidovel_visual_line', {}, { TITLE: stringExpr('Learning rate'), SERIES: stringExpr('Cosine'), Y: metric('lr') }),
    print(reporter('final_metric', {}, { METRIC: 'lr' })),
  );
  return workspace([hat(chain(blocks))]);
}

export interface ExampleInfo {
  files?: ProgramFile[];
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
    id: 'summary',
    name: 'Number list · interactive function',
    blurb: 'Enter numbers in Terminal. Step into a function that returns a dictionary.',
    workspace: summaryExample,
  },
  {
    id: 'interactive',
    name: 'Ask XOR · live predictions',
    blurb: 'Train once, enter two bits and try as many pairs as you like.',
    workspace: interactiveExample,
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
  {
    id: 'tensor-math',
    name: 'Tensor math · matrices',
    blurb: 'Reshape a range, average each row and multiply by the transpose. Download the product as CSV.',
    workspace: tensorMathExample,
  },
  {
    id: 'csv-workshop',
    name: 'CSV workshop · prepare a dataset',
    blurb: 'Fill missing hours, standardize a column and encode study methods. Compare both tables in Files.',
    workspace: csvWorkshopExample,
    files: [studyFile],
  },
  {
    id: 'save-reload',
    name: 'Save & reload · trained model',
    blurb: 'Train a line, save its model and weights, then compare predictions after reloading.',
    workspace: saveReloadExample,
  },
  {
    id: 'resume', name: 'Resume training · model checkpoint',
    blurb: 'Save at epoch 4, reload the model and run 6 more epochs. Inspect all 10 epochs in Visuals.',
    workspace: resumeExample,
  },
  {
    id: 'residual', name: 'Residual network · skip connection',
    blurb: 'Reuse one input along two paths. Add them together and explore the branches in Visuals.',
    workspace: residualExample,
  },
  {
    id: 'two-inputs', name: 'Two inputs · two outputs',
    blurb: 'Connect two bits. A shared network predicts their sum and whether they differ, with one loss per output.',
    workspace: twoInputsExample,
  },
  {
    id: 'overfitting', name: 'Overfitting · early stopping',
    blurb: 'Track validation loss, save the best Iris model and evaluate it on a separate test set.',
    workspace: overfittingExample,
  },
  {
    id: 'rate', name: 'Learning rate · cosine schedule',
    blurb: 'Follow the learning rate across epochs and compare it with the loss curve.',
    workspace: () => exploreExample(false),
  },
  {
    id: 'inside', name: 'Inside the network',
    blurb: 'Examine weights and hidden activations on XOR. Open Visuals to compare maps and a histogram.',
    workspace: () => exploreExample(true),
  },
  ...IMAGE_EXAMPLES,
  ...ADVANCED_EXAMPLES,
  ...MANUAL_EXAMPLES,
  {
    id: 'encoder-decoder', name: 'Encoder–decoder · cross-attention',
    blurb: 'Read one of two bits. The decoder asks for a position using the encoder’s keys and values.',
    workspace: encoderDecoderExample,
  },
  ...VISUAL_EXAMPLES,
  ...COMPONENT_EXAMPLES,
  {
    id: 'dynamic-network', name: 'Dynamic network · choose depth',
    blurb: 'Answer in Terminal to build layers in a loop. Compare the resulting networks across runs.',
    workspace: dynamicNetworkExample,
  },
    {
      id: 'hand-weights', name: 'Set weights by hand · subtraction',
      blurb: 'Make a neuron subtract two numbers. Set its connections and bias in Network, then test your own inputs.',
      workspace: handWeightsExample,
    },
  ...MATH_EXAMPLES,
  ...MODULE_EXAMPLES,
  ...WORKSHOP_EXAMPLES,
  ...VISION_EXAMPLES,
  ...STUDY_EXAMPLES,
  CLUSTER_EXAMPLE,
  {
    id:'neural-submission',name:'Neural submission · Your own network',
    blurb:'Use custom network blocks, a validation fold and a CSV template to classify synthetic digits.',
    files:STUDY_EXAMPLES.find(example=>example.id==='digit-submission')!.files,workspace:neuralSubmission,
  },
];
