/**
 * Gradflow Blockly block definitions (JSON) + palette categories.
 * Statements connect top-to-bottom; reporters plug into slots.
 */
import * as Blockly from 'blockly';
import { COLORS } from './theme';

type Json = Record<string, unknown>;

const stmt = { previousStatement: null, nextStatement: null };
const num = (v: number) => ({ shadow: { type: 'math_number', fields: { NUM: v } } });

export function defineGradflowBlocks(): void {
  const defs: Json[] = [
    /* -------------------------------- Events -------------------------------- */
    {
      type: 'gradflow_when_clicked',
      message0: 'when ▶ clicked',
      ...stmt,
      colour: COLORS.events,
      hat: 'cap',
      tooltip: 'Starting point of the program — press ▶ Run to execute.',
      helpUrl: '',
    },

    /* ------------------------- Values / output (slate) ----------------------- */
    {
      type: 'gradflow_show',
      message0: 'show %1',
      args0: [{ type: 'input_value', name: 'VALUE' }],
      ...stmt,
      colour: COLORS.output,
      tooltip: 'Print a value to the console. Tensors print their shape and first rows.',
      helpUrl: '',
    },
    {
      type: 'gradflow_set',
      message0: 'set %1 to %2',
      args0: [
        { type: 'field_variable', name: 'NAME', variable: 'data' },
        { type: 'input_value', name: 'VALUE' },
      ],
      ...stmt,
      colour: COLORS.output,
      tooltip: 'Store a value into a variable.',
      helpUrl: '',
    },
    {
      type: 'gradflow_change',
      message0: 'change %1 by %2',
      args0: [
        { type: 'field_variable', name: 'NAME', variable: 'x' },
        { type: 'input_value', name: 'VALUE', check: 'Number', ...num(1) },
      ],
      ...stmt,
      colour: COLORS.output,
      tooltip: 'Add a number to a numeric variable.',
      helpUrl: '',
    },

    /* ----------------------------- Control (orange) -------------------------- */
    {
      type: 'gradflow_wait',
      message0: 'wait %1 seconds',
      args0: [{ type: 'input_value', name: 'SECONDS', check: 'Number', ...num(1) }],
      ...stmt,
      colour: COLORS.control,
      tooltip: 'Pause the program for a moment (still allows Pause and Stop).',
      helpUrl: '',
    },
    {
      type: 'gradflow_if',
      message0: 'if %1 then',
      args0: [{ type: 'input_value', name: 'COND', check: 'Boolean' }],
      message1: '%1',
      args1: [{ type: 'input_statement', name: 'DO' }],
      message2: 'else %1',
      args2: [{ type: 'input_statement', name: 'ELSE' }],
      ...stmt,
      colour: COLORS.control,
      tooltip: 'Run one group of blocks or the other.',
      helpUrl: '',
    },
    {
      type: 'gradflow_repeat',
      message0: 'repeat %1 times',
      args0: [{ type: 'input_value', name: 'TIMES', check: 'Number', ...num(3) }],
      message1: '%1',
      args1: [{ type: 'input_statement', name: 'DO' }],
      ...stmt,
      colour: COLORS.control,
      tooltip: 'Repeat the blocks inside this many times.',
      helpUrl: '',
    },
    {
      type: 'gradflow_stop',
      message0: 'stop program',
      ...stmt,
      colour: COLORS.control,
      tooltip: 'Stop the program right here.',
      helpUrl: '',
    },

    /* ------------------------------ Datasets (blue) -------------------------- */
    {
      type: 'gradflow_dataset',
      message0: 'dataset %1',
      args0: [
        {
          type: 'field_dropdown',
          name: 'DATASET',
          options: [
            ['Iris', 'Iris'],
            ['XOR', 'XOR'],
            ['Spiral', 'Spiral'],
            ['Blobs', 'Blobs'],
          ],
        },
      ],
      output: 'Dataset',
      colour: COLORS.dataset,
      tooltip:
        'Load a built-in dataset.\nIris: 150 flowers, 4 features, 3 classes.\nXOR: 4 points, 2 classes.\nSpiral: 150 points, 3 spiral classes.\nBlobs: 90 points, 3 clusters.',
      helpUrl: '',
    },
    {
      type: 'gradflow_shuffle',
      message0: 'shuffle %1',
      args0: [{ type: 'input_value', name: 'DATASET', check: 'Dataset' }],
      output: 'Dataset',
      colour: COLORS.dataset,
      tooltip: 'Randomly reorder the rows of a dataset.',
      helpUrl: '',
    },
    {
      type: 'gradflow_split',
      message0: 'split %1 test %2 %',
      args0: [
        { type: 'input_value', name: 'DATASET', check: 'Dataset' },
        { type: 'input_value', name: 'PERCENT', check: 'Number', ...num(20) },
      ],
      output: 'Split',
      colour: COLORS.dataset,
      tooltip: 'Hold out a percentage of the dataset for testing. Keeps classes balanced.',
      helpUrl: '',
    },
    {
      type: 'gradflow_split_part',
      message0: '%1 part of %2',
      args0: [
        {
          type: 'field_dropdown',
          name: 'PART',
          options: [
            ['train', 'train'],
            ['test', 'test'],
          ],
        },
        { type: 'input_value', name: 'SPLIT', check: 'Split' },
      ],
      output: 'Dataset',
      colour: COLORS.dataset,
      tooltip: 'Pick the train or test part of a split.',
      helpUrl: '',
    },
    {
      type: 'gradflow_features',
      message0: 'features of %1',
      args0: [{ type: 'input_value', name: 'DATASET', check: 'Dataset' }],
      output: 'Tensor',
      colour: COLORS.dataset,
      tooltip: 'The input matrix of a dataset: rows × features, e.g. [150, 4].',
      helpUrl: '',
    },
    {
      type: 'gradflow_labels',
      message0: 'labels of %1',
      args0: [{ type: 'input_value', name: 'DATASET', check: 'Dataset' }],
      output: 'Tensor',
      colour: COLORS.dataset,
      tooltip: 'The labels of a dataset as class indices (0, 1, 2, …).',
      helpUrl: '',
    },
    {
      type: 'gradflow_classes',
      message0: 'classes of %1',
      args0: [{ type: 'input_value', name: 'DATASET', check: 'Dataset' }],
      output: null,
      colour: COLORS.dataset,
      tooltip: 'List of class names in a dataset.',
      helpUrl: '',
    },

    /* ------------------------------ Tensors (teal) --------------------------- */
    {
      type: 'gradflow_tensor',
      message0: 'tensor from list %1',
      args0: [{ type: 'input_value', name: 'LIST', check: 'Array' }],
      output: 'Tensor',
      colour: COLORS.data,
      tooltip: 'Turn a (nested) list of numbers into a tensor. A list of lists makes a 2-D tensor.',
      helpUrl: '',
    },
    {
      type: 'lists_create_with',
      // built-in Blockly list block is replaced/used for nested lists in examples
    },
    {
      type: 'gradflow_normalise',
      message0: 'normalise %1',
      args0: [{ type: 'input_value', name: 'TENSOR', check: 'Tensor' }],
      output: 'Tensor',
      colour: COLORS.data,
      tooltip: 'Z-score normalise each column (mean 0, std 1).',
      helpUrl: '',
    },
    {
      type: 'gradflow_slice',
      message0: 'rows %1 to %2 of %3',
      args0: [
        { type: 'input_value', name: 'FROM', check: 'Number', ...num(0) },
        { type: 'input_value', name: 'TO', check: 'Number', ...num(5) },
        { type: 'input_value', name: 'TENSOR', check: 'Tensor' },
      ],
      output: 'Tensor',
      colour: COLORS.data,
      tooltip: 'Take rows from..to (0-based, "to" not included) of a tensor.',
      helpUrl: '',
    },
    {
      type: 'gradflow_noise',
      message0: 'add noise %1 to %2',
      args0: [
        { type: 'input_value', name: 'AMOUNT', check: 'Number', ...num(0.1) },
        { type: 'input_value', name: 'TENSOR', check: 'Tensor' },
      ],
      output: 'Tensor',
      colour: COLORS.data,
      tooltip: 'Add uniform random noise in [-amount, +amount] to every value.',
      helpUrl: '',
    },
    {
      type: 'gradflow_shape',
      message0: 'shape of %1',
      args0: [{ type: 'input_value', name: 'VALUE' }],
      output: 'Shape',
      colour: COLORS.value,
      tooltip: 'The shape of a tensor (e.g. [150, 4]) or the size of a list.',
      helpUrl: '',
    },
    {
      type: 'gradflow_tensor_rows',
      message0: 'rows of %1',
      args0: [{ type: 'input_value', name: 'TENSOR', check: 'Tensor' }],
      output: 'Number',
      colour: COLORS.value,
      tooltip: 'Number of rows of a tensor.',
      helpUrl: '',
    },
    {
      type: 'gradflow_tensor_cols',
      message0: 'columns of %1',
      args0: [{ type: 'input_value', name: 'TENSOR', check: 'Tensor' }],
      output: 'Number',
      colour: COLORS.value,
      tooltip: 'Row size (columns) of a tensor.',
      helpUrl: '',
    },
    {
      type: 'gradflow_list_item',
      message0: 'item %1 of %2',
      args0: [
        { type: 'input_value', name: 'INDEX', check: 'Number', ...num(1) },
        { type: 'input_value', name: 'LIST' },
      ],
      output: null,
      colour: COLORS.lists,
      tooltip: '1-based item of a list (or the n-th row of a tensor).',
      helpUrl: '',
    },
    {
      type: 'gradflow_list_length',
      message0: 'length of %1',
      args0: [{ type: 'input_value', name: 'LIST' }],
      output: 'Number',
      colour: COLORS.lists,
      tooltip: 'Number of items in a list, or rows in a tensor.',
      helpUrl: '',
    },

    /* ------------------------------ Model (violet) --------------------------- */
    {
      type: 'gradflow_new_model',
      message0: 'new model',
      output: 'Model',
      colour: COLORS.model,
      tooltip: 'Create an empty sequential neural network.',
      helpUrl: '',
    },
    {
      type: 'gradflow_dense',
      message0: 'Dense layer units %1 activation %2',
      args0: [
        { type: 'input_value', name: 'UNITS', check: 'Number', ...num(8) },
        {
          type: 'field_dropdown',
          name: 'ACTIVATION',
          options: [
            ['relu', 'relu'],
            ['tanh', 'tanh'],
            ['sigmoid', 'sigmoid'],
            ['linear', 'linear'],
          ],
        },
      ],
      output: 'Layer',
      colour: COLORS.layer,
      tooltip:
        'A fully-connected layer with the given number of neurons.\nThe LAST Dense layer becomes the output layer (softmax for classification, 1 linear unit for regression).',
      helpUrl: '',
    },
    {
      type: 'gradflow_dropout',
      message0: 'Dropout rate %1',
      args0: [{ type: 'input_value', name: 'RATE', check: 'Number', ...num(0.2) }],
      output: 'Layer',
      colour: COLORS.layer,
      tooltip: 'Randomly zeroes a fraction of neurons during training — fights overfitting.',
      helpUrl: '',
    },
    {
      type: 'gradflow_flatten',
      message0: 'Flatten',
      output: 'Layer',
      colour: COLORS.layer,
      tooltip: 'Flatten a multi-dimensional input into a vector.',
      helpUrl: '',
    },
    {
      type: 'gradflow_add_layer',
      message0: 'add %1 to %2',
      args0: [
        { type: 'input_value', name: 'LAYER', check: 'Layer' },
        { type: 'input_value', name: 'MODEL', check: 'Model' },
      ],
      ...stmt,
      colour: COLORS.model,
      tooltip: 'Append a layer to the model (in order).',
      helpUrl: '',
    },
    {
      type: 'gradflow_compile',
      message0: 'compile %1 optimiser %2 lr %3 loss %4',
      args0: [
        { type: 'input_value', name: 'MODEL', check: 'Model' },
        {
          type: 'field_dropdown',
          name: 'OPTIMIZER',
          options: [
            ['Adam', 'adam'],
            ['SGD', 'sgd'],
          ],
        },
        { type: 'input_value', name: 'LR', check: 'Number', ...num(0.01) },
        {
          type: 'field_dropdown',
          name: 'LOSS',
          options: [
            ['cross-entropy', 'crossentropy'],
            ['MSE', 'mse'],
          ],
        },
      ],
      ...stmt,
      colour: COLORS.model,
      tooltip: 'Choose how the model learns.\nCross-entropy = classification (2+ classes).\nMSE = regression (predict a number).',
      helpUrl: '',
    },

    /* ----------------------------- Training (pink) --------------------------- */
    {
      type: 'gradflow_train',
      message0: 'train %1 on inputs %2 labels %3 epochs %4 batch %5',
      args0: [
        { type: 'input_value', name: 'MODEL', check: 'Model' },
        { type: 'input_value', name: 'X', check: 'Tensor' },
        { type: 'input_value', name: 'Y', check: 'Tensor' },
        { type: 'input_value', name: 'EPOCHS', check: 'Number', ...num(50) },
        { type: 'input_value', name: 'BATCH', check: 'Number', ...num(16) },
      ],
      ...stmt,
      colour: COLORS.training,
      tooltip:
        'Train the model for a number of epochs.\nLive loss is drawn in the Visuals tab; you can pause or stop at any epoch.',
      helpUrl: '',
    },
    {
      type: 'gradflow_last_report',
      message0: 'last training report',
      output: 'Report',
      colour: COLORS.training,
      tooltip: 'The report from the most recent "train" block.',
      helpUrl: '',
    },
    {
      type: 'gradflow_final_loss',
      message0: 'final loss',
      output: 'Number',
      colour: COLORS.training,
      tooltip: 'Training loss after the last epoch.',
      helpUrl: '',
    },
    {
      type: 'gradflow_final_acc',
      message0: 'final training accuracy',
      output: 'Number',
      colour: COLORS.training,
      tooltip: 'Training accuracy after the last epoch (classification only).',
      helpUrl: '',
    },
    {
      type: 'gradflow_losses',
      message0: 'loss history',
      output: null,
      colour: COLORS.training,
      tooltip: 'List of loss values, one per epoch.',
      helpUrl: '',
    },
    {
      type: 'gradflow_epochs',
      message0: 'epochs trained',
      output: 'Number',
      colour: COLORS.training,
      tooltip: 'Number of epochs the last training actually ran.',
      helpUrl: '',
    },
    {
      type: 'gradflow_plot',
      message0: 'plot loss curve',
      ...stmt,
      colour: COLORS.training,
      tooltip: 'Show the training loss curve of the last training.',
      helpUrl: '',
    },

    /* ---------------------------- Evaluation (cyan) -------------------------- */
    {
      type: 'gradflow_accuracy',
      message0: 'accuracy of %1 on inputs %2 labels %3',
      args0: [
        { type: 'input_value', name: 'MODEL', check: 'Model' },
        { type: 'input_value', name: 'X', check: 'Tensor' },
        { type: 'input_value', name: 'Y', check: 'Tensor' },
      ],
      output: 'Number',
      colour: COLORS.evaluate,
      tooltip: 'Fraction of correct predictions (0..1). For classification.',
      helpUrl: '',
    },
    {
      type: 'gradflow_loss',
      message0: 'loss of %1 on inputs %2 labels %3',
      args0: [
        { type: 'input_value', name: 'MODEL', check: 'Model' },
        { type: 'input_value', name: 'X', check: 'Tensor' },
        { type: 'input_value', name: 'Y', check: 'Tensor' },
      ],
      output: 'Number',
      colour: COLORS.evaluate,
      tooltip: 'Loss of the model on a dataset (matches the compile loss).',
      helpUrl: '',
    },
    {
      type: 'gradflow_confusion',
      message0: 'confusion matrix of %1 on inputs %2 labels %3',
      args0: [
        { type: 'input_value', name: 'MODEL', check: 'Model' },
        { type: 'input_value', name: 'X', check: 'Tensor' },
        { type: 'input_value', name: 'Y', check: 'Tensor' },
      ],
      output: null,
      colour: COLORS.evaluate,
      tooltip: 'Rows = true class, columns = predicted class. Drawn in Visuals.',
      helpUrl: '',
    },
    {
      type: 'gradflow_predict',
      message0: 'predict %1 on inputs %2',
      args0: [
        { type: 'input_value', name: 'MODEL', check: 'Model' },
        { type: 'input_value', name: 'X', check: 'Tensor' },
      ],
      output: 'Prediction',
      colour: COLORS.evaluate,
      tooltip: 'Class probabilities for a few samples, plotted as bars.',
      helpUrl: '',
    },
    {
      type: 'gradflow_show_probs',
      message0: 'show probabilities %1 on inputs %2',
      args0: [
        { type: 'input_value', name: 'MODEL', check: 'Model' },
        { type: 'input_value', name: 'X', check: 'Tensor' },
      ],
      ...stmt,
      colour: COLORS.evaluate,
      tooltip: 'Draw predicted class probabilities as bars in Visuals.',
      helpUrl: '',
    },
    {
      type: 'gradflow_clear_visuals',
      message0: 'clear visuals',
      ...stmt,
      colour: COLORS.evaluate,
      tooltip: 'Clear the Visuals panel.',
      helpUrl: '',
    },
  ];

  // Give Blockly's built-in list block a matching colour so nested lists look right.
  // Skip definitions that already exist (StrictMode double-mount, HMR reloads):
  // Blockly warns on every redefinition otherwise.
  Blockly.defineBlocksWithJsonArray(
    defs.filter((d) => d.type !== 'lists_create_with' && !Blockly.Blocks[String(d.type)]) as never,
  );
}

/* ------------------------------------------------------------------ */
/* Palette categories (used by the Blockly toolbox / flyout)           */
/* ------------------------------------------------------------------ */

export interface CategoryDef {
  id: string;
  label: string;
  hint: string;
  colour: string;
  blocks: string[];
}

export const CATEGORIES: CategoryDef[] = [
  { id: 'events', label: 'Events', hint: 'Start the program', colour: COLORS.events, blocks: ['gradflow_when_clicked'] },
  {
    id: 'values',
    label: 'Values',
    hint: 'Show, variables, shapes',
    colour: COLORS.output,
    blocks: ['gradflow_show', 'gradflow_set', 'gradflow_change', 'gradflow_shape', 'gradflow_list_item', 'gradflow_list_length'],
  },
  {
    id: 'control',
    label: 'Control',
    hint: 'Wait, if, repeat, stop',
    colour: COLORS.control,
    blocks: ['gradflow_wait', 'gradflow_if', 'gradflow_repeat', 'gradflow_stop'],
  },
  {
    id: 'operators',
    label: 'Operators',
    hint: 'Math, logic, text',
    colour: COLORS.operators,
    blocks: ['math_arithmetic', 'math_single', 'math_modulo', 'math_random_int', 'logic_compare', 'logic_operation', 'logic_negate', 'text_join'],
  },
  {
    id: 'data',
    label: 'Datasets',
    hint: 'Built-in data, split, features, labels',
    colour: COLORS.dataset,
    blocks: [
      'gradflow_dataset',
      'gradflow_shuffle',
      'gradflow_split',
      'gradflow_split_part',
      'gradflow_features',
      'gradflow_labels',
      'gradflow_classes',
    ],
  },
  {
    id: 'tensors',
    label: 'Tensors',
    hint: 'Build, normalise, slice',
    colour: COLORS.data,
    blocks: [
      'gradflow_tensor',
      'lists_create_with',
      'gradflow_normalise',
      'gradflow_slice',
      'gradflow_noise',
      'gradflow_tensor_rows',
      'gradflow_tensor_cols',
      'gradflow_list_item',
    ],
  },
  {
    id: 'layers',
    label: 'Model',
    hint: 'New model, Dense, Dropout, Flatten',
    colour: COLORS.model,
    blocks: ['gradflow_new_model', 'gradflow_dense', 'gradflow_dropout', 'gradflow_flatten', 'gradflow_add_layer'],
  },
  {
    id: 'training',
    label: 'Training',
    hint: 'Compile, train, loss history',
    colour: COLORS.training,
    blocks: [
      'gradflow_compile',
      'gradflow_train',
      'gradflow_plot',
      'gradflow_last_report',
      'gradflow_final_loss',
      'gradflow_final_acc',
      'gradflow_losses',
      'gradflow_epochs',
    ],
  },
  {
    id: 'evaluation',
    label: 'Evaluate',
    hint: 'Accuracy, loss, confusion, probabilities',
    colour: COLORS.evaluate,
    blocks: ['gradflow_accuracy', 'gradflow_loss', 'gradflow_confusion', 'gradflow_predict', 'gradflow_show_probs', 'gradflow_clear_visuals'],
  },
];
