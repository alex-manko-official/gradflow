import * as Blockly from 'blockly';
import type { CategoryDef } from './blocks';

const graph = '#715591', train = '#A7476D', inspect = '#397490';
const input = (name: string, check?: string | string[]) => ({ type: 'input_value', name, check });
const dropdown = (name: string, options: string[][]) => ({ type: 'field_dropdown', name, options });
const model = input('MODEL', 'Model');
const num = (key: string) => input(key, 'Number');
const link = (key: string) => input(key, 'Node');
const batch = (key: string) => input(key, ['Tensor', 'Array']);
const monitorOptions = [['validation loss', 'val_loss'], ['validation accuracy', 'val_acc'], ['training loss', 'loss'], ['training accuracy', 'acc']];
const monitor = dropdown('MONITOR', monitorOptions);
const report = input('REPORT', 'Report');
const metric = dropdown('METRIC', [...monitorOptions.slice(2), ...monitorOptions.slice(0, 2), ['learning rate', 'lr']]);
const layer = input('LAYER', 'Layer');
type Arg = Record<string, unknown>;
const def = (type: string, message0: string, args0: Arg[], tooltip: string, output: string | null | false, colour: string) => ({
  type: 'gradflow_' + type, message0, args0, tooltip, colour,
  ...(output === false ? { previousStatement: null, nextStatement: null } : { output }),
});
const branch = (type: string, message: string, args: Arg[], tip: string, output = 'Node') =>
  def('graph_' + type, message, args, tip, output, graph);
const plan = (type: string, message: string, args: Arg[], tip: string) =>
  def('fit_' + type, message, args, tip, false, train);
const graphDefs = [
  def('auto_shape', 'Auto · sample shape of %1', [input('DATA', ['Dataset', 'Tensor', 'Node'])],
    'Use a dataset, tensor or connection. The batch axis is omitted.', 'Array', graph),
  def('auto_size', 'Auto · %1 from %2', [dropdown('MODE', [
    ['output units', 'output'], ['classes', 'classes'], ['binary output', 'binary'], ['regression output', 'regression'],
    ['feature width', 'features'], ['half width', 'half'], ['double width', 'double'], ['hidden width', 'hidden'], ['attention heads', 'heads'], ['vocabulary size', 'vocab'],
  ]), input('DATA', ['Dataset', 'Tensor', 'Node', 'Dictionary'])],
    'Output units uses the class count of a dataset or the width of numeric targets. Choose classes for integer IDs. Hidden width suggests 8–256 units. Attention heads divide the feature width.', 'Number', graph),
  branch('input', 'Input · sample shape %1', [input('SHAPE', ['Array','Shape','String','Number'])],
    'Enter the shape of one sample, e.g. 4 or 28, 28, 1. Save this input in a variable to reuse it.'),
  branch('apply', 'apply %1 to %2', [layer, input('SOURCE', ['Node','Array'])],
    'Apply a layer to an input or a previous layer. Save the result to branch from it.'),
  branch('merge', '%1 branches %2 and %3', [dropdown('OP', [['add','add'],['subtract','subtract'],['multiply','multiply'],['average','average']]), link('A'), link('B')],
    'Combine two branches of equal shape. For a residual connection, add a layer’s output to its original input.'),
  branch('concat', 'concat branches %1 and %2 axis %3', [link('A'), link('B'), num('AXIS')],
    'Join branches along a sample axis. Use −1 for the last axis. All other sizes must match.'),
  branch('attention', 'apply %1 query %2 key %3 value %4', [layer, link('Q'), link('K'), link('V')],
    'Use an Attention or MultiHeadAttention layer on three connections. Keys and values use the same sequence length.'),
  branch('pair', 'pair %1 and %2', [input('A'), input('B')],
    'Pass two inputs, outputs, losses or tensors in order. For more than two, use a list.', 'Array'),
  branch('model', 'Model from inputs %1 to outputs %2', [input('INPUTS', ['Node','Array']),input('OUTPUTS', ['Node','Array'])],
    'Connect your original inputs and the last layer of each branch. Compile this model as usual.', 'Model'),
];
const controlDefs = [
  plan('validation', 'reserve %1 %% for validation of %2', [num('PERCENT'), model], 'Set aside a random fraction of the training rows before fitting.'),
  plan('holdout', 'validate %1 on inputs %2 targets %3', [model, batch('X'), batch('Y')], 'Use separate validation tensors during training. Keep the test data for the final evaluation.'),
  plan('stopping', 'early stopping for %1 monitor %2 patience %3 epochs minimum change %4 restore best %5',
    [model, monitor, num('PATIENCE'), num('DELTA'), { type: 'field_checkbox', name: 'RESTORE', checked: true }],
    'Stop after several epochs without improvement. Lower loss and higher accuracy count as improvements.'),
  plan('checkpoint', 'save best %1 by %2 to %3', [model, monitor, input('FILE', 'String')],
    'Update this model in Files when the selected metric improves. Download it before reloading the tab.'),
  plan('step', 'StepLR for %1 every %2 epochs multiply rate by %3', [model, num('PERIOD'), num('FACTOR')], 'Multiply the learning rate after each interval.'),
  plan('exponential', 'ExponentialLR for %1 multiply by %2 each epoch', [model, num('FACTOR')], 'Reduce the learning rate by the same factor every epoch.'),
  plan('plateau', 'ReduceLROnPlateau for %1 monitor %2 patience %3 epochs factor %4 minimum rate %5',
    [model, monitor, num('PERIOD'), num('FACTOR'), num('MINIMUM')], 'Lower the rate when the selected metric stops improving.'),
  plan('cosine', 'CosineAnnealingLR for %1 over %2 epochs minimum rate %3', [model, num('PERIOD'), num('MINIMUM')], 'Follow a cosine curve from the initial learning rate to the minimum.'),
  plan('reset', 'reset training options of %1', [model], 'Clear validation, early stopping, checkpoint and learning rate settings.'),
  def('metric_history', 'history of %1 from %2', [metric, report], 'Values by epoch. Leave the report empty to use the latest training run.', 'Array', train),
  def('final_metric', 'last %1 from %2', [metric, report], 'Last recorded value. An empty report slot uses the latest run.', 'Number', train),
  def('best_epoch', 'best epoch of %1', [report], 'Epoch with the best monitored value. The default metric is validation loss, or loss without validation.', 'Number', train),
];
const inspectDefs = [
  def('layer_values', '%1 of layer %2 in %3', [dropdown('KEY', [
    ['weights', 'weights'], ['bias', 'bias'], ['recurrent weights','recurrent_kernel'], ['scale γ','gamma'], ['offset β','beta'],
    ['moving mean','moving_mean'], ['moving variance','moving_variance'],
  ]), num('INDEX'), model], 'Layer numbers start at 1. Combine with a histogram, heatmap or tensor slice.', 'Tensor', inspect),
  def('layer_activation', 'output of layer %1 in %2 on %3', [num('INDEX'), model, batch('X')],
    'Run inference to inspect an intermediate output or activation. The first layer is 1.', 'Tensor', inspect),
  def('predict_head', 'predict output %1 of %2 on %3', [num('INDEX'), model, batch('X')],
    'Get a tensor from an output branch. Outputs start at 1. Classification returns class probabilities.', 'Tensor', inspect),
  def('accuracy_head', 'accuracy of output %1 in %2 on %3 labels %4', [num('INDEX'), model, batch('X'), input('Y', 'Tensor')],
    'Choose a classification output starting at 1. Use the labels for this output only.', 'Number', inspect),
  def('confusion_head', 'confusion matrix of output %1 in %2 on %3 labels %4', [num('INDEX'), model, batch('X'), input('Y', 'Tensor')],
    'Compare predicted and true classes for one output. The first output is 1.', null, inspect),
];
const split = def('three_way', 'split %1 validation %2 %% test %3 %%', [input('DATASET','Dataset'),num('VALIDATION'),num('TEST')],
  'The remaining rows train the model. Select the train, validation or test part from a saved split.', 'Split', '#416D96');
const group = (id: string, label: string, hint: string, colour: string, defs: typeof graphDefs): CategoryDef =>
  ({ id, label, hint, colour, blocks: defs.map(d => d.type) });
export const GRAPH_CATEGORY = group('graph','Functional model','Inputs, branches, residual connections and outputs',graph,graphDefs);
export const FIT_CATEGORY = group('fit','Training controls','Validation, callbacks and learning rate schedules',train,controlDefs);
export const INSPECT_CATEGORY = group('inspect','Inside the network','Explore weights, features and outputs',inspect,inspectDefs);
const all = [split, ...graphDefs, ...controlDefs, ...inspectDefs];
export function defineComposerBlocks() {
  Blockly.defineBlocksWithJsonArray(all.filter(d => !Blockly.Blocks[d.type]));
}

export function composerShadow(type: string, name: string): Blockly.serialization.blocks.State | undefined {
  if (name === 'LAYER') return type.endsWith('_attention') ? { type: 'gradflow_attention' } :
    { type: 'gradflow_linear', inputs: { UNITS: { shadow: { type: 'math_number', fields: { NUM: 8 } } } } };
  if (name === 'SHAPE' || name === 'FILE') return { type: 'text', fields: { TEXT: name === 'SHAPE' ? '4' : 'best_model' } };
  const defaults: Record<string, number> = {
    VALIDATION: 15, TEST: 15, AXIS: -1, INDEX: 1, PERCENT: 20, PATIENCE: 10, DELTA: 0.001,
    MINIMUM: 0.0001, PERIOD: type.endsWith('_cosine') ? 50 : 5, FACTOR: type.endsWith('_exponential') ? 0.95 : 0.5,
  };
  if (name in defaults) return { type: 'math_number', fields: { NUM: defaults[name] } };
}
