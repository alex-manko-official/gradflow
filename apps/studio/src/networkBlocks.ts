import * as Blockly from 'blockly';
import { ACTIVATIONS, LOSSES, OPTIMIZERS } from '@gradflow/core';
import type { CategoryDef } from './blocks';
import { COLORS } from './theme';

const activationColour = '#7A539A';
const optimizerColour = '#9D527E';
const lossColour = '#AA4A5D';

const activationTips: Record<keyof typeof ACTIVATIONS, string> = {
  relu: 'Keeps positive inputs and replaces negative values with zero.',
  leaky_relu: 'Keeps a small slope of 0.01 for negative values.',
  sigmoid: 'Maps each input to a number between 0 and 1. Optional after Dense(1) for BCE.',
  tanh: 'Maps each input to a number between −1 and 1.',
  softmax: 'Converts scores to probabilities that sum to 1. Optional before CrossEntropy.',
  gelu: 'Smoothly scales each value by the normal cumulative distribution.',
  elu: 'Keeps positive values and smoothly approaches −1 for negative inputs.',
};
const lossTips: Record<keyof typeof LOSSES, string> = {
  crossentropy: 'Classification. End with one Dense unit per class. Softmax is optional.',
  bce: 'Binary classification. Use labels 0 and 1 and one output unit. Sigmoid is optional.',
  mse: 'Mean squared error for numeric predictions. Use one output unit.',
  mae: 'Mean absolute error for numeric predictions. Use one output unit.',
  huber: 'Quadratic near zero, linear for larger errors. Uses a threshold of 1.',
};
const optimizerTips: Record<keyof typeof OPTIMIZERS, string> = {
  adam: 'Adapts step sizes from the first and second moments of the gradients.',
  adamw: 'Adam with decoupled weight decay. The default is 0.01. Override it in Loss & gradients.',
  sgd: 'Stochastic gradient descent with a fixed learning rate.',
  rmsprop: 'Scales each update using a running average of squared gradients.',
};

const keys = <T extends object>(obj: T) => Object.keys(obj) as (keyof T)[];
const input = (name: string, check?: string | string[]) => ({ type: 'input_value', name, check });

/** Named inputs preserve the upper connections when the layer count changes. */
function defineSequential(): void {
  if (Blockly.Blocks.gradflow_sequential) return;
  Blockly.Blocks.gradflow_sequential = {
    init(this: Blockly.Block) {
      let size = 0;
      const resize = (count: number) => {
        while (size > count) this.removeInput('LAYER' + --size);
        while (size < count) {
          this.appendValueInput('LAYER' + size).setCheck('Layer').appendField(String(++size));
        }
      };
      const count = new Blockly.FieldNumber(3, 0, 64, 1);
      this.appendDummyInput().appendField('Sequential').appendField(count, 'COUNT').appendField('layers');
      this.setInputsInline(false);
      this.setOutput(true, 'Model');
      this.setColour(COLORS.model);
      this.setTooltip('Change the number of slots. Connect layers from top to bottom, then store the model in a variable.');
      count.setValidator(n => { resize(Number(n)); return n; });
      resize(3);
      this.saveExtraState = () => ({ count: size });
      this.loadExtraState = state => count.setValue(state.count ?? 3);
    },
  };
}

export function defineNetworkBlocks(): void {
  defineSequential();
  const defs = [
    {
      type: 'gradflow_linear', message0: 'Dense %1 units', args0: [input('UNITS', 'Number')],
      output: 'Layer', colour: COLORS.layer,
      tooltip: 'A linear layer with bias. Add an activation block separately. The output size stays exactly as specified.',
    },
    {
      type: 'gradflow_batchnorm', message0: 'BatchNorm', output: 'Layer', colour: COLORS.layer,
      tooltip: 'Normalize features over a training batch. Use a batch size of at least two.',
    },
    {
      type: 'gradflow_reshape', message0: 'Reshape %1', args0: [input('SHAPE')],
      output: 'Layer', colour: COLORS.layer, tooltip: 'Set the shape of one sample. Connect a list of dimensions such as [2, 2].',
    },
    ...keys(ACTIVATIONS).map(key => ({
      type: 'gradflow_' + key, message0: ACTIVATIONS[key], output: 'Layer',
      colour: activationColour, tooltip: activationTips[key],
    })),
    ...keys(OPTIMIZERS).map(key => ({
      type: 'gradflow_optimizer_' + key, message0: OPTIMIZERS[key] + ' lr %1',
      args0: [input('LR', 'Number')], output: 'Optimizer', colour: optimizerColour,
      tooltip: optimizerTips[key],
    })),
    ...keys(LOSSES).map(key => ({
      type: 'gradflow_loss_' + key, message0: LOSSES[key], output: 'Loss',
      colour: lossColour, tooltip: lossTips[key],
    })),
    {
      type: 'gradflow_compile_network', message0: 'compile %1 optimizer %2 loss %3',
      args0: [input('MODEL', 'Model'), input('OPTIMIZER', 'Optimizer'), input('LOSS', ['Loss', 'Array'])],
      previousStatement: null, nextStatement: null, colour: COLORS.model, inputsInline: false,
      tooltip: 'Choose an optimizer and a loss function before training the model.',
    },
  ];
  Blockly.defineBlocksWithJsonArray(defs.filter(d => !Blockly.Blocks[d.type]));
}

export const NETWORK_CATEGORIES: CategoryDef[] = [
  {
    id: 'model', label: 'Model', hint: 'Build a network in order', colour: COLORS.model,
    blocks: ['gradflow_sequential', 'gradflow_new_model', 'gradflow_add_layer'],
  },
  {
    id: 'layers', label: 'Layers', hint: 'Dense, BatchNorm, Dropout and shapes', colour: COLORS.layer,
    blocks: ['gradflow_linear', 'gradflow_batchnorm', 'gradflow_dropout', 'gradflow_flatten', 'gradflow_reshape'],
  },
  {
    id: 'activations', label: 'Activations', hint: 'Nonlinear layers and probabilities', colour: activationColour,
    blocks: keys(ACTIVATIONS).map(key => 'gradflow_' + key),
  },
  {
    id: 'optimizers', label: 'Optimizers', hint: 'Update the network parameters', colour: optimizerColour,
    blocks: keys(OPTIMIZERS).map(key => 'gradflow_optimizer_' + key),
  },
  {
    id: 'losses', label: 'Losses', hint: 'Classification and regression objectives', colour: lossColour,
    blocks: keys(LOSSES).map(key => 'gradflow_loss_' + key),
  },
];
