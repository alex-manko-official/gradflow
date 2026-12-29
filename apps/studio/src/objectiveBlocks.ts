import * as Blockly from 'blockly';
import type { CategoryDef } from './blocks';

const colour = '#A7476D';
const socket = (name: string, check = 'Number') => ({ type: 'input_value', name, check });
const option = (type: string, message0: string, args: string[], tooltip: string) => ({
  type: 'gradflow_fit_' + type, colour, message0, args0: [socket('MODEL', 'Model'), ...args.map(name => socket(name))],
  previousStatement: null, nextStatement: null, tooltip,
});

const ramp = (stage: boolean) => ({
  type: 'field_dropdown', name: 'MODE', options: stage
    ? [['cosine','cosine'], ['linear','linear'], ['constant','constant'], ['exponential','exponential']]
    : [['linear','linear'], ['cosine','cosine']],
});

const definitions = [
  {
    type: 'gradflow_mask_numeric', colour, message0: 'numeric targets %1 with mask %2',
    args0: [socket('TARGETS', 'Tensor'), socket('MASK', 'Tensor')], output: 'Tensor',
    tooltip: 'MSE or MAE over selected values. Use 1 to count, 0 to ignore. A [batch, patches] mask covers all features of each patch.',
  },
  option('smoothing', 'for %1 smooth labels by %2', ['AMOUNT'],
    'Use a fraction in [0, 1) to blend classification targets with a uniform distribution. Masked labels stay ignored.'),
  option('decay', 'for %1 weight decay %2', ['DECAY'],
    'Decoupled decay for all trainable parameters. AdamW defaults to 0.01, other optimizers to 0.'),
  option('group_decay', 'for %1 layers %2 to %3 weight decay %4', ['FIRST', 'LAST', 'DECAY'],
    'Override decay on a range of layers, starting at 1. Shared parameters have a single setting.'),
  {
    ...option('warmup', 'for %1 warm up %2 over %3 epochs', [],
      'Ramp up to the compile rate before the main schedule or stages.'),
    args0: [socket('MODEL', 'Model'), ramp(false), socket('EPOCHS')],
  },
  option('onecycle', 'for %1 OneCycle over %2 epochs peak at %3 %%', ['PERIOD', 'PERCENT'],
    'Single cosine rise and decay. The compile rate is the peak. Set a duration of at least 3 epochs and a peak between 0 and 100 percent.'),
  {
    ...option('stage', 'for %1 append %2 stage for %3 epochs ending at %4 × base rate', [],
      'Stack stages in order after warmup. Each factor is relative to the compile rate. The last rate is held if training continues.'),
    args0: [socket('MODEL', 'Model'), ramp(true), socket('EPOCHS'), socket('FACTOR')],
  },
  option('weight', 'for %1 multiply loss of output %2 by %3', ['INDEX', 'WEIGHT'],
    'Use after compile. The total loss is the sum of weighted output losses. Use 0 to disable an output.'),
  {
    type: 'gradflow_mask_targets', colour, message0: 'targets %1 with mask %2',
    args0: [socket('TARGETS', 'Tensor'), socket('MASK', 'Tensor')], output: 'Tensor',
    tooltip: 'Use matching shapes. Keep class IDs where the mask is 1. Ignore positions marked 0 in classification loss and accuracy.',
  },
  option('gradient', 'for %1 clip gradient norm to %2 accumulate %3 batches', ['CLIP', 'ACCUMULATE'],
    'Average over a group of batches before each optimizer step. Set the global norm limit to 0 to turn off clipping.'),
  option('group', 'for %1 layers %2 to %3 multiply learning rate by %4', ['FIRST', 'LAST', 'SCALE'],
    'Layer numbers start at 1. Shared parameters have one rate. Use 0 to freeze the group.'),
];

export const OBJECTIVE_CATEGORY: CategoryDef = {
  id: 'objectives', label: 'Loss & gradients', colour, hint: 'Output weights, target masks and optimizer controls',
  blocks: definitions.map(d => d.type),
};

export function defineObjectiveBlocks() {
  Blockly.defineBlocksWithJsonArray(definitions.filter(d => !Blockly.Blocks[d.type]));
}

export function objectiveShadow(type: string, name: string): Blockly.serialization.blocks.State | undefined {
  if (!OBJECTIVE_CATEGORY.blocks.includes(type)) return;
  const defaults: Record<string, number> = { INDEX: 1, WEIGHT: 1, CLIP: 1, ACCUMULATE: 1, FIRST: 1, LAST: 1, SCALE: 0.1 };
  Object.assign(defaults, { AMOUNT: 0.05, DECAY: type.endsWith('_group_decay') ? 0 : 0.01,
    EPOCHS: type.endsWith('_stage') ? 5 : 3, PERIOD: 20, PERCENT: 30, FACTOR: 0.1 });
  if (Object.hasOwn(defaults, name)) return { type: 'math_number', fields: { NUM: defaults[name] } };
}
