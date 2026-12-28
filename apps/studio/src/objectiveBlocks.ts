import * as Blockly from 'blockly';
import type { CategoryDef } from './blocks';

const colour = '#A7476D';
const socket = (name: string, check = 'Number') => ({ type: 'input_value', name, check });
const option = (type: string, message0: string, args: string[], tooltip: string) => ({
  type: 'gradflow_fit_' + type, colour, message0, args0: [socket('MODEL', 'Model'), ...args.map(name => socket(name))],
  previousStatement: null, nextStatement: null, tooltip,
});

const definitions = [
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
  if (Object.hasOwn(defaults, name)) return { type: 'math_number', fields: { NUM: defaults[name] } };
}
