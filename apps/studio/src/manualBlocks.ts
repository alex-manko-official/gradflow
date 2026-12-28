import * as Blockly from 'blockly';
import type { CategoryDef } from './blocks';

const formula = '#78518f', step = '#426e85';
const input = (name: string, check?: string | string[]) => ({ type: 'input_value', name, ...(check && { check }) });
const number = (name: string) => input(name, 'Number');
const term = (name: string) => input(name, ['Formula', 'Number']);
const choice = (name: string, options: string[][]) => ({ type: 'field_dropdown', name, options });
const model = input('MODEL', 'Model');
const index = number('INDEX');
const body = term('FORMULA');
const data = (name: string) => input(name, ['Tensor', 'Array']);
const block = (name: string, message0: string, args0: object[], tooltip: string, output?: string | null, inputsInline = true) => ({
  type: 'gradflow_' + name, message0, args0, tooltip, inputsInline,
  ...(output === undefined ? { previousStatement: null, nextStatement: null } : { output }),
});

const expressions = [
  block('formula_arg', 'argument %1', [choice('ARG', [
    ['x', 'x'], ['prediction', 'pred'], ['target', 'target'], ['weight', 'weight'], ['gradient', 'grad'],
    ['learning rate', 'lr'], ['state', 'state'], ['step number', 'step'],
  ])], 'Use x in activations, prediction and target in a loss, or optimizer arguments in an update.', 'Formula'),
  block('formula_binary', '%1 %2 %3', [term('A'), choice('OP', [
    ['×', 'mul'], ['+', 'add'], ['−', 'sub'], ['÷', 'div'], ['minimum', 'min'], ['maximum', 'max'],
  ]), term('B')], 'Combine formula arguments or numbers element by element.', 'Formula'),
  block('formula_unary', '%1 of %2', [choice('OP', ['square','sqrt','neg','abs','exp','log','tanh','sigmoid','relu','softplus','sin','cos']
    .map(name => [name, name])), term('A')], 'Apply a differentiable function to a formula.', 'Formula'),
  block('formula_at', '%1 of %2 at x %3', [choice('MODE', [['value','value'],['derivative','grad']]), body, input('X', ['Number','Tensor'])],
    'Evaluate a formula or its derivative at a single x or a batch of values.', null),
  block('formula_activation', 'activation f(x) %1', [body], 'Use x for each value. Include weight to add one trainable coefficient per channel, initially 1.', 'Layer'),
  block('loss_custom', 'loss · mean of %1', [body], 'For numeric targets. Use both prediction and target in your formula.', 'Loss'),
].map(def => ({ ...def, colour: formula }));
const steps = [
  block('backward', 'compute gradients of %1 inputs %2 targets %3', [model, data('X'), data('Y')],
    'Run one forward and backward pass. Starts a fresh gradient snapshot and leaves the trainable weights unchanged.', undefined, false),
  block('batch_loss', 'last batch loss of %1', [model], 'The loss measured by the last compute gradients block, before the step.', 'Number'),
  block('parameter_count', 'parameter tensors in %1', [model], 'Count trainable tensors. A shared parameter is counted once.', 'Number'),
  block('parameter', '%1 of parameter %2 in %3', [
    choice('KEY', [['value','value'],['gradient','gradient'],['custom state','state'],['name','name']]), index, model,
  ], 'Parameters start at 1. Read a gradient between compute gradients and step.', null),
  block('set_parameter', 'set parameter %1 in %2 to %3', [index, model, input('VALUE','Tensor')],
    'Replace a parameter with a same-shaped tensor. Clears pending gradients and custom state.'),
  block('optimizer_step', 'optimizer step on %1', [model], 'Apply the compiled optimizer once and consume the current gradients.'),
  block('formula_step', 'custom step on %1 learning rate %2 next state %3 next weight %4',
    [model, number('LR'), term('STATE'), term('UPDATE')],
    'For every parameter, compute state first, then weight using that new state. State starts at zero. Step number starts at 1.', undefined, false),
  block('zero_grad', 'clear gradients of %1', [model], 'Discard gradients without changing the model or the custom state.'),
].map(def => ({ ...def, colour: step }));

export const MANUAL_CATEGORIES: CategoryDef[] = [
  { id: 'formulas', label: 'Formulas', colour: formula, hint: 'Differentiable expressions, activations and losses', blocks: expressions.map(b => b.type) },
  { id: 'manual-training', label: 'Manual training', colour: step, hint: 'Parameters, gradients and optimizer steps', blocks: steps.map(b => b.type) },
];
export function defineManualBlocks() {
  Blockly.defineBlocksWithJsonArray([...expressions, ...steps].filter(b => !Blockly.Blocks[b.type]));
}
type State = Blockly.serialization.blocks.State;
export function manualShadow(type: string, name: string): State | undefined {
  const arg = (ARG: string): State => ({ type: 'gradflow_formula_arg', fields: { ARG } });
  const num = (NUM: number): State => ({ type: 'math_number', fields: { NUM } });
  const op = (OP: string, left: State, right?: State): State => ({
    type: 'gradflow_formula_' + (right ? 'binary' : 'unary'), fields: { OP },
    inputs: { A: { shadow: left }, ...(right && { B: { shadow: right } }) },
  });
  switch (name) {
    case 'FORMULA': return type === 'gradflow_loss_custom'
      ? op('square',op('sub',arg('pred'),arg('target'))) : op('mul',arg('x'),op('sigmoid',arg('x')));
    case 'A': return arg('x');
    case 'B': case 'INDEX': return num(1);
    case 'X': if (type === 'gradflow_formula_at') return num(1); break;
    case 'STATE': return arg('grad');
    case 'UPDATE': return op('sub',arg('weight'),op('mul',arg('lr'),arg('state')));
    case 'LR': return num(0.01);
  }
}
