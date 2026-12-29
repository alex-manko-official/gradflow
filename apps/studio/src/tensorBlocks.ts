import * as Blockly from 'blockly';
import type { CategoryDef } from './blocks';

const shapeColour = '#367E80';
const mathColour = '#487F6C';
const prefix = 'gradflow_tensor_';

type Arg = Record<string, unknown>;
const slot = (name: string, check: string | string[]) => ({ type: 'input_value', name, check });
const tensor = slot('TENSOR', ['Tensor', 'Node']);
const dataTensor = slot('TENSOR', 'Tensor');
const number = (name: string) => slot(name, 'Number');
const shape = slot('SHAPE', ['Array', 'Number', 'String', 'Shape']);
const axis = number('AXIS');
const allOrAxis = slot('AXIS', ['Number', 'String']);
const binary = [slot('A', ['Tensor', 'Node']), slot('B', ['Tensor', 'Node'])];
const operand = (name: string) => slot(name, ['Tensor', 'Number', 'Node']);
const axisTip = 'Axes and indices start at 0. Use −1 for the last position.';
const shapeTip = 'Enter dimensions such as 2, 3 or connect a list or shape block.';

function define(op: string, message0: string, args0: Arg[], tooltip: string, output: string | null = 'Tensor') {
  const graph = args0.some(arg => Array.isArray(arg.check) && arg.check.includes('Node'));
  const result = graph && output && output !== 'Array' ? [output, 'Node'] : output;
  const note = graph ? ' Graph nodes use sample axes without batch and keep scalar results as [1].' : '';
  return { type: prefix + op, message0, args0, tooltip: tooltip + note, output: result, inputsInline: true };
}

const shapes = [
  define('zeros', 'zeros %1', [shape], 'Fill a tensor with zeros. ' + shapeTip),
  define('ones', 'ones %1', [shape], 'Fill a tensor with ones. ' + shapeTip),
  define('random', 'random tensor %1', [shape], 'Uniform numbers from 0 up to but excluding 1. ' + shapeTip),
  define('arange', 'arange %1 to %2 step %3', [number('START'), number('END'), number('STEP')],
    'Create a vector. The end is excluded. Negative and fractional steps are allowed.'),
  define('dimensions', 'dimensions of %1 as list', [tensor], 'Return the sizes of all axes as a list of numbers.', 'Array'),
  define('reshape', 'reshape %1 to %2', [tensor, shape], 'Keep the same values. Use −1 to infer one size. ' + shapeTip),
  define('flatten', 'flatten tensor %1', [tensor], 'Read the values in row order as a single vector.'),
  define('transpose', 'transpose %1 axes %2 and %3', [tensor, axis, number('OTHER')], 'Swap any two axes. ' + axisTip),
  define('squeeze', 'squeeze %1 axis %2', [tensor, allOrAxis],
    'Remove size-one axes. Type all or a zero-based axis number. A single value becomes a number.', null),
  define('unsqueeze', 'unsqueeze %1 axis %2', [operand('TENSOR'), axis],
    'Insert a new size-one axis. Axis 0 prepends it, −1 appends it.'),
  define('get', 'value of %1 at %2', [tensor, slot('INDICES', ['Array', 'Number', 'String'])],
    'Enter coordinates such as 0, 1 or connect a list. ' + axisTip, 'Number'),
  define('select', 'select %1 axis %2 index %3', [tensor, axis, number('INDEX')],
    'Pick one row, column or element and remove that axis. ' + axisTip, null),
  define('slice', 'slice %1 axis %2 from %3 to %4 step %5', [tensor, axis, number('START'), number('END'), number('STEP')],
    'Keep positions from start up to but excluding end. Use a positive step, or step 1 on graph nodes. ' + axisTip),
  define('concat', 'concat %1 and %2 axis %3', [...binary, axis],
    'Join two tensors along an existing axis. All other sizes must match. ' + axisTip),
  define('stack', 'stack %1 and %2 axis %3', [...binary, axis],
    'Join two tensors of the same shape along a new axis. ' + axisTip),
  define('to_list', 'tensor %1 to list', [dataTensor], 'Turn a tensor into a nested list in row order.', 'Array'),
].map(def => ({ ...def, colour: shapeColour }));

function reduction(op: string, tip: string) {
  return define(op, op + ' of %1 axis %2', [op === 'std' || op === 'argmax' ? dataTensor : tensor, allOrAxis],
    tip + ' Type all for a single number, or enter a zero-based axis to reduce. Axis 0 combines rows.', null);
}

const math = [
  define('binary', 'elementwise %1 %2 %3', [
    operand('A'),
    { type: 'field_dropdown', name: 'OP', options: [['+', 'add'], ['−', 'sub'], ['×', 'mul'], ['÷', 'div'], ['^', 'pow']] },
    operand('B'),
  ], 'Combine tensors or scale by a number. Broadcasting aligns dimensions from the right and expands size-one axes. Powers require data tensors.', null),
  define('matmul', 'matmul %1 × %2', binary,
    'Multiply vectors or matrices. For [m, k] × [k, n] the result is [m, n]. Batch axes broadcast.', null),
  define('dot', 'dot %1 · %2', binary, 'Inner product of two vectors of equal length.', 'Number'),
  reduction('sum', 'Add the values.'),
  reduction('mean', 'Compute the arithmetic mean.'),
  reduction('min', 'Find the smallest value.'),
  reduction('max', 'Find the largest value.'),
  reduction('argmax', 'Find the first maximum. Indices start at 0. For all, count in row order.'),
  reduction('std', 'Population standard deviation, dividing by the full number of items.'),
].map(def => ({ ...def, colour: mathColour }));

export const TENSOR_CATEGORIES: CategoryDef[] = [
  {
    id: 'tensor-shapes', label: 'Shape & slice', colour: shapeColour,
    hint: 'Create, reshape, index and combine tensors', blocks: shapes.map(def => def.type),
  },
  {
    id: 'tensor-math', label: 'Tensor math', colour: mathColour,
    hint: 'Broadcasting, matrix products and reductions', blocks: math.map(def => def.type),
  },
];

export function defineTensorBlocks(): void {
  Blockly.defineBlocksWithJsonArray([...shapes, ...math].filter(d => !Blockly.Blocks[d.type]));
}

/** Small editable literals keep the flyout usable. Shape slots can also take list blocks. */
export function tensorShadow(type: string, name: string): Blockly.serialization.blocks.State | undefined {
  if (!type.startsWith(prefix)) return;
  const op = type.slice(prefix.length);
  const number = (NUM: number) => ({ type: 'math_number', fields: { NUM } });
  const text = (TEXT: string) => ({ type: 'text', fields: { TEXT } });
  switch (name) {
    case 'SHAPE': return text('2, 3');
    case 'INDICES': return text('0, 0');
    case 'AXIS':
      return op === 'squeeze' || ['sum', 'mean', 'min', 'max', 'std', 'argmax'].includes(op)
        ? text('all') : number(0);
    case 'START':
    case 'INDEX': return number(0);
    case 'OTHER':
    case 'STEP': return number(1);
    case 'END': return number(op === 'arange' ? 6 : 2);
    case 'B': return op === 'binary' ? number(2) : undefined;
  }
}
