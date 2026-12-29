import {dimensionModes, transforms, isTransformType} from '@eidovel/core';
import * as Blockly from 'blockly';
import type { CategoryDef } from './blocks';

const colour = '#566E9B';
const number = (name: string) => ({ type: 'input_value', name, check: 'Number' });
const shape = (name: string) => ({ type: 'input_value', name,
  check: name === 'SHAPE' ? ['String', 'Array', 'Number', 'Shape'] : ['String', 'Array'] });
const check = (name: string, checked = false) => ({ type: 'field_checkbox', name, checked });
const choice = (name: string, options: string[][]) => ({ type: 'field_dropdown', name, options });
const axis = ' Count axes from 0, excluding batch. −1 is the last axis.';

function layer(kind: string, message0: string, args0: object[], tooltip: string, inputsInline = true) {
  return { type: 'eidovel_op_' + kind, message0, args0, tooltip, colour, inputsInline, output: 'Layer' };
}

const defs = [
  { type:'eidovel_dimension',message0:'size %1 %2 %3 %4',args0:[
    {type:'field_input',name:'NAME',text:'width'},number('A'),choice('MODE',Object.entries(dimensionModes).map(([v,k])=>[k,v])),number('B')
  ],colour,output:'Number',inputsInline:true,tooltip:'Build a dependent size. Value and round use the first input. In Network, edit all linked constants by name.'},
  ...Object.entries(transforms).map(([id,schema])=>{
    const message:string[]=[schema.label];
    const args:object[]=[];
    for (const [k,v] of Object.entries(schema.fields)) {
      args.push(choice(k,v.map((item:string)=>[item,item])));
      message.push('%'+args.length);
    }
    for (const k of Object.keys(schema.inputs)) {
      args.push(number(k));
      message.push(k.toLowerCase()+' %'+args.length);
    }
    const help:Record<string,string>={
      op_axis:'Count sets the factor, copies, axes to merge or number of parts. Index selects the part, destination, slice or signed shift.',
      op_similarity:'Connect queries and keys as a pair. Scores are computed for every query and key.',
      op_pattern:'Connect the score matrix. Send this binary mask to Masked softmax together with the original scores.',
      op_drop_path:'Drop a whole branch, token, head or individual coefficients during training. Inference leaves values intact.',
      op_statistics:'Reduce one dimension and keep it at size 1 for broadcasting.',
    };
    return layer(id.slice(3),message.join(' '),args,(help[id]??schema.label+'.')+axis,args.length<4);
  }),
  layer('parameter', 'Parameter %1 shape %2 init %3 constant %4 seed %5 trainable %6', [
    { type: 'field_input', name: 'NAME', text: 'W' }, shape('SHAPE'),
    choice('INIT', [['Xavier', 'xavier'], ['He', 'he'], ['zeros', 'zeros'], ['ones', 'ones'],
      ['constant', 'constant'], ['uniform ±0.05', 'uniform'], ['normal σ 0.05', 'normal']]),
    number('VALUE'), number('SEED'), check('TRAINABLE', true),
  ], 'Apply to a node to share one weight tensor across samples. “in” is the input width. Example: “in, 8” for a matrix or “8” for a bias. Seed 0 picks a fresh seed. Constant is used only for constant initialization.', false),
  layer('matmul', 'MatMul', [],
    'Apply to a pair of nodes. Multiply matching inner dimensions, e.g. [steps, in] × [in, out] → [steps, out].'),
  layer('binary', 'Broadcast %1', [
    choice('OP', [['add', 'add'], ['subtract', 'subtract'], ['multiply', 'multiply'], ['divide', 'divide']]),
  ], 'Apply to a pair. Match dimensions from the right and repeat singleton dimensions, e.g. add a bias [width] to [steps, width].'),
  layer('scale', 'Scale by %1', [number('FACTOR')], 'Multiply every element by this number.'),
  layer('softmax', 'Softmax axis %1', [number('AXIS')], 'Normalize scores to probabilities along one axis.' + axis),
  layer('masked_softmax', 'Masked softmax causal %1', [check('CAUSAL')],
    'Apply to a pair of scores and a binary mask. Normalize visible keys on the last axis. Causal mode hides future keys. Fully masked rows give zeros.'),
  layer('reduce', 'Reduce %1 axis %2 keep axis %3', [
    choice('OP', [['mean', 'mean'], ['sum', 'sum'], ['min', 'min'], ['max', 'max']]), number('AXIS'), check('KEEP'),
  ], 'Reduce across one dimension. Keep axis replaces the dimension with size 1.' + axis),
  layer('permute', 'Permute axes %1', [shape('ORDER')],
    'Reorder sample axes. Use “1, 0” to transpose a matrix or “0, 2, 1” for a stack of matrices.'),
  layer('broadcast', 'Broadcast to shape %1', [shape('SHAPE')],
    'Repeat singleton dimensions to reach the given sample shape. “in” uses the input width.'),
  layer('expand', 'Expand axis %1', [number('AXIS')], 'Insert a dimension of size 1.' + axis),
  layer('squeeze', 'Squeeze axis %1', [number('AXIS')], 'Remove a dimension of size 1.' + axis),
  layer('slice', 'Slice axis %1 start %2 size %3', [number('AXIS'), number('START'), number('SIZE')],
    'Take consecutive values starting at a zero-based index. Negative starts count from the end.' + axis),
  layer('gather', 'Gather axis %1', [number('AXIS')],
    'Apply to a pair of data and a vector of zero-based indices per sample. Repeats are allowed.' + axis),
  layer('stack', 'Stack axis %1', [number('AXIS')], 'Join two identically shaped nodes along a new axis.' + axis),
  layer('where', 'Where', [],
    'Apply to a list of three nodes in order: mask, value when 1, value when 0. Compatible shapes broadcast.'),
  layer('stop', 'Stop gradient', [], 'Keep the forward value and block gradients through this branch during training.'),
];

export const MATH_LAYER_CATEGORY: CategoryDef = {
  id: 'graph-math', label: 'Graph math', colour,
  hint: 'Build trainable layers from parameters, matrix products and tensor operations',
  blocks: defs.map(b => b.type),
};

export function defineMathLayerBlocks(): void {
  Blockly.defineBlocksWithJsonArray(defs.filter(b => !Blockly.Blocks[b.type]));
}

export function mathLayerShadow(type: string, name: string): Blockly.serialization.blocks.State | undefined {
  if (!MATH_LAYER_CATEGORY.blocks.includes(type)) return;
  if (name === 'SHAPE' || name === 'ORDER') {
    const TEXT = name === 'ORDER' ? '1, 0' : type === 'eidovel_op_parameter' ? 'in, 8' : '2, in';
    return { type: 'text', fields: { TEXT } };
  }
  if(type==='eidovel_dimension')return {type:'math_number',fields:{NUM:1}};
  const id=type.slice('eidovel_'.length);
  if(isTransformType(id)){
    const values:Record<string,number>=transforms[id].inputs;
    if(Object.hasOwn(values,name)) return {type:'math_number',fields:{NUM:values[name]}};
  }
  const defaults: Record<string, number> = {
    VALUE: 0, SEED: 0, FACTOR: 0.5, START: 0, SIZE: 1,
    AXIS: type === 'eidovel_op_reduce' || type === 'eidovel_op_softmax' ? -1 : 0,
  };
  if (Object.hasOwn(defaults, name)) return { type: 'math_number', fields: { NUM: defaults[name] } };
}
