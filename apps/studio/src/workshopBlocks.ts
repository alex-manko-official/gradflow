import * as Blockly from 'blockly';
import { spatialLabels, spatialDefaults, workshopDefaults } from '@gradflow/core';
import type { CategoryDef } from './blocks';

const socket=(name:string,check?:string)=>({type:'input_value',name,check});
const num=(name:string)=>socket(name,'Number');
const select=(values:string[],name='MODE')=>({type:'field_dropdown',name,options:values.map(s=>[s,s])});
const vocab=socket('VOCABULARY','Dictionary'), data=socket('DATA','Tensor');
const spatial=Object.entries(spatialDefaults).map(([type,defaults])=>{
  const keys=Object.keys(defaults),method=type==='resize2d'||type==='up2d';
  const message=[spatialLabels[type as keyof typeof spatialLabels],...keys.map((k,i)=>k.toLowerCase()+' %'+(i+1))];
  if(method)message.push('%'+(keys.length+1));
  return {type:'gradflow_'+type,colour:'#437795',message0:message.join(' '),output:'Layer',inputsInline:true,
    args0:[...keys.map(num),...(method?[select(['nearest','bilinear'],'METHOD')]:[])],
    tooltip:type==='learned_position'?'Learn a separate position vector for each step. Input [time, features].':
      'Input [height, width, channels]. Use nearest interpolation for class labels.'};
});
function reporter(type:string,message0:string,args0:object[],tooltip:string,output='Tensor'){
  return {type:'gradflow_'+type,colour:'#397D78',message0,args0,tooltip,output};
}
const defs=[
  reporter('shape_pairs','shape %1 count %2 size %3 seed %4',[select(['images','labels']),num('COUNT'),num('SIZE'),num('SEED')],
    'Use the same size and seed twice to create matching images and class masks.'),
  reporter('move_pixels','move %1 quarter turns %2 right %3 down %4',[data,num('TURNS'),num('DX'),num('DY')],
    'Apply the same clockwise turns and pixel shifts to images and masks. Empty pixels become zero.'),
  reporter('pixel_map','pixel %1 from %2 sample %3 reference %4',[select(['map','errors']),data,num('INDEX'),socket('LABELS','Tensor')],
    'Turn a batch of scores or masks into a heatmap. Reference labels are needed only for errors.'),
  reporter('text_dictionary','character dictionary from %1',[socket('TEXTS')],'Build a dictionary with padding, unknown, beginning and end IDs.','Dictionary'),
  reporter('language_batch','next character %1 from %2 dictionary %3 window %4',[select(['tokens','targets','mask']),socket('TEXTS'),vocab,num('LENGTH')],
    'Make aligned token windows. Targets are shifted by one. Padding uses −1 for ignored labels and 0 in the attention mask.'),
  reporter('decode_text','decode %1 sample %2 dictionary %3',[data,num('INDEX'),vocab],'Read characters until the end token.','String'),
  reporter('generate_text','generate with %1 dictionary %2 start %3 steps %4 temperature %5 top k %6 top p %7',
    [socket('MODEL','Model'),vocab,socket('PROMPT','String'),num('STEPS'),num('TEMPERATURE'),num('TOP_K'),num('TOP_P')],
    'Use 1 step for the next character, temperature 0 for greedy choice. Top k 0 and top p 1 keep the full distribution.','String'),
];
export const WORKSHOP_CATEGORIES:CategoryDef[]=[
  {id:'spatial',label:'Resize & convolution',hint:'Upsampling, padding and spatial layers',blocks:spatial.map(d=>d.type),colour:'#437795'},
  {id:'workshop',label:'Masks & generation',hint:'Segmentation and next-character modeling',blocks:defs.map(d=>d.type),colour:'#397D78'},
];
export function defineWorkshopBlocks(){
  Blockly.defineBlocksWithJsonArray([...defs,...spatial].filter(d=>!Blockly.Blocks[d.type]));
}
export function workshopShadow(type:string,name:string):Blockly.serialization.blocks.State|undefined{
  const k=type.slice(9);
  const v=(workshopDefaults[k]??spatialDefaults[k as keyof typeof spatialDefaults])?.[name];
  if(typeof v==='string')return {type:'text',fields:{TEXT:v}};
  if(typeof v==='number')return {type:'math_number',fields:{NUM:v}};
}
