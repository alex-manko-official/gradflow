import * as Blockly from 'blockly';
import { spatialLabels, spatialDefaults, spatialFieldOptions, workshopDefaults, visionLabels, tokenLabels } from '@eidovel/core';
import type { CategoryDef } from './blocks';

const socket=(name:string,check?:string)=>({type:'input_value',name,check});
const num=(name:string)=>socket(name,'Number');
const select=(values:string[],name='MODE')=>({type:'field_dropdown',name,options:values.map(s=>[s,s])});
const vocab=socket('VOCABULARY','Dictionary'), data=socket('DATA','Tensor');
const names:Record<string,string>={PH:'patch h',PW:'patch w',SY:'step y',SX:'step x',COLS:'columns',
  PREFIX:'prefix',DY:'down',DX:'right',INDEX:'at',COUNT:'count'};
const descriptions:Record<string,string>={
  patchify:'Split [height, width, channels] into tokens. Step 0 uses the patch size. Use a smaller step for overlap. Pad or crop the right and bottom edges.',
  unpatchify:'Fold tokens back to an image. Use the original dimensions, step, edge and order. Average or sum overlapping pixels.',
  grid_to_tokens:'Turn each location of a feature grid into one token, row by row.',
  tokens_to_grid:'Rebuild a rectangular grid from [tokens, features]. Remove CLS before converting.',
  window_partition:'Group non-overlapping windows as [windows, pixels, channels]. Both sides must tile exactly.',
  window_reverse:'Restore the original feature grid after processing windows.',
  shift_windows:'Shift cyclically. Use negative values to move up or left.',
  window_attention:'Multi-head attention within each window. Shifted windows mask wrapping edges. Use shift 0 for regular windows.',
  patch_merge:'Pack the pixels of each patch into channels. Follow with Dense to reduce the channel count.',
  patch_expand:'Move channels back into spatial positions. The channel count must be divisible by the patch area.',
  cls_token:'Prepend one trainable vector shared by the batch. Select token 0 after the encoder for classification.',
  learnable_tokens:'Insert trainable vectors. Use 0 to prepend, −1 to append or a token index to insert.',
  select_token:'Select a token from [tokens, features]. Use 0 for the first or −1 for the last.',
  remove_tokens:'Cut a consecutive range of tokens starting at a zero-based index.',
  pool_tokens:'Summarize [tokens, features] as one vector. Attention learns one pooling query.',
  visible_tokens:'Pass this many randomly chosen tokens to the encoder in shuffled order. Use the same seed in Restore with mask tokens.',
  restore_tokens:'Fill hidden positions with a shared learnable vector. Match the original length and the seed used to choose visible tokens.',
  mask_tokens:'Replace hidden tokens with zeros in place. Keep a fixed number of original tokens using a repeatable seed.',
  shuffle_tokens:'Apply one fixed random permutation along the token axis.',
  restore_order:'Undo Shuffle tokens with the same seed.',
  learned_position:'Learn a separate position vector for each step. Input [time, features].',
  learned_position_2d:'Learn one vector per grid location and per prefix token. Transfer positions between resolutions in Weights.',
  sinusoidal_2d:'Encode rows and columns as sine and cosine pairs. Prefix tokens stay unchanged.',
  rope:'Rotate each feature pair according to its sequence position. Apply separately to queries and keys.',
  rope_2d:'Rotate pairs in two feature groups by row and column. Prefix tokens stay unchanged.',
  relative_bias:'Add learnable offsets to [heads, queries, keys] or unheaded attention scores. Insert before Softmax.',
};
const spatial=Object.entries(spatialDefaults).map(([key,defaults])=>{
  const type=key as keyof typeof spatialLabels;
  const keys=Object.keys(defaults),options=Object.entries(spatialFieldOptions[type]??{});
  const message=[spatialLabels[type],...keys.map((k,i)=>(names[k]??k.toLowerCase())+' %'+(i+1))];
  options.forEach(([k],i)=>message.push(k.toLowerCase()+' %'+(keys.length+i+1)));
  return {type:'eidovel_'+type,colour:Object.hasOwn(tokenLabels,type)?'#397D78':'#437795',message0:message.join(' '),
    output:'Layer',inputsInline:keys.length+options.length<=5,
    args0:[...keys.map(num),...options.map(([name,values])=>select(values,name))],
    tooltip:descriptions[type]??'Input [height, width, channels]. Use nearest interpolation for class labels.'};
});
function reporter(type:string,message0:string,args0:object[],tooltip:string,output='Tensor'){
  return {type:'eidovel_'+type,colour:'#397D78',message0,args0,tooltip,output};
}
const defs=[
  reporter('patch_mask','patch %1 tokens %2 batch %3 keep %4 seed %5',
    [select(['visible','hidden','mask','shuffle','restore']),num('COUNT'),num('BATCH'),num('KEEP'),num('SEED')],
    'Generate different permutations for each sample. Reuse the same settings for visible IDs, restore IDs and the loss mask. A 1 marks a hidden patch.'),
  reporter('image_patches','split images %1 patch h %2 w %3',[data,num('PH'),num('PW')],
    'Split an image batch into non-overlapping patches, row by row. For trainable graphs use Patchify.'),
  reporter('image_unpatches','fold patches %1 patch h %2 w %3 image height %4 width %5',
    [data,num('PH'),num('PW'),num('HEIGHT'),num('WIDTH')],'Reassemble a batch of patch vectors into images.'),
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
const layerIds=(labels:Record<string,string>)=>Object.keys(labels).map(key=>'eidovel_'+key);
export const WORKSHOP_CATEGORIES:CategoryDef[]=[
  {id:'vision',label:'Patches & windows',hint:'Image tokens, patch merging and local attention',blocks:layerIds(visionLabels),colour:'#437795'},
  {id:'tokens',label:'Tokens & positions',hint:'CLS, masks, pooling, rotary embeddings and 2D positions',blocks:layerIds(tokenLabels),colour:'#397D78'},
  {id:'spatial',label:'Resize & convolution',hint:'Upsampling, padding and spatial layers',blocks:spatial.map(d=>d.type).filter(k=>!Object.hasOwn(visionLabels,k.slice('eidovel_'.length))&&!Object.hasOwn(tokenLabels,k.slice('eidovel_'.length))),colour:'#437795'},
  {id:'workshop',label:'Masks & generation',hint:'Segmentation and next-character modeling',blocks:defs.map(d=>d.type),colour:'#397D78'},
];
export function defineWorkshopBlocks(){
  Blockly.defineBlocksWithJsonArray([...defs,...spatial].filter(d=>!Blockly.Blocks[d.type]));
}
export function workshopShadow(type:string,name:string):Blockly.serialization.blocks.State|undefined{
  const k=type.slice('eidovel_'.length);
  const v=(workshopDefaults[k]??spatialDefaults[k as keyof typeof spatialDefaults])?.[name];
  if(typeof v==='string')return {type:'text',fields:{TEXT:v}};
  if(typeof v==='number')return {type:'math_number',fields:{NUM:v}};
}
