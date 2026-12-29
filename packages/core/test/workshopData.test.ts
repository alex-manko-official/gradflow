import { it,expect } from 'vitest';
import { workshopValue } from '../src/workshop';
import { type Tensor, type Dictionary, type Value } from '../src/ir';

function read(type:string,MODE:string,values:Record<string,Value>){
  return workshopValue({type:'gradflow_'+type,id:'case',fields:{MODE}},(k,fallback)=>values[k]??fallback??null);
}

it('shifts across window boundaries, preserves Unicode and ignores padding at the end of each sample',()=>{
  const TEXTS=['ёж🙂a','Ж'];
  const VOCABULARY=read('text_dictionary','',{TEXTS}) as Dictionary;
  const batch=(mode:string)=>read('language_batch',mode,{TEXTS,VOCABULARY,LENGTH:3}) as Tensor;
  const tokens=batch('tokens');
  expect(tokens.shape).toEqual([3,3]);
  expect(Array.from(tokens.data)).toEqual([2,4,5,6,7,0,2,8,0]);
  expect(Array.from(batch('targets').data)).toEqual([4,5,6,7,3,-1,8,3,-1]);
  expect(Array.from(batch('mask').data)).toEqual([1,1,1,1,1,0,1,1,0]);
  expect(read('decode_text','',{VOCABULARY,DATA:tokens,INDEX:2})).toBe('🙂a');
  const corrupt=new Map(VOCABULARY);
  corrupt.set('a',3);
  expect(()=>read('language_batch','tokens',{TEXTS,VOCABULARY:corrupt})).toThrow(/unique/);
});

it('keeps generated examples and labels aligned through rotation and translation',()=>{
  const draw=(mode:string)=>read('shape_pairs',mode,{SIZE:9,SEED:11,COUNT:7}) as Tensor;
  for(const TURNS of [0,1,2,3]){
    const move=(DATA:Tensor)=>read('move_pixels','',{DATA,TURNS,DX:2,DY:-1}) as Tensor;
    const images=move(draw('images')),labels=move(draw('labels'));
    expect(images.shape).toEqual([7,9,9,1]);
    expect(labels.shape).toEqual([7,9,9]);
    expect(Array.from(images.data,Math.round)).toEqual(Array.from(labels.data));
    expect((read('pixel_map','errors',{DATA:images,LABELS:labels}) as Tensor).data.every(n=>n===0)).toBe(true);
  }
  expect(()=>read('shape_pairs','images',{SIZE:600})).toThrow(/size/);
});
