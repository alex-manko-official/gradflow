import type { AstBlock, WorkspaceState } from './interpreter';
import { defaultStudy, type Study } from './study';
import { outputFileName } from './files';

export interface StudyProgram extends Study { train: string; test: string; sample: string; result: string }
export function studySettings(b: AstBlock) {
  const values = { ...defaultStudy };
  for (const [key,base] of Object.entries(defaultStudy)) {
    const value = b.fields?.[key.toUpperCase()] ?? base;
    Object.assign(values,{ [key]: typeof base === 'number' ? Number(value) : String(value).trim() });
  }
  return values;
}

/** A Data edit produces the same file, variable and training blocks as a hand-built program. */
export function studyWorkspace(s:StudyProgram): WorkspaceState {
  let seq=0;
  const variables = ['train','test',...(s.sample ? ['sample'] : []),'predictions','validation'].map(name=>({name,id:'study_'+name}));
  const ref = (name:string) => ({id:'study_'+name});
  const make = (type:string, fields?:AstBlock['fields'], inputs?:AstBlock['inputs']):AstBlock => ({id:'data_'+ ++seq,type,fields,inputs});
  const get = (name:string) => ({block:make('variables_get',{VAR:ref(name)})});
  const path = (name:string) => ({shadow:make('text',{TEXT:name})});
  const read = (variable:string,file:string) => make('eidovel_read_file',{FORMAT:'csv',NAME:ref(variable)},{FILE:path(file)});
  const write = (variable:string,file:string) => make('eidovel_write_file',{FORMAT:'csv'},{FILE:path(file),VALUE:get(variable)});
  const fields: Record<string,unknown> = { PRED:ref('predictions'), OOF:ref('validation') };
  for (const key of Object.keys(defaultStudy) as (keyof Study)[]) fields[key.toUpperCase()] = s[key];
  const start = {...make('eidovel_when_clicked'),x:38,y:36};
  const blocks = [start,read('train',s.train),read('test',s.test),...(s.sample ? [read('sample',s.sample)] : []),
    make('eidovel_cross_validate',fields,{TRAIN:get('train'),TEST:get('test'),...(s.sample ? {SAMPLE:get('sample')} : {})}),
    write('validation','validation.csv'),write('predictions',s.result)];
  blocks.slice(1).forEach((block,i)=>blocks[i].next={block});
  return { variables,blocks:{languageVersion:0,blocks:[start]} };
}

// Never translate an arbitrary program by silently dropping a preprocessing step.
export function readStudy(state:WorkspaceState):StudyProgram | undefined {
  const top = state.blocks?.blocks;
  if (top?.length!==1 || top[0].type!=='eidovel_when_clicked') return;
  const node = (b:AstBlock,name:string) => {
    const child=b.inputs?.[name] as {block?:AstBlock;shadow?:AstBlock}|undefined;
    return child?.block ?? child?.shadow;
  };
  const id = (v:unknown) => (v as {id?:string}|undefined)?.id;
  const variable = (b:AstBlock,key:string) => {
    const child=node(b,key);
    return child?.type==='variables_get' ? id(child.fields?.VAR) : undefined;
  };
  const path = (b:AstBlock) => {
    const file = node(b,'FILE');
    return file?.type==='text' && b.fields?.FORMAT==='csv' ? String(file.fields?.TEXT ?? '').trim() : '';
  };
  const inputs = new Map<string,string>();
  let block=top[0].next?.block;
  while (block?.type==='eidovel_read_file') {
    const v=id(block.fields?.NAME);
    if (!v || inputs.has(v) || !path(block)) return;
    inputs.set(v,path(block));
    block=block.next?.block;
  }
  if (block?.type!=='eidovel_cross_validate') return;
  const train=inputs.get(variable(block,'TRAIN') ?? ''), test=inputs.get(variable(block,'TEST') ?? '');
  const sample=inputs.get(variable(block,'SAMPLE') ?? '') ?? '';
  if (!train || !test || !!node(block,'SAMPLE')!==!!sample || inputs.size!==(sample ? 3 : 2)) return;
  const oof=block.next?.block, out=oof?.next?.block;
  if (oof?.type!=='eidovel_write_file' || out?.type!=='eidovel_write_file' || out.next || path(oof)!=='validation.csv' || !path(out) ||
      !variable(oof,'VALUE') || !variable(out,'VALUE') || variable(oof,'VALUE')!==id(block.fields?.OOF) || variable(out,'VALUE')!==id(block.fields?.PRED)) return;
  return { ...studySettings(block),train,test,sample,result:outputFileName(path(out),'csv') };
}
