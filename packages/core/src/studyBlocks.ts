import type { AstBlock, WorkspaceState } from './interpreter';
import { defaultStudy, type Study } from './study';
import { outputFileName } from './files';

import { autoPrep, estimatorType, foldOptions, modelFields, modelOptions, preparation, taskField, usesLogTarget, type Preparation, type ModelOptions } from './competitionConfig';
import { continuous, type ScoreName } from './validation';

export interface StudyProgram extends Study {
  train:string; test:string; sample:string; result:string;
  logTarget?:boolean; preprocessing?:Preparation; firstOptions?:ModelOptions; secondOptions?:ModelOptions; predictionName?:string;
}
export function studySettings(b: AstBlock) {
  const values = { ...defaultStudy };
  for (const [key,base] of Object.entries(defaultStudy)) {
    const value = b.fields?.[key.toUpperCase()] ?? base;
    Object.assign(values,{ [key]: typeof base === 'number' ? Number(value) : String(value).trim() });
  }
  return values;
}

// Never translate an arbitrary program by silently dropping a preprocessing step.
function legacyStudy(state:WorkspaceState):StudyProgram | undefined {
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


/** Generate ordinary assignments. None of the learning blocks reads or writes a file. */
export function studyWorkspace(s:StudyProgram):WorkspaceState {
  let seq=0;
  const variables=new Map<string,string>();
  const ref=(name:string)=>{
    const id='study_'+name;
    variables.set(name,id);
    return {id};
  };
  const make=(type:string, fields?:AstBlock['fields'],inputs?:AstBlock['inputs']):AstBlock=>({type,id:'data_'+ ++seq,fields,inputs});
  const val=(block:AstBlock)=>({block});
  const get=(name:string)=>val(make('variables_get',{VAR:ref(name)}));
  const path=(name:string)=>({shadow:make('text',{TEXT:name})});
  const read=(name:string,file:string)=>make('eidovel_read_file',{FORMAT:'csv',NAME:ref(name)},{FILE:path(file)});
  const write=(name:string,file:string)=>make('eidovel_write_file',{FORMAT:'csv'},{FILE:path(file),VALUE:get(name)});
  const assign=(name:string,value:AstBlock)=>make('eidovel_set',{NAME:ref(name)},{VALUE:val(value)});
  const prep=s.preprocessing??autoPrep;
  const cluster=s.model==='K-means';
  const task=cluster?'Clustering':continuous(s.metric)?'Regression':'Classification';
  const transform=task==='Regression' && (s.logTarget??s.metric==='RMSLE');
  const withTest=!cluster||!!s.test;
  const taskFields={TASK:task,...cluster?{}:{TARGET:s.target},...transform?{TRANSFORM:'Log1p'}:{}};
  const fit=(model:Study['model'],params?:ModelOptions)=>make('eidovel_ml_fit',{},{
    MODEL:val(make(estimatorType(model),{...modelFields(model,params),...cluster?{SEED:s.seed}:{}})),
    DATA:get('features'),PREP:get('preprocessing'),...cluster?{}:{CV:get('folds')},
  });
  const start={...make('eidovel_when_clicked'),x:38,y:36};
  const blocks:AstBlock[]=[start,read('train',s.train)];
  if(withTest)blocks.push(read('test',s.test));
  if(s.sample)blocks.push(read('sample',s.sample));
  blocks.push(
    assign('task',make('eidovel_ml_task',taskFields,{TABLE:get('train')})),
    assign('features',make('eidovel_ml_features',{FEATURES:s.features,ID:s.id},{DATA:get('task'),...withTest?{SHARED:get('test')}:{} })),
    assign('preprocessing',make('eidovel_ml_prepare',{FILL:prep.fill,SCALE:prep.scale,ENCODE:prep.encode})),
  );
  if(!cluster)blocks.push(assign('folds',make('eidovel_ml_folds',{SPLIT:s.split,FOLDS:s.folds,SEED:s.seed,KEY:s.key})));
  blocks.push(assign(cluster||s.second==='None'?'model':'first',fit(s.model,s.firstOptions)));
  if(!cluster && s.second!=='None')blocks.push(
    assign('second',fit(s.second,s.secondOptions)),
    assign('model',make('eidovel_ml_ensemble',{WEIGHT:s.weight},{LEFT:get('first'),RIGHT:get('second')})),
  );
  if(!cluster)blocks.push(
    make('eidovel_ml_evaluate',{METRIC:s.metric},{MODEL:get('model')}),
    assign('validation',make('eidovel_ml_oof',{},{MODEL:get('model')})),
  );
  blocks.push(assign('predictions',make('eidovel_ml_predict',{OUTPUT:cluster?'Labels':s.output,AS:s.predictionName??''},
    {MODEL:get('model'),TABLE:get(withTest?'test':'train')})));
  if(s.sample)blocks.push(assign('submission',make('eidovel_ml_align',{MODE:s.output},{TABLE:get('predictions'),SAMPLE:get('sample')})));
  if(!cluster)blocks.push(write('validation','validation.csv'));
  blocks.push(write(s.sample?'submission':'predictions',s.result));
  blocks.slice(1).forEach((block,i)=>blocks[i].next={block});
  return {variables:[...variables].map(([name,id])=>({name,id})),blocks:{languageVersion:0,blocks:[start]}};
}

function child(b:AstBlock|undefined,key:string):AstBlock|undefined {
  const x=b?.inputs?.[key] as {block?:AstBlock;shadow?:AstBlock;type?:string}|undefined;
  return x?.block??x?.shadow??(x?.type?x as AstBlock:undefined);
}
function getField(b:AstBlock|undefined,key:string) {return String(b?.fields?.[key]??'').trim();}

// Compare connections and variable bindings, independently of Blockly IDs and screen coordinates.
// A program with any extra transform or custom wiring stays under the user's control in Blocks.
function matchesProgram(state:WorkspaceState, expected:WorkspaceState) {
  const bindings=new Map<string,string>();
  function match(a?:AstBlock,b?:AstBlock):boolean {
    if(!a||!b)return !a&&!b;
    if(a.type!==b.type)return false;
    for(const [key,value] of Object.entries(b.fields??{})) {
      const field=a.fields?.[key];
      if(value && typeof value==='object' && 'id' in value) {
        const name=String(value.id);
        const id=(field as {id?:string})?.id;
        if(!id || bindings.has(name) && bindings.get(name)!==id)return false;
        bindings.set(name,id);
      } else if(String(field??'')!==String(value))return false;
    }
    const keys=new Set([...Object.keys(a.inputs??{}),...Object.keys(b.inputs??{})]);
    for(const k of keys)if(!match(child(a,k),child(b,k)))return false;
    return match(a.next?.block,b.next?.block);
  }
  return match(state.blocks?.blocks?.[0],expected.blocks!.blocks![0]) && new Set(bindings.values()).size===bindings.size;
}

export function readStudy(state:WorkspaceState):StudyProgram|undefined {
  const roots=state.blocks?.blocks;
  if(roots?.length!==1||roots[0].type!=='eidovel_when_clicked')return;
  const all:AstBlock[]=[];
  for(let b=roots[0].next?.block;b;b=b.next?.block)all.push(b);
  if(all.some(b=>b.type==='eidovel_cross_validate'))return legacyStudy(state);
  const items=all.map(b=>b.type==='eidovel_set'?child(b,'VALUE'):b).filter((b):b is AstBlock=>!!b);
  const one=(key:string)=>items.find(b=>b.type==='eidovel_ml_'+key);
  const task=one('task'),features=one('features'),folds=one('folds'),prep=one('prepare'),output=one('predict');
  if(!task||!features||!prep||!output)return;
  const models=items.filter(b=>b.type==='eidovel_ml_fit').map(b=>child(b,'MODEL'));
  if(!models[0])return;
  const file=(b:AstBlock)=>getField(child(b,'FILE'),'TEXT');
  const files=all.filter(b=>b.type==='eidovel_read_file').map(file);
  const sample=one('align')?files.pop()??'':'';
  const [train,test='']=files;
  const metric=getField(one('evaluate'),'METRIC') as ScoreName;
  if(!train)return;
  try {
    const firstOptions=modelOptions(models[0]),secondOptions=models[1]?modelOptions(models[1]):undefined;
    const cluster=taskField(task)==='Clustering';
    if(!cluster && (!test||!metric||!folds))return;
    if(secondOptions?.model==='K-means')return;
    const plan:StudyProgram={
      ...defaultStudy,train,test,sample,result:file(all.at(-1)!),target:cluster?'':getField(task,'TARGET'),features:getField(features,'FEATURES'),
      ...taskField(task)==='Regression'?{logTarget:usesLogTarget(task)}:{},
      id:getField(features,'ID'),model:firstOptions.model,firstOptions,secondOptions,second:secondOptions?.model??'None',
      weight:Number(one('ensemble')?.fields?.WEIGHT??.5),...(cluster?{seed:firstOptions.seed??42}:{...foldOptions(folds!),metric}),
      preprocessing:preparation(prep),output:getField(output,'OUTPUT') as Study['output'],predictionName:getField(output,'AS'),
    };
    if(taskField(task)==='Classification' && continuous(metric))return;
    return matchesProgram(state,studyWorkspace(plan))?plan:undefined;
  } catch {return;}
}

export function upgradeStudy(state:WorkspaceState):WorkspaceState {
  const legacy=legacyStudy(state);
  return legacy ? studyWorkspace(legacy) : state;
}
