import type { AstBlock } from './interpreter';
import { EidovelError, type Table, type TableCell, type Value } from './ir';
import { asTable, checkSize } from './tableData';
import { defaultStudy, encoder, featureNames, type StudyReport } from './study';
import { fitEstimator, type Checkpoint } from './estimators';
import { bestClass, blank, continuous, seeded, scoreRows, validationFolds, type ScoreName } from './validation';
import { column, submission, uniqueIds, type OutputMode } from './submission';
import { autoPrep, checkTaskModel, foldOptions, modelOptions, preparation, taskField, usesLogTarget, type FitSpec, type FoldOptions, type ModelOptions, type Preparation, type Task } from './competitionConfig';

type Data = { train:Table; shared?:Table; target:string; task:Task; logTarget:boolean; features:string; id:string };
export interface Trained {
  fold:number[]; oof:number[][];
  predict:(table:Table)=>Promise<number[][]>;
}
export type FitRequest = {data:Table; names:string[]; labels:number[]; classes:number; spec:FitSpec; keys?:TableCell[]};
export type FitHost = (request:FitRequest,tick:Checkpoint)=>Promise<Trained>;
interface Model extends Trained {
  data:Data; names:string[]; labels:number[]; classes:TableCell[]; spec:FitSpec;
  parts?:[Model,Model]; weight?:number;
}
type Contents = {task:Data; features:Data; preparation:Preparation; folds:FoldOptions; estimator:ModelOptions; fitted:Model};
export type MLValue = {kind:'competition';description:string} & {[K in keyof Contents]:{type:K;value:Contents[K]}}[keyof Contents];

function wrap<K extends keyof Contents>(type:K,value:Contents[K],description:string):MLValue {
  return {kind:'competition',type,value,description} as MLValue;
}
function unwrap<K extends keyof Contents>(v:Value,type:K):Contents[K] {
  if(v && typeof v==='object' && 'kind' in v && v.kind==='competition' && v.type===type)return v.value as Contents[K];
  throw new EidovelError('Expected '+type+' from Competitions.');
}
function dataOf(v:Value) {
  if(v && typeof v==='object' && 'kind' in v && v.kind==='competition' && v.type==='task')return v.value;
  return unwrap(v,'features');
}
function selectedRows(t:Table,names:string[]) {
  const idx=names.map(n=>column(t,n));
  return (r:TableCell[])=>idx.map(i=>r[i]);
}
export function featureRows(t:Table,names:string[]) {return t.rows.map(selectedRows(t,names));}

// The non-browser runner has no Python worker. Use seeded k-means++ followed by
// Lloyd updates so a headless program can also reuse the fitted centroids.
async function compactClusters(data:Table,names:string[],spec:FitSpec,tick:Checkpoint):Promise<Trained> {
  const idx=data.rows.map((_,i)=>i);
  const encode=encoder(data,data,idx,names);
  const x=data.rows.map(r=>encode(r));
  const random=seeded(spec.seed??42),k=spec.size;
  const distance=(row:Float32Array,c:Float32Array)=>{
    let d=0;
    for(let i=0;i<row.length;i++)d+=(row[i]-c[i])**2;
    return d;
  };
  const centers=[x[Math.floor(random()*x.length)].slice()];
  const nearest=x.map(()=>Infinity);
  while(centers.length<k){
    await tick();
    let sum=0;
    for(const i of idx)sum+=nearest[i]=Math.min(nearest[i],distance(x[i],centers.at(-1)!));
    if(!sum)throw new EidovelError('Select fewer clusters or add distinct training rows.');
    let t=random()*sum;
    centers.push(x[idx.find(i=>(t-=nearest[i])<0)??idx.at(-1)!].slice());
  }
  const assign=(row:Float32Array)=>{
    let best=Infinity,label=0;
    for(let j=0;j<k;j++){
      const d=distance(row,centers[j]);
      if(d<best){best=d;label=j;}
    }
    return label;
  };
  const labels=idx.map(()=>-1);
  for(let step=0;step<100;step++){
    const sums=centers.map(c=>new Float64Array(c.length)),counts=centers.map(()=>0);
    let changed=false;
    for(const i of idx){
      if(i%512===0)await tick();
      const c=assign(x[i]);
      if(labels[i]!==c)changed=true;
      labels[i]=c;counts[c]++;
      for(let j=0;j<x[i].length;j++)sums[c][j]+=x[i][j];
    }
    if(!changed)break;
    for(let c=0;c<k;c++)if(counts[c])centers[c]=Float32Array.from(sums[c],v=>v/counts[c]);
  }
  return {oof:[],fold:[],predict:async table=>{
    const transform=encoder(data,table,idx,names);
    const result:number[][]=[];
    for(const row of table.rows){
      if(result.length%512===0)await tick();
      result.push([assign(transform(row,true))]);
    }
    return result;
  }};
}

// Keep a small CPU implementation for headless consumers with no Python runtime.
// Studio supplies its own scikit-learn host for every fit.
export async function compactFit({data,names,labels,classes,spec,keys}:FitRequest,tick:Checkpoint):Promise<Trained> {
  if(spec.model==='K-means')return compactClusters(data,names,spec,tick);
  const {cv}=spec;
  const splits=cv?validationFolds(labels,cv.split,cv.folds,cv.seed,keys):[{train:labels.map((_,i)=>i),valid:[]}];
  const fold=labels.map(()=>0),oof=labels.map(()=>[] as number[]);
  const models:((row:TableCell[])=>number[])[]=[];
  for(const [f,part] of splits.entries()) {
    await tick();
    const transform=encoder(data,data,part.train,names);
    const x=[];
    for(const i of part.train) {
      if(x.length%512===0)await tick();
      x.push(transform(data.rows[i]));
    }
    const y=part.train.map(i=>labels[i]);
    if(classes && new Set(y).size!==classes)throw new EidovelError('A training fold lacks a class. Choose another split.');
    const fit=await fitEstimator(spec.model,x,spec.logTarget?y.map(Math.log1p):y,classes,(cv?.seed??42)+f,tick,spec.size,spec.depth);
    const infer=(row:TableCell[])=>{
      const result=fit(transform(row));
      return spec.logTarget?[Math.max(0,Math.expm1(result[0]))]:result;
    };
    for(const i of part.valid) {
      fold[i]=f+1; oof[i]=infer(data.rows[i]);
      if(i%512===0)await tick();
    }
    models.push(infer);
  }
  return {fold,oof,predict:async t=>{
    const idx=names.map(n=>column(t,n));
    const slots=names.map(n=>column(data,n));
    const rows:number[][]=[];
    if(spec.model==='KNN' && t.rows.length*data.rows.length*names.length>500_000_000)throw new EidovelError('Use Linear for large tables.');
    for(const row of t.rows) {
      if(rows.length%256===0)await tick();
      const aligned:TableCell[]=[];
      for(let j=0;j<idx.length;j++)aligned[slots[j]]=row[idx[j]];
      const p=Array<number>(classes||1).fill(0);
      for(const infer of models)infer(aligned).forEach((v,j)=>p[j]+=v/models.length);
      rows.push(p);
    }
    return rows;
  }};
}

type Inputs=(key:string,fallback?:Value)=>Value;
async function train(inputs:Inputs,fit:FitHost,tick:Checkpoint) {
  const data=dataOf(inputs('DATA')), model=unwrap(inputs('MODEL'),'estimator');
  const cv=unwrapOptional(inputs('CV',null),'folds'), prep=unwrapOptional(inputs('PREP',null),'preparation')??autoPrep;
  checkTaskModel(data.task,model.model,!!cv);
  const spec={...model,...prep,task:data.task,logTarget:data.logTarget,cv};
  const {train,target}=data;
  const names=featureNames(train,data.shared??train,{...defaultStudy,...data,model:model.model,...cv});
  const regression=data.task==='Regression';
  if(!train.rows.length)throw new EidovelError('Add training rows.');
  if(data.task==='Clustering'){
    if(model.size>train.rows.length)throw new EidovelError('Use at least one training row per cluster.');
    const trained=await fit({data:train,names,labels:[],classes:0,spec},tick);
    return wrap('fitted',{...trained,data,names,labels:[],classes:[],spec},'K-means · '+model.size+' clusters · '+names.length+' features');
  }
  if(regression && cv?.split==='Stratified')throw new EidovelError('Choose a regression estimator and a non-stratified split.');
  const index=column(train,target);
  const values=train.rows.map(row=>row[index]);
  if(values.some(blank))throw new EidovelError('Fill or remove missing labels.');
  const lookup=new Map(values.map(v=>[String(v),v]));
  const keysSorted=regression?[]:[...lookup.keys()];
  if(keysSorted.every(k=>Number.isFinite(Number(k))))keysSorted.sort((a,b)=>+a-+b);
  else keysSorted.sort();
  const classes=keysSorted.map(k=>lookup.get(k)!);
  if(!regression && (classes.length<2||classes.length>100))throw new EidovelError('Use 2–100 classes or select regression.');
  const labels=values.map(v=>regression?Number(v):keysSorted.indexOf(String(v)));
  if(labels.some(v=>!Number.isFinite(v)||data.logTarget&&v<0))throw new EidovelError('Check numeric labels. Log scaling requires nonnegative targets.');
  const j=cv && ['Group','Time series'].includes(cv.split)?column(train,cv.key):-1;
  const keys=j>=0?train.rows.map(row=>row[j]):undefined;
  if(keys?.some(blank))throw new EidovelError('Fill missing group or time values.');
  if(cv && cv.split==='Stratified' && classes.some((_,c)=>labels.filter(t=>t===c).length<cv.folds))throw new EidovelError('Use at least one example per class per fold.');
  checkSize(labels.length,(classes.length||1)+3);
  const trained=await fit({data:train,names,labels,classes:classes.length,spec,keys},tick);
  return wrap('fitted',{...trained,data,names,labels,classes,spec},model.model+' · '+names.length+' features · '+(cv?cv.folds+' folds':'full fit'));
}
function unwrapOptional<K extends keyof Contents>(v:Value,k:K) {return v==null?undefined:unwrap(v,k);}
function valid(m:Model) {
  if(m.spec.task==='Clustering')throw new EidovelError('Clustering has no target to score. Use Predict with Labels to inspect group assignments.');
  if(!m.spec.cv)throw new EidovelError('Connect validation folds to Fit to get held-out scores.');
  return m.fold.flatMap((f,i)=>f?[i]:[]);
}

export function competitionReport(v:Value,metric:ScoreName):StudyReport {
  const model=unwrap(v,'fitted'),ids=valid(model);
  const {spec,classes,labels,data,parts}=model;
  if(continuous(metric)!==!classes.length)throw new EidovelError('Choose a metric for the selected task.');
  const scores=[...(parts??[]),model].map(m=>{
    const score=(indices:number[])=>scoreRows(metric,indices.map(i=>labels[i]),indices.map(i=>m.oof[i]));
    return {name:m.parts?'Blend':m.spec.model,score:score(ids),
      folds:Array.from({length:spec.cv!.folds},(_,f)=>score(ids.filter(i=>m.fold[i]===f+1)))};
  });
  return {settings:{...defaultStudy,...spec.cv,model:spec.model,target:data.target,features:data.features,id:data.id,
    metric,second:parts&&parts[1].spec.model!=='K-means'?parts[1].spec.model:'None',weight:model.weight??.5,output:classes.length?'Labels':'Values'},
    scores,rows:labels.length,scored:ids.length,features:model.names.length,classes:classes.map(String)};
}

const autoIDs=new WeakSet<Table>();
export async function competitionValue(b:AstBlock,input:Inputs,fit:FitHost,tick:Checkpoint):Promise<Value> {
  const f=(k:string)=>String(b.fields?.[k]??'').trim();
  switch(b.type){
    case 'eidovel_ml_task':{
      const train=asTable(input('TABLE')),task=taskField(b);
      const target=task==='Clustering'?'':f('TARGET'),logTarget=usesLogTarget(b);
      if(task!=='Clustering')column(train,target);
      return wrap('task',{train,target,task,logTarget,features:'*',id:''},
        task==='Clustering'?'Group similar rows':task+' · '+target+(logTarget?' · log(1 + y)':''));
    }
    case 'eidovel_ml_features':{
      const task=dataOf(input('DATA')),t=input('SHARED',null);
      const features=f('FEATURES'),id=f('ID');
      return wrap('features',{...task,shared:t==null?undefined:asTable(t),features,id},(features==='*'?'Shared features':features)+' · '+task.target);
    }
    case 'eidovel_ml_prepare':{
      const prep=preparation(b);
      return wrap('preparation',prep,[prep.fill,prep.scale,prep.encode].join(' · '));
    }
    case 'eidovel_ml_folds':{
      const cv=foldOptions(b);
      return wrap('folds',cv,cv.split+' × '+cv.folds+' · seed '+cv.seed);
    }
    case 'eidovel_ml_fit':return train(input,fit,tick);
    case 'eidovel_ml_ensemble':{
      const a=unwrap(input('LEFT'),'fitted'),r=unwrap(input('RIGHT'),'fitted'),w=Number(f('WEIGHT'));
      if(!Number.isFinite(w)||w<0||w>1)throw new EidovelError('Use a weight between 0 and 1.');
      if(a.spec.task==='Clustering'||r.spec.task==='Clustering')throw new EidovelError('Cluster numbers cannot be blended across models.');
      if(a.data.train!==r.data.train||a.data.target!==r.data.target||a.data.task!==r.data.task||a.fold.some((v,i)=>v!==r.fold[i])) {
        throw new EidovelError('Fit both models on the same target, rows and validation folds.');
      }
      const mix=(l:number[][],right:number[][])=>l.map((row,i)=>row.map((v,j)=>w*v+(1-w)*right[i][j]));
      const predict=async(t:Table)=>mix(await a.predict(t),await r.predict(t));
      return wrap('fitted',{...a,parts:[a,r],weight:w,oof:mix(a.oof,r.oof),predict},'Blend · '+w+' / '+(1-w));
    }
    case 'eidovel_ml_oof':{
      const m=unwrap(input('MODEL'),'fitted'),rows=valid(m);
      return {kind:'table',columns:['row','fold','actual',...m.classes.length?m.classes.map(c=>'p('+c+')'):['prediction']],
        rows:rows.map(i=>[i+1,m.fold[i],m.classes.length?m.classes[m.labels[i]]:m.labels[i],...m.oof[i]])};
    }
    case 'eidovel_ml_predict':{
      const m=unwrap(input('MODEL'),'fitted'),test=asTable(input('TABLE'));
      const {id,target}=m.data, mode=f('OUTPUT') as OutputMode;
      if(!test.rows.length)throw new EidovelError('Provide nonempty test rows.');
      if(id)uniqueIds(test,id);
      const cluster=m.spec.task==='Clustering';
      if(cluster&&mode!=='Labels')throw new EidovelError('Choose Labels to get the cluster number for each row.');
      if(!cluster && (mode==='Values')!==!m.classes.length)throw new EidovelError('Use Values for regression and labels or probabilities for classification.');
      if(mode==='Probability'&&m.classes.length!==2)throw new EidovelError('Use All classes for multiclass predictions.');
      const j=id?column(test,id):-1;
      const columns=[id||'Id',...(mode==='All classes'?m.classes.map(String):[f('AS')||target||'cluster'])];
      if(new Set(columns).size!==columns.length)throw new EidovelError('Use different names for ID and prediction columns.');
      checkSize(test.rows.length,columns.length);
      const p=await m.predict(test);
      const rows=p.map((r,i)=>{
        const probs=r.map(x=>Math.max(0,Math.min(1,x)));
        const result=cluster?r:mode==='All classes'?probs:mode==='Probability'?[probs[1]]:mode==='Values'?r:[m.classes[bestClass(r)]];
        return [id?test.rows[i][j]:i+1,...result];
      });
      const result=submission({kind:'table',columns,rows},undefined,columns[0],mode);
      if(!id)autoIDs.add(result);
      return result;
    }
    case 'eidovel_ml_align':{
      const t=asTable(input('TABLE')),s=asTable(input('SAMPLE'));
      const id=autoIDs.has(t)?s.columns[0]:t.columns[0];
      const ids=uniqueIds(s,id), columns=t.columns.slice();
      columns[0]=id;
      if(columns.length===2 && s.columns.length===2)columns[1]=s.columns.find(x=>x!==id)!;
      const useOrder=autoIDs.has(t)&&!t.rows.every(r=>ids.has(String(r[0])));
      const rows=useOrder?t.rows.map((r,i)=>[s.rows[i]?.[0],...r.slice(1)]):t.rows;
      return submission({kind:'table',columns,rows},s,id,f('MODE') as OutputMode);
    }
    default:{
      const options=modelOptions(b);
      return wrap('estimator',options,options.model+' · '+(options.model==='Decision tree'?options.depth:options.size));
    }
  }
}
