import { EidovelError } from './ir';
import type { AstBlock } from './interpreter';
import type { Estimator } from './estimators';
import { foldMethods, type FoldMethod } from './validation';

export const modelTypes = {
  forest:'Random forest', tree:'Decision tree', linear:'Linear',
  dense:'Dense', sgd:'SGD', knn:'KNN', svm:'Linear SVM', kmeans:'K-means',
} as const;
export type ModelKey=keyof typeof modelTypes;
export const taskTypes=['Classification','Regression','Clustering'] as const;
export type Task=typeof taskTypes[number];
export type ModelName=Estimator|'K-means';
export type Preparation={fill:'Mean'|'Median'|'Zero'; scale:'Standard'|'Min-max'|'None'; encode:'One-hot'|'Ordinal'};
export const autoPrep:Preparation={fill:'Mean',scale:'Standard',encode:'One-hot'};
export type ModelOptions={model:ModelName; size:number; depth:number; iterations?:number; seed?:number};
export type FoldOptions={split:FoldMethod;folds:number;seed:number;key:string};
export type Recipe={task:Task; target:string; id:string; features:string; columns:string[]};
export type FitSpec=ModelOptions & Preparation & {cv?:FoldOptions;task:Task;logTarget?:boolean};

const defaults:Record<ModelName,number>={'K-means':3,'Random forest':24,'Decision tree':1,Linear:1,SGD:6,Dense:24,KNN:5,'Linear SVM':1};
export function modelFields(name:ModelName,options?:ModelOptions) {
  const size=options?.model===name?options.size:defaults[name];
  const depth=options?.model===name?options.depth:10;
  if (name==='K-means') return {SIZE:size,SEED:options?.seed??42};
  if (name==='Dense') return {SIZE:size,ITERATIONS:options?.model===name?options.iterations??300:300};
  if (name==='Decision tree') return {DEPTH:depth};
  if (name==='Random forest') return {SIZE:size,DEPTH:depth};
  return {SIZE:size};
}
export function estimatorType(name:ModelName) {
  return 'eidovel_ml_'+Object.keys(modelTypes).find(k=>modelTypes[k as ModelKey]===name);
}

function bounded(value:unknown, base:number, min:number, max:number, integer=true) {
  const x=Number(value??base);
  if (!Number.isFinite(x) || integer&&!Number.isInteger(x) || x<min || x>max) throw new EidovelError('Use a valid model parameter between '+min+' and '+max+'.');
  return x;
}
function option<T extends string>(value:unknown,options:readonly T[]):T {
  if(value===undefined)return options[0];
  if(!options.includes(value as T))throw new EidovelError('Invalid setting. Choose an option in the block.');
  return value as T;
}
export function taskField(b:AstBlock) {
  return b.fields?.TASK==='Log regression'?'Regression':option(b.fields?.TASK,taskTypes);
}
export function usesLogTarget(b:AstBlock) {
  return b.fields?.TASK==='Log regression'||(taskField(b)==='Regression'&&b.fields?.TRANSFORM==='Log1p');
}
export function checkTaskModel(task:Task,model:ModelName,validation:boolean) {
  if(task==='Clustering') {
    if(model!=='K-means')throw new EidovelError('Choose K-means from Estimators to group similar rows.');
    if(validation)throw new EidovelError('Disconnect validation folds for clustering. Use Predict with Labels to see the groups.');
  } else if(model==='K-means')throw new EidovelError('K-means needs a Clustering task without a target column.');
  if(task==='Regression'&&model==='Linear SVM')throw new EidovelError('Linear SVM is classification only. Choose a regression estimator.');
}
export function preparation(b:AstBlock):Preparation {
  const f=b.fields??{};
  return {fill:option(f.FILL,['Mean','Median','Zero']),scale:option(f.SCALE,['Standard','Min-max','None']),encode:option(f.ENCODE,['One-hot','Ordinal'])};
}
export function foldOptions(b:AstBlock):FoldOptions {
  const f=b.fields??{};
  return {split:option(f.SPLIT,foldMethods),folds:bounded(f.FOLDS,3,2,20),seed:bounded(f.SEED,42,0,2147483647),key:String(f.KEY??'').trim()};
}
export function modelOptions(b:AstBlock):ModelOptions {
  const key=b.type.slice('eidovel_ml_'.length);
  if(!Object.hasOwn(modelTypes,key))throw new EidovelError('Connect a competition estimator.');
  const model=modelTypes[key as ModelKey];
  if(model==='K-means')return {model,size:bounded(b.fields?.SIZE,3,2,512),depth:0,seed:bounded(b.fields?.SEED,42,0,2147483647)};
  const strength=model==='Linear'||model==='Linear SVM';
  return {model,size:bounded(b.fields?.SIZE,defaults[model],strength?.001:1,strength?1000:512,!strength),
    depth:bounded(b.fields?.DEPTH,10,1,50),
    ...(model==='Dense'?{iterations:bounded(b.fields?.ITERATIONS,300,1,5000)}:{})};
}
