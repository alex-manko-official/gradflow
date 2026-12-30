import { studyWorkspace, type StudyProgram } from './studyBlocks';
import { checkFileName } from './files';
import { EidovelError } from './ir';
import { continuous } from './validation';
import { competitionPython, pythonHeader } from './competitionPython';

export const engines = ['Study models','XGBoost','LightGBM','CatBoost'] as const;
export type Engine = typeof engines[number];

export function pythonNotebook(code:string,deps='numpy pandas scikit-learn') {
  const main=code.indexOf('\ndef main():');
  const helpers=code.indexOf('\ndef ',main+2);
  const run=code.lastIndexOf('\nif __name__');
  if(!code.startsWith(pythonHeader)||main<0||run<0)throw new EidovelError('Finish connecting the competition program first.');
  const cells=[
    ['Imports',code.slice(0,main)],
    ['Your blocks',code.slice(main,helpers<0?run:helpers)],
    ['Data and model functions',helpers<0?'# All steps are in main().':code.slice(helpers,run)],
    ['Run the program','main()'],
  ];
  return JSON.stringify({nbformat:4,nbformat_minor:5,metadata:{kernelspec:{name:'python3',language:'python',display_name:'Python 3'}},
    cells:[{id:'intro',cell_type:'markdown',metadata:{},source:'# Eidovel · Competitions\nAttach your input CSVs, then run all cells. Packages: `'+deps+'`.'},
      ...cells.flatMap(([heading,src],i)=>[
        {id:'title-'+i,cell_type:'markdown',metadata:{},source:'## '+heading},
        {id:'step-'+i,cell_type:'code',metadata:{},execution_count:null,outputs:[],source:src.trim()},
      ])]},null,2);
}

function external(engine:Engine,gpu:boolean,s:StudyProgram) {
  if(engine==='Study models')return;
  const suffix=continuous(s.metric)?'Regressor':'Classifier';
  const seed=Number(s.seed);
  if(engine==='XGBoost')return {imports:'import xgboost',estimator:'xgboost.XGB'+suffix+
    '(n_estimators=140, tree_method="hist", device="'+(gpu?'cuda':'cpu')+'", random_state='+seed+')'};
  if(engine==='CatBoost')return {imports:'import catboost',estimator:'catboost.CatBoost'+suffix+
    '(iterations=140, verbose=False, allow_writing_files=False, task_type="'+(gpu?'GPU':'CPU')+'", random_seed='+seed+')'};
  return {imports:'import lightgbm',estimator:'lightgbm.LGBM'+suffix+'(n_estimators=140, verbosity=-1, random_state='+seed+')'};
}

export function exportStudy(s:StudyProgram, engine:Engine='Study models', gpu=false, format:'py'|'ipynb'='ipynb') {
  const cluster=s.model==='K-means';
  if(cluster && engine!=='Study models')throw new EidovelError('Use the scikit-learn exporter for K-means.');
  const files=[s.train,...(cluster&&!s.test?[]:[s.test]),...(s.sample?[s.sample]:[]),s.result,...cluster?[]:['validation.csv']];
  if(files.some(name=>!checkFileName(name)||name!==name.trim()||!name.toLowerCase().endsWith('.csv'))||
    new Set(files.map(x=>x.toLowerCase())).size!==files.length)throw new EidovelError('Use distinct CSV names for inputs and results.');
  if(gpu&&!['XGBoost','CatBoost'].includes(engine))throw new EidovelError('Choose XGBoost or CatBoost for GPU training.');
  const code=competitionPython(studyWorkspace(s),external(engine,gpu,s));
  if(!code?.startsWith(pythonHeader))throw new EidovelError(code??'Check the study settings.');
  const deps='numpy pandas scikit-learn'+(engine==='Study models'?'':' '+engine.toLowerCase());
  return format==='py'?code:pythonNotebook(code,deps);
}
