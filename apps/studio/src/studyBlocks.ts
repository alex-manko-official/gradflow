import { competitionDefs, defineTaskBlock } from './competitionBlocks';
import * as Blockly from 'blockly';
import { classMetrics, continuousMetrics, estimators, foldMethods } from '@eidovel/core';
import { COLORS } from './theme';

const field = (name:string, text:string) => ({type:'field_input',name,text});
const table = (name='TABLE') => ({type:'input_value',name,check:'Table'});
const dropdown = (name:string,options:readonly string[]) => ({type:'field_dropdown',name,options:options.map(v=>[v,v])});
const number = (name:string,value:number,min?:number,max?:number,precision?:number) => ({type:'field_number',name,value,min,max,precision});
const variable = (name:string,variable:string) => ({type:'field_eidovel_variable',name,variable});
const metrics = dropdown('METRIC',[...classMetrics,...continuousMetrics]);
const output = ['Labels','Probability','All classes','Values'];
const col = (name:string) => field('COLUMN',name);
const second = (name:string) => field('B',name);
const result = field('AS','result');
const weight = number('WEIGHT',.5,0,1);
const op = (...choices:string[]) => dropdown('OP',choices);

const defs = [
  ...competitionDefs,
  // Retain the old statement only to load custom legacy programs.
  {
    type:'eidovel_cross_validate',colour:COLORS.training,previousStatement:null,nextStatement:null,
    message0:'cross-validate %1 score %2', args0:[dropdown('MODEL',['Random forest',...estimators.filter(x=>x!=='Random forest')]),metrics],
    message1:'train %1',args1:[table('TRAIN')],message2:'predict %1',args2:[table('TEST')],
    message3:'template (optional) %1',args3:[table('SAMPLE')],
    message4:'target %1 ID %2',args4:[field('TARGET','target'),field('ID','id')],
    message5:'features %1',args5:[field('FEATURES','*')],
    message6:'%1 folds %2 seed %3',args6:[dropdown('SPLIT',['Stratified',...foldMethods.filter(x=>x!=='Stratified')]),number('FOLDS',3,2,20,1),number('SEED',42,0,2147483647,1)],
    message7:'group or time column %1',args7:[field('KEY','')],
    message8:'blend with %1 first weight %2',args8:[dropdown('SECOND',['None',...estimators]),weight],
    message9:'%1 → %2 validation → %3',args9:[dropdown('OUTPUT',output),variable('PRED','predictions'),variable('OOF','validation')],
    tooltip:'Fit preprocessing inside each fold. * uses shared columns except target, ID and split key. Leave ID empty for 1-based positions. Regression uses Values. Binary probability is for the second sorted class.',
  },
  {
    type:'eidovel_fold_rows',colour:COLORS.dataset,output:'Table',
    message0:'%1 rows of %2',args0:[dropdown('PART',['train','validation']),table()],
    message1:'%1 fold %2',args1:[dropdown('SPLIT',foldMethods),{type:'input_value',name:'INDEX',check:'Number'}],
    message2:'of %1 seed %2',args2:[number('FOLDS',3,2,20,1),number('SEED',42,0,2147483647,1)],
    message3:'stratify by %1 group or time %2',args3:[field('TARGET','target'),field('KEY','')],
    tooltip:'Connect a loop counter to rotate held-out rows. Fit preprocessing on the training partition only.',
  },
  {
    type:'eidovel_prediction_rows',colour:COLORS.evaluate,output:'Table',
    message0:'table of predictions %1',args0:[{type:'input_value',name:'PREDICTIONS'}],
    message1:'%1 as %2 ID %3',args1:[dropdown('MODE',output),field('AS','prediction'),col('id')],
    message2:'IDs from test (optional) %1',args2:[table('SOURCE')],
    tooltip:'Use predictions from your trained network. With no test table, IDs start at 1. Binary probability uses the second class.',
  },
  ...[
    ['join','%1 join %2 key %3 with %4 key %5',[op('left','inner'),table(),col('id'),table('OTHER'),second('id')],'Match records by key. Duplicate matches create multiple rows.'],
    ['group','group %1 by %2 %3 of %4 as %5',[table(),col('group'),op('mean','count','min','max','sum'),second('x'),result],'Count rows or aggregate numeric values per group.'],
    ['filter','filter %1 where %2 %3 %4',[table(),col('x'),op('=','≠','>','≥','<','≤','contains','missing','present'),field('VALUE','0')],'Keep rows that match a condition. Missing and present ignore the last field.'],
    ['deduplicate','unique rows of %1 by %2',[table(),col('*')],'Keep the first row for each key. Use * or comma-separated columns.'],
    ['compute','add column to %1 %2 %3 %4 as %5',[table(),col('x'),op('+','−','×','÷'),second('y'),result],'Use another column or number. Division by zero returns a missing cell.'],
    ['date_part','in %1 extract %2 from %3 as %4',[table(),op('year','month','day','weekday'),col('date'),result],'UTC calendar fields. Sunday is 0.'],
    ['clip','clip %1 column %2 between %3 and %4',[table(),col('x'),number('MIN',0),number('MAX',1)],'Limit numeric outliers without changing missing cells.'],
    ['encode','in %1 encode %2 using %3 target %4 as %5 fit on (optional) %6',[table(),col('category'),op('label','target mean'),second('target'),result,table('REFERENCE')],'Fit on training rows only. Target mean excludes the current row on the training table. Apply after splitting to avoid leakage.'],
    ['profile','profile %1',[table()],'Summarize types, missing values, distinct counts, ranges and means.'],
    ['correlation','correlation in %1 of %2 and %3',[table(),col('x'),second('y')],'Pearson correlation of two numeric columns, ignoring incomplete pairs.'],
    ['blend','blend %1 weight %2 with %3 match ID %4',[table(),weight,table('OTHER'),col('id')],'Match IDs and blend numeric values or probabilities.'],
    ['submission','check %1 ID %2 output %3 match template %4',[table(),col('id'),dropdown('MODE',output),table('OTHER')],'Validate row IDs, predictions and columns. Return the table in template order for CSV export.'],
    ['score','%1 actual %2 column %3 predicted %4 columns %5',[metrics,table(),col('actual'),table('OTHER'),second('prediction')],'Use one numeric prediction for regression or comma-separated class probabilities with zero-based class IDs.'],
  ].map(([kind,message0,args0,tooltip])=>({
    type:'eidovel_'+kind,message0,args0,tooltip,output:['score','correlation'].includes(String(kind)) ? 'Number' : 'Table',
    colour:['blend','score','submission'].includes(String(kind)) ? COLORS.evaluate : ['date_part','clip','encode'].includes(String(kind)) ? '#527568' : COLORS.data,
  })),
];

export function defineStudyBlocks() {
  defineTaskBlock();
  Blockly.defineBlocksWithJsonArray(defs.filter(d=>!Blockly.Blocks[d.type]).map(d=>({...d,inputsInline:false})));
}
