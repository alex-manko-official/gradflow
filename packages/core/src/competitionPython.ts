import type { AstBlock, WorkspaceState } from './interpreter';
import { checkTaskModel, usesLogTarget, foldOptions, modelOptions, preparation, taskField, type FoldOptions, type ModelOptions, type Task, autoPrep } from './competitionConfig';
import { sklearnImports, sklearnCV, sklearnPrep, sklearnEstimator, sklearnFit } from './sklearn';
import { alignPython, blendPython, modelPython, oofPython, predictionPython, readCsvPython, scorePython } from './sklearnHelpers';
import { pandasExpression } from './competitionPandas';
import { upgradeStudy } from './studyBlocks';
import { checkFileName, outputFileName } from './files';
import { isDataOp } from './dataOps';

export const pythonHeader='# Eidovel · scikit-learn';
const id=(ref:unknown)=>typeof ref==='string'?ref:String((ref as {id?:string})?.id??'');
const quote=(v:unknown)=>JSON.stringify(String(v??''));
interface Expression {code:string;task?:Task;cv?:FoldOptions;model?:ModelOptions}
function child(b:AstBlock,k:string) {
  const x=b.inputs?.[k] as {block?:AstBlock;shadow?:AstBlock;type?:string}|undefined;
  return x?.block??x?.shadow??(x?.type?x as AstBlock:undefined);
}
function any(b:AstBlock|undefined,check:(t:string)=>boolean):boolean {
  if(!b)return false;
  return check(b.type)||Object.keys(b.inputs??{}).some(k=>any(child(b,k),check))||any(b.next?.block,check);
}
const mlStep=(type:string)=>type.startsWith('eidovel_ml_')||type==='eidovel_cross_validate';
export function hasCompetitionBlocks(state:WorkspaceState) {
  return !!state.blocks?.blocks?.some(b=>any(b,mlStep));
}
const reserved=new Set(('False None True and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield print main str float list vars SimpleNamespace csv pd np Path input '+
  'input_file train_table fit_models frame predict_models blend_models evaluate_model held_out prediction_table align_predictions score_predictions '+
  'profile_table join_tables transform_table encode_column fold_rows select_columns blend_tables '+
  sklearnImports.replace(/from [\w.]+ import /g,'')).split(/\W+/));

/** Compile the actual connected stack, including manually wired inputs. No dependence
 * on the Data form or on a specific ordering of reads, fits, evaluations and writes. */
export function competitionPython(state:WorkspaceState,first?:{imports:string;estimator:string}):string|undefined {
  const program=upgradeStudy(state);
  const start=program.blocks?.blocks?.find(b=>b.type==='eidovel_when_clicked')?.next?.block;
  const ml=any(start,mlStep);
  if(!ml && (!any(start,isDataOp)||any(start,t=>['eidovel_train','eidovel_predict','eidovel_compile_network'].includes(t))))return;
  const sourceFiles=new Set<string>();
  let fitCount=0;
  const lines:string[]=[],helpers=new Set<string>();
  const use=(s:string)=>{helpers.add(s);};
  const names=new Map<string,string>(), values=new Map<string,Expression>();
  const name=(key:string)=>{
    const existing=names.get(key);
    if(existing)return existing;
    const raw=program.variables?.find(v=>v.id===key)?.name??key;
    const base=raw.replace(/[^A-Za-z0-9_]/g,'_').replace(/^(?=\d)/,'v_')||'value';
    let varName=base;
    for(let i=2;reserved.has(varName)||[...names.values()].includes(varName);i++)varName=base+'_'+i;
    names.set(key,varName);
    return varName;
  };
  const emit=(key:string,value:Expression)=>{
    lines.push(name(key)+' = '+value.code);
    values.set(key,{...value,code:name(key)});
  };
  const statement=(b:AstBlock):Expression=>{
    const f=(k:string)=>String(b.fields?.[k]??'').trim();
    const q=(k:string)=>quote(f(k));
    const input=(key:string,fallback?:string):Expression=>{
      const c=child(b,key);
      if(c)return statement(c);
      if(fallback!==undefined)return {code:fallback};
      throw new Error('Connect '+key.toLowerCase()+' on '+b.type.slice(8)+'.');
    };
    const arg=(k:string,fallback?:string)=>input(k,fallback).code;
    const e=(code:string):Expression=>({code});
    switch(b.type){
      case 'variables_get':{
        const v=values.get(id(b.fields?.VAR));
        if(!v)throw new Error('Set '+name(id(b.fields?.VAR))+' before using it.');
        return v;
      }
      case 'text':return e(quote(b.fields?.TEXT));
      case 'math_number':return e(String(Number(b.fields?.NUM)));
      case 'logic_boolean':return e(f('BOOL')==='TRUE'?'True':'False');
      case 'eidovel_ml_task':{
        const task=taskField(b);
        const target=task==='Clustering'?'None':q('TARGET');
        const transform=usesLogTarget(b)?'True':'False';
        return {task,code:'SimpleNamespace(table='+arg('TABLE')+', target='+target+',\n    task='+quote(task)+', log_target='+transform+',\n    columns="*", id="", shared=None)'};
      }
      case 'eidovel_ml_features':{
        const data=input('DATA');
        return {task:data.task,code:'SimpleNamespace(**{**vars('+data.code+'), "columns": '+q('FEATURES')+', "id": '+q('ID')+', "shared": '+arg('SHARED','None')+'})'};
      }
      case 'eidovel_ml_folds':{
        const cv=foldOptions(b);
        return {code:sklearnCV(cv),cv};
      }
      case 'eidovel_ml_prepare':return e(sklearnPrep(preparation(b)));
      case 'eidovel_ml_fit':{
        const data=input('DATA'),cv=input('CV','None'),model=input('MODEL');
        const regression=data.task==='Regression';
        if(!data.task||!model.model)throw new Error('Connect features and an estimator to Fit.');
        checkTaskModel(data.task,model.model.model,!!cv.cv);
        const group=cv.cv&&['Group','Time series'].includes(cv.cv.split)?cv.cv.key:'';
        const est=first && fitCount++===0 ? first.estimator : child(b,'MODEL')?.type==='variables_get'?model.code+'('+quote(data.task)+', '+(cv.cv?.seed??42)+')':
          sklearnEstimator(model.model,regression,cv.cv?.seed??42);
        use(sklearnFit);use(modelPython);
        return {task:data.task,code:'train_table('+data.code+', make_pipeline('+arg('PREP',sklearnPrep(autoPrep))+',\n    '+est+'), '+cv.code+', '+quote(group)+')'};
      }
      case 'eidovel_ml_ensemble':{
        const l=input('LEFT'),r=input('RIGHT'),weight=Number(f('WEIGHT'));
        if(!Number.isFinite(weight)||weight<0||weight>1)throw new Error('Use a weight between 0 and 1.');
        if(l.task==='Clustering'||r.task==='Clustering')throw new Error('Cluster numbers cannot be blended across models.');
        use(blendPython);return {task:l.task,code:'blend_models('+l.code+', '+r.code+', '+weight+')'};
      }
      case 'eidovel_ml_predict':{
        const model=input('MODEL');
        if(model.task==='Clustering'&&f('OUTPUT')!=='Labels')throw new Error('Use Labels to get cluster numbers.');
        use(predictionPython);return e('prediction_table('+[model.code,arg('TABLE'),q('OUTPUT'),q('AS')].join(', ')+')');
      }
      case 'eidovel_ml_oof':use(oofPython);return e('held_out('+arg('MODEL')+')');
      case 'eidovel_ml_align':use(alignPython);return e('align_predictions('+[arg('TABLE'),arg('SAMPLE'),q('MODE')].join(', ')+', rename=True)');
      default: {
        if(b.type.startsWith('eidovel_ml_')) {
          const model=modelOptions(b);
          if(model.model==='K-means')return {model,code:'lambda task, seed: '+sklearnEstimator(model,false,42)};
          const code=(reg:boolean)=>sklearnEstimator(model,reg,42).replace('random_state=42','random_state=seed');
          return {model,code:'lambda task, seed: '+code(false)+' if task == "Classification" else '+code(true)};
        }
        const expression=pandasExpression(b,arg,use);
        if(expression)return e(expression);
        throw new Error('This program also uses '+b.type.replace(/^eidovel_/,'')+'. Standalone export supports competition and table steps.');
      }
    }
  };
  try{
    for(let b=start;b;b=b.next?.block){
      const arg=(key:string)=>{
        const c=child(b,key);
        if(!c)throw new Error('Connect '+key.toLowerCase()+' to '+b.type.replace(/^eidovel_/,'')+'.');
        return statement(c);
      };
      switch(b.type){
        case 'eidovel_cross_validate':throw new Error('Replace the legacy validation step with Fit, Evaluate and Predict in Competitions.');
        case 'eidovel_read_file':{
          use(readCsvPython);
          if(!['csv','auto'].includes(String(b.fields?.FORMAT??'auto')))throw new Error('Use CSV inputs for competition scripts.');
          const file=child(b,'FILE');
          const literal=file?.type==='text'?checkFileName(String(file.fields?.TEXT??'')):undefined;
          if(literal)sourceFiles.add(literal.toLowerCase());
          const path=literal?quote(literal):!file||file.type==='eidovel_choose_file'||literal===''?'input("CSV file: ")':arg('FILE').code;
          emit(id(b.fields?.NAME),{code:'input_file('+path+')'});break;
        }
        case 'eidovel_set':case 'variables_set':emit(id(b.fields?.NAME??b.fields?.VAR),arg('VALUE'));break;
        case 'eidovel_ml_evaluate':
          use(scorePython);lines.push('evaluate_model('+arg('MODEL').code+', '+quote(b.fields?.METRIC)+')');break;
        case 'eidovel_show':case 'eidovel_print':lines.push('print('+arg('VALUE').code+')');break;
        case 'eidovel_write_file':{
          if(b.fields?.FORMAT!=='csv')throw new Error('Choose CSV outputs for the competition script.');
          const path=child(b,'FILE');
          const literal=path?.type==='text'?checkFileName(String(path.fields?.TEXT??'')):undefined;
          if(literal==='')throw new Error('Enter a filename for the result.');
          const target=literal && outputFileName(literal,'csv');
          if(target && sourceFiles.has(target.toLowerCase()))throw new Error('Use distinct CSV names for inputs and results.');
          const file=target?quote(target):arg('FILE').code;
          lines.push(arg('VALUE').code+'.to_csv('+file+', index=False)');break;
        }
        default:throw new Error('The step '+b.type.replace(/^eidovel_/,'')+' cannot be exported as a standalone competition script.');
      }
    }
  } catch(error) {
    return '# Competition script incomplete\n# '+(error as Error).message.replace(/[\r\n]/g,' ');
  }
  const main=lines.join('\n').replaceAll('\n','\n    ');
  return [pythonHeader,'# Dependencies: numpy pandas scikit-learn','from pathlib import Path','from types import SimpleNamespace','import csv',
    sklearnImports,first?.imports??'','def main():','    '+main,'',...helpers,'','if __name__ == "__main__":','    main()',''].join('\n');
}
