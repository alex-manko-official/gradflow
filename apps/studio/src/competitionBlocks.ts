import * as Blockly from 'blockly';
import { classMetrics, continuousMetrics, foldMethods, taskTypes } from '@eidovel/core';
import type { CategoryDef } from './blocks';
import { COLORS } from './theme';

const data=COLORS.dataset, prep=COLORS.data, model=COLORS.model, training=COLORS.training, evaluation=COLORS.evaluate;
const category=(id:string,label:string,colour:string,hint:string,blocks:string[]):CategoryDef=>({
  id:'comp-'+id,label,colour,hint,blocks:blocks.map(x=>x==='variables_get'?x:'eidovel_'+x),
});
export const COMPETITION_CATEGORIES=[
  category('data','Data & task',data,'Choose what to predict or which rows to group',[
    'read_file','set','variables_get','ml_task','ml_features','profile','correlation','table_select','table_column']),
  category('prepare','Feature engineering',prep,'Clean, combine and transform tables',[
    'ml_prepare','filter','join','group','compute','date_part','deduplicate','clip','encode',
    'table_drop_missing','table_fill_missing','table_mean_missing','table_one_hot','table_standardize','table_min_max']),
  category('split','Validation',data,'Partition rows and inspect held-out predictions',['ml_folds','fold_rows','ml_oof']),
  category('estimators','Estimators',model,'Choose a scikit-learn estimator',['ml_forest','ml_tree','ml_linear','ml_sgd','ml_knn','ml_svm','ml_dense','ml_kmeans']),
  category('train','Fit & predict',training,'Train once and predict on any table',['ml_fit','ml_predict','ml_ensemble','set','variables_get']),
  category('scores','Scoring & blends',evaluation,'Measure validation performance or combine predictions',['ml_evaluate','score','ml_ensemble','blend','show']),
  category('output','Submissions',evaluation,'Align IDs and download results',['ml_align','submission','prediction_rows','write_file']),
];

const input=(name:string,check:string|string[])=>({type:'input_value',name,check});
const field=(name:string,text:string)=>({type:'field_input',name,text});
const choose=(name:string,options:readonly string[])=>({type:'field_dropdown',name,options:options.map(x=>[x,x])});
const number=(name:string,value:number,min:number,max:number,precision=1)=>({type:'field_number',name,value,min,max,precision});
const size=(n:number)=>number('SIZE',n,1,512);
const depth=()=>number('DEPTH',10,1,50);
const strength=()=>number('SIZE',1,.001,1000,.001);
const weight=number('WEIGHT',.5,0,1,.01);
const outputs=['Labels','Probability','All classes','Values'];
const predictor=()=>input('MODEL','FittedEstimator');
const table=(name='TABLE')=>input(name,'Table');

function reporter(name:string,colour:string,output:string,message0:string,args0:unknown[],tooltip:string) {
  return {type:'eidovel_ml_'+name,colour,output,message0,args0,tooltip};
}
// Keep fields attached when hidden so switching tasks or undoing an edit
// preserves the column name and the regression transform.
export function defineTaskBlock() {
  if(Blockly.Blocks.eidovel_ml_task)return;
  Blockly.Blocks.eidovel_ml_task={init(this:Blockly.Block){
    const select=new Blockly.FieldDropdown(taskTypes.map((name):[string,string]=>[name,name]));
    this.appendValueInput('TABLE').setCheck('Table').appendField(select,'TASK').appendField('using');
    const action=new Blockly.FieldLabel('predict category in');
    const column=new Blockly.FieldTextInput('target');
    this.appendDummyInput('GOAL').appendField(action).appendField(column,'TARGET');
    const scale=this.appendDummyInput('SCALE').appendField('target scale')
      .appendField(new Blockly.FieldDropdown([['Original','None'],['log(1 + y)','Log1p']]),'TRANSFORM');
    const update=(task:string)=>{
      const group=task==='Clustering',regression=task==='Regression';
      action.setValue(group?'group similar rows · no target':regression?'predict number in':'predict category in');
      column.setVisible(!group);
      scale.setVisible(regression);
      this.setTooltip(group?'Use K-means to group similar rows without a target column. Connect this task to Features or Fit.':
        (regression?'Predict a numeric value. Log scaling learns log(1 + y) and converts predictions back.':'Predict a category, such as a species or a yes/no label.')+
        ' Pick the training table and type the name of the column to predict. Connect this task to Features or Fit.');
    };
    this.setInputsInline(false);
    this.setOutput(true,'LearningTask');
    this.setColour(data);
    update(select.getValue()??taskTypes[0]);
    select.setValidator(next=>{update(next);return next;});
  }};
}

export const competitionDefs=[
  reporter('features',data,'FeatureSet','features for %1 columns %2 row ID %3 shared with (optional) %4',[
    input('DATA',['LearningTask','FeatureSet']),field('FEATURES','*'),field('ID','id'),table('SHARED')],
    'Select comma-separated columns or * for all shared columns. Target, ID and split keys are excluded. Leave ID empty for row order.'),
  reporter('prepare',prep,'Preprocessor','fill %1 scale %2 categories %3',[
    choose('FILL',['Mean','Median','Zero']),choose('SCALE',['Standard','Min-max','None']),choose('ENCODE',['One-hot','Ordinal'])],
    'Numeric imputation, scaling and categorical encoding are fit inside every training fold.'),
  reporter('folds',data,'FoldPlan','%1 × %2 seed %3 group or time %4',[
    choose('SPLIT',foldMethods),number('FOLDS',3,2,20),number('SEED',42,0,2147483647),field('KEY','')],
    'Reuse a validation plan across estimators. Choose a column for Group or Time series.'),
  reporter('kmeans',model,'Estimator','K-means · clusters %1 seed %2',[number('SIZE',3,2,512),number('SEED',42,0,2147483647)],
    'Group similar rows into clusters. Connect to Fit with a Clustering task and no validation folds. Predict Labels returns the group number.'),
  reporter('forest',model,'Estimator','random forest · trees %1 depth %2',[size(24),depth()],'RandomForestClassifier or RandomForestRegressor.'),
  reporter('tree',model,'Estimator','decision tree · depth %1',[depth()],'DecisionTreeClassifier or DecisionTreeRegressor.'),
  reporter('linear',model,'Estimator','linear · C or alpha %1',[strength()],'LogisticRegression uses C for classification. Ridge uses alpha for regression.'),
  reporter('sgd',model,'Estimator','linear SGD · epochs %1',[size(6)],'SGDClassifier with log loss or SGDRegressor. Useful for wide numeric tables and pixels.'),
  reporter('knn',model,'Estimator','nearest neighbors · k %1',[size(5)],'KNeighborsClassifier or KNeighborsRegressor.'),
  reporter('svm',model,'Estimator','linear SVM · C %1',[strength()],'SVC with a linear kernel and probability estimates. Classification only.'),
  reporter('dense',model,'Estimator','dense MLP · hidden units %1 max iterations %2',[size(24),number('ITERATIONS',300,1,5000)],'MLPClassifier or MLPRegressor with one hidden layer. Increase iterations if the optimizer has not converged.'),
  reporter('fit',training,'FittedEstimator','fit %1 on %2 preprocessing %3 validation (optional) %4',[
    input('MODEL','Estimator'),input('DATA',['LearningTask','FeatureSet']),input('PREP','Preprocessor'),input('CV','FoldPlan')],
    'Return a fitted estimator. Without a validation plan it learns from all rows. Connect folds to compute held-out scores.'),
  reporter('ensemble',training,'FittedEstimator','blend models %1 first weight %2 with %3',[
    input('LEFT','FittedEstimator'),weight,input('RIGHT','FittedEstimator')],
    'Combine two fitted models on matching folds. Connect another blend to include more models.'),
  reporter('predict',evaluation,'Table','predict %1 with %2 on %3 name %4',[
    choose('OUTPUT',outputs),predictor(),table(),field('AS','')],
    'Return a table. Use Labels for class names or cluster numbers. Probability uses the second sorted class.'),
  reporter('oof',evaluation,'Table','held-out rows of %1',[predictor()],'Ground truth and out-of-fold predictions in training row order.'),
  reporter('align',evaluation,'Table','align %1 to sample %2 check %3',[table(),table('SAMPLE'),choose('MODE',outputs)],
    'Check IDs and predictions, reorder rows and match the template header. Use Export to write a file.'),
  {type:'eidovel_ml_evaluate',colour:evaluation,previousStatement:null,nextStatement:null,
    message0:'evaluate %1 of %2',args0:[choose('METRIC',[...classMetrics,...continuousMetrics]),predictor()],
    tooltip:'Compare held-out predictions in Terminal, Visuals and Experiments. Reuse models to evaluate another metric.'},
];
