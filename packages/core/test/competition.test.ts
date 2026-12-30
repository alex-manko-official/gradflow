import { describe, expect, it } from 'vitest';
import '@tensorflow/tfjs-backend-cpu';
import { WorkspaceRunner, type AstBlock, type WorkspaceState } from '../src/interpreter';
import { readStudy, studyWorkspace, upgradeStudy } from '../src/studyBlocks';
import { STUDY_EXAMPLES } from '../src/studyExamples';
import { workspaceToPython } from '../src/python';
import { type FitHost, compactFit } from '../src/competition';
import { upgradeBlockTypes } from '../src/compatibility';
import { exportStudy, pythonNotebook } from '../src/notebook';

const demo=STUDY_EXAMPLES[0];
const base={...readStudy(demo.workspace())!,second:'None' as const,sample:''};
const get=(name:string)=>({block:{id:'get_'+name,type:'variables_get',fields:{VAR:{id:'study_'+name}}}});
function steps(s:WorkspaceState) {
  const blocks:AstBlock[]=[];
  for(let b=s.blocks!.blocks![0].next?.block;b;b=b.next?.block)blocks.push(b);
  return blocks;
}
function value(b:AstBlock) {return (b.inputs?.VALUE as {block?:AstBlock})?.block;}
function find(s:WorkspaceState,op:string) {return steps(s).map(value).find(b=>b?.type==='eidovel_ml_'+op)!;}
async function run(state:WorkspaceState,fitCompetition?:FitHost) {
  const writes=new Map<string,string>(),reports:string[]=[];
  let error:Error|undefined;
  const runner=new WorkspaceRunner(state,{
    onReadFile:async({name})=>({name,text:demo.files!.find(f=>f.name===name)!.text}),
    onWriteFile:f=>{writes.set(f.name,f.text);},
    onError:e=>{error=e;},onStudy:r=>reports.push(r.settings.metric),fitCompetition,
  },{isStopped:()=>false,waitIfPaused:async()=>{}});
  try {await runner.run();return {error,writes,reports};}finally{runner.dispose();}
}

describe('Learning tasks',()=>{
  const cluster={...base,model:'K-means' as const,test:'',result:'groups.csv',target:'',features:'Pclass,Fare',
    firstOptions:{model:'K-means' as const,seed:42,size:2,depth:0}};
  it('clusters a single table without a target, validation or a separate test table',async()=>{
    const s=studyWorkspace(cluster);
    expect(find(s,'task').fields).toEqual({TASK:'Clustering'});
    expect(find(s,'fit').inputs?.CV).toBeUndefined();
    expect(readStudy(s)).toMatchObject({model:'K-means',target:'',test:'',firstOptions:{size:2}});
    expect(studyWorkspace(readStudy(s)!)).toEqual(s);
    const {writes,error,reports}=await run(s);
    expect(error).toBeUndefined();
    expect(reports).toEqual([]);
    expect([...writes.keys()]).toEqual(['groups.csv']);
    const [header,...rows]=writes.get('groups.csv')!.trim().split(/\r?\n/);
    expect(header).toBe('PassengerId,cluster');
    expect(rows).toHaveLength(48);
    expect(new Set(rows.map(r=>r.split(',')[1]))).toEqual(new Set(['0','1']));
    const python=exportStudy(cluster,'Study models',false,'py');
    expect(python).toContain('cluster.KMeans(n_clusters=2');
    expect(python).toContain('target=None');
    expect(python).toContain('clone(pipeline).fit(X)');
    expect(python).not.toContain('validation.csv');
    expect(JSON.parse(exportStudy(cluster)).nbformat).toBe(4);
  });
  it('assigns new test rows to learned clusters and preserves their IDs',async()=>{
    const s=studyWorkspace({...cluster,test:base.test,seed:123});
    expect(readStudy(s)?.seed).toBe(123);
    const result=await run(s);
    expect(result.error).toBeUndefined();
    expect(result.writes.get('groups.csv')?.trim().split(/\r?\n/)).toHaveLength(13);
    expect(workspaceToPython(s)).toContain('prediction_table(model, test,');
  });
  it('rejects incompatible models, cross-validation and probability output',async()=>{
    for(const [type,pattern] of [['task',/K-means/],['folds',/disconnect validation/i],['predict',/Labels/]] as const){
      const s=studyWorkspace(cluster);
      if(type==='task')find(s,'task').fields={TASK:'Classification',TARGET:'Survived'};
      if(type==='folds')find(s,'fit').inputs!.CV={block:{id:'cv',type:'eidovel_ml_folds'}};
      if(type==='predict')find(s,'predict').fields!.OUTPUT='Probability';
      expect((await run(s)).error?.message).toMatch(pattern);
      expect(workspaceToPython(s)).toMatch(/^# Competition script incomplete/);
    }
  });
  it('migrates log regression to a regression task with a separate target scale',()=>{
    const s=STUDY_EXAMPLES[1].workspace(),task=find(s,'task');
    expect(task.fields).toMatchObject({TASK:'Regression',TRANSFORM:'Log1p'});
    const original=workspaceToPython(s);
    task.fields!.TASK='Log regression';
    delete task.fields!.TRANSFORM;
    expect(workspaceToPython(s)).toEqual(original);
    upgradeBlockTypes(s.blocks?.blocks);
    expect(task.fields).toMatchObject({TASK:'Regression',TRANSFORM:'Log1p'});
    expect(readStudy(s)?.logTarget).toBe(true);
    task.fields!.TRANSFORM='None';
    const normal=readStudy(s)!;
    expect(normal.logTarget).toBe(false);
    expect(normal.metric).toBe('RMSLE');
    expect(workspaceToPython(studyWorkspace(normal))).toContain('log_target=False');
  });
});

describe('Competition blocks',()=>{
  it('round-trips model and fold-local preprocessing choices into the runtime and Python',async()=>{
    const s=studyWorkspace({...base,model:'Random forest',firstOptions:{model:'Random forest',size:8,depth:4},
      preprocessing:{fill:'Median',scale:'Min-max',encode:'Ordinal'},predictionName:'survival'});
    expect(studyWorkspace(readStudy(s)!)).toEqual(s);
    const code=workspaceToPython(s);
    expect(code).toContain('ensemble.RandomForestClassifier(n_estimators=8, max_depth=4');
    expect(code).toContain('SimpleImputer(strategy="median"');
    expect(code).toContain('MinMaxScaler()');
    expect(code).toContain('OrdinalEncoder(');
    expect(code).toContain('StratifiedKFold(');
    expect(code).not.toContain('cross_validate(');
    expect(JSON.parse(pythonNotebook(code)).cells[4].source).toContain('train_table(');
    let params;
    const result=await run(s,async(job,tick)=>{params=job.spec;return compactFit(job,tick);});
    expect(result.error).toBeUndefined();
    expect(params).toMatchObject({size:8,depth:4,fill:'Median',scale:'Min-max',encode:'Ordinal'});
    expect(result.writes.get('submission.csv')).toMatch(/^PassengerId,survival/);
  });
  it('fits once without validation, then predicts on two different tables without writing any files',async()=>{
    const s=studyWorkspace(base), fit=find(s,'fit');
    delete fit.inputs!.CV;
    delete fit.inputs!.PREP;
    const blocks=steps(s);
    const train=blocks.find(b=>value(b)===fit)!;
    const predict=blocks.find(b=>value(b)?.type==='eidovel_ml_predict')!;
    train.next={block:predict};
    const again=structuredClone(predict);
    again.id='again';
    again.next=null;
    value(again)!.inputs!.TABLE=get('train');
    predict.next={block:again};
    expect(readStudy(s)).toBeUndefined();
    const counts:number[]=[];
    let fits=0;
    const result=await run(s,async(job,tick)=>{
      ++fits;
      if(job.spec.cv)throw Error('Unexpected folds');
      const trained=await compactFit(job,tick);
      return {...trained,predict:t=>{counts.push(t.rows.length);return trained.predict(t);}};
    });
    expect(result.error).toBeUndefined();
    expect(fits).toBe(1);
    expect(counts).toEqual([12,48]);
    expect(result.writes.size).toBe(0);
    expect(result.reports).toEqual([]);
    const code=workspaceToPython(s);
    expect(code).toContain('prediction_table(model, train,');
    expect(code).toContain('prediction_table(model, test,');
    expect(code).not.toContain('.to_csv(');
  });
  it('keeps hand-wired extra evaluations and does not retrain the blend',async()=>{
    const s=demo.workspace();
    const score=steps(s).find(b=>b.type==='eidovel_ml_evaluate')!;
    score.next={block:{...score,id:'metric_2',fields:{METRIC:'Log loss'}}};
    expect(readStudy(s)).toBeUndefined();
    expect(upgradeStudy(s)).toBe(s);
    let fits=0;
    const result=await run(s,(job,tick)=>{fits++;return compactFit(job,tick);});
    expect(result.error).toBeUndefined();
    expect(fits).toBe(2);
    expect(result.reports).toEqual(['Accuracy','Log loss']);
    expect(workspaceToPython(s)).toContain('evaluate_model(model, "Log loss")');
  });
  it('does not score on training rows when validation is disconnected',async()=>{
    const s=studyWorkspace(base);
    delete find(s,'fit').inputs!.CV;
    const result=await run(s);
    expect(result.error?.message).toMatch(/connect validation folds/i);
    expect(result.writes.size).toBe(0);
  });
  it('upgrades the old generator while retaining its output paths',()=>{
    const s=studyWorkspace(base);
    const blocks=steps(s);
    blocks[1].next={block:{
      type:'eidovel_cross_validate',id:'legacy',fields:{TARGET:base.target,ID:base.id,PRED:{id:'study_predictions'},OOF:{id:'study_validation'}},
      inputs:{TRAIN:get('train'),TEST:get('test')},next:{block:blocks.at(-2)!},
    }};
    expect(readStudy(upgradeStudy(s))).toMatchObject({train:base.train,result:base.result,target:base.target});
    expect(workspaceToPython(s)).toContain('make_pipeline(');
    expect(JSON.stringify(upgradeStudy(s))).not.toContain('eidovel_cross_validate');
  });
  it('disables script downloads for broken connections and unsupported steps',()=>{
    const s=studyWorkspace(base);
    delete find(s,'fit').inputs!.MODEL;
    expect(workspaceToPython(s)).toMatch(/^# Competition script incomplete\n# Connect model/i);
    const t=demo.workspace();
    steps(t).at(-1)!.next={block:{type:'eidovel_train',id:'neural'}};
    expect(workspaceToPython(t)).toMatch(/^# Competition script incomplete/);
  });
  it('preserves a custom MLP iteration budget in Blocks and the exported script',()=>{
    const s=studyWorkspace({...base,model:'Dense',firstOptions:{model:'Dense',size:32,depth:10,iterations:900}});
    expect(readStudy(s)?.firstOptions).toMatchObject({model:'Dense',size:32,iterations:900});
    expect(workspaceToPython(s)).toContain('MLPClassifier(hidden_layer_sizes=(32,), max_iter=900');
  });
  it('protects input files and keeps invalid field values out of the script',()=>{
    const code=workspaceToPython(studyWorkspace({...base,result:base.train}));
    expect(code).toMatch(/^# Competition script incomplete/);
    const s=studyWorkspace(base);
    const first=steps(s)[0];
    first.next={block:{type:'eidovel_set',id:'bad_date',fields:{NAME:{id:'computed'}},inputs:{
      VALUE:{block:{type:'eidovel_date_part',id:'invalid',fields:{OP:'year; print(9)'},inputs:{TABLE:get('train')}}},
    },next:first.next}};
    expect(workspaceToPython(s)).toMatch(/Choose a calendar field/);
    expect(workspaceToPython(s)).not.toContain('print(9)');
  });
  it.each([['Group','GroupKFold'],['Time series','TimeSeriesSplit']] as const)('compiles %s with its key', (split,name)=>{
    const code=workspaceToPython(studyWorkspace({...base,model:'SGD',split,key:'Pclass'}));
    expect(code).toContain(name+'(n_splits=3)');
    expect(code).toContain('linear_model.SGDClassifier(');
    expect(code).toContain('folds, "Pclass")');
  });
});
