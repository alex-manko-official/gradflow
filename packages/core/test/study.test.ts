import { describe, expect, it } from 'vitest';
import '@tensorflow/tfjs-backend-cpu';
import { EXAMPLES } from '../src/examples';
import { WorkspaceRunner } from '../src/interpreter';
import { parseDataFile, exportDataFile } from '../src/dataFiles';
import { STUDY_EXAMPLES } from '../src/studyExamples';
import { readStudy, studyWorkspace } from '../src/studyBlocks';
import { runStudy, defaultStudy } from '../src/study';
import { scoreRows, validationFolds } from '../src/validation';
import { submission, blend } from '../src/submission';
import { estimators } from '../src/estimators';
import { evalDataOp, isDataOp, profile, correlation } from '../src/dataOps';
import { exportStudy } from '../src/notebook';
import type { Table, Value } from '../src/ir';
const csv=(text:string)=>parseDataFile(text,'csv') as Table;

describe('Data programs',()=>{
  it.each(STUDY_EXAMPLES)('runs $name from the same blocks as Studio',async demo=>{
    const state=demo.workspace(), plan=readStudy(state)!;
    expect(plan).toBeDefined();
    expect(readStudy(studyWorkspace(plan))).toEqual(plan);
    const files=new Map(demo.files!.map(f=>[f.name,f.text]));
    let error:Error|undefined, scored=0;
    const runner=new WorkspaceRunner(state,{
      onReadFile:async ({name})=>({name,text:files.get(name)!}),
      onWriteFile:file=>{files.set(file.name,file.text);},
      onError:e=>{error=e;},
      onStudy:report=>{scored=report.scored;expect(report.scores.every(m=>Number.isFinite(m.score))).toBe(true);},
    },{isStopped:()=>false,waitIfPaused:async()=>{}});
    try{
      await runner.run();
      expect(error).toBeUndefined();
      expect(scored).toBe(48);
      const result=csv(files.get('submission.csv')!),sample=csv(files.get(plan.sample)!);
      expect(result.columns).toEqual(sample.columns);
      expect(result.rows.map(r=>r[0])).toEqual(sample.rows.map(r=>r[0]));
      expect(csv(files.get('validation.csv')!).rows).toHaveLength(48);
      if(demo.id==='spaceship')expect(result.rows.every(r=>['True','False'].includes(String(r[1])))).toBe(true);
      if(demo.id==='titanic')expect(result.rows.every(r=>r[1]===0||r[1]===1)).toBe(true);
      if(demo.id==='house-prices')expect(result.rows.every(r=>Number(r[1])>=0)).toBe(true);
      if(demo.id==='photo-submission')expect(result.rows.every(r=>Number(r[1])>=0&&Number(r[1])<=1)).toBe(true);
      const notebook=JSON.parse(exportStudy(plan));
      expect(notebook.nbformat).toBe(4);
      expect(notebook.cells.filter((c:{cell_type:string})=>c.cell_type==='code')).toHaveLength(4);
    }finally{runner.dispose();}
  });
  it('connects a neural model to validation, predictions, template matching and CSV export',async()=>{
    const ex=EXAMPLES.find(e=>e.id==='neural-submission')!;
    const files=new Map(ex.files!.map(f=>[f.name,f.text]));
    let error:Error|undefined;
    const runner=new WorkspaceRunner(ex.workspace(),{
      onReadFile:async({name})=>({name,text:files.get(name)!}),
      onWriteFile:file=>{files.set(file.name,file.text);},onError:e=>{error=e;},
    },{isStopped:()=>false,waitIfPaused:async()=>{}});
    try{
      await runner.run();
      expect(error).toBeUndefined();
      const out=csv(files.get('submission.csv')!);
      expect(out.columns).toEqual(['ImageId','Label']);
      expect(out.rows).toHaveLength(12);
      expect(out.rows[0][0]).toBe(12);
      expect(out.rows.every(row=>[0,1,2].includes(Number(row[1])))).toBe(true);
    }finally{runner.dispose();}
  });
  it('refuses to infer a portable program after custom preprocessing',()=>{
    const s=STUDY_EXAMPLES[0].workspace();
    const first=s.blocks!.blocks![0].next!.block;
    first.next={block:{type:'eidovel_show',id:'custom',next:first.next}};
    expect(readStudy(s)).toBeUndefined();
  });
  it('protects input files and keeps filenames in data, not code',()=>{
    const plan=readStudy(STUDY_EXAMPLES[0].workspace())!;
    expect(()=>exportStudy({...plan,result:plan.train})).toThrow(/distinct/);
    expect(()=>exportStudy({...plan,result:'../file.csv'})).toThrow();
    expect(exportStudy({...plan,target:'x\nprint(7)'},'XGBoost',true,'py')).not.toContain('\nprint(7)');
    expect(()=>exportStudy(plan,'LightGBM',true)).toThrow(/GPU/);
  });
  it.each([...estimators])('fits %s with missing values and unseen categories',async model=>{
    const train=csv('id,x,z,target\n1,0,A,no\n2,1,B,yes\n3,0,A,no\n4,1,B,yes\n5,,A,no\n6,1,B,yes');
    const test=csv('x,id,z\n0,003,other\n1,001,B');
    const s={...defaultStudy,model,output:'All classes' as const};
    const a=await runStudy(train,test,s),b=await runStudy(train,test,s);
    expect(a).toEqual(b);
    expect(a.predictions.columns).toEqual(['id','no','yes']);
    expect(a.predictions.rows[0][0]).toBe('003');
    expect(a.validation.rows.map(r=>r[0])).toEqual([1,2,3,4,5,6]);
    for(const [,p,q] of a.predictions.rows)expect(Number(p)+Number(q)).toBeCloseTo(1);
  });
  it('keeps test statistics out of training and excludes the label and ID',async()=>{
    const train=csv('id,x,target\n1,2,0\n2,3,1\n3,,0\n4,7,1\n5,2,0\n6,8,1');
    const test=csv('id,x\n10,5'),s={...defaultStudy,model:'Linear' as const};
    const a=await runStudy(train,test,s);
    const b=await runStudy(train,csv('id,x\n10,5\n11,1e15'),s);
    expect(a.validation).toEqual(b.validation);
    expect(a.predictions.rows[0]).toEqual(b.predictions.rows[0]);
    expect(a.report.features).toBe(1);
    await expect(runStudy(train,test,{...s,features:'target'})).rejects.toThrow(/Remove target/);
    await expect(runStudy(train,test,{...s,features:'id'})).rejects.toThrow(/Remove target/);
  });
});

describe('fold boundaries and metrics',()=>{
  const y=[0,0,0,0,1,1,1,1];
  it('holds out each row once and balances stratified folds',()=>{
    const folds=validationFolds(y,'Stratified',4,13);
    expect(folds.flatMap(f=>f.valid).sort()).toEqual(y.map((_,i)=>i));
    for(const {train,valid} of folds){
      expect(valid.map(i=>y[i])).toEqual([0,1]);
      expect(train.some(i=>valid.includes(i))).toBe(false);
    }
    expect(()=>validationFolds(y,'Stratified',5,4)).toThrow(/at least/);
  });
  it('keeps people together and never learns from a future or tied date',()=>{
    const keys=[5,3,4,2,1,1,3,5];
    for(const split of ['Group','Time series'] as const){
      for(const {train,valid} of validationFolds(y,split,3,42,keys)){
        const before=train.map(i=>keys[i]),after=valid.map(i=>keys[i]);
        expect(before.some(t=>after.includes(t))).toBe(false);
        if(split==='Time series')expect(Math.max(...before)).toBeLessThan(Math.min(...after));
      }
    }
  });
  it('handles ranking ties, macro scores, binary overlap and regression',()=>{
    const t=[0,1,0,1],p=[[.9,.1],[.6,.4],[.65,.35],[.2,.8]];
    expect(scoreRows('ROC-AUC',t,p)).toBe(1);
    expect(scoreRows('ROC-AUC',t,t.map(()=>[.5,.5]))).toBe(.5);
    expect(scoreRows('mAP',t,p)).toBe(1);
    expect(scoreRows('Precision',t,p)).toBe(1);
    expect(scoreRows('Recall',t,p)).toBe(.5);
    expect(scoreRows('Accuracy',t,p)).toBe(.75);
    expect(scoreRows('IoU',t,p)).toBe(.5);
    expect(scoreRows('F1',t,p)).toBeCloseTo(2/3);
    expect(scoreRows('Dice',t,p)).toBeCloseTo(2/3);
    expect(scoreRows('Log loss',t,p)).toBeCloseTo(-Math.log(.9*.4*.65*.8)/4);
    expect(scoreRows('RMSE',[1,3],[[2],[2]])).toBe(1);
    expect(scoreRows('R²',[1,3],[[2],[2]])).toBe(0);
    expect(scoreRows('RMSLE',[1],[[3]])).toBeCloseTo(Math.log(2));
    expect(()=>scoreRows('RMSLE',[-1],[[2]])).toThrow();
    expect(()=>scoreRows('Accuracy',[0],[[.7,.7]])).toThrow();
  });
});

describe('data integrity',()=>{
  const sample=csv('id,y\n001,0\n002,0');
  it('aligns by exact ID and rejects invalid outputs',()=>{
    const pred=csv('y,id\n0.1,002\n0.8,001');
    expect(submission(pred,sample,'id','Probability').rows).toEqual([['001',.8],['002',.1]]);
    expect(blend(sample,pred,'id',.25).rows[0][1]).toBeCloseTo(.6);
    for(const bad of ['001,1\n001,0','003,1\n002,0','001,1','001,\n002,1','001,2\n002,1']){
      expect(()=>submission(csv('id,y\n'+bad),sample,'id','Probability')).toThrow();
    }
  });
  it('preserves CSV semantics on packed rows and falls back on quoted cells',()=>{
    const names=Array.from({length:36},(_,i)=>'p'+i).join(',');
    const line=Array.from({length:36},(_,i)=>i).join(',');
    const t=csv([names,line,line.replace('0,','"00",'),line.replace('0,','512,')].join('\r\n'));
    expect(t.rows.map(r=>r[0])).toEqual([0,'00',512]);
    expect(csv(exportDataFile(t,'csv'))).toEqual(t);
    expect(()=>csv(names+'\n'+line+',')).toThrow(/expected/);
  });
  it('profiles, joins, aggregates, filters and transforms without mutating input',()=>{
    const t=csv('id,x,y,day\nA,2,0,2024-01-03\nB,4,1,2023-02-01\nB,6,3,2023-04-04');
    const run=(type:string,fields:Record<string,string>,extra:Record<string,Value>={})=>{
      const name='eidovel_'+type;
      expect(isDataOp(name)).toBe(true);
      return evalDataOp({type:name,id:'op',fields},(key,fallback)=>key==='TABLE'?t:extra[key]??fallback) as Table;
    };
    expect(profile(t)[1]).toMatchObject({mean:4,distinct:3});
    expect(correlation(t,'x','y')).toBeGreaterThan(.9);
    expect(run('group',{COLUMN:'id',B:'x',OP:'mean',AS:'avg'}).rows).toEqual([['A',2],['B',5]]);
    expect(run('join',{COLUMN:'id',B:'id',OP:'left'},{OTHER:csv('id,z\nB,5')}).rows[0].at(-1)).toBeNull();
    expect(run('filter',{COLUMN:'x',OP:'>',VALUE:'3'}).rows).toHaveLength(2);
    expect(run('deduplicate',{COLUMN:'id'}).rows).toHaveLength(2);
    expect(run('date_part',{COLUMN:'day',OP:'month',AS:'month'}).rows[1].at(-1)).toBe(2);
    expect(run('compute',{COLUMN:'x',B:'y',OP:'÷',AS:'ratio'}).rows[0].at(-1)).toBeNull();
    expect(run('clip',{COLUMN:'x',MIN:'3',MAX:'5'}).rows[0][1]).toBe(3);
    expect(run('encode',{COLUMN:'id',B:'y',OP:'target mean',AS:'code'}).rows.map(r=>r.at(-1))).toEqual([2,3,1]);
    expect(t.rows[0][1]).toBe(2);
  });
});
