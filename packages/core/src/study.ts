import { EidovelError, type Table, type TableCell } from './ir';
import { blank, bestClass, continuous, scoreRows, validationFolds, type FoldMethod, type ScoreName } from './validation';
import { column, submission, uniqueIds, type OutputMode } from './submission';
import { fitEstimator, type Estimator, type Checkpoint } from './estimators';
import { checkSize } from './tableData';

export interface Study {
  target: string;
  id: string;
  features: string;
  model: Estimator | 'K-means';
  second: Estimator | 'None';
  weight: number;
  split: FoldMethod;
  folds: number;
  seed: number;
  key: string;
  metric: ScoreName;
  output: OutputMode;
}
export interface StudyReport {
  settings: Study;
  rows: number;
  scored: number;
  features: number;
  scores: { name: string; folds: number[]; score: number }[];
  classes: string[];
}

export const defaultStudy: Study = { target:'target',id:'id',features:'*',model:'Random forest',second:'None',weight:.5,
  split:'Stratified',folds:3,seed:42,key:'',metric:'Accuracy',output:'Labels' };

export function featureNames(train: Table, test: Table, s: Study) {
  if(s.model!=='K-means')column(train,s.target);
  if (s.target && s.target === s.id) throw new EidovelError('Choose a target different from the row ID.');
  const exclude = [s.target,s.id,...(['Group','Time series'].includes(s.split) ? [s.key] : [])];
  const names = s.features.trim() === '*' ? train.columns.filter(name => !exclude.includes(name) && test.columns.includes(name)) :
    s.features.split(',').map(name => name.trim()).filter(Boolean);
  if (!names.length || new Set(names).size !== names.length) throw new EidovelError('Select at least one shared feature, with no duplicates.');
  for (const name of names) {
    if (exclude.includes(name)) throw new EidovelError('Remove target, ID and split keys from features.');
    column(train,name); column(test,name);
  }
  return names;
}

function category(v: TableCell) { return blank(v) ? '' : String(v); }
const numeric = (v: TableCell) => !blank(v) && Number.isFinite(Number(v));

/** Learn all feature statistics on this fold's training indices only. Unknown categories map to zero.
 * High-cardinality columns use frequency encoding to bound memory. */
export function encoder(train: Table, test: Table, indices: number[], names: string[]) {
  let width = 0;
  const specs = names.map(name => {
    const j = column(train,name), k = column(test,name), offset = width;
    let count = 0, mean = 0, variance = 0, isNumeric = true;
    for (const i of indices) {
      const v = train.rows[i][j];
      if (blank(v)) continue;
      if (!numeric(v)) {isNumeric = false; break;}
      const delta = Number(v) - mean;
      mean += delta / ++count;
      variance += delta * (Number(v) - mean);
    }
    const scale = Math.sqrt(variance / count) || 1;
    const codes = new Map<string,number>();
    if (!isNumeric) for (const i of indices) {
      const key = category(train.rows[i][j]);
      codes.set(key,(codes.get(key) ?? 0)+1);
    }
    const oneHot = codes.size > 0 && codes.size <= 32;
    if (oneHot) {
      let c = 0;
      for (const key of codes.keys()) codes.set(key,c++);
    }
    width += oneHot ? codes.size : 1;
    return {j,k,offset,isNumeric,mean,scale,codes,oneHot};
  });
  if (indices.length * width > 40_000_000 || width > 8192) throw new EidovelError('Too many encoded features. Select a smaller set or export a notebook.');
  return (row: TableCell[], isTest=false) => {
    const out = new Float32Array(width);
    for (let l=0;l<specs.length;l++) {
      const f = specs[l], v = row[isTest ? f.k : f.j];
      if (f.isNumeric) {
        if (numeric(v)) out[f.offset] = Math.min(8, Math.max(-8,(Number(v)-f.mean)/f.scale));
      } else {
        const c = f.codes.get(category(v));
        if (c !== undefined) {
          if (f.oneHot) out[f.offset+c] = 1;
          else out[f.offset] = c/indices.length;
        }
      }
    }
    return out;
  };
}

export async function runStudy(train: Table, test: Table, s: Study, sample?: Table,
    progress: (message:string) => void = () => {}, tick: Checkpoint = async () => {}) {
  if(s.model==='K-means')throw new EidovelError('Connect K-means to Fit in a clustering program.');
  const names = featureNames(train,test,s), regression = continuous(s.metric);
  if (!test.rows.length || !train.rows.length) throw new EidovelError('Provide nonempty training and test files.');
  if (s.id) uniqueIds(test,s.id);
  if (sample && sample.rows.length !== test.rows.length) throw new EidovelError('Test and template row counts differ.');
  const outId = s.id || sample?.columns[0] || 'Id';
  if (sample) uniqueIds(sample,outId);
  if (regression && s.split === 'Stratified') throw new EidovelError('Choose K-fold, Group or Time series for regression.');
  if (regression !== (s.output === 'Values')) throw new EidovelError('Use Values for regression and labels or probabilities for classification.');
  if (!Number.isFinite(s.weight) || s.weight < 0 || s.weight > 1) throw new EidovelError('Choose a model weight from 0 to 1.');
  const target = column(train,s.target), values = train.rows.map(row => row[target]);
  if (values.some(blank)) throw new EidovelError('Fill or remove rows with missing targets.');
  const classes = regression ? [] : [...new Set(values.map(String))];
  if (classes.every(numeric)) classes.sort((a,b)=>Number(a)-Number(b));
  else classes.sort();
  if (!regression && (classes.length < 2 || classes.length > 100)) throw new EidovelError('Use 2–100 classes or select a regression metric.');
  if (s.output === 'Probability' && classes.length !== 2) throw new EidovelError('Probability requires two classes. Use All classes for multiclass.');
  const classValues = classes.map(c=>values.find(v=>String(v)===c)!);
  const labels = values.map(v => regression ? Number(v) : classes.indexOf(String(v)));
  if (labels.some(v => !Number.isFinite(v) || (s.metric === 'RMSLE' && v<0))) throw new EidovelError('Check numeric targets. RMSLE needs nonnegative values.');
  const key = ['Group','Time series'].includes(s.split) ? column(train,s.key) : -1;
  const splits = validationFolds(labels,s.split,s.folds,s.seed,key<0 ? undefined : train.rows.map(r => r[key]));
  const models: Estimator[] = s.second === 'None' ? [s.model] : [s.model,s.second];
  const scores = models.map(name => ({ name: String(name),folds: [] as number[],score:0 }));
  if (models.length > 1) scores.push({name:'Blend',folds:[],score:0});
  const width = classes.length || 1;
  checkSize(train.rows.length,width+3);
  checkSize(test.rows.length,width+1);
  const targetName = sample && sample.columns.length === 2 ? sample.columns.find(c => c !== outId)! : s.target;
  const headers = [outId,...(s.output === 'All classes' ? classes : [targetName])];
  if (new Set(headers).size !== headers.length || sample && (headers.length !== sample.columns.length || headers.some(c => !sample.columns.includes(c)))) {
    throw new EidovelError('The template must contain an ID and one prediction column, or one column per class.');
  }
  const testIds = test.rows.map((r,i) => s.id ? r[column(test,s.id)] : i+1);
  if (sample && s.id) {
    const ids = uniqueIds(sample,s.id);
    if (testIds.some(id => !ids.has(String(id)))) throw new EidovelError('Test IDs differ from template IDs.');
  } else if (sample) {
    // When the test set has no key, use 1-based ImageId for a permuted 1..n template.
    const ids = uniqueIds(sample,outId);
    if (!testIds.every(id => ids.has(String(id)))) testIds.forEach((_,i) => testIds[i]=sample.rows[i][0]);
  }
  const testSum = test.rows.map(() => Array(width).fill(0) as number[]);
  const oof = scores.map(() => new Array<number[]>(labels.length));
  const foldIndex = labels.map(() => 0);
  const mix = (a:number[],b:number[]) => a.map((v,j) => s.weight*v+(1-s.weight)*b[j]);
  const fitY = s.metric === 'RMSLE' ? labels.map(Math.log1p) : labels;
  for (const [f,split] of splits.entries()) {
    progress('Fold ' + (f+1) + '/' + s.folds + ' · preparing ' + names.length + ' features');
    await tick();
    const transform = encoder(train,test,split.train,names);
    const x = [];
    for (const i of split.train) {
      if (!(x.length % 1024)) await tick();
      x.push(transform(train.rows[i]));
    }
    const y = split.train.map(i => fitY[i]);
    if (!regression && new Set(y).size !== classes.length) throw new EidovelError('A training fold lacks a class. Choose another split or provide more labeled rows.');
    if (models.includes('KNN') && (test.rows.length + split.valid.length)*x.length*x[0].length > 500_000_000) throw new EidovelError('KNN is expensive on this table. Try Linear or export a notebook.');
    for (const [m,model] of models.entries()) {
      progress('Fold ' + (f+1) + '/' + s.folds + ' · ' + model);
      const predict = await fitEstimator(model,x,y,classes.length,s.seed+f*97+m,tick);
      const infer = (row:TableCell[],isTest=false) => {
        const p = predict(transform(row,isTest));
        return s.metric === 'RMSLE' ? [Math.max(0,Math.expm1(p[0]))] : p;
      };
      for (const i of split.valid) {
        foldIndex[i] = f+1;
        oof[m][i] = infer(train.rows[i]);
        if (m) oof[2][i] = mix(oof[0][i],oof[1][i]);
        if (!(i % 512)) await tick();
      }
      const weight = models.length === 1 ? 1 : m ? 1-s.weight : s.weight;
      for (let i=0;i<test.rows.length;i++) {
        if (!(i % 512)) await tick();
        infer(test.rows[i],true).forEach((v,j) => testSum[i][j] += weight*v/s.folds);
      }
    }
    for (const [m,result] of scores.entries()) result.folds.push(scoreRows(s.metric,split.valid.map(i=>labels[i]),split.valid.map(i=>oof[m][i])));
  }
  const valid = labels.map((_,i)=>i).filter(i=>foldIndex[i]);
  scores.forEach((result,m) => result.score = scoreRows(s.metric,valid.map(i=>labels[i]),valid.map(i=>oof[m][i])));
  const report: StudyReport = {settings:s,rows:labels.length,scored:valid.length,features:names.length,scores,classes};
  const probs = (p:number[]) => p.map(v => Math.max(0,Math.min(1,v)));
  const predictions: Table = {kind:'table',columns:headers,rows:testSum.map((p,i) => [testIds[i],...(
    s.output === 'All classes' ? probs(p) : s.output === 'Probability' ? [probs(p)[1]] :
    regression ? p : [classValues[bestClass(p)]])])};
  const validation: Table = {kind:'table',columns:['row','fold','actual',...(regression ? ['prediction'] : classes.map(c=>'p('+c+')'))],
    rows:valid.map(i => [i+1,foldIndex[i],values[i],...oof.at(-1)![i]])};
  return { predictions: submission(predictions,sample,outId,s.output), validation, report };
}
