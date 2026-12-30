import type { StudyProgram } from './studyBlocks';
import { checkFileName } from './files';
import { EidovelError } from './ir';

export const engines = ['Study models','XGBoost','LightGBM','CatBoost'] as const;
export type Engine = typeof engines[number];

const load = String.raw`
from pathlib import Path
import csv
import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.model_selection import KFold, GroupKFold, StratifiedKFold, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

# Run beside the CSVs, or attach a dataset in a Kaggle Notebook.
root = Path('/kaggle/input')
output = Path('/kaggle/working') if root.is_dir() else Path.cwd()
def read(name):
    path = Path(name)
    if not path.is_file():
        matches = [p for p in root.rglob('*') if p.is_file() and p.name == name] if root.is_dir() else []
        if len(matches) != 1:
            raise ValueError(f'Expected one {name}. Check attached files and duplicate names.')
        path = matches[0]
    with path.open(encoding='utf-8-sig', newline='') as stream:
        header = stream.readline()
    delimiter = max([',', ';', '\t'], key=lambda d: len(next(csv.reader([header], delimiter=d))))
    return pd.read_csv(path, sep=delimiter, dtype=str, keep_default_na=False, encoding='utf-8-sig').replace(r'^\s*$', np.nan, regex=True)

train, test = read(cfg['train']), read(cfg['test'])
sample = read(cfg['sample']) if cfg['sample'] else None
target, key, mode, metric = cfg['target'], cfg['key'], cfg['output'], cfg['metric']
method, seed, k = cfg['split'], cfg['seed'], cfg['folds']
identifier = cfg['id'] or (sample.columns[0] if sample is not None else 'Id')
def check_id(df):
    assert df[identifier].notna().all() and df[identifier].is_unique, 'Missing or duplicate IDs'
if sample is not None:
    check_id(sample)
    assert len(sample) == len(test), 'Template length differs from test'
if cfg['id']:
    check_id(test)
    ids = test[identifier].tolist()
else:
    ids = [str(i+1) for i in range(len(test))]
    if sample is not None and set(ids) != set(sample[identifier]):
        ids = sample[identifier].tolist()
if sample is not None:
    assert set(ids) == set(sample[identifier]), 'Template IDs differ from test'

exclude = {cfg['id'], target} | ({key} if method in ('Group', 'Time series') else set())
features = ([c for c in train if c in test and c not in exclude] if cfg['features'] == '*'
            else [c.strip() for c in cfg['features'].split(',')])
assert features and not exclude.intersection(features) and len(features) == len(set(features))
assert train[target].notna().all(), 'Missing targets'
reg = metric in ('RMSE','RMSLE','MAE','R²')
assert reg == (mode == 'Values'), 'Check output mode'
if reg:
    y = train[target].astype(float).to_numpy()
    classes = []
    if metric == 'RMSLE':
        assert min(y) >= 0
else:
    classes = sorted(train[target].unique())
    try:
        classes = sorted(classes, key=float)
    except ValueError:
        pass
    assert len(classes) >= 2 and (mode != 'Probability' or len(classes) == 2)
    y = pd.Categorical(train[target], categories=classes).codes.astype(int)
width = len(classes) or 1
print(len(train), 'training rows,', len(test), 'test rows,', len(features), 'features', classes)
`;

const prepare = String.raw`
def folds():
    if method == 'Stratified':
        assert not reg and np.bincount(y).min() >= k
        return StratifiedKFold(k, shuffle=True, random_state=seed).split(train, y)
    if method == 'K-fold':
        return KFold(k, shuffle=True, random_state=seed).split(train)
    assert train[key].notna().all()
    if method == 'Group':
        return GroupKFold(k).split(train, y, train[key])
    try:
        times = pd.to_numeric(train[key])
    except ValueError:
        times = pd.to_datetime(train[key], utc=True)
    unique = np.sort(times.unique())
    return ((np.flatnonzero(times.isin(unique[a])), np.flatnonzero(times.isin(unique[b])))
            for a,b in TimeSeriesSplit(k).split(unique))

def encode(a, b):
    # Fit every statistic on a. b contains the held-out rows and test rows.
    left, right = {}, {}
    for c in features:
        v = pd.to_numeric(a[c], errors='coerce')
        if v.notna().sum() == a[c].notna().sum():
            mean = v.mean() if v.notna().any() else 0
            std = v.std(ddof=0) if v.notna().any() else 1
            for dest, frame in ((left,a),(right,b)):
                raw = pd.to_numeric(frame[c], errors='coerce').fillna(mean)
                dest[(c,0)] = ((raw-mean)/(std or 1)).clip(-8,8).to_numpy(dtype=np.float32)
        else:
            counts = a[c].fillna('').value_counts(normalize=True)
            for dest, frame in ((left,a),(right,b)):
                raw = frame[c].fillna('')
                if len(counts) <= 32:
                    for label in counts.index:
                        dest[(c,label)] = (raw == label).to_numpy(dtype=np.float32)
                else:
                    dest[(c,0)] = raw.map(counts).fillna(0).to_numpy(dtype=np.float32)
    return np.column_stack(list(left.values())), np.column_stack(list(right.values()))

def estimator(name, n):
    if name == 'XGBoost':
        from xgboost import XGBClassifier, XGBRegressor
        return (XGBRegressor if reg else XGBClassifier)(n_estimators=140, tree_method='hist',
            device='cuda' if gpu else 'cpu', random_state=n)
    if name == 'CatBoost':
        from catboost import CatBoostClassifier, CatBoostRegressor
        return (CatBoostRegressor if reg else CatBoostClassifier)(iterations=140, random_seed=n,
            verbose=False, allow_writing_files=False, task_type='GPU' if gpu else 'CPU')
    if name == 'LightGBM':
        from lightgbm import LGBMClassifier, LGBMRegressor
        return (LGBMRegressor if reg else LGBMClassifier)(n_estimators=140, verbosity=-1, random_state=n)
    from sklearn.linear_model import Ridge, LogisticRegression
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.neural_network import MLPClassifier, MLPRegressor
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
    from sklearn.svm import SVC
    if name == 'Linear':
        return Ridge() if reg else LogisticRegression(max_iter=500,random_state=n)
    if name == 'Decision tree':
        return (DecisionTreeRegressor if reg else DecisionTreeClassifier)(max_depth=10, random_state=n)
    if name == 'Random forest':
        return (RandomForestRegressor if reg else RandomForestClassifier)(n_estimators=24, max_depth=10, random_state=n)
    if name == 'KNN':
        return (KNeighborsRegressor if reg else KNeighborsClassifier)(n_neighbors=min(5,len(tr)))
    if name == 'Dense':
        return (MLPRegressor if reg else MLPClassifier)(hidden_layer_sizes=(24,), activation='tanh', random_state=n, max_iter=300)
    assert name == 'Linear SVM' and not reg
    return SVC(kernel='linear', probability=True, random_state=n)
`;

const evaluate = String.raw`
def score(y_true, p):
    if reg:
        if metric == 'R²': return metrics.r2_score(y_true, p[:,0]) if len(y_true)>1 else float(y_true[0] == p[0,0])
        if metric == 'MAE': return metrics.mean_absolute_error(y_true,p[:,0])
        f = metrics.mean_squared_log_error if metric == 'RMSLE' else metrics.mean_squared_error
        return float(np.sqrt(f(y_true,p[:,0])))
    if metric == 'Log loss': return metrics.log_loss(y_true,p,labels=np.arange(width))
    if metric in ('mAP','ROC-AUC'):
        f = metrics.average_precision_score if metric == 'mAP' else metrics.roc_auc_score
        return np.mean([f(y_true == i, p[:,i]) for i in ([1] if width==2 else range(width))])
    label = np.argmax(p, axis=1)
    if metric == 'Accuracy': return metrics.accuracy_score(y_true,label)
    f = {'F1':metrics.f1_score, 'Precision':metrics.precision_score, 'Recall':metrics.recall_score,
         'Dice':metrics.f1_score, 'IoU':metrics.jaccard_score}[metric]
    return f(y_true, label, labels=np.arange(width), average='binary' if width==2 else 'macro', zero_division=0)

models = [engine if engine != 'Study models' else cfg['model']]
if cfg['second'] != 'None':
    models.append(cfg['second'])
oof = np.full((len(models),len(train),width), np.nan)
pred = np.zeros((len(models),len(test),width))
fold_id = np.zeros(len(train), dtype=int)
for fold,(tr,va) in enumerate(folds(),1):
    fold_id[va] = fold
    X, Z = encode(train.iloc[tr], pd.concat([train.iloc[va],test], ignore_index=True))
    for j,name in enumerate(models):
        model = estimator(name, seed+(fold-1)*97+j)
        truth = np.log1p(y[tr]) if metric=='RMSLE' else y[tr]
        if reg:
            scaler = StandardScaler().fit(truth[:,None])
            model.fit(X,scaler.transform(truth[:,None]).ravel())
            p = scaler.inverse_transform(model.predict(Z).reshape(-1,1))
            if metric=='RMSLE':
                p = np.maximum(0,np.expm1(p))
        else:
            assert len(np.unique(truth)) == width, 'A training fold lacks a class. Choose another split.'
            model.fit(X, truth)
            p = model.predict_proba(Z)
        oof[j,va] = p[:len(va)]
        pred[j] += p[len(va):] / k
        print(fold,name,metric,score(y[va],oof[j,va]))
used = fold_id > 0
weights = [cfg['weight'],1-cfg['weight']] if len(models)==2 else [1]
validation = np.average(oof[:,used],axis=0,weights=weights)
prediction = np.average(pred,axis=0,weights=weights)
assert np.isfinite(prediction).all() and np.isfinite(validation).all()
print('OOF',metric,score(y[used],validation))
`;

const save = String.raw`
valid = pd.DataFrame({'row': np.flatnonzero(used)+1, 'fold': fold_id[used], 'actual':train.loc[used,target].to_numpy()})
valid[['prediction'] if reg else [f'p({c})' for c in classes]] = validation
valid.to_csv(output/'validation.csv',index=False)
answer = pd.DataFrame({identifier:ids})
if mode=='All classes':
    assert identifier not in classes and np.allclose(prediction.sum(axis=1),1)
    answer[classes] = prediction
else:
    name = next(c for c in sample if c != identifier) if sample is not None else target
    assert name != identifier
    answer[name] = (prediction[:,0] if reg else prediction[:,1] if mode=='Probability'
                    else np.array(classes)[prediction.argmax(axis=1)])
if sample is not None:
    assert set(sample.columns)==set(answer.columns)
    answer = answer.set_index(identifier).loc[sample[identifier]].reset_index()[sample.columns]
assert len(answer)==len(test) and not answer.isna().any().any()
answer.to_csv(output/cfg['result'],index=False)
print(output/cfg['result'])
print(answer.head())
`;

export function exportStudy(s:StudyProgram, engine:Engine='Study models', gpu=false, format:'py'|'ipynb'='ipynb') {
  const sources=[s.train,s.test,...(s.sample ? [s.sample] : [])];
  const files=[...sources,s.result,'validation.csv'];
  if (files.some(name=>!checkFileName(name) || name!==name.trim() || !name.toLowerCase().endsWith('.csv')) || new Set(files.map(x=>x.toLowerCase())).size!==files.length)
    throw new EidovelError('Use distinct CSV names for inputs and results.');
  if (gpu && !['XGBoost','CatBoost'].includes(engine)) throw new EidovelError('Choose XGBoost or CatBoost for GPU training.');
  const config='import json\ncfg = json.loads('+JSON.stringify(JSON.stringify(s))+')\nengine = '+JSON.stringify(engine)+'\ngpu = '+(gpu?'True':'False');
  const cells=[
    ['Setup',config+load],['Fold-specific preprocessing and models',prepare],['Train and evaluate',evaluate],['Validate and write results',save],
  ];
  const deps='numpy pandas scikit-learn'+(engine==='Study models'?'':' '+engine.toLowerCase());
  if (format==='py') return '# Eidovel · pip install '+deps+'\n'+cells.map(([heading,src])=>'\n# '+heading+'\n'+src.trim()+'\n').join('');
  return JSON.stringify({nbformat:4,nbformat_minor:5,metadata:{kernelspec:{name:'python3',language:'python',display_name:'Python 3'}},
    cells:[{id:'intro',cell_type:'markdown',metadata:{},source:'# Eidovel · Cross-validation\nAttach your input CSVs, then run all cells. Packages: `'+deps+'`.'},
      ...cells.flatMap(([heading,src],i)=>[
        {id:'title-'+i,cell_type:'markdown',metadata:{},source:'## '+heading},
        {id:'step-'+i,cell_type:'code',metadata:{},execution_count:null,outputs:[],source:src.trim()},
      ])]},null,2);
}
