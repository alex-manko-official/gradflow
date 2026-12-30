import type { FoldOptions, ModelOptions, Preparation } from './competitionConfig';

// Only trusted, predefined Python runs in the worker. User tables are transferred as values.
// The standalone program reuses these definitions with ordinary sklearn objects.
export const sklearnImports=`import numpy as np
import pandas as pd
from sklearn import cluster, ensemble, linear_model, metrics, neighbors, neural_network, svm, tree
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, StandardScaler`;

export function sklearnPrep(p:Preparation) {
  const numeric=p.fill==='Zero'?'strategy="constant", fill_value=0':'strategy="'+p.fill.toLowerCase()+'"';
  const scale=p.scale==='Standard'?', StandardScaler()':p.scale==='Min-max'?', MinMaxScaler()':'';
  const encode=p.encode==='Ordinal'?'OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)':'OneHotEncoder(handle_unknown="ignore", max_categories=64, sparse_output=False)';
  return `ColumnTransformer([
    ("numbers", make_pipeline(SimpleImputer(${numeric}, keep_empty_features=True)${scale}),
     make_column_selector(dtype_include=np.number)),
    ("categories", make_pipeline(SimpleImputer(strategy="constant", fill_value=""), ${encode}),
     make_column_selector(dtype_exclude=np.number)),
])`;
}
export function sklearnEstimator(m:ModelOptions,reg:boolean,seed:number) {
  const suffix=reg?'Regressor':'Classifier',rand='random_state='+seed;
  switch(m.model) {
    case 'K-means':return 'cluster.KMeans(n_clusters='+m.size+', n_init=10, random_state='+(m.seed??42)+')';
    case 'Random forest':return 'ensemble.RandomForest'+suffix+'(n_estimators='+m.size+', max_depth='+m.depth+', '+rand+', n_jobs=1)';
    case 'Decision tree':return 'tree.DecisionTree'+suffix+'(max_depth='+m.depth+', '+rand+')';
    case 'Linear':return reg?'linear_model.Ridge(alpha='+m.size+')':'linear_model.LogisticRegression('+(m.size===1?'':'C='+m.size+', ')+'max_iter=500, '+rand+')';
    case 'SGD':return 'linear_model.SGD'+suffix+'('+(reg?'':'loss="log_loss", ')+'max_iter='+m.size+', tol=None, '+rand+')';
    case 'Dense':return 'neural_network.MLP'+suffix+'(hidden_layer_sizes=('+m.size+',), max_iter='+(m.iterations??300)+', '+rand+')';
    case 'KNN':return 'neighbors.KNeighbors'+suffix+'(n_neighbors='+m.size+')';
    case 'Linear SVM':return 'svm.SVC(C='+m.size+', kernel="linear", probability=True, '+rand+')';
  }
}
export function sklearnCV(cv?:FoldOptions) {
  if(!cv)return 'None';
  switch(cv.split) {
    case 'Time series':return 'TimeSeriesSplit(n_splits='+cv.folds+')';
    case 'Group':return 'GroupKFold(n_splits='+cv.folds+')';
    default:return (cv.split==='Stratified'?'StratifiedKFold':'KFold')+'(n_splits='+cv.folds+', shuffle=True, random_state='+cv.seed+')';
  }
}

export const sklearnFit=String.raw`def frame(table, columns):
    X = table.loc[:, columns].copy()
    for col in X.select_dtypes(exclude=np.number).columns:
        values = X[col].replace(r"^\s*$", np.nan, regex=True)
        numbers = pd.to_numeric(values, errors="coerce")
        if numbers.notna().sum() == values.notna().sum():
            X[col] = numbers.astype(float)
        else:
            X[col] = values.map(lambda v: "" if pd.isna(v) else str(v)).astype(object)
    return X

def predict_one(model, X, task, log_target=False):
    if task == "Classification":
        return model.predict_proba(X)
    values = model.predict(X).reshape(-1, 1)
    return np.maximum(0, np.expm1(values)) if log_target else values

def fit_models(pipeline, X, y, task, cv=None, groups=None, log_target=False):
    if task == "Clustering":
        if cv is not None:
            raise ValueError("Disconnect validation folds for clustering")
        model = clone(pipeline).fit(X)
        return [model], np.empty((0, 0)), np.empty(0, dtype=int)
    target = np.log1p(y) if log_target else y
    width = len(np.unique(y)) if task == "Classification" else 1
    oof = np.zeros((len(X), width))
    fold = np.zeros(len(X), dtype=int)
    if cv is None:
        splits = [(np.arange(len(X)), [])]
    elif isinstance(cv, TimeSeriesSplit):
        times = pd.to_numeric(groups, errors="coerce")
        if np.isnan(times).any():
            times = pd.to_datetime(groups, utc=True)
        ordered, ranks = np.unique(times, return_inverse=True)
        splits = ((np.flatnonzero(np.isin(ranks, a)), np.flatnonzero(np.isin(ranks, b)))
                  for a, b in cv.split(ordered))
    elif isinstance(cv, GroupKFold):
        splits = cv.split(X, y, groups)
    else:
        splits = cv.split(X, y)
    models = []
    for k, (train_idx, valid_idx) in enumerate(splits, 1):
        if width > 1 and len(np.unique(y[train_idx])) != width:
            raise ValueError("A training fold lacks a class. Choose another split.")
        model = clone(pipeline).fit(X.iloc[train_idx], target[train_idx])
        models.append(model)
        if len(valid_idx):
            oof[valid_idx] = predict_one(model, X.iloc[valid_idx], task, log_target)
            fold[valid_idx] = k
    return models, oof, fold

def predict_models(models, X, task, log_target=False):
    if task == "Clustering":
        return models[0].predict(X).reshape(-1, 1)
    return np.mean([predict_one(model, X, task, log_target) for model in models], axis=0)`;
