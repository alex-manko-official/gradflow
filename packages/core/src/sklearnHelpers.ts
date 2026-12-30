export const readCsvPython=String.raw`def input_file(name):
    path = Path(name)
    if not path.is_file():
        choices = [p for p in Path("/kaggle/input").rglob("*") if p.is_file() and p.name == name]
        if len(choices) != 1:
            raise FileNotFoundError(f"Expected exactly one {name}. Check the input files.")
        path = choices[0]
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = stream.readline()
    sep = max([",", ";", "\t"], key=lambda d: len(next(csv.reader([header], delimiter=d))))
    data = pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    data = data.replace(r"^\s*$", np.nan, regex=True)
    for name in data:
        raw = data[name].dropna()
        # Preserve text IDs such as 00123 and numbers larger than exact JS integers.
        if len(raw) and not raw.str.match(r"^[+-]?0\d|^[+-]?\d{16,}$").any():
            numbers = pd.to_numeric(data[name], errors="coerce")
            if numbers.notna().sum() == len(raw):
                data[name] = numbers
    return data`;

export const modelPython=String.raw`def train_table(data, pipeline, cv=None, key=""):
    table, target, task = data.table, data.target, data.task
    skip = {target, data.id, key}
    if data.columns == "*":
        names = [s for s in table if s not in skip and (data.shared is None or s in data.shared)]
    else:
        names = [s.strip() for s in data.columns.split(",")]
    if not names or skip.intersection(names) or len(names) != len(set(names)):
        raise ValueError("Check feature names. Exclude target, ID and split keys.")
    if task != "Classification" and isinstance(cv, StratifiedKFold):
        raise ValueError("Choose a non-stratified split for regression")
    if task == "Clustering":
        models, oof, fold = fit_models(pipeline, frame(table, names), None, task, cv)
        return SimpleNamespace(data=data, y=None, classes=[], fold=fold, oof=oof,
                               predict=lambda t: predict_models(models, frame(t, names), task))
    values = table[target]
    if values.isna().any():
        raise ValueError("Missing targets")
    classes = []
    if task == "Classification":
        classes = sorted(values.unique().tolist())
        try:
            classes = sorted(classes, key=float)
        except ValueError:
            pass
        if not 2 <= len(classes) <= 100:
            raise ValueError("Expected 2–100 classes")
        y = pd.Categorical(values, categories=classes).codes.astype(int)
        if isinstance(cv, StratifiedKFold) and np.bincount(y).min() < cv.n_splits:
            raise ValueError("Too few examples per class for this split")
    else:
        y = values.to_numpy(dtype=float)
        if data.log_target and min(y) < 0:
            raise ValueError("Log scaling needs nonnegative targets")
    groups = table[key].to_numpy() if key else None
    if groups is not None and pd.isna(groups).any():
        raise ValueError("Missing validation keys")
    models, oof, fold = fit_models(pipeline, frame(table, names), y, task, cv, groups, data.log_target)
    return SimpleNamespace(data=data, y=y, classes=classes, fold=fold, oof=oof,
                           predict=lambda t: predict_models(models, frame(t, names), task, data.log_target))`;

export const blendPython=String.raw`def blend_models(left, right, weight):
    if (left.data.table is not right.data.table or left.data.target != right.data.target
            or left.data.task != right.data.task or not np.array_equal(left.fold, right.fold)):
        raise ValueError("Use the same train rows, target and folds")
    mix = lambda a, b: weight * a + (1 - weight) * b
    return SimpleNamespace(data=left.data, y=left.y, classes=left.classes, fold=left.fold,
                           oof=mix(left.oof, right.oof), parts=(left, right),
                           predict=lambda t: mix(left.predict(t), right.predict(t)))`;

export const predictionPython=String.raw`def prediction_table(model, table, mode, name=""):
    data = model.data
    clustering = data.task == "Clustering"
    if clustering and mode != "Labels":
        raise ValueError("Use Labels for cluster numbers")
    if not clustering and (mode == "Values") != (not model.classes):
        raise ValueError("Use Values for regression and labels or probabilities for classification")
    if data.id:
        ids = table[data.id].to_numpy()
    else:
        ids = np.arange(1, len(table) + 1)
    if pd.isna(ids).any() or not pd.Index(ids).is_unique:
        raise ValueError("Missing or duplicate test IDs")
    p = model.predict(table)
    if not np.isfinite(p).all():
        raise ValueError("Invalid prediction")
    if mode == "All classes":
        result = pd.DataFrame(p, columns=list(map(str, model.classes)))
    else:
        if clustering:
            values = p[:, 0].astype(int)
        elif mode == "Probability":
            if len(model.classes) != 2:
                raise ValueError("Probability needs two classes")
            values = np.clip(p[:, 1], 0, 1)
        elif mode == "Values":
            values = p[:, 0]
        else:
            values = np.asarray(model.classes)[p.argmax(axis=1)]
        result = pd.DataFrame({name or data.target or "cluster": values})
    result.insert(0, data.id or "Id", ids)
    result.attrs["row_ids"] = not data.id
    return result`;

export const oofPython=String.raw`def held_out(model):
    idx = np.flatnonzero(model.fold > 0)
    if not len(idx):
        raise ValueError("Connect validation folds to Fit")
    frame = pd.DataFrame({"row": idx + 1, "fold": model.fold[idx],
                          "actual": model.data.table[model.data.target].to_numpy()[idx]})
    names = [f"p({c})" for c in model.classes] or ["prediction"]
    frame[names] = model.oof[idx]
    return frame`;

export const alignPython=String.raw`def align_predictions(pred, sample, mode, key="", rename=False):
    sample = pred if sample is None else sample
    if len(pred) != len(sample) or len(pred.columns) != len(sample.columns) or not len(pred):
        raise ValueError("Prediction dimensions differ from the template")
    output = pred.copy()
    key = key or output.columns[0]
    if rename and pred.attrs.get("row_ids"):
        key = sample.columns[0]
        output = output.rename(columns={output.columns[0]: key})
        if set(output[key].astype(str)) != set(sample[key].astype(str)):
            output[key] = sample[key].to_numpy()
    if rename and len(output.columns) == 2:
        output = output.rename(columns={output.columns[1]: next(c for c in sample if c != key)})
    if set(output.columns) != set(sample.columns):
        raise ValueError("Check prediction columns")
    for t in (output, sample):
        if t[key].isna().any() or not t[key].astype(str).is_unique:
            raise ValueError("Missing or duplicate ID")
    output.index = output[key].astype(str)
    output = output.loc[sample[key].astype(str), sample.columns].reset_index(drop=True)
    output[key] = sample[key].to_numpy()
    if output.isna().any().any():
        raise ValueError("Missing prediction")
    if mode != "Labels":
        p = output.drop(columns=key).to_numpy(dtype=float)
        if not np.isfinite(p).all() or mode != "Values" and ((p < 0) | (p > 1)).any():
            raise ValueError("Invalid prediction")
        if mode == "All classes" and not np.allclose(p.sum(axis=1), 1):
            raise ValueError("Class probabilities must sum to one")
    return output`;

export const scorePython=String.raw`def score_predictions(y, p, metric):
    y = np.asarray(y)
    p = np.asarray(p, dtype=float)
    regression = metric in ("RMSE", "MAE", "RMSLE", "R²")
    if regression != (p.shape[1] == 1):
        raise ValueError("Check prediction columns for the selected metric")
    if not regression and (not np.allclose(p.sum(axis=1), 1) or (p < 0).any() or (p > 1).any()):
        raise ValueError("Use class probabilities summing to one")
    if metric == "RMSE":
        return np.sqrt(metrics.mean_squared_error(y, p[:, 0]))
    if metric == "RMSLE":
        if (p < 0).any() or (y < 0).any():
            raise ValueError("RMSLE needs nonnegative targets and predictions")
        return np.sqrt(metrics.mean_squared_log_error(y, p[:, 0]))
    if metric == "MAE":
        return metrics.mean_absolute_error(y, p[:, 0])
    if metric == "R²":
        return metrics.r2_score(y, p[:, 0]) if len(y) > 1 else float(y[0] == p[0, 0])
    n = p.shape[1]
    if metric == "Log loss":
        return metrics.log_loss(y, p, labels=np.arange(n))
    if metric in ("mAP", "ROC-AUC"):
        fn = metrics.average_precision_score if metric == "mAP" else metrics.roc_auc_score
        return np.mean([fn(y == c, p[:, c]) for c in ([1] if n == 2 else range(n))])
    label = np.argmax(p, axis=1)
    if metric == "Accuracy":
        return metrics.accuracy_score(y, label)
    fn = {"F1": metrics.f1_score, "Precision": metrics.precision_score, "Recall": metrics.recall_score,
          "Dice": metrics.f1_score, "IoU": metrics.jaccard_score}[metric]
    return fn(y, label, labels=np.arange(n), average="binary" if n == 2 else "macro", zero_division=0)

def evaluate_model(model, metric):
    valid = model.fold > 0
    if not valid.any():
        raise ValueError("Connect validation folds to Fit")
    for i, current in enumerate([*getattr(model, "parts", ()), model], 1):
        score = lambda mask: score_predictions(current.y[mask], current.oof[mask], metric)
        print(i, metric, score(valid), "folds", [score(model.fold == k) for k in np.unique(model.fold[valid])])`;
