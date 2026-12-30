import type { AstBlock } from './interpreter';
import { foldOptions } from './competitionConfig';
import { sklearnCV } from './sklearn';
import { alignPython,scorePython } from './sklearnHelpers';

const joinTables=String.raw`def join_tables(left, right, key, other, how):
    other = other or key
    right = right.dropna(subset=[other]).copy()
    name = "_join_key"
    while name in left or name in right:
        name += "_"
    def key_text(x):
        if pd.isna(x):
            return None
        return str(int(x)) if isinstance(x, float) and x.is_integer() else str(x)
    left = left.assign(**{name: left[key].map(key_text)})
    right[name] = right.pop(other).map(key_text)
    return left.merge(right, on=name, how=how, suffixes=("", "_right")).drop(columns=name)`;
const prepTable=String.raw`def transform_table(data, cols, ref, op, replacement=None):
    cols = list(data.columns) if cols == "*" else [v.strip() for v in cols.split(",")] if isinstance(cols, str) else cols
    ref = data if ref is None else ref
    t = data.copy()
    if op == "drop_missing":
        return t.dropna(subset=cols).reset_index(drop=True)
    for name in cols:
        values = ref[name]
        if op == "one_hot":
            for value in values.dropna().unique():
                t[f"{name}_{value}"] = (t[name] == value).astype(int)
            t.drop(columns=name, inplace=True)
        elif op == "mean_missing":
            t[name] = t[name].fillna(values.mean())
        elif op == "fill_missing":
            t[name] = t[name].fillna(replacement)
        elif op == "min_max":
            t[name] = (t[name] - values.min()) / ((values.max() - values.min()) or 1)
        elif op == "standardize":
            t[name] = (t[name] - values.mean()) / (values.std(ddof=0) or 1)
    return t`;
const encode=String.raw`def encode_column(t, ref, category, target, out, op):
    ref = t if ref is None else ref
    if op == "label":
        codes = {v: i for i, v in enumerate(ref[category].unique())}
        result = t[category].map(codes).fillna(-1)
    else:
        grouped = ref.groupby(category, dropna=False)[target].agg(["sum", "count"])
        own = t[target] if ref is t else 0
        count = t[category].map(grouped["count"]) - int(ref is t)
        total = t[category].map(grouped["sum"]) - own
        base = (ref[target].sum() - own) / (len(ref) - int(ref is t))
        result = (total / count).where(count > 0, base)
    return t.assign(**{out: result})`;
const partitions=String.raw`def fold_rows(t, cv, target, key, index, part):
    if isinstance(cv, TimeSeriesSplit):
        times = pd.to_numeric(t[key], errors="coerce")
        if times.isna().any():
            times = pd.to_datetime(t[key], utc=True)
        ordered, ranks = np.unique(times, return_inverse=True)
        a, b = list(cv.split(ordered))[index - 1]
        rows = np.flatnonzero(np.isin(ranks, a if part == "train" else b))
    else:
        groups = t[key] if isinstance(cv, GroupKFold) else None
        y = t[target] if isinstance(cv, StratifiedKFold) else None
        rows = list(cv.split(t, y, groups))[index - 1][0 if part == "train" else 1]
    return t.iloc[rows].reset_index(drop=True)`;
const summary=String.raw`def profile_table(t):
    stats = pd.DataFrame({"column": t.columns, "type": ["Number" if pd.api.types.is_numeric_dtype(t[c]) else "Text" for c in t],
                          "missing": t.isna().sum().to_numpy(), "distinct": t.nunique().to_numpy()})
    for key in ["min","mean","max"]:
        stats[key] = t.select_dtypes(include=np.number).agg(key).reindex(t.columns).to_numpy()
    return stats`;

export function pandasExpression(b:AstBlock,arg:(k:string,empty?:string)=>string,use:(s:string)=>void) {
  const f=(k:string)=>String(b.fields?.[k]??'').trim();
  const q=(k:string)=>JSON.stringify(f(k));
  const names=(k:string)=>JSON.stringify(f(k).split(',').map(x=>x.trim()));
  const t=arg('TABLE','None'),a=q('COLUMN'),other=q('B'),op=f('OP');
  const left=t+'['+a+']';
  const add=(code:string)=>t+'.assign(**{'+q('AS')+': '+code+'})';
  const reset='.reset_index(drop=True)';
  switch(b.type.slice(8)) {
    case 'table_rows':return t+'.values.tolist()';
    case 'table_columns':return 'list('+t+'.columns)';
    case 'table_column':return t+'['+arg('COLUMN')+'].tolist()';
    case 'table_select':use('def select_columns(t, names):\n    if names == "*": return t.copy()\n    return t[[x.strip() for x in names.split(",")] if isinstance(names, str) else names].copy()');return 'select_columns('+t+', '+arg('COLUMNS')+')';
    case 'table_from_rows':return 'pd.DataFrame('+arg('ROWS')+', columns='+arg('COLUMNS')+'.split(","))';
    case 'profile':use(summary);return 'profile_table('+t+')';
    case 'correlation':return left+'.corr('+t+'['+other+'])';
    case 'join':use(joinTables);return 'join_tables('+[t,arg('OTHER'),a,other,q('OP')].join(', ')+')';
    case 'group':return t+'.groupby('+a+', sort=False, dropna=False)'+(op==='count'?'.size()':'['+other+'].agg('+q('OP')+')')+'.reset_index(name='+q('AS')+')';
    case 'deduplicate':return t+'.drop_duplicates('+(f('COLUMN')==='*'?'':names('COLUMN'))+')'+reset;
    case 'filter': {
      const mode=({'>':'>','<':'<','≥':'>=','≤':'<=','=':'==','≠':'!='} as Record<string,string>)[op];
      if(!['>','<','≥','≤','=','≠','contains','missing','present'].includes(op))throw new Error('Choose a filter operator.');
      const check=op==='present'?left+'.notna()':op==='missing'?left+'.isna()':op==='contains'?left+'.astype(str).str.contains('+q('VALUE')+', regex=False)':
        ['=','≠'].includes(op)?left+'.astype(str) '+mode+' '+q('VALUE'):'pd.to_numeric('+left+') '+mode+' float('+q('VALUE')+')';
      return t+'.loc['+(op==='missing'?'':left+'.notna() & ')+'('+check+')]'+reset;
    }
    case 'compute': {
      if(!['+','−','×','÷'].includes(op))throw new Error('Choose a column operation.');
      const calc=({'+':'+','−':'-','×':'*','÷':'/'} as Record<string,string>)[op];
      return add('('+left+' '+calc+' ('+t+'['+other+'] if '+other+' in '+t+' else float('+other+'))).replace([np.inf, -np.inf], np.nan)');
    }
    case 'date_part':
      if(!['year','month','day','weekday'].includes(op))throw new Error('Choose a calendar field.');
      return add('pd.to_datetime('+left+', utc=True).dt.'+(op==='weekday'?'dayofweek.add(1).mod(7)':op));
    case 'clip':return t+'.assign(**{'+a+': '+left+'.clip(float('+q('MIN')+'), float('+q('MAX')+'))})';
    case 'encode':use(encode);return 'encode_column('+[t,arg('REFERENCE','None'),a,other,q('AS'),q('OP')].join(', ')+')';
    case 'submission':use(alignPython);return 'align_predictions('+[t,arg('OTHER','None'),q('MODE'),a].join(', ')+')';
    case 'blend':use(alignPython);use('def blend_tables(a, b, key, w):\n    aligned = align_predictions(b, a, "Values", key)\n    cols = a.columns.drop(key)\n    result = a.copy()\n    result[cols] = a[cols] * w + aligned[cols] * (1-w)\n    return result');
      return 'blend_tables('+[t,arg('OTHER'),a,'float('+q('WEIGHT')+')'].join(', ')+')';
    case 'fold_rows':use(partitions);return 'fold_rows('+[t,sklearnCV(foldOptions(b)),q('TARGET'),q('KEY'),arg('INDEX','1'),q('PART')].join(', ')+')';
    case 'score':use(scorePython);return 'score_predictions('+left+', '+arg('OTHER')+(f('B')==='*'?'':'['+names('B')+']')+', '+q('METRIC')+')';
    case 'table_standardize':case 'table_one_hot':case 'table_fill_missing':case 'table_mean_missing':case 'table_drop_missing':case 'table_min_max':
      use(prepTable);return 'transform_table('+[t,arg('COLUMNS','"*"'),arg('REFERENCE','None'),JSON.stringify(b.type.slice(14)),arg('VALUE','None')].join(', ')+')';
  }
}
