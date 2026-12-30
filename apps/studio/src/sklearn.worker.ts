import type { PyodideInterface } from 'pyodide';
import type { FitSpec } from '@eidovel/core';
import { sklearnImports, sklearnFit, sklearnEstimator, sklearnPrep, sklearnCV } from '../../../packages/core/src/sklearn';

let runtime:Promise<PyodideInterface>|undefined;
async function initialize(url:string) {
  const {loadPyodide}=await import(/* @vite-ignore */ url+'pyodide.mjs');
  const py:PyodideInterface=await loadPyodide({indexURL:url});
  await py.loadPackage(['pandas','scikit-learn']);
  py.runPython(sklearnImports+'\nimport json, warnings\nfrom sklearn.exceptions import ConvergenceWarning\n'+sklearnFit+'\n_fitted = {}');
  return py;
}
interface Job { url:string; op:'fit'|'predict'|'release'; slot:number; payload:string; spec:FitSpec; matrix?:Float32Array|Float64Array }

// Data and filenames are never interpolated into Python source. Only the closed set of
// numeric estimator settings constructed by the interpreter enters the expressions.
self.onmessage=async({data}:MessageEvent<Job>)=>{
  try {
    const py=await (runtime??=initialize(data.url));
    if(data.op==='release') {
      py.runPython('_fitted.clear()');
      return;
    }
    const ns=py.runPython('dict()');
    const matrix=data.matrix?py.toPy(data.matrix):undefined;
    try {
      ns.set('payload',data.payload);
      ns.set('slot',data.slot);
      ns.set('log_target',!!data.spec.logTarget);
      const s=data.spec;
      if(matrix){
        ns.set('matrix',matrix);
        ns.set('precision',data.matrix!.BYTES_PER_ELEMENT);
      }
      const inputs=`
d = json.loads(payload)
names = d["names"]
if "matrix" in locals():
    values = np.frombuffer(matrix, dtype=np.float32 if precision == 4 else np.float64)
    if d.get("task") == "Clustering":
        values = values.astype(np.float64, copy=False)
    X = pd.DataFrame(values.reshape(-1,len(names)), columns=names, copy=False)
else:
    X = frame(pd.DataFrame(d["rows"],columns=names), names)
`;
      const code=data.op==='fit'?`
pipeline = make_pipeline(${sklearnPrep(s)}, ${sklearnEstimator(s,s.task!=='Classification',s.cv?.seed??42)})
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always", ConvergenceWarning)
    warnings.filterwarnings("ignore", message="JsProxy.as_object_map.*deprecated")
    models, oof, fold = fit_models(pipeline, X, np.asarray(d["labels"]), d["task"], ${sklearnCV(s.cv)}, d.get("keys"), log_target)
messages = list(dict.fromkeys(str(w.message) for w in caught if issubclass(w.category, (ConvergenceWarning, RuntimeWarning, UserWarning))))
_fitted[slot] = (models, d["task"])
json.dumps(dict(oof=oof.tolist(), fold=fold.tolist(), messages=messages[:3]), allow_nan=False)
`:`
models, task = _fitted[slot]
json.dumps(predict_models(models, X, task, log_target).tolist(), allow_nan=False)
`;
      const result=py.runPython(inputs+code,{locals:ns});
      self.postMessage({result:JSON.parse(result)});
    }finally{ns.destroy();matrix?.destroy();}
  }catch(e){
    self.postMessage({error:(e as Error).message?.trim().split('\n').at(-1) || 'Unable to run scikit-learn.'});
  }
};
