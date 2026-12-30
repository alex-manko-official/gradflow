import { ArrowLeft, Plus, Play, X } from 'lucide-react';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { getBackend } from '@tensorflow/tfjs';
import {
  experimentWorkspace, measureRun, runCandidate, serializeProject, sweepGrid, sweepParameters, sweepLimit,
  type StudyReport, type ChartSpec, type Experiment, type WorkspaceState,
} from '@eidovel/core';
import Brand from './Brand';
import { Plot } from './visuals';
import { COLORS } from './theme';
import { downloadFile, type FileLibrary, type StudioFile } from './fileLibrary';
import './experiments.css';

const palette = [COLORS.accent, COLORS.training, COLORS.data, COLORS.control, COLORS.model, COLORS.output];
const charts = {
  losses: 'Training loss', accs: 'Training accuracy', validationLosses: 'Validation loss',
  validationAccs: 'Validation accuracy', learningRates: 'Learning rate',
};
type Metric = keyof typeof charts;
const entries = Object.entries(charts) as [Metric, string][];
const label = (item: Experiment) => item.title + (item.modelName === 'model' ? '' : ' · ' + item.modelName);
const fixed = (x?: number) => x === undefined ? '—' : Number(x.toPrecision(4)).toString();
const percent = (x?: number) => x === undefined || !Number.isFinite(x) ? '—' : (100 * x).toFixed(1) + '%';
const accuracy = (run: Experiment) => {
  const last = run.report.accs.at(-1);
  return last !== undefined && Number.isFinite(last) ? last : -1;
};
const weightsName = (item: Experiment) => 'experiment-' + item.id.slice(0, 8) + '.eidovel.model.json';
const current = () => window.location.hash === '#experiments';
const sizeOf = (item: Experiment) => item.checkpoint.length + JSON.stringify(item.state).length;
const maxRecent = 48;

// Keep recent runs in this tab only. Export is intentional and never collects
// unrelated files from the user's library.
export function useExperiments() {
  const [visible, show] = useState(current);
  const [runs, setRuns] = useState<Experiment[]>([]);
  type Entry={title:string;report:StudyReport;state:WorkspaceState;time:number;file?:StudioFile};
  const [studies,setStudies]=useState<Entry[]>([]);
  const recordStudy=useCallback((entry:Entry)=>setStudies(old=>{
    let total=0;
    return [entry,...old].slice(0,maxRecent).filter(item=>{
      total+=item.file?.size??0;
      return total<=64*1024*1024;
    });
  }),[]);
  useEffect(() => {
    const sync = () => show(current());
    window.addEventListener('hashchange', sync);
    return () => window.removeEventListener('hashchange', sync);
  }, []);
  const publish = useCallback((item: Experiment) => {
    setRuns(old => {
      const result = [item];
      let bytes = sizeOf(item);
      for (const previous of old) {
        bytes += sizeOf(previous);
        if (result.length >= maxRecent || bytes > 64 * 1024 * 1024) break;
        result.push(previous);
      }
      return result;
    });
  }, []);
  const start = useCallback((title: string, state: WorkspaceState) => measureRun(title, state, publish), [publish]);
  const open = () => { history.pushState({ experiments: true }, '', '#experiments'); show(true); };
  const close = () => {
    if (history.state?.experiments) history.back();
    else {
      history.replaceState(null, '', location.pathname + location.search);
      show(false);
    }
  };
  return { studies, setStudies, recordStudy, runs, setRuns, visible, start, publish, open, close };
}

function saveExperiment(item: Experiment) {
  const metadata = { title: item.title, modelName: item.modelName, time: new Date(item.time).toISOString(),
    elapsedMs: item.elapsed, splitSeed: item.splitSeed, settings: item.settings, report: item.report,
    inspection: item.inspection, confusionOnFirst16: item.matrix };
  const text = serializeProject(item.title, item.state, [
    { name: weightsName(item), text: item.checkpoint, source: 'snapshot' },
    { name: 'experiment.json', text: JSON.stringify(metadata), source: 'result' },
  ]);
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], { type: 'application/json' }));
  a.download = (item.title.replace(/[^a-z0-9_-]+/gi, '-') || 'experiment') + '.eidovel.json';
  a.click();
  window.setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}

interface Props {
  experiments: ReturnType<typeof useExperiments>;
  title: string;
  state: WorkspaceState;
  files: StudioFile[];
  put: FileLibrary['put'];
  disabled: boolean;
  apply: (next: WorkspaceState) => void;
}

function Comparison({ runs }: { runs: Experiment[] }) {
  const [preferred, choose] = useState<Metric>('losses');
  const metrics = entries.filter(([k]) => runs.some(item => item.report[k]?.some(Number.isFinite)));
  const metric = metrics.some(([k]) => k === preferred) ? preferred : 'losses';
  const [view, switchView] = useState('history');
  const series = useMemo<ChartSpec>(() => ({
    kind: 'line', title: charts[metric], style: { xLabel: 'Epoch', yLabel: charts[metric] },
    lines: runs.flatMap((item, index) => {
      const values = item.report[metric];
      if (!values?.some(Number.isFinite)) return [];
      const x = values.flatMap((v,i)=>Number.isFinite(v) ? [i+1] : []);
      const suffix = runs.some(other=>other!==item && label(other)===label(item)) ? ' · ' + (index + 1) : '';
      return [{ name: label(item) + suffix, color: palette[index], x, y: values.filter(Number.isFinite) }];
    }),
  }), [runs, metric]);
  return <section className="exp-panel exp-compare" aria-label="Comparison">
    <div className="exp-bar">
      <div className="exp-tabs">
        {['History', 'Architecture', 'Confusion'].map(name =>
          <button key={name} onClick={() => switchView(name.toLowerCase())}
            aria-pressed={view === name.toLowerCase()}>{name}</button>)}
      </div>
      {view === 'history' && <select aria-label="Comparison metric" value={metric}
        onChange={event => choose(event.target.value as Metric)}>
        {metrics.map(([k, name]) => <option key={k} value={k}>{name}</option>)}
      </select>}
    </div>
    {view === 'history' && <>
      <Plot chart={series} metric="both" expanded={false} onSelect={() => {}}/>
      {series.lines!.length < runs.length && <small>Only runs that recorded this metric are shown.</small>}
    </>}
    {view !== 'history' && <div className="exp-grids">
      {runs.map((item, index) => <div key={item.id}>
        <strong style={{color:palette[index]}}>{label(item)}</strong>
        {view === 'architecture' ? <>
          <p>{item.inspection.layers.length} layers · {item.inspection.params?.toLocaleString() ?? '—'} parameters</p>
          <ol>{item.inspection.layers.map((l,i) => <li key={i}>{l.name} <code>{l.output?.join(' × ')}</code></li>)}</ol>
        </> : item.matrix ? <>
          <Plot chart={{kind:'confusion', title:'Confusion', matrix:item.matrix}} expanded={false}
            metric="both" onSelect={() => {}}/>
          <small>First {item.matrix.flat().reduce((a,b)=>a+b,0)} training input rows · first output</small>
        </> : <p>Available for single-label classifiers with up to 32 classes.</p>}
      </div>)}
    </div>}
  </section>;
}

type SweepField = { id: string; values: string };
function Sweep({ state, title, sourceName, files, disabled, experiments, onFinish, running, setRunning, stop }: Props & {
  sourceName: string; onFinish: (items: string[]) => void; running: boolean;
  setRunning: (v:boolean) => void; stop: {current: AbortController | null};
}) {
  const params = useMemo(() => sweepParameters(state), [state]);
  const [name, rename] = useState(title);
  const [seed, setSeed] = useState('42');
  const [fields, setFields] = useState<SweepField[]>([]);
  const [status, progress] = useState('');
  const [failures, report] = useState<string[]>([]);
  const free = params.filter(p => !fields.some(f => f.id === p.id));
  const add = () => {
    const next = free.find(p => p.label.startsWith('Learning rate')) ?? free[0];
    if (next) setFields([...fields,{id: next.id, values: String(next.value)}]);
  };
  const edit = (index: number, entry: SweepField) => setFields(fields.map((f,i)=>i === index ? entry : f));
  const parsed = useMemo(() => {
    try {
      if (!seed.trim() || !Number.isInteger(Number(seed)) || Number(seed) < 0 || Number(seed) >= 2 ** 32)
        throw new Error('Choose a nonnegative whole split seed below 2³².');
      return { points: sweepGrid(fields.map(f => ({
        id: f.id, values: f.values.split(',').map(s => s.trim() ? Number(s) : NaN),
      }))) };
    } catch (e) { return { error: (e as Error).message }; }
  }, [fields, seed]);
  const run = async () => {
    if (!parsed.points || running) return;
    const controller = new AbortController();
    stop.current = controller;
    setRunning(true);
    report([]);
    const ids: string[] = [];
    let completed = 0;
    try {
      for (const [index, point] of parsed.points.entries()) {
        if (controller.signal.aborted) break;
        const task = 'Run ' + (index + 1) + ' of ' + parsed.points.length;
        progress(task);
        const settings = Object.fromEntries(Object.entries(point).map(([id, value]) => [
          params.find(p => p.id === id)?.label ?? id, value,
        ]));
        try {
          await runCandidate({
            title: name.trim() + (parsed.points.length > 1 ? ' · ' + (index + 1) : ''),
            splitSeed: Number(seed), state: experimentWorkspace(state, point), files, signal: controller.signal, settings,
            progress: message => progress(task + ' · ' + message),
            publish: item => { experiments.publish(item); ids.unshift(item.id); },
          });
          if (!controller.signal.aborted) completed++;
        } catch (e) {
          if (!controller.signal.aborted) report(current => [...current, task + ' · ' + (e as Error).message]);
        }
      }
    } finally {
      progress((controller.signal.aborted ? 'Stopped · ' : '') + completed + ' of ' + parsed.points.length + ' runs finished');
      setRunning(false);
      stop.current = null;
      if (completed === parsed.points.length) onFinish(ids.slice(0, palette.length));
    }
  };
  return <section className="exp-panel exp-sweep">
    <h2>Parameter sweep</h2>
    <p>Train copies of <strong>{sourceName}</strong> with different settings, one at a time.</p>
    <fieldset disabled={disabled || running}>
      <div className="exp-config">
        <label>Experiment name<input maxLength={70} value={name} onChange={e=>rename(e.target.value)}/></label>
        <label>Split seed<input type="number" value={seed} min={0} step={1} onChange={e=>setSeed(e.target.value)}/></label>
      </div>
      <h3>Settings</h3>
      {fields.map((f,i) => <div key={i} className="exp-config exp-param">
        <select value={f.id} aria-label={'Setting ' + (i+1)} onChange={e=>{
          const p=params.find(q=>q.id===e.target.value)!;
          edit(i, {id:p.id,values:String(p.value)});
        }}>
          {params.map(p=><option key={p.id} value={p.id} disabled={p.id!==f.id && !free.includes(p)}>{p.label}</option>)}
        </select>
        <input aria-label={'Values ' + (i+1)} value={f.values} placeholder="2, 4, 8" onChange={e=>edit(i,{...f,values:e.target.value})}/>
        <button aria-label={'Remove setting ' + (i+1)} onClick={()=>setFields(fields.filter((_,k)=>k!==i))}><X size={15}/></button>
      </div>)}
      <button disabled={!free.length} onClick={add}><Plus size={16}/>Add setting</button>
      <p>Enter comma-separated values. Each combination runs once, up to {sweepLimit} runs. With no settings, the program runs once.</p>
      <p>The seed keeps splits and shuffles consistent. Weights and augmentation may vary. Use named files instead of interactive input.</p>
    </fieldset>
    {parsed.error && <p className="exp-warning">{parsed.error}</p>}
    <div className="exp-bar">
      {running ? <button onClick={()=>stop.current?.abort()}>Stop sweep</button> :
        <button className="exp-primary" disabled={disabled || !name.trim() || !parsed.points} onClick={run}>
          <Play size={14} fill="currentColor"/>Run {parsed.points?.length ?? 0} experiment{parsed.points?.length === 1 ? '' : 's'}
        </button>}
      <span role="status">{status || getBackend()?.toUpperCase()}</span>
    </div>
    {failures.map((msg, i) => <p role="alert" key={i} className="exp-warning">{msg}</p>)}
  </section>;
}

export default function ExperimentsPage(props: Props) {
  const { experiments, title, state, put, apply, disabled } = props;
  const { runs, setRuns, close } = experiments;
  const [basis, setBasis] = useState<Experiment | 'studio'>();
  const [selected, select] = useState(() => runs.slice(0, 3).map(r=>r.id));
  const [running, setRunning] = useState(false);
  const [status, message] = useState('');
  const [order, sort] = useState('newest');
  const stop = useRef<AbortController | null>(null);
  const dialog = useRef<HTMLDialogElement>(null);
  const chosen = useMemo(() => selected.map(id=>runs.find(r=>r.id===id)).filter((r):r is Experiment=>!!r), [runs,selected]);
  const rows = useMemo(() => {
    const list = [...runs];
    if (order === 'loss') list.sort((a,b)=>(a.report.losses.at(-1) ?? Infinity) - (b.report.losses.at(-1) ?? Infinity));
    if (order === 'accuracy') list.sort((a,b)=>accuracy(b) - accuracy(a));
    if (order === 'time') list.sort((a,b)=>a.elapsed-b.elapsed);
    return list;
  }, [order,runs]);
  useEffect(() => {
    const previous = document.title;
    document.title = 'Experiments · Eidovel';
    const page = dialog.current!;
    page.showModal();
    return () => {
      stop.current?.abort();
      document.title = previous;
      page.close();
    };
  }, []);
  const act = (fn: () => void) => {
    message('');
    try { fn(); } catch (e) { message((e as Error).message); }
  };
  const remove = (item: Experiment) => {
    setRuns(old=>old.filter(r=>r.id!==item.id));
    select(old=>old.filter(id=>id!==item.id));
  };
  const pick = (item: Experiment) => {
    if (selected.includes(item.id)) select(selected.filter(id=>id!==item.id));
    else select([...chosen.map(x=>x.id),item.id].slice(-palette.length));
  };
  const openSweep = (source: Experiment | 'studio') => {
    message('');
    setBasis(source);
    if(dialog.current) dialog.current.scrollTop=0;
  };
  const finish = (ids: string[]) => {
    select(ids); setBasis(undefined); message('Sweep finished. Compare your results below.');
  };
  const leave = () => { if (!running) close(); };
  const source = basis && basis!=='studio' ? basis : null;
  return <dialog ref={dialog} className="experiments-page" aria-labelledby="experiments-heading"
    onCancel={e=>{ e.preventDefault(); leave(); }}>
    <header className="experiments-header">
      <Brand/>
      <button onClick={leave} disabled={running}><ArrowLeft size={17}/>Back to Studio</button>
    </header>
    <main>
      <div className="exp-bar exp-top">
        <h1 id="experiments-heading">Experiments</h1>
        {basis ? <button disabled={running} onClick={()=>setBasis(undefined)}><ArrowLeft size={16}/>Back to comparison</button> :
          runs.length > 0 && <button className="exp-primary" disabled={disabled} onClick={()=>openSweep('studio')}><Plus size={16}/>New experiment</button>}
      </div>
      {status && <p role="status">{status}</p>}
      {basis ? <Sweep {...props} title={source?.title ?? title} state={source?.state ?? state}
        sourceName={source ? label(source) : title} stop={stop} running={running} setRunning={setRunning} onFinish={finish}/> :
        <>
          {!!experiments.studies.length && <section className="exp-panel study-log">
            <h2>Cross-validation</h2>
            <p>Out-of-fold scores from this session. Compare models on the same target, metric and split.</p>
            {experiments.studies.map((item,index)=>{
              const {settings:s,scores,scored,rows,features}=item.report;
              return <article key={index}>
                <strong>{item.title} · {s.target}</strong>
                <small>{new Date(item.time).toLocaleTimeString()} · {s.split} × {s.folds} · Seed {s.seed} · {features} features · {scored}/{rows} rows</small>
                {scores.map((record,i)=><div className="study-score" key={i}>
                  <span>{record.name}{record.name==='Blend'?' · '+Math.round(s.weight*100)+'% first':''}</span>
                  <b>{s.metric} {fixed(record.score)}</b>
                  <small>Folds · {record.folds.map(fixed).join(' / ')}</small>
                </div>)}
                <div className="exp-buttons">
                  {item.file&&<button onClick={()=>downloadFile(item.file!)}>Download predictions</button>}
                  <button disabled={disabled} onClick={()=>{apply(item.state);close();}}>Edit blocks in Studio</button>
                  <button onClick={()=>experiments.setStudies(old=>old.filter(x=>x!==item))}>Remove run</button>
                </div>
              </article>;
            })}
          </section>}
          {chosen.length>0 && <Comparison runs={chosen}/>}
          {!runs.length ? experiments.studies.length ? null : <section className="exp-panel exp-empty">
            <svg viewBox="0 0 240 112" width="240" height="112" fill="none" stroke="var(--accent)" aria-hidden>
              {[22,56,90].map((y,i) => <g key={y}>
                <path d={`M18 56 C68 56 48 ${y} 92 ${y} H148 C192 ${y} 172 56 222 56`} strokeWidth="1.5"/>
                <rect x={80} y={y-10} width={80} height={20} rx={5} fill="white"/>
                <path d={`M90 ${y} h60`} strokeWidth="2" opacity=".3"/>
                <circle cx={104+i*16} cy={y} r={4} fill="var(--accent)"/>
              </g>)}
              <circle cx="18" cy="56" r="6" fill="white" strokeWidth="2"/>
              <circle cx="222" cy="56" r="6" fill="var(--accent)"/>
            </svg>
            <h2>Compare training runs</h2>
            <p>Try different settings for <strong>{title || 'Untitled'}</strong> and compare the results. Your blocks stay unchanged.</p>
            <button className="exp-primary" disabled={disabled} onClick={()=>openSweep('studio')}><Plus size={16}/>New experiment</button>
          </section> : <>
            <div className="exp-bar">
              <h2>Runs <span>({runs.length})</span></h2>
              <select aria-label="Sort experiments" value={order} onChange={e=>sort(e.target.value)}>
                <option value="newest">Newest first</option><option value="loss">Lowest loss</option>
                <option value="accuracy">Highest accuracy</option><option value="time">Shortest training</option>
              </select>
            </div>
            <p>Select up to six runs. Export results before reloading this tab. Save external input files separately.</p>
            <section className="exp-panel exp-rows">
              <div className="exp-row exp-labels"><span>Experiment</span><span>Epochs</span><span>Parameters</span>
                <span>Loss</span><span>Accuracy</span><span>Time</span><span/></div>
              {rows.map(item => {
                const index = chosen.indexOf(item);
                const config = Object.entries(item.settings).map(([k,v])=>k.split(' · ')[0]+' '+fixed(v)).join('  ·  ');
                return <div key={item.id} className="exp-record">
                  <div className="exp-row">
                    <label>
                      <input type="checkbox" checked={index>=0} onChange={()=>pick(item)}
                        style={{accentColor:palette[index]}} aria-label={'Compare '+label(item)}/>
                      <span>
                        <strong>{label(item)}</strong>
                        <small>{config || item.inspection.optimizer + ' · LR ' + fixed(item.inspection.lr)}</small>
                      </span>
                    </label>
                    <span data-label="Epochs">{item.report.epochs}</span>
                    <span data-label="Parameters">{item.inspection.params?.toLocaleString() ?? '—'}</span>
                    <span data-label="Loss">{fixed(item.report.losses.at(-1))}</span>
                    <span data-label="Accuracy">{percent(item.report.accs.at(-1))}</span>
                    <span data-label="Time">{(item.elapsed/1000).toFixed(2)} s</span>
                    <button disabled={disabled} onClick={()=>openSweep(item)}>Use settings</button>
                  </div>
                  <details>
                    <summary>Details &amp; export</summary>
                    <p>{new Date(item.time).toLocaleString()} · {item.inspection.loss} · {item.inspection.optimizer} · LR {fixed(item.inspection.lr)}
                      {item.splitSeed!==undefined && ' · Split seed '+item.splitSeed}
                      {item.report.validationAccs?.some(Number.isFinite) ? ' · Validation accuracy '+percent(item.report.validationAccs.at(-1)):''}
                      {item.report.validationLosses?.length ? ' · Validation loss '+fixed(item.report.validationLosses.at(-1)):''}
                    </p>
                    <div className="exp-buttons">
                      <input aria-label="Run name" maxLength={70} value={item.title}
                        onChange={e=>setRuns(runs.map(r=>r===item?{...r,title:e.target.value}:r))}/>
                      <button onClick={()=>act(()=>saveExperiment(item))}>Export run</button>
                      <button disabled={disabled} onClick={()=>act(()=>{
                        const file = put({ name: weightsName(item), text: item.checkpoint }, 'snapshot');
                        message(file.name + ' is ready in Files.');
                        if (dialog.current) dialog.current.scrollTop = 0;
                      })}>Copy model to Files</button>
                      <button disabled={disabled} onClick={()=>act(()=>{apply(item.state);close();})}>Edit blocks in Studio</button>
                      <button onClick={()=>remove(item)}>Remove run</button>
                    </div>
                  </details>
                </div>;
              })}
            </section>
          </>}
        </>}
    </main>
  </dialog>;
}
