import { useEffect, useRef, useState } from 'react';
import {
  architectureModules, architectureModule, canonicalFormat, type ArchitectureModule,
  moduleHints, modulePlan, inputNode, portRole, diagramId, disposeModel, exportModule, importModule, listModuleNames, makeOp, moduleSettings, restoreModel, saveFrame, testModule,
  type AstBlock, type ProgramFile, type WeightTimeline, type WorkspaceState,
} from '@eidovel/core';
import { downloadFile, type StudioFile } from './fileLibrary';
import { readStudioStorage } from './storage';
import './moduleLibrary.css';

interface Props {
  state: WorkspaceState;
  onApply: (s: WorkspaceState) => void;
  onOpen: (name: string) => void;
  onClose: () => void;
  timeline: WeightTimeline;
  put: (file: ProgramFile, source: StudioFile['source']) => StudioFile;
}

const nameOf = (b: AstBlock) => String(b.fields?.NAME ?? '').trim();
const find = (s: WorkspaceState, name: string) => s.blocks?.blocks?.find(b =>
  b.type === 'eidovel_module_define' && nameOf(b) === name);
const stem = (name: string) => name.replace(/[^\p{Letter}\p{Number}_-]+/gu, '-').slice(0, 80) || 'module';
function freshName(base: string, names: string[]) {
  let name = base, i = 1;
  while (names.includes(name)) name = base + ' ' + ++i;
  return name;
}

function ports(def: AstBlock, inputs: boolean) {
  const size = Number(def.fields?.[inputs ? 'INPUTS' : 'OUTPUTS'] ?? 1);
  const labels = String(def.fields?.[inputs ? 'LABELS' : 'RETURNS'] ?? '').split(',');
  return Array.from({ length: Math.min(64, size) }, (_, i) => labels[i]?.trim() || (inputs ? 'Input ' : 'Output ') + (i + 1));
}

function signature(def: AstBlock) {
  return ports(def, true).join(', ') + ' → ' + ports(def, false).join(', ') +
    ' · width ' + (Number(def.fields?.DEFAULT_WIDTH ?? 8) || 'auto');
}

function parse(text: string, shape: boolean, label: string) {
  const trimmed = text.trim().replace(/^\[|\]$/g, '');
  const numbers = trimmed.split(shape ? /[,x×\s]+/ : /[,\s]+/).map(Number);
  if (!trimmed || numbers.some(n => !Number.isFinite(n) || (shape && (!Number.isInteger(n) || n <= 0)))) {
    throw new Error(label + (shape ? ' needs positive whole dimensions, e.g. 3 or 2, 4.' : ' needs a list of numbers.'));
  }
  return numbers;
}

export function ModuleTest({ state, def }: { state: WorkspaceState; def: AstBlock }) {
  const labels = ports(def, true);
  const outputs = ports(def, false);
  const [width, setWidth] = useState(Number(def.fields?.DEFAULT_WIDTH ?? 8));
  const [settings, configure] = useState(() => Array.from(moduleSettings(def), ([key, initial]) => ({ key, initial, value: '' })));
  const [inputs, edit] = useState(() => labels.map((name,i) => ({
    name, shape: moduleHints(def)?.shapes[i]?.join(', ')??String(/^\s*(step|token)$/i.test(name) ? 1 : width || 4), data: '',
  })));
  const [result, show] = useState<Awaited<ReturnType<typeof testModule>>>();
  const [error, warn] = useState('');
  const [running, run] = useState(false);
  function change(i: number, key: 'shape' | 'data', value: string) {
    edit(inputs.map((item, j) => i === j ? { ...item, [key]: value } : item));
    show(undefined); warn('');
  }
  function sample() {
    try {
      let roles:string[]=[];
      try{
        const graph=modulePlan(state,nameOf(def));
        roles=graph.nodes.filter(inputNode).map(n=>portRole(graph,n.id));
      }catch{ /* The module may have a dynamic body. */ }
      edit(inputs.map((item,k) => {
        const size = parse(item.shape, true, item.name).reduce((a, b) => a * b, 1);
        if (size > 256) throw new Error('Example values support up to 256 numbers per port. Leave larger inputs blank to use zeros.');
        const at=(i:number)=>roles[k]==='Binary mask'?1:roles[k]==='Indices'?i%2:((i%8)+1)/8;
        return { ...item, data: Array.from({ length: size }, (_, i) => at(i)).join(', ') };
      }));
      show(undefined); warn('');
    } catch (e) { warn((e as Error).message); }
  }
  async function test() {
    show(undefined); warn(''); run(true);
    try {
      const shapes = inputs.map(i => parse(i.shape, true, i.name));
      const data = inputs.map((item, i) => {
        if (item.data.trim()) return parse(item.data, false, item.name);
        const size = shapes[i].reduce((a, b) => a * b, 1);
        if (size > 65536) throw new Error('Use at most 65,536 numbers per input.');
        return new Array<number>(size).fill(0);
      });
      const overrides = Object.fromEntries(settings.filter(s => s.value !== '').map(s => [s.key, Number(s.value)]));
      show(await testModule(state, nameOf(def), shapes, width, data, overrides));
    } catch (e) { warn((e as Error).message); }
    finally { run(false); }
  }
  return <form className="ml-test" onSubmit={e => { e.preventDefault(); void test(); }}>
    <div className="ml-row"><h3>Test module</h3>
      <label>Width <input type="number" min={0} max={4096} required value={width} disabled={running}
        onChange={e => { setWidth(Number(e.target.value)); show(undefined); warn(''); }} /></label>
    </div>
    <p>Try one sample with fresh weights. Omit the batch dimension. Empty values use zeros.</p>
    {settings.length > 0 && <div className="ml-settings">
      {settings.map(({ key, value, initial }, i) => <label key={key}>{key}
        <input type="number" step="any" value={value} placeholder={String(initial ?? 'Auto')} disabled={running}
          onChange={e => {
            configure(settings.map((s, j) => i === j ? { ...s, value: e.target.value } : s));
            show(undefined); warn('');
          }} />
      </label>)}
    </div>}
    <div className="ml-inputs">
      <span>Input</span><span>Shape</span><span>Values</span>
      {inputs.map((item, i) => <div className="ml-input" key={i}>
        <span>{i + 1} · {item.name}</span>
        <input aria-label={item.name + ' shape'} value={item.shape} required disabled={running} placeholder="2, 3"
          onChange={e => change(i, 'shape', e.target.value)} />
        <input aria-label={item.name + ' values'} value={item.data} disabled={running} placeholder="0, 0, …"
          onChange={e => change(i, 'data', e.target.value)} />
      </div>)}
    </div>
    <div className="ml-actions">
      <button type="button" disabled={running} onClick={sample}>Fill example</button>
      <button className="ml-primary" disabled={running}>{running ? 'Testing…' : 'Run test'}</button>
    </div>
    {error && <p role="alert">{error}</p>}
    {result && <div className="ml-results" role="status">
      <strong>{result.layers} layers · {result.params.toLocaleString()} trainable parameters</strong>
      {result.outputs.map((shape, i) => {
        const v = result.values[i];
        return <div key={i}>{outputs[i]} · [{shape.join(' × ')}]
          <code>{v.slice(0, 12).map(n => Number(n.toPrecision(5))).join(', ')}{v.length > 12 ? ' …' : ''}</code>
        </div>;
      })}
      {result.gradient.count > 0 && <div>
        Gradients of the first output value
        <code>Norm {Number(result.gradient.norm.toPrecision(4))} · max |g| {Number(result.gradient.maximum.toPrecision(4))}
          {' · '}{result.gradient.nonzero}/{result.gradient.count} nonzero</code>
      </div>}
      <details>
        <summary>Layer values · first 8 per layer</summary>
        {result.activations.map((a,i)=><div key={i}>
          {i+1} · {a.name} [{a.shape.join(' × ')}] {a.gradient?' · nonzero weight gradient':''}
          <code>{a.values.map(v=>Number(v.toPrecision(4))).join(', ')}</code>
        </div>)}
      </details>
    </div>}
  </form>;
}

type Page = 'inspect' | 'create' | 'copy' | 'import' | 'export';
type Pending = { text: string; name: string; def: AstBlock; companion: boolean; dependencies: number };

export default function ModuleLibrary({ state, onApply, onOpen, onClose, timeline, put }: Props) {
  const names = listModuleNames(state);
  const [page, view] = useState<Page>(names.length ? 'inspect' : 'create');
  const shelfKey='eidovel:modules:v1';
  const [shelf,saveShelf]=useState<{name:string;text:string}[]>(()=>{
    try{const data=JSON.parse(readStudioStorage(shelfKey)??'[]');
      return Array.isArray(data)?data.filter(v=>typeof v?.name==='string'&&typeof v.text==='string'):[];}
    catch{return [];}
  });
  const [template,preset]=useState<ArchitectureModule>('Transformer encoder');
  function store(items:typeof shelf){
    try{localStorage.setItem(shelfKey,JSON.stringify(items));saveShelf(items);warn('');}
    catch{warn('Browser storage is full. Export the module to a file.');}
  }
  function addTemplate(label:string,raw?:string){
    try{
      const data=importModule(state,raw??architectureModule(template),freshName(label,names));
      onApply(data.state);choose(data.name);navigate('inspect');notify('Added '+data.name+'. Insert it from Modules in the layer list.');
    }catch(e){warn((e as Error).message);}
  }
  const [picked, choose] = useState(names[0] ?? '');
  const current = find(state, picked) ?? find(state, names[0]);
  const name = current ? nameOf(current) : '';
  const [next, rename] = useState(() => freshName('My module', names));
  const [pending, stage] = useState<Pending>();
  const [include, setInclude] = useState(false);
  const [traceId, attach] = useState('');
  const [error, warn] = useState('');
  const [message, notify] = useState('');
  const [busy, wait] = useState(false);
  const ref = useRef<HTMLDialogElement>(null);
  const picker = useRef<HTMLInputElement>(null);
  useEffect(() => { ref.current?.showModal(); }, []);
  const traces = timeline.traces.filter(t => t.current);
  const collision = pending && find(state, pending.name);

  function navigate(to: Page) {
    view(to); notify(''); warn(''); attach(''); stage(undefined); setInclude(false);
    if (to === 'create' || to === 'copy') rename(freshName(to === 'copy' ? name + ' copy' : 'My module', names));
  }

  async function upload(file: File) {
    wait(true); warn(''); notify('');
    try {
      if (file.size > 68 * 1024 * 1024) throw new Error('Choose a module file up to 68 MiB.');
      const text = await file.text();
      const data = importModule({}, text);
      const def = find(data.state, data.name)!;
      navigate('import');
      stage({ text, def, name: data.name, companion: !!data.modelText, dependencies: data.state.blocks!.blocks!.length - 1 });
      rename(freshName(data.name, names));
      setInclude(!!data.modelText);
    } catch (e) { warn((e as Error).message); }
    finally { wait(false); }
  }

  async function apply() {
    wait(true); warn('');
    try {
      const label = next.trim();
      if (!label || names.includes(label)) throw new Error('Choose a unique module name.');
      let updated: WorkspaceState;
      let fileName = '';
      if (page === 'create') {
        const blocks = state.blocks?.blocks ?? [];
        const x = blocks.reduce((max, b) => Math.max(max, Number((b as { x?: number }).x || 0) + 680), 40);
        const def = { ...makeOp('module_define', diagramId(), {
          NAME: label, INPUTS: 1, OUTPUTS: 1, LABELS: 'x', RETURNS: 'y', DEFAULT_WIDTH: 8, DESCRIPTION: '',
        }), x, y: 40 };
        updated = { ...state, blocks: { languageVersion: 0, ...state.blocks, blocks: [...blocks, def] } };
      } else {
        const result = importModule(state, pending?.text ?? exportModule(state, name), label);
        updated = result.state;
        if (result.modelText && include) {
          const weights = canonicalFormat(JSON.parse(result.modelText).format) === 'eidovel.weights';
          if (!weights) disposeModel(await restoreModel(result.modelText));
          const file = stem(label) + (weights ? '.eidovel.weights.json' : '.eidovel.model.json');
          fileName = put({ name: file, text: result.modelText }, 'upload').name;
        }
      }
      onApply(updated); choose(label); navigate('inspect');
      notify(fileName ? 'Added ' + fileName + ' to Files.' : 'Added ' + label + ' to Blocks.');
    } catch (e) { warn((e as Error).message); }
    finally { wait(false); }
  }

  async function download() {
    warn(''); wait(true);
    try {
      const trace = traces.find(t => t.id === traceId);
      const frame = trace?.current;
      if (traceId && !frame) throw new Error('The snapshot is no longer available.');
      const model = trace && frame ? await saveFrame(trace, frame, frame.weights, trace.model.frozen) : undefined;
      const text = exportModule(state, name, model);
      downloadFile({ name: stem(name) + '.eidovel.module.json', text, source: 'result', kind: 'json', size: text.length });
      navigate('inspect'); notify('Downloaded ' + name + '.');
    } catch (e) { warn((e as Error).message); }
    finally { wait(false); }
  }

  return <dialog ref={ref} className="module-library" aria-labelledby="ml-title"
    onCancel={e => { if (busy) e.preventDefault(); else onClose(); }} onKeyDown={e => e.stopPropagation()}>
    <header><h2 id="ml-title">Module library</h2>
      <button onClick={onClose} disabled={busy} aria-label="Close module library">Close</button>
    </header>
    <div className="ml-layout">
      <aside>
        <div className="ml-actions">
          <button disabled={busy} onClick={() => navigate('create')}>+ New</button>
          <button disabled={busy} onClick={() => picker.current?.click()}>Import…</button>
          <input ref={picker} hidden type="file" accept=".json,application/json" onChange={e => {
            const file = e.target.files?.[0]; e.target.value = ''; if (file) void upload(file);
          }} />
        </div>
        <section className="ml-presets">
          <label>Architecture presets<select aria-label="Architecture presets" value={template} onChange={e=>preset(e.target.value as ArchitectureModule)}>
            {Object.keys(architectureModules).map(n=><option key={n}>{n}</option>)}
          </select></label>
          <p>{architectureModules[template]}</p>
          <button disabled={busy} onClick={()=>addTemplate(template)}>+ Add to project</button>
        </section>
        {!!shelf.length&&<details className="ml-presets"><summary>My modules · {shelf.length}</summary>
          {shelf.map(v=><div key={v.name}>
            <button disabled={busy} onClick={()=>addTemplate(v.name,v.text)}>+ {v.name}</button>
            <button aria-label={'Remove saved '+v.name} disabled={busy} onClick={()=>store(shelf.filter(x=>x!==v))}>×</button>
          </div>)}
        </details>}
        <nav aria-label="Saved modules">
          {names.map((n, i) => <button key={i} disabled={busy} aria-pressed={page === 'inspect' && n === name}
            onClick={() => { choose(n); navigate('inspect'); }}>{n}</button>)}
        </nav>
        {!names.length && <p>Define reusable branches and cells here or drag a module from Blocks.</p>}
      </aside>
      <section>
        {page === 'inspect' && current ? <>
          <h3>{name}</h3>
          {!!current.fields?.DESCRIPTION && <p>{String(current.fields.DESCRIPTION)}</p>}
          <p className="ml-signature">{signature(current)}</p>
          <div className="ml-actions">
            <button disabled={busy} onClick={() => { onClose(); onOpen(name); }}>Open definition</button>
            <button disabled={busy} onClick={() => navigate('copy')}>Duplicate</button>
            <button disabled={busy} onClick={() => navigate('export')}>Export…</button>
            <button disabled={busy} onClick={()=>{
              try{store([...shelf.filter(v=>v.name!==name),{name,text:exportModule(state,name)}]);}
              catch(e){warn((e as Error).message);}
            }}>{shelf.some(v=>v.name===name)?'Update My modules':'Save to My modules'}</button>
          </div>
          <ModuleTest key={current.id} state={state} def={current} />
        </> : page === 'export' ? <>
          <h3>Export {name}</h3>
          <p>The file includes this definition, its variables and all nested modules and components.</p>
          <label>Include a model snapshot
            <select disabled={busy || !traces.length} value={traceId} onChange={e => attach(e.target.value)}>
              <option value="">Definition only</option>
              {traces.map(t => <option key={t.id} value={t.id}>{t.name} · {t.kind} {t.current!.epoch}</option>)}
            </select>
          </label>
          <p>{traces.length ? 'A snapshot saves the entire trained model. Import it into Files to load its weights separately.'
            : 'Train a model to include a snapshot.'}</p>
          <div className="ml-actions">
            <button disabled={busy} onClick={() => navigate('inspect')}>Back</button>
            <button disabled={busy} className="ml-primary" onClick={download}>Download module</button>
          </div>
        </> : <form onSubmit={e => { e.preventDefault(); void apply(); }}>
          <h3>{page === 'import' ? 'Import module' : page === 'copy' ? 'Duplicate ' + name : 'New module'}</h3>
          {pending ? <>
            <p>From file · {pending.name} · {pending.dependencies} nested definitions</p>
            <p className="ml-signature">{signature(pending.def)}</p>
            {collision && <>
              <p>Already in this project · {pending.name}</p>
              <p className="ml-signature">{signature(collision)}</p>
              <p>Choose a new name to keep both versions.</p>
            </>}
          </> : <p>{page === 'copy' ? 'The copy has its own local variables and nested definitions.'
            : 'Start with an empty definition. Open it to connect inputs and return one or more outputs.'}</p>}
          <label>Module name
            <input required maxLength={100} value={next} disabled={busy} onChange={e => rename(e.target.value)} />
          </label>
          {pending?.companion && <label className="ml-check">
            <input type="checkbox" checked={include} disabled={busy} onChange={e => setInclude(e.target.checked)} />
            Add the bundled model or weights to Files
          </label>}
          <div className="ml-actions">
            {current && <button type="button" disabled={busy} onClick={() => navigate('inspect')}>Back</button>}
            <button className="ml-primary" disabled={busy}>{page === 'import' ? 'Import module' : page === 'copy' ? 'Duplicate' : 'Create module'}</button>
          </div>
        </form>}
        {error && <p role="alert">{error}</p>}
        {message && <p role="status">{message}</p>}
      </section>
    </div>
  </dialog>;
}
