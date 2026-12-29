import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import * as Blockly from 'blockly';
import * as tf from '@tensorflow/tfjs';
import {
  EXAMPLES, WeightTimeline,
  readNetworks, checkNetwork, architectureChart, isModel,
  StopSignal,
  WorkspaceRunner,
  collectProjectFiles,
  parseProject,
  serializeProject,
  PROJECT_MAX_BYTES,
  workspaceToPython,
  type InterpreterEvents,
  type ChartSpec,
  type WorkspaceState,
} from '@gradflow/core';
import Workspace, { type WorkspaceHandle } from './Workspace';
import type { ModuleBranchRequest } from './moduleBranch';
import ModuleBranchDialog from './ModuleBranchDialog';
import Palette from './Palette';
import NetworkWorkbench from './NetworkWorkbench';
import ShapeBadges from './ShapeBadges';
import Panel, { TAB_LABELS, type PanelTab, type PendingInput, type TerminalLine } from './Panel';
import { RunControl, type RunState } from './RunControl';
import { useVariables } from './Variables';
import type { ImagePrompt } from './FilesPanel';
import FilesDrawer from './FilesDrawer';
import { useFileLibrary, type PendingFile, type StudioFile } from './fileLibrary';
import { paletteBlock, spawnBlock } from './spawn';
import { COLORS } from './theme';

const STORAGE_KEY = 'gradflow:project:v1';

/** Software WebGL runs every kernel through a CPU shader emulator. For small
 * networks this can turn a fit of a few seconds into several minutes. Only
 * inspect the existing context locally, without storing the renderer name. */
function softwareWebGL() {
  const backend = tf.backend() as { getGPGPUContext?: () => { gl: WebGLRenderingContext } };
  const gl = backend.getGPGPUContext?.().gl;
  const info = gl?.getExtension('WEBGL_debug_renderer_info');
  if (!gl || !info) return false;
  return /SwiftShader|llvmpipe|softpipe|software rasterizer|Microsoft Basic Render/i.test(
    String(gl.getParameter(info.UNMASKED_RENDERER_WEBGL)),
  );
}

function now() {
  const d = new Date();
  return d.toLocaleTimeString('en-GB', { hour12: false });
}

/** Coalesce bursts of output and keep only a bounded scrollback. */
function useTerminalHistory() {
  const [lines, setLines] = useState<TerminalLine[]>([]);
  const pending = useRef<TerminalLine[]>([]);
  const lineId = useRef(0);
  const frame = useRef<number>();
  const pushLine = useCallback((kind: TerminalLine['kind'], text: string, blockId?: string) => {
    const history = pending.current;
    history.push({ id: ++lineId.current, kind, text, time: now(), blockId });
    if (history.length > 400) history.shift();
    frame.current ??= requestAnimationFrame(() => {
      frame.current = undefined;
      setLines(pending.current.slice());
    });
  }, []);
  const clearHistory = useCallback(() => {
    pending.current = [];
    setLines([]);
  }, []);
  useEffect(() => () => {
    if (frame.current !== undefined) cancelAnimationFrame(frame.current);
  }, []);
  return { lines, pushLine, clearHistory };
}

export default function App() {
  const [ws, setWs] = useState<Blockly.WorkspaceSvg | null>(null);
  const [networkOpen,setNetworkOpen]=useState(false);
  const [networkDirty,setNetworkDirty]=useState(false);
  const [workspaceState,setWorkspaceState]=useState<WorkspaceState>({});
  const [snapshots,setSnapshots]=useState<ChartSpec[]>([]);
  const [timeline,setTimeline]=useState(()=>new WeightTimeline());
  const [,refreshTimeline]=useState(0);
  const [beforeEdit,setBeforeEdit]=useState<WorkspaceState|null>(null);
  const [moduleBranch,setModuleBranch]=useState<ModuleBranchRequest|null>(null);
  const networkPlans=useMemo(()=>readNetworks(workspaceState),[workspaceState]);
  const networkChecks=useMemo(()=>networkPlans.filter(p=>!p.locked).map(checkNetwork),[networkPlans]);
  const problems=networkChecks.reduce((n,c)=>n+c.problems.length,0);
  const handleRef = useRef<WorkspaceHandle | null>(null);
  const [tab, setTab] = useState<PanelTab>('terminal');
  const [charts, setCharts] = useState<ChartSpec[]>([]);
  const [imagePrompt, setImagePrompt] = useState<ImagePrompt | null>(null);
  const [python, setPython] = useState('');
  const { lines, pushLine, clearHistory } = useTerminalHistory();
  const { rows, update: updateVariables, clear: clearVariables, flush: flushVariables } = useVariables();
  const [input, setInput] = useState<PendingInput | null>(null);
  const library = useFileLibrary();
  const { find, put, files, replace } = library;
  const [filesOpen, setFilesOpen] = useState(false);
  const [archiving, setArchiving] = useState(false);
  const captureRef = useRef<RunControl | null>(null);
  const [pendingFile, setPendingFile] = useState<PendingFile | null>(null);
  const [runState, setRunState] = useState<RunState>('idle');
  const [progress, setProgress] = useState('');
  const [projectName, setProjectName] = useState('Untitled');
  const [exampleId, setExampleId] = useState<string>('xor');
  const [menuOpen, setMenuOpen] = useState<'examples' | null>(null);
  const [exampleQuery, setExampleQuery] = useState('');
  const examplesButton = useRef<HTMLButtonElement>(null);
  const [toast, setToast] = useState<string | null>(null);
  const [backendReady, setBackendReady] = useState(false);
  const [mobilePanel, setMobilePanel] = useState(false);

  const requestId = useRef(0);
  const runRef = useRef<RunControl | null>(null);
  const [stepMode, setStepMode] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const saveTimer = useRef<number | null>(null);
  const toastTimer = useRef<number | null>(null);

  /* ----------------------------- init tfjs ----------------------------- */
  useEffect(() => {
    let alive = true;
    (async () => {
      try {
        // Prefer hardware WebGL and skip the shader emulator on CPU-only machines.
        const ok = await tf.setBackend('webgl').catch(() => false);
        if (!alive) return;
        if (!ok || softwareWebGL()) await tf.setBackend('cpu');
        await tf.ready();
      } catch {
        await tf.setBackend('cpu').catch(() => undefined);
      }
      if (alive) setBackendReady(true);
    })();
    return () => {
      alive = false;
    };
  }, []);

  const showToast = useCallback((msg: string) => {
    setToast(msg);
    if (toastTimer.current) window.clearTimeout(toastTimer.current);
    toastTimer.current = window.setTimeout(() => setToast(null), 2200);
  }, []);

  /* --------------------------- workspace change --------------------------- */
  const refreshPython = useCallback(() => {
    const h = handleRef.current;
    if (!h) return;
    try {
      const state = h.save() as WorkspaceState;
      setWorkspaceState(state);
      setPython(workspaceToPython(state));
    } catch (e) {
      setPython(`# Could not generate Python preview: ${(e as Error).message}`);
    }
  }, []);

  const persist = useCallback((name = projectName, example = exampleId) => {
    const h = handleRef.current;
    if (!h) return;
    try {
      const state = h.save();
      localStorage.setItem(STORAGE_KEY, JSON.stringify({ name, exampleId: example, state }));
    } catch {
      /* quota */
    }
  }, [projectName, exampleId]);

  const schedulePersist = useCallback(() => {
    setBeforeEdit(null);
    if (saveTimer.current) window.clearTimeout(saveTimer.current);
    saveTimer.current = window.setTimeout(() => {
      refreshPython();
      persist();
    }, 200);
  }, [persist, refreshPython]);

  /* -------------------------------- control ------------------------------- */

  const stopProgram = useCallback((reset = false) => {
    const run = runRef.current;
    if (!run && !reset) return;
    run?.stop();
    runRef.current = null;
    setFilesOpen(false);
    setInput(null);
    setImagePrompt(null);
    setPendingFile(null);
    setRunState(reset ? 'idle' : 'stopped');
    setProgress('');
    setStepMode(false);
    handleRef.current?.highlight(null);
    if (reset) {
      setNetworkOpen(false);
      setNetworkDirty(false);
      setBeforeEdit(null);
      setSnapshots([]);
      setTimeline(new WeightTimeline());
      captureRef.current = null;
      setArchiving(false);
      clearHistory();
      clearVariables();
      setCharts([]);
      setMobilePanel(false);
      if (saveTimer.current) window.clearTimeout(saveTimer.current);
    } else {
      // Stop during a fit settles at the next epoch boundary. Avoid exporting the previous snapshot.
      if (run && captureRef.current === run) setArchiving(true);
      flushVariables();
    }
  }, [clearHistory, clearVariables, flushVariables]);

  useEffect(() => () => {
    runRef.current?.stop();
    captureRef.current = null;
    if (saveTimer.current) window.clearTimeout(saveTimer.current);
    if (toastTimer.current) window.clearTimeout(toastTimer.current);
  }, []);

  const startRun = useCallback(
    async (mode: 'run' | 'step') => {
      const h = handleRef.current;
      if (!h || !ws || runRef.current) return;
      if (!backendReady) {
        showToast('TensorFlow.js is still loading…');
        return;
      }
      const state = h.save() as WorkspaceState;
      const run = new RunControl(mode === 'step', setRunState);
      const history=new WeightTimeline();
      let nextRefresh=0;
      setTimeline(history);
      setSnapshots([]);
      runRef.current = run;
      captureRef.current = run;
      setArchiving(false);
      setStepMode(run.stepping);
      setToast(null);
      h.clearMarks();
      clearHistory();
      clearVariables();
      setCharts([]);
      setProgress('');
      setRunState('running');

      // A stopped run may still be unwinding a training promise. Never let it
      // write into the next run or into a newly loaded workspace.
      const events: InterpreterEvents = {
        onInspect: (model,event) => {
          if (captureRef.current!==run) return;
          if (history.observe(model,event) && performance.now()>=nextRefresh) {
            nextRefresh=performance.now()+120;
            refreshTimeline(n=>n+1);
          }
        },
        onStep: (blockId) => {
          if (run.isStopped()) return;
          h.highlight(blockId ?? null);
          setProgress('');
        },
        onProgress: (text) => {
          if (!run.isStopped()) setProgress(text);
        },
        onPrint: (text, blockId) => {
          if (!run.isStopped()) pushLine('out', text, blockId);
        },
        onClear: () => {
          if (!run.isStopped()) clearHistory();
        },
        onVariables: (values) => {
          if (!run.isStopped()) updateVariables(values);
        },
        onImages: (request) => {
          if (run.isStopped()) return Promise.reject(new StopSignal());
          h.highlight(request.blockId);
          setFilesOpen(true);
          setProgress('');
          flushVariables();
          const reply = run.waitForInput();
          let sent = false;
          setImagePrompt({
            request,
            accept(value) {
              if (sent || run.isStopped()) return;
              sent = true;
              setImagePrompt(null);
              setFilesOpen(false);
              run.answer(value);
            },
            cancel() {
              if (!sent && runRef.current === run) stopProgram();
            },
          });
          return reply;
        },
        onReadFile: async (request) => {
          if (run.isStopped()) throw new StopSignal();
          const known = request.name && find(request.name);
          if (known) return known;
          h.highlight(request.blockId);
          setFilesOpen(true);
          setProgress('');
          flushVariables();
          const reply = run.waitForInput();
          let selected: StudioFile | undefined;
          setPendingFile({
            ...request,
            choose: (file) => {
              if (selected || run.isStopped()) return;
              selected = file;
              setPendingFile(null);
              setFilesOpen(false);
              pushLine('answer', file.name, request.blockId);
              run.answer(file.name);
            },
          });
          await reply;
          if (!selected || run.isStopped()) throw new StopSignal();
          return selected;
        },
        onWriteFile: (file) => {
          if (!run.isStopped()) put(file, 'result');
        },
        onInput: (request) => {
          if (run.isStopped()) return run.waitForInput();
          setFilesOpen(false);
          h.highlight(request.blockId);
          setTab('terminal');
          setMobilePanel(true);
          setProgress('');
          flushVariables();
          const reply = run.waitForInput();
          let sent = false;
          setInput({
            ...request,
            id: ++requestId.current,
            answer: (text, value) => {
              if (sent || run.isStopped()) return;
              sent = true;
              pushLine('prompt', request.prompt || 'Enter a value', request.blockId);
              pushLine('answer', text, request.blockId);
              setInput(null);
              run.answer(value);
            },
          });
          return reply;
        },
        onVisual: (c) => {
          if (run.isStopped()) return;
          if (c.architecture) setSnapshots(current=>[...current.filter(a=>a.slot!==c.slot).slice(-23),c]);
          setCharts(current => {
            if (c.title === 'visuals cleared' && c.kind === 'bars' && !c.bars) return [];
            const key = c.slot ?? c.kind + ':' + (c.blockId ?? c.title);
            const next = { ...c, slot: key };
            const old = current.findIndex(item => item.slot === key);
            return old < 0 ? [...current.slice(-23), next] : current.map((item, i) => i === old ? next : item);
          });
        },
        onError: (err) => {
          if (run.isStopped()) return;
          setFilesOpen(false);
          pushLine('error', err.hint ? `${err.message} — ${err.hint}` : err.message, err.blockId);
          if (err.blockId) h.markError(err.blockId);
          setRunState('error');
          setTab('terminal');
          setMobilePanel(true);
        },
        onStop: () => {
          if (!run.isStopped()) setRunState('stopped');
        },
        onFinish: () => {
          if (run.isStopped()) return;
          const seen = new Map<string,ChartSpec>();
          for (const value of runner.context.globals.values()) {
            if (isModel(value) && value.layers.length) {
              try { seen.set(value.id,architectureChart(value)); }
              catch { /* An incomplete draft can still be edited in Blocks. */ }
            }
          }
          if (seen.size) setSnapshots(current=>[...new Map([...current,...seen.values()].map(c=>[c.slot,c])).values()].slice(-24));
          setRunState('done');
        },
      };
      const runner = new WorkspaceRunner(state, events, run);
      try {
        await runner.run();
      } finally {
        if (runRef.current === run) {
          runRef.current = null;
          h.highlight(null);
          setInput(null);
          setImagePrompt(null);
          setPendingFile(null);
          setProgress('');
          setStepMode(false);
          flushVariables();
        }
        const active = () => captureRef.current === run;
        try {
          if (active()) {
            setArchiving(true);
            const names=new Map([...runner.context.globals].flatMap(([name,value])=>isModel(value)?[[value,name] as const]:[]));
            for(const model of new Set([...runner.models,...names.keys()])) {
              if (!model.layers.length) continue;
              try { history.finish(model,names.get(model)); }
              catch(e){history.error=(e as Error).message;}
            }
            refreshTimeline(n=>n+1);
            const warnings = await collectProjectFiles(runner.context.globals, runner.models,
              file => put(file, 'snapshot'), active,(model,text)=>history.attach(model,text));
            if (active() && warnings.length) {
              pushLine('error', 'Could not save all snapshots to Files. ' + warnings.slice(0, 3).join(' · '));
              showToast('Some snapshots could not be saved. Check Terminal.');
            }
          }
        } finally {
          if (active()) {
            captureRef.current = null;
            setArchiving(false);
          }
          runner.dispose();
        }
      }
    },
    [backendReady, clearHistory, clearVariables, find, flushVariables, pushLine, put, showToast, stopProgram, updateVariables, ws],
  );

  const runProgram = useCallback(() => {
    void startRun('run');
  }, [startRun]);

  const stepProgram = useCallback(() => {
    if (runState === 'waiting') return;
    const run = runRef.current;
    if (!run) {
      void startRun('step');
      return;
    }
    setStepMode(true);
    run.resume(true);
  }, [runState, startRun]);

  /* ----------------------------- load example ----------------------------- */
  const loadExampleFiles = useCallback((id?: string) => {
    const example = EXAMPLES.find((entry) => entry.id === id);
    for (const file of example?.files ?? []) {
      try { put(file, 'example'); }
      catch (error) {
        showToast((error as Error).message);
        return false;
      }
    }
    return true;
  }, [put, showToast]);

  const loadExample = useCallback(
    (id: string, announce = true) => {
      const ex = EXAMPLES.find((e) => e.id === id) ?? EXAMPLES[0];
      const h = handleRef.current;
      if (!h || !loadExampleFiles(ex.id)) return;
      stopProgram(true);
      const state = ex.workspace();
      h.load(state);
      h.clearMarks();
      setProjectName(ex.id === 'starter' ? 'Untitled' : ex.name.split(' · ')[0]);
      setExampleId(ex.id);
      refreshPython();
      try {
        localStorage.setItem(
          STORAGE_KEY,
          JSON.stringify({ name: ex.id === 'starter' ? 'Untitled' : ex.name.split(' · ')[0], exampleId: ex.id, state }),
        );
      } catch {
        /* quota */
      }
      if (announce) showToast(`Loaded “${ex.name}”`);
    },
    [loadExampleFiles, refreshPython, showToast, stopProgram],
  );

  /* ----------------------- on workspace ready / handle --------------------- */
  const onHandle = useCallback((h: WorkspaceHandle) => {
    handleRef.current = h;
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) {
        const saved = JSON.parse(raw) as { name?: string; exampleId?: string; state?: unknown };
        if (saved.state) {
          h.load(saved.state);
          loadExampleFiles(saved.exampleId);
          setProjectName(saved.name ?? 'Untitled');
          setExampleId(saved.exampleId ?? 'xor');
          const state = h.save() as WorkspaceState;
          setWorkspaceState(state);
          setPython(workspaceToPython(state));
          return;
        }
      }
    } catch {
      /* corrupted save — fall through to example */
    }
    const ex = EXAMPLES.find((e) => e.id === 'xor')!;
    h.load(ex.workspace());
    setProjectName('XOR');
    setExampleId('xor');
    const state = h.save() as WorkspaceState;
    setWorkspaceState(state);
    setPython(workspaceToPython(state));
  }, [loadExampleFiles]);

  const addFileBlock = (file: StudioFile) => {
    if (!ws) return;
    if (networkDirty) return showToast('Apply or discard your network changes first.');
    setNetworkOpen(false);
    const type = file.kind === 'model' ? 'gradflow_load_model'
      : file.kind === 'weights' ? 'gradflow_load_weights' : 'gradflow_read_file';
    const state = paletteBlock(type);
    state.inputs = { ...state.inputs, FILE: { shadow: { type: 'text', fields: { TEXT: file.name } } } };
    spawnBlock(ws, type, undefined, state);
    setFilesOpen(false);
    setMobilePanel(false);
    refreshPython();
  };

  /* ------------------------------- project IO ------------------------------ */
  const exportProject = useCallback(() => {
    const h = handleRef.current;
    if (!h) return;
    let text: string;
    try { text = serializeProject(projectName, h.save() as WorkspaceState, files.slice().reverse()); }
    catch (e) { showToast((e as Error).message); return; }
    const blob = new Blob([text], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${projectName.replace(/[^a-z0-9_-]+/gi, '-').toLowerCase() || 'gradflow-project'}.gradflow.json`;
    a.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    showToast(files.length ? `Exported project with ${files.length} files` : 'Project exported');
  }, [files, projectName, showToast]);

  const importProject = useCallback(
    (file: File) => {
      const h = handleRef.current;
      if (!h) return;
      if (file.size > PROJECT_MAX_BYTES) return showToast('Project exceeds 208 MiB.');
      const reader = new FileReader();
      reader.onerror = () => showToast('Could not read the project file.');
      reader.onload = () => {
        try {
          const parsed = parseProject(String(reader.result));
          if (parsed.files) {
            const next = new Map(parsed.files.map(f => [f.name, f.text]));
            const conflicts = files.filter(f => next.get(f.name) !== f.text);
            if (conflicts.length && !window.confirm(
              `Importing this project replaces Files. ${conflicts.length} existing file(s) would be removed or changed. Export your current project first to keep them. Continue?`
            )) return;
          }
          const previous = h.save();
          stopProgram(true);
          try { h.load(parsed.state); }
          catch (e) { h.load(previous); throw e; }
          if (parsed.files) replace(parsed.files);
          h.clearMarks();
          const name = parsed.name ?? 'Imported program';
          setProjectName(name);
          setExampleId('');
          refreshPython();
          persist(name, '');
          showToast(parsed.files ? `Imported project with ${parsed.files.length} files` : 'Project imported');
        } catch (e) {
          showToast(`Import failed: ${(e as Error).message}`);
        }
      };
      reader.readAsText(file);
    },
    [files, persist, refreshPython, replace, showToast, stopProgram],
  );

  const clearWorkspace = useCallback(() => {
    const h = handleRef.current;
    if (!h) return;
    stopProgram(true);
    h.load({ blocks: { languageVersion: 0, blocks: [] } });
    setProjectName('Untitled');
    setExampleId('starter');
    refreshPython();
    persist('Untitled', 'starter');
  }, [persist, refreshPython, stopProgram]);

  /* ----------------------------- keyboard ------------------------------ */
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (filesOpen || e.isComposing || e.defaultPrevented || networkDirty) return;
      const target = e.target as HTMLElement;
      if (target.closest('input, textarea, [contenteditable]') && target.id !== 'terminal-answer') return;
      if (e.ctrlKey && e.key === 'Enter') {
        e.preventDefault();
        if (!runRef.current) runProgram();
      }
      if (e.key === 'Escape') {
        stopProgram();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [filesOpen, networkDirty, runProgram, stopProgram]);

  const openNetwork=useCallback(()=>{
    ws?.getToolbox()?.clearSelection();
    refreshPython();setNetworkOpen(true);setMobilePanel(false);
  },[ws,refreshPython]);
  const focusBlock=(id?:string)=>{
    if (networkDirty) {showToast('Apply or discard your network changes first.');return;}
    setNetworkOpen(false);setMobilePanel(false);
    if (!id || !ws?.getBlockById(id)) return;
    requestAnimationFrame(()=>{ws.centerOnBlock(id,true);handleRef.current?.highlight(id);});
  };
  const applyGraph=(next:WorkspaceState,undo=false,expected=workspaceState)=>{
    const h=handleRef.current;
    if (!h || runRef.current) return;
    const previous=h.save() as WorkspaceState;
    if (!undo && JSON.stringify(previous)!==JSON.stringify(expected)) throw new Error('Blocks changed. Discard these edits and reopen Network.');
    if (saveTimer.current) window.clearTimeout(saveTimer.current);
    h.load(next);
    setBeforeEdit(undo?null:previous);
    h.clearMarks();
    refreshPython();persist();setSnapshots([]);setTimeline(new WeightTimeline());setCharts([]);clearVariables();setRunState('idle');
  };
  /* ----------------------------- renders ------------------------------- */
  const currentExample = useMemo(() => EXAMPLES.find((e) => e.id === exampleId), [exampleId]);
  const examples = useMemo(() => {
    const words = exampleQuery.toLowerCase().split(/[\s/_-]+/).filter(Boolean);
    return EXAMPLES.filter(({ name, blurb }) => {
      const text = (name + ' ' + blurb).toLowerCase();
      return words.every(word => text.includes(word));
    });
  }, [exampleQuery]);

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <svg className="brand-mark" viewBox="0 0 32 32" width="26" height="26" aria-hidden>
            <rect x="3" y="4" width="26" height="7" rx="3" fill={COLORS.events} />
            <rect x="3" y="13" width="18" height="6" rx="3" fill={COLORS.model} transform="translate(4)" />
            <rect x="3" y="22" width="26" height="5" rx="2.5" fill={COLORS.training} />
          </svg>
          <div className="brand-text">
            <span className="brand-name">Gradflow</span>
            <span className="brand-tag">visual machine learning</span>
          </div>
        </div>

        <div className="project-field">
          <input
            aria-label="Project name"
            value={projectName}
            onChange={(e) => setProjectName(e.target.value)}
            onBlur={() => persist()}
            spellCheck={false}
          />
        </div>

        <div className="topbar-actions">
          <button type="button" className={`ghost-btn files-button${library.unseen ? ' has-results' : ''}`}
            aria-haspopup="dialog" aria-expanded={filesOpen} onClick={() => setFilesOpen(true)}
            title={library.unseen ? 'New results in Files' : 'Files and saved snapshots'}>
            <svg width="16" height="16" viewBox="0 0 20 20" fill="none" stroke="currentColor"
              strokeWidth="1.5" strokeLinejoin="round" aria-hidden>
              <path d="M2 5a2 2 0 0 1 2-2h4l2 2h6a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2zM2 8h16" />
            </svg>
            Files
          </button>
          <div className="menu-wrap" onKeyDown={e => {
            if (e.key === 'Escape' && menuOpen) {
              e.preventDefault();
              e.stopPropagation();
              setMenuOpen(null);
              examplesButton.current?.focus();
            }
          }}>
            <button
              ref={examplesButton}
              type="button"
              className="ghost-btn"
              aria-haspopup="menu"
              disabled={networkDirty}
              aria-expanded={menuOpen === 'examples'}
              onClick={() => {
                setExampleQuery('');
                setMenuOpen((m) => (m === 'examples' ? null : 'examples'));
              }}
            >
              Examples <span className="caret">▾</span>
            </button>
            {menuOpen === 'examples' && (
              <>
                <div className="menu-backdrop" onClick={() => setMenuOpen(null)} />
                <div className="menu">
                  <input className="example-search" type="search" aria-label="Search examples"
                    placeholder="Search examples…" value={exampleQuery}
                    autoFocus={window.matchMedia('(pointer: fine)').matches}
                    onChange={e => setExampleQuery(e.target.value)}
                    onKeyDown={e => {
                      if (e.key === 'ArrowDown') {
                        e.preventDefault();
                        e.currentTarget.parentElement?.querySelector<HTMLButtonElement>('.menu-item')?.focus();
                      }
                    }} />
                  {!examples.length && <p className="palette-empty">No examples match “{exampleQuery}”.</p>}
                  <div className="example-scroll" role="menu" aria-label="Examples">
                  {examples.map((ex) => (
                    <button
                      key={ex.id}
                      type="button"
                      role="menuitem"
                      className={`menu-item${ex.id === exampleId ? ' is-current' : ''}`}
                      onClick={() => {
                        setMenuOpen(null);
                        loadExample(ex.id);
                      }}
                    >
                      <span className="menu-item-name">{ex.name}</span>
                      <span className="menu-item-blurb">{ex.blurb}</span>
                    </button>
                  ))}
                  </div>
                </div>
              </>
            )}
          </div>
          <button type="button" className="ghost-btn" onClick={exportProject} disabled={archiving||networkDirty}
            title={archiving ? 'Preparing snapshots…' : `Download the program and all ${files.length} files in one .gradflow.json`}>
            Export
          </button>
          <button type="button" className="ghost-btn" disabled={networkDirty} onClick={() => fileInputRef.current?.click()} title="Open a .gradflow.json">
            Import
          </button>
          <input
            ref={fileInputRef}
            type="file"
            accept=".json,application/json"
            hidden
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) importProject(f);
              e.target.value = '';
            }}
          />
          <button type="button" className="ghost-btn" disabled={networkDirty} onClick={clearWorkspace} title="Start from a blank workspace">
            Clear
          </button>
        </div>
      </header>

      <div className="body">
        <main className="stage">
          <div className="stage-toolbar">
            <div className="editor-switch" role="group" aria-label="Editor view">
              <button type="button" aria-pressed={!networkOpen} onClick={()=>focusBlock()}>Blocks</button>
              <button type="button" aria-pressed={networkOpen} onClick={openNetwork}>Network
                {!!problems && !networkOpen && <span className="issue-count" title="Check layer connections">{problems}</span>}
              </button>
            </div>
            <div className="run-controls">
              {runState === 'waiting' ? (
                <button type="button" className="run-btn" disabled>Waiting…</button>
              ) : runState === 'running' ? (
                stepMode ? (
                  <button type="button" className="run-btn" disabled title="Step mode — use Step">
                    ▶ Running
                  </button>
                ) : (
                  <button type="button" className="run-btn is-pause" onClick={() => runRef.current?.pause()} title="Pause (Esc to stop)">
                    ❚❚ Pause
                  </button>
                )
              ) : runState === 'paused' ? (
                stepMode ? (
                  <button type="button" className="run-btn" onClick={stepProgram} title="Run the highlighted block, then pause again">
                    ▸ Next block
                  </button>
                ) : (
                  <button type="button" className="run-btn" onClick={() => runRef.current?.resume(false)} title="Resume">
                    ▶ Resume
                  </button>
                )
              ) : (
                <button
                  type="button"
                  className="run-btn"
                  onClick={() => void runProgram()}
                  disabled={!backendReady||networkDirty}
                  title="Run program (Ctrl+Enter)"
                >
                  {backendReady ? '▶ Run' : 'loading…'}
                </button>
              )}
              <button
                type="button"
                className="tool-btn"
                onClick={stepProgram}
                disabled={!backendReady || networkDirty || runState === 'waiting' || (stepMode && runState === 'running')}
                title="Run one statement at a time"
              >
                Step
              </button>
              <button
                type="button"
                className="tool-btn"
                onClick={() => stopProgram()}
                disabled={runState !== 'running' && runState !== 'paused' && runState !== 'waiting'}
                title="Stop (Esc)"
              >
                ■ Stop
              </button>
            </div>

            <div className="stage-meta">
              {beforeEdit && !networkDirty && <button className="tool-btn" disabled={!!runRef.current} onClick={()=>applyGraph(beforeEdit,true)}>Undo network</button>}
              {!beforeEdit && currentExample && <span className="meta-pill">{currentExample.name}</span>}
              {!beforeEdit && <span className="meta-hint">Ctrl+Enter run · Esc stop</span>}
            </div>
          </div>

          <div className="stage-workspace">
            <Workspace
              onWorkspaceReady={(w) => setWs(w)}
              onHandle={onHandle}
              onChanged={schedulePersist}
              onModuleBranch={request => {
                if (runRef.current || archiving) return showToast('Wait for the current run to finish.');
                if (networkDirty) return showToast('Apply or discard your network changes first.');
                setModuleBranch(request);
              }}
            />
            {moduleBranch && <ModuleBranchDialog request={moduleBranch} onClose={() => setModuleBranch(null)}
              onApply={(next, id) => {
                applyGraph(next, false, moduleBranch.state);
                setModuleBranch(null);
                focusBlock(id);
                showToast('Created module. Use Undo network to restore the previous blocks.');
              }} />}
            <Palette workspace={ws} onSpawned={refreshPython} />
            {networkOpen ? <NetworkWorkbench state={workspaceState} plans={networkPlans} snapshots={snapshots}
              timeline={timeline} files={files} put={put} dirty={networkDirty}
              onApply={applyGraph} onDirty={setNetworkDirty} goTo={focusBlock}
              busy={runState==='running'||runState==='paused'||runState==='waiting'||archiving}/>
              : ws && <ShapeBadges workspace={ws} checks={networkChecks} open={openNetwork}/>}
            <div className="status-strip">
              <span className={`status-dot is-${runState}`} />
              <span className="status-text">
                {runState === 'running'
                  ? progress || (stepMode ? 'running one block…' : 'running…')
                  : runState === 'waiting'
                    ? imagePrompt ? 'waiting for images in Files' : pendingFile ? 'waiting for a file in Files' : 'waiting for input in Terminal'
                    : runState === 'paused'
                      ? stepMode ? 'stepped — press “Next block” to run the highlighted block' : 'paused'
                      : runState === 'done'
                        ? 'finished — see Terminal for output'
                        : runState === 'error'
                          ? 'stopped on an error — see Terminal'
                          : runState === 'stopped' ? 'stopped' : 'ready'}
              </span>
              <span className="status-right mono">
                {backendReady && <span className="backend-label" title="TensorFlow.js backend">
                  {tf.getBackend() === 'webgl' ? 'WebGL' : 'CPU'} · </span>}
                {python ? `${python.split('\n').length} lines of PyTorch` : 'PyTorch preview'}
              </span>
            </div>
          </div>
        </main>

        <div className={`panel-wrap${mobilePanel ? ' is-open' : ''}`}>
          <Panel
            tab={tab}
            onTab={setTab}
            charts={charts}
            onRemoveVisual={(chart) => setCharts(current => current.filter(c => c.slot !== chart.slot))}
            python={python}
            lines={lines}
            input={input}
            variables={rows}
            mobileOpen={mobilePanel}
            runState={runState}
            progress={progress}
            onClear={clearHistory}
            onClearVisuals={() => setCharts([])}
            onSelectBlock={focusBlock}
          />
        </div>
      </div>

      <button
        type="button"
        className="mobile-panel-btn"
        aria-expanded={mobilePanel}
        onClick={() => {
          if (!mobilePanel && input) setTab('terminal');
          setMobilePanel((v) => !v);
        }}
      >
        {mobilePanel ? 'Close panel' : input ? 'Input' : TAB_LABELS[tab]}
      </button>

      {filesOpen && <FilesDrawer library={library} pending={pendingFile} image={imagePrompt} addBlock={addFileBlock}
        close={() => {
          if (pendingFile || imagePrompt) stopProgram();
          else setFilesOpen(false);
        }} />}

      {toast && (
        <div className="toast" role="status">
          {toast}
        </div>
      )}
    </div>
  );
}
