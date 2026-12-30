import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import Brand from './Brand';
import { readStudioStorage } from './storage';
import {
  Blocks, Table2, Clock3, FlaskConical, FolderClosed, LayoutGrid, Network, PanelLeft, PanelRight,
  Pause, Play, Square, StepForward, TerminalSquare, Undo2, X,
} from 'lucide-react';
import { CanvasScale, HistoryControls, PanelDivider, ProjectMenu, useCompact } from './StudioTools';
import ExamplesPage, { useExamplesPage } from './ExamplesPage';
import ExperimentsPage, { useExperiments } from './ExperimentsPage';
import * as Blockly from 'blockly';
import * as tf from '@tensorflow/tfjs';
import {
  EXAMPLES, WeightTimeline, hasCompetitionBlocks, readStudy, type StudyProgram, type StudyReport,
  readNetworks, checkNetwork, architectureChart, isModel,
  StopSignal,
  WorkspaceRunner,
  collectProjectFiles,
  parseProject,
  serializeProject,
  upgradeBlockTypes,
  PROJECT_MAX_BYTES,
  workspaceToPython, studyWorkspace,
  type InterpreterEvents,
  type ChartSpec,
  type WorkspaceState,
} from '@eidovel/core';
import Workspace, { type WorkspaceHandle } from './Workspace';
import type { ModuleBranchRequest } from './moduleBranch';
import ModuleBranchDialog from './ModuleBranchDialog';
import Palette from './Palette';
import DataPreview from './DataPreview';
import DataWorkbench, { type DataHandle } from './DataWorkbench';
import NetworkWorkbench from './NetworkWorkbench';
import ShapeBadges from './ShapeBadges';
import Panel, { TAB_LABELS, type PanelTab, type PendingInput, type TerminalLine } from './Panel';
import { sklearnRuntime } from './sklearnRuntime';
import { RunControl, type RunState } from './RunControl';
import { useVariables } from './Variables';
import type { ImagePrompt } from './FilesPanel';
import FilesDrawer from './FilesDrawer';
import { useFileLibrary, type PendingFile, type StudioFile } from './fileLibrary';
import { paletteBlock, spawnBlock } from './spawn';

const STORAGE_KEY = 'eidovel:project:v1';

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
  const [dataOpen,setDataOpen]=useState(false);
  const dataRef=useRef<DataHandle>(null);
  const [dataEdit,setDataEdit]=useState(false);
  const [dataDraft,setDataDraft]=useState<StudyProgram>();
  const lastStudy=useRef<{program:StudyProgram;files:WeakSet<StudioFile>}>();
  const priorDataProject=useRef<{name:string;id:string}>();
  const [networkOpen,setNetworkOpen]=useState(false);
  const [networkBar, setNetworkBar] = useState<HTMLDivElement | null>(null);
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
  const customData=useMemo(()=>dataOpen&&!dataDraft&&hasCompetitionBlocks(workspaceState)&&!readStudy(workspaceState),[dataOpen,dataDraft,workspaceState]);
  const visiblePython=useMemo(()=>dataOpen && dataDraft && dataDraft.train && (dataDraft.test||dataDraft.model==='K-means')
    ? workspaceToPython(studyWorkspace(dataDraft)) : python,[dataOpen,dataDraft,python]);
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
  const gallery = useExamplesPage();
  const experiments = useExperiments();
  const [toast, setToast] = useState<string | null>(null);
  const [backendReady, setBackendReady] = useState(false);
  const [mobilePanel, setMobilePanel] = useState(false);
  const [panelHidden, hidePanel] = useState(false);
  const narrow = useCompact('(max-width: 960px)');
  const small = useCompact('(max-width: 680px)');
  const [libraryClosed, closeLibrary] = useState(small);
  const showPanel = narrow ? mobilePanel : !panelHidden;
  useEffect(() => closeLibrary(small), [small]);
  useEffect(() => {
    if (!ws) return;
    if (libraryClosed) ws.getToolbox()?.clearSelection();
    const updateSize = () => {
      if (!container?.isConnected) return;
      ws.getToolbox()?.position();
      Blockly.svgResize(ws);
      ws.resizeContents();
      ws.getFlyout()?.position();
    };
    const observer = new ResizeObserver(updateSize);
    const container = ws.getInjectionDiv().parentElement;
    if (container) observer.observe(container);
    // The phone layout contracts the category list when a flyout opens.
    const toolbox = container?.querySelector('.blocklyToolboxDiv');
    if (toolbox) observer.observe(toolbox);
    updateSize();
    return () => observer.disconnect();
  }, [ws, libraryClosed, showPanel, networkOpen]);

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
    setDataDraft(undefined);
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
      setDataOpen(false);
      setDataDraft(undefined);
      priorDataProject.current=undefined;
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
      if (dataRef.current && !dataRef.current.prepare()) return;
      const state = h.save() as WorkspaceState;
      const reports:StudyReport[]=[];
      const sources=new WeakSet<StudioFile>();
      lastStudy.current=undefined;
      const run = new RunControl(mode === 'step', setRunState);
      const measurement = experiments.start(projectName, state);
      let completed = false;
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

      const showTerminal = () => {
        setTab('terminal');
        setMobilePanel(true);
        hidePanel(false);
      };
      if (mode === 'run') showTerminal();

      // A stopped run may still be unwinding a training promise. Never let it
      // write into the next run or into a newly loaded workspace.
      const sklearn=sklearnRuntime(run.abort.signal,text=>{if(!run.isStopped())setProgress(text);},
        text=>{if(!run.isStopped())pushLine('out',text);});
      const events: InterpreterEvents = {
        fitCompetition:sklearn.fit,
        onStudy: report => reports.push(report),
        onInspect: (model,event) => {
          if (captureRef.current!==run) return;
          measurement.inspect(model,event);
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
          if (known) {sources.add(known);return known;}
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
          sources.add(selected);
          return selected;
        },
        onWriteFile: (file) => {
          if (!run.isStopped()) put(file, 'result');
        },
        onInput: (request) => {
          if (run.isStopped()) return run.waitForInput();
          setFilesOpen(false);
          h.highlight(request.blockId);
          showTerminal();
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
          pushLine('error', err.hint ? `${err.message} ${err.hint}` : err.message, err.blockId);
          if (err.blockId) h.markError(err.blockId);
          setRunState('error');
          showTerminal();
        },
        onStop: () => {
          if (!run.isStopped()) setRunState('stopped');
        },
        onFinish: () => {
          if (run.isStopped()) return;
          completed = true;
          const study=readStudy(state);
          if(study) {
            const result=find(study.result);
            if(result)sources.add(result);
            lastStudy.current={program:study,files:sources};
          }
          for (const report of reports) {
            experiments.recordStudy({title:study?.train ?? projectName,report:study?{...report,settings:study}:report,state,time:Date.now(),
              file:study ? find(study.result) : undefined});
          }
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
        sklearn.dispose();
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
              file => put(file, 'snapshot'), active, (model,text) => {
                history.attach(model,text);
                if (completed) measurement.capture(model,text,names.get(model));
              });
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
    [backendReady, clearHistory, clearVariables, experiments.start, experiments.recordStudy, find, flushVariables, projectName, pushLine, put, showToast, stopProgram, updateVariables, ws],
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
      if (!h || !loadExampleFiles(ex.id)) return false;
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
      if(readStudy(state)) {setDataOpen(true);setMobilePanel(false);}
      if (announce) showToast(`Loaded “${ex.name}”`);
      return true;
    },
    [loadExampleFiles, refreshPython, showToast, stopProgram],
  );

  /* ----------------------- on workspace ready / handle --------------------- */
  const onHandle = useCallback((h: WorkspaceHandle) => {
    handleRef.current = h;
    try {
      const raw = readStudioStorage(STORAGE_KEY);
      if (raw) {
        const saved = JSON.parse(raw) as { name?: string; exampleId?: string; state?: WorkspaceState };
        if (saved.state) {
          upgradeBlockTypes(saved.state.blocks?.blocks);
          h.load(saved.state);
          loadExampleFiles(saved.exampleId);
          setProjectName(saved.name ?? 'Untitled');
          setExampleId(saved.exampleId ?? 'xor');
          const state = h.save() as WorkspaceState;
          setWorkspaceState(state);
          if(readStudy(state)) setDataOpen(true);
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
    setDataOpen(false);
    setNetworkOpen(false);
    const type = file.kind === 'model' ? 'eidovel_load_model'
      : file.kind === 'weights' ? 'eidovel_load_weights' : 'eidovel_read_file';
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
    try {
      const current=h.save() as WorkspaceState;
      const snapshot=dataRef.current?.snapshot();
      text=serializeProject(projectName,snapshot ?? current,files.slice().reverse());
    }
    catch (e) { showToast((e as Error).message); return; }
    const blob = new Blob([text], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${projectName.replace(/[^a-z0-9_-]+/gi, '-').toLowerCase() || 'eidovel-project'}.eidovel.json`;
    a.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    showToast(files.length ? `Exported project with ${files.length} files` : 'Project exported');
  }, [files, projectName, showToast]);

  const importProject = useCallback(
    (file: File) => {
      const h = handleRef.current;
      if (!h) return;
      if (file.size > PROJECT_MAX_BYTES) return showToast('Project exceeds 400 MiB.');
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
          if(readStudy(parsed.state)) setDataOpen(true);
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
      if (gallery.visible || experiments.visible || filesOpen || e.isComposing || e.defaultPrevented || networkDirty) return;
      const target = e.target as HTMLElement;
      // Text fields keep all typing shortcuts, including slashes in replies and paths.
      if (target.closest('input, textarea, select, [contenteditable]') &&
          !(target.id === 'terminal-answer' && e.key === 'Escape')) return;
      if (e.key === '/' && !dataOpen && !networkOpen && !e.altKey && !e.ctrlKey && !e.metaKey && !document.querySelector('dialog[open]')) {
        e.preventDefault();
        ws?.getToolbox()?.clearSelection();
        closeLibrary(false);
        setMobilePanel(false);
        requestAnimationFrame(() => document.querySelector<HTMLInputElement>('.palette-search input')?.focus());
      }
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
  }, [gallery.visible, experiments.visible, filesOpen, networkDirty, networkOpen, dataOpen, runProgram, stopProgram, ws]);

  const openNetwork=useCallback(()=>{
    ws?.getToolbox()?.clearSelection();
    setDataOpen(false);refreshPython();setNetworkOpen(true);setMobilePanel(false);
  },[ws,refreshPython]);
  const focusBlock=(id?:string)=>{
    if (networkDirty) {showToast('Apply or discard your network changes first.');return;}
    setDataOpen(false);setNetworkOpen(false);setMobilePanel(false);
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
    setDataDraft(undefined);
    const restore=undo && dataEdit ? priorDataProject.current : undefined;
    if(restore){setProjectName(restore.name);setExampleId(restore.id);}
    priorDataProject.current=undefined;
    setDataEdit(false);
    setBeforeEdit(undo?null:previous);
    h.clearMarks();
    refreshPython();persist(restore?.name,restore?.id);setSnapshots([]);setTimeline(new WeightTimeline());setCharts([]);clearVariables();setRunState('idle');
  };
  /* ----------------------------- renders ------------------------------- */
  const currentExample = useMemo(() => EXAMPLES.find(e => e.id === exampleId), [exampleId]);
  const togglePanel = () => {
    if (!showPanel && input) setTab('terminal');
    if (narrow) setMobilePanel(!mobilePanel);
    else hidePanel(!panelHidden);
  };

  return <>
    <div ref={gallery.studio} className={`app${gallery.visible ? ' browsing-examples' : ''}${libraryClosed ? ' library-closed' : ''}`}>
      <header className="topbar">
        <Brand />

        <ProjectMenu name={projectName} example={exampleId === 'starter' ? undefined : currentExample?.name} rename={setProjectName} save={() => persist()} locked={networkDirty}
          archiving={archiving} fileCount={files.length} download={exportProject}
          upload={() => fileInputRef.current?.click()} clear={clearWorkspace}/>
        <nav className="topbar-actions" aria-label="Studio">
          <button type="button" className={`ghost-btn files-button${library.unseen ? ' has-results' : ''}`}
            aria-label="Files" aria-haspopup="dialog" aria-expanded={filesOpen} onClick={() => setFilesOpen(true)}
            title={library.unseen ? 'New results in Files' : 'Files and saved snapshots'}>
            <FolderClosed/><span>Files</span>
          </button>
          <button type="button" ref={gallery.trigger} className="ghost-btn examples-link"
            aria-label="Examples" title="Examples" disabled={networkDirty} onClick={() => { setToast(null); gallery.open(); }}>
            <LayoutGrid/><span>Examples</span>
          </button>
          <button type="button" className="ghost-btn experiments-link" title="Experiments" aria-label="Experiments"
            disabled={networkDirty || archiving || !!runRef.current} onClick={experiments.open}>
            <FlaskConical/><span>Experiments</span>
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
        </nav>
        <div className="run-controls">
          {runState === 'waiting' ? (
            <button type="button" className="run-btn" aria-label="Waiting" disabled><Clock3/><span>Waiting…</span></button>
          ) : runState === 'running' ? (
            stepMode ? (
              <button type="button" className="run-btn" disabled aria-label="Running" title="Step mode">
                <Play/><span>Running</span>
              </button>
            ) : (
              <button type="button" className="run-btn is-pause" aria-label="Pause" onClick={() => runRef.current?.pause()} title="Pause (Esc to stop)">
                <Pause/><span>Pause</span>
              </button>
            )
          ) : runState === 'paused' ? (
            stepMode ? (
              <button type="button" className="run-btn" aria-label="Next block" onClick={stepProgram} title="Run the highlighted block, then pause again">
                <StepForward/><span>Next block</span>
              </button>
            ) : (
              <button type="button" className="run-btn" aria-label="Resume" onClick={() => runRef.current?.resume(false)} title="Resume">
                <Play/><span>Resume</span>
              </button>
            )
          ) : (
            <button
              type="button"
              className="run-btn"
              onClick={() => void runProgram()}
              disabled={!backendReady||networkDirty}
              title="Run program (Ctrl+Enter)" aria-label={backendReady ? 'Run' : 'Loading'}
            >
              <Play/><span>{backendReady ? 'Run' : 'Loading…'}</span>
            </button>
          )}
          <button
            type="button"
            className="tool-btn" aria-label="Step"
            onClick={stepProgram}
            disabled={!backendReady || networkDirty || runState === 'waiting' || (stepMode && runState === 'running')}
            title="Run one statement at a time"
          >
            <StepForward/><span>Step</span>
          </button>
          <button
            type="button"
            className="tool-btn stop" aria-label="Stop"
            onClick={() => stopProgram()}
            disabled={runState !== 'running' && runState !== 'paused' && runState !== 'waiting'}
            title="Stop (Esc)"
          >
            <Square/><span>Stop</span>
          </button>
        </div>

      </header>

      <div className="body">
        <main className="stage">
          <div className="stage-toolbar">
            {!networkOpen && !dataOpen && <div className="library-title">
              {!libraryClosed && <strong>Block library</strong>}
              <button type="button" className="icon-btn" aria-expanded={!libraryClosed}
                aria-label="Block library" title={libraryClosed ? 'Show block library' : 'Hide block library'}
                onClick={() => {
                  if (small && !libraryClosed && ws?.getToolbox()?.getSelectedItem()) ws.getToolbox()?.clearSelection();
                  else closeLibrary(!libraryClosed);
                  setMobilePanel(false);
                }}>
                <PanelLeft/>
              </button>
            </div>}
            <div className="editor-switch" role="group" aria-label="Editor view">
              <button type="button" aria-pressed={!networkOpen&&!dataOpen} onClick={()=>focusBlock()}><Blocks/>Blocks</button>
              <button type="button" aria-pressed={dataOpen} disabled={networkDirty} onClick={()=>{
                ws?.getToolbox()?.clearSelection();refreshPython();setNetworkOpen(false);setMobilePanel(false);setDataOpen(true);
              }}><Table2/>Data</button>
              <button type="button" aria-pressed={networkOpen} onClick={openNetwork}><Network/>Network
                {!!problems && !networkOpen && <span className="issue-count" title="Check layer connections">{problems}</span>}
              </button>
            </div>
            <div className="network-bar" ref={setNetworkBar}/>
            <div className="stage-meta">
              {beforeEdit && !networkDirty && <button className="tool-btn" title={dataEdit?'Undo data program':'Undo network'}
                aria-label={dataEdit?'Undo data program':'Undo network'} disabled={!!runRef.current} onClick={()=>applyGraph(beforeEdit,true)}>
                <Undo2/><span>{dataEdit?'Undo data program':'Undo network'}</span>
              </button>}
              {!networkOpen && !dataOpen && ws && <HistoryControls ws={ws}/>}
              <button className="icon-btn mobile-panel-btn" type="button" aria-expanded={showPanel}
                title={showPanel ? 'Hide output panel' : 'Show output panel'} aria-label={showPanel ? 'Close panel' : TAB_LABELS[tab]}
                onClick={togglePanel}>
                {narrow ? showPanel ? <X/> : <TerminalSquare/> : <PanelRight/>}
                {narrow && <span>{showPanel ? 'Close' : input ? 'Input' : TAB_LABELS[tab]}</span>}
              </button>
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
            <Palette workspace={ws} onSpawned={() => {refreshPython(); if (small) closeLibrary(true)}} />
            {dataOpen ? <DataWorkbench ref={dataRef} library={library} state={workspaceState} draft={dataDraft} setDraft={setDataDraft}
              busy={!!runRef.current||archiving} completed={runState==='done'?lastStudy.current:undefined} files={()=>setFilesOpen(true)}
              apply={next=>{
                const program=readStudy(next);
                applyGraph(next);setDataEdit(true);
                if(program && !readStudy(workspaceState)){
                  const name=exampleId && (projectName==='Untitled'||projectName===currentExample?.name.split(' · ')[0])
                    ? program.model==='K-means'?'Row clusters':program.target+' prediction' : projectName;
                  priorDataProject.current={name:projectName,id:exampleId};
                  setProjectName(name);setExampleId('');persist(name,'');
                }
              }}
              example={id=>loadExample(id,false)} close={()=>focusBlock()}/>
              : networkOpen ? <NetworkWorkbench navigation={networkBar} state={workspaceState} plans={networkPlans} snapshots={snapshots}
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
                      ? stepMode ? 'Select Next block to continue' : 'paused'
                      : runState === 'done'
                        ? 'Finished. Output is in Terminal'
                        : runState === 'error'
                          ? 'Stopped. See the error in Terminal'
                          : runState === 'stopped' ? 'Stopped' : 'Ready'}
              </span>
              <span className="status-right mono">
                {backendReady && <span className="backend-label" title="TensorFlow.js backend">
                  {tf.getBackend() === 'webgl' ? 'WebGL' : 'CPU'} · </span>}
                {visiblePython ? `${visiblePython.split('\n').length} lines of Python` : 'Python preview'}
              </span>
              {!networkOpen && !dataOpen && ws && <CanvasScale ws={ws}/>}
            </div>
          </div>
        </main>

        <div className={`panel-wrap${showPanel ? ' is-open' : ''}`}>
          {!narrow && <PanelDivider/>}
          <Panel
            tab={tab}
            dataPreview={dataOpen && !customData ? <DataPreview files={files} program={dataDraft ?? readStudy(workspaceState)}/> : undefined}
            preview={networkOpen ? undefined : networkChecks[0]}
            openNetwork={openNetwork}
            onTab={setTab}
            charts={charts}
            onRemoveVisual={(chart) => setCharts(current => current.filter(c => c.slot !== chart.slot))}
            python={visiblePython}
            lines={lines}
            input={input}
            variables={rows}
            mobileOpen={showPanel}
            runState={runState}
            progress={progress}
            onClear={clearHistory}
            onClearVisuals={() => setCharts([])}
            onSelectBlock={focusBlock}
          />
        </div>
      </div>

      {filesOpen && <FilesDrawer openData={networkDirty ? undefined : ()=>{setFilesOpen(false);ws?.getToolbox()?.clearSelection();refreshPython();setNetworkOpen(false);setMobilePanel(false);setDataOpen(true);}} library={library} pending={pendingFile} image={imagePrompt} addBlock={addFileBlock}
        close={() => {
          if (pendingFile || imagePrompt) stopProgram();
          else setFilesOpen(false);
        }} />}

    </div>
    {gallery.visible && (
      <ExamplesPage
        current={exampleId}
        dirty={networkDirty}
        back={gallery.close}
        choose={(id) => {
          if (!networkDirty && loadExample(id)) gallery.close();
        }}
      />
    )}
    {experiments.visible && <ExperimentsPage experiments={experiments} title={projectName} state={workspaceState}
      files={files} put={put} disabled={networkDirty || archiving || !!runRef.current || !backendReady}
      apply={next=>{applyGraph(next);focusBlock();}} />}
    {toast && <div className="toast" role="status">{toast}</div>}
  </>;
}
