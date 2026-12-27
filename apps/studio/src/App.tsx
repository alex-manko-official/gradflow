import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import * as Blockly from 'blockly';
import * as tf from '@tensorflow/tfjs';
import {
  EXAMPLES,
  WorkspaceRunner,
  workspaceToPython,
  GradflowError,
  type ChartSpec,
  type PauseControl,
  type WorkspaceState,
} from '@gradflow/core';
import Workspace, { type WorkspaceHandle } from './Workspace';
import Palette from './Palette';
import Panel, { type ConsoleLine, type PanelTab } from './Panel';
import { COLORS } from './theme';

const STORAGE_KEY = 'gradflow:project:v1';

type RunState = 'idle' | 'running' | 'paused' | 'done' | 'error';

function now() {
  const d = new Date();
  return d.toLocaleTimeString('en-GB', { hour12: false });
}

export default function App() {
  const [ws, setWs] = useState<Blockly.WorkspaceSvg | null>(null);
  const handleRef = useRef<WorkspaceHandle | null>(null);
  const [tab, setTab] = useState<PanelTab>('visuals');
  const [chart, setChart] = useState<ChartSpec | null>(null);
  const [chartKey, setChartKey] = useState(0);
  const [python, setPython] = useState('');
  const [lines, setLines] = useState<ConsoleLine[]>([]);
  const [runState, setRunState] = useState<RunState>('idle');
  const [progress, setProgress] = useState('');
  const [projectName, setProjectName] = useState('Untitled');
  const [exampleId, setExampleId] = useState<string>('xor');
  const [menuOpen, setMenuOpen] = useState<'examples' | null>(null);
  const [toast, setToast] = useState<string | null>(null);
  const [backendReady, setBackendReady] = useState(false);
  const [mobilePanel, setMobilePanel] = useState(false);

  const lineId = useRef(0);
  const runnerRef = useRef<WorkspaceRunner | null>(null);
  const stoppedRef = useRef(false);
  const pausedRef = useRef(false);
  const pauseResumeRef = useRef<(() => void) | null>(null);
  const stepModeRef = useRef(false);
  const stepResumeRef = useRef<(() => void) | null>(null);
  /** One statement runs freely after each Step press; the gate after it pauses. */
  const stepFreePassRef = useRef(false);
  const [stepMode, setStepMode] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const saveTimer = useRef<number | null>(null);
  const toastTimer = useRef<number | null>(null);

  /* ----------------------------- init tfjs ----------------------------- */
  useEffect(() => {
    let alive = true;
    (async () => {
      try {
        // Prefer WebGL for speed; fall back to CPU when no GPU is available.
        const ok = await tf.setBackend('webgl').catch(() => false);
        if (!ok) await tf.setBackend('cpu');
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

  const pushLine = useCallback((kind: ConsoleLine['kind'], text: string, blockId?: string) => {
    setLines((prev) => [...prev.slice(-400), { id: ++lineId.current, kind, text, time: now(), blockId }]);
  }, []);

  /* --------------------------- workspace change --------------------------- */
  const refreshPython = useCallback(() => {
    const h = handleRef.current;
    if (!h) return;
    try {
      const state = h.save() as WorkspaceState;
      setPython(workspaceToPython(state));
    } catch (e) {
      setPython(`# Could not generate Python preview: ${(e as Error).message}`);
    }
  }, []);

  const persist = useCallback(() => {
    const h = handleRef.current;
    if (!h) return;
    try {
      const state = h.save();
      localStorage.setItem(STORAGE_KEY, JSON.stringify({ name: projectName, exampleId, state }));
    } catch {
      /* quota */
    }
  }, [projectName, exampleId]);

  const schedulePersist = useCallback(() => {
    if (saveTimer.current) window.clearTimeout(saveTimer.current);
    saveTimer.current = window.setTimeout(() => {
      refreshPython();
      persist();
    }, 200);
  }, [persist, refreshPython]);

  /* ----------------------------- load example ----------------------------- */
  const loadExample = useCallback(
    (id: string, announce = true) => {
      const ex = EXAMPLES.find((e) => e.id === id) ?? EXAMPLES[0];
      const h = handleRef.current;
      if (!h) return;
      stopProgram(true);
      const state = ex.workspace();
      h.load(state);
      h.clearMarks();
      setProjectName(ex.id === 'starter' ? 'Untitled' : ex.name.split(' · ')[0]);
      setExampleId(ex.id);
      setChart(null);
      setLines([]);
      setProgress('');
      setRunState('idle');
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
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [refreshPython, showToast],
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
          setProjectName(saved.name ?? 'Untitled');
          setExampleId(saved.exampleId ?? 'xor');
          const state = h.save() as WorkspaceState;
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
    setPython(workspaceToPython(state));
  }, []);

  /* -------------------------------- control ------------------------------- */

  const makeControl = (): PauseControl => ({
    waitIfPaused: async () => {
      if (stoppedRef.current) return;
      if (stepModeRef.current) {
        // Step mode: every gate pauses unless the user just pressed Step.
        if (stepFreePassRef.current) {
          stepFreePassRef.current = false;
          return;
        }
        pausedRef.current = true;
        setRunState('paused');
        await new Promise<void>((resolve) => {
          stepResumeRef.current = resolve;
        });
        if (stoppedRef.current) return;
        // Resumed by a Step press: the loop now runs exactly one gen.next()
        // (one statement) and comes back to this gate, where it pauses again.
        pausedRef.current = false;
        return;
      }
      if (pausedRef.current) {
        await new Promise<void>((resolve) => {
          pauseResumeRef.current = resolve;
        });
      }
    },
    // Between training epochs: real Pause/Stop still work, but step mode lets
    // the whole epoch loop run so one Step = one `train` block.
    waitBetweenEpochs: async () => {
      if (stoppedRef.current) return;
      if (stepModeRef.current) return;
      if (pausedRef.current) {
        await new Promise<void>((resolve) => {
          pauseResumeRef.current = resolve;
        });
      }
    },
    isStopped: () => stoppedRef.current,
  });

  const startRun = useCallback(
    async (mode: 'run' | 'step') => {
      const h = handleRef.current;
      if (!h || !ws) return;
      if (!backendReady) {
        showToast('TensorFlow.js is still loading…');
        return;
      }
      if (runnerRef.current) return;
      stoppedRef.current = false;
      pausedRef.current = false;
      stepModeRef.current = mode === 'step';
      // In step mode the first gate passes so the very first block is
      // highlighted before the program pauses on it.
      stepFreePassRef.current = mode === 'step';
      setStepMode(mode === 'step');
      pauseResumeRef.current = null;
      stepResumeRef.current = null;
      h.clearMarks();
      setLines([]);
      setProgress('');
      setRunState('running');
      setTab((t) => (t === 'console' ? 'console' : 'visuals'));

      const state = h.save() as WorkspaceState;
      const events = {
        onStep: (blockId: string | undefined) => {
          ws.highlightBlock(blockId ?? null);
        },
        onProgress: (text: string) => {
          // In step mode a block's progress line (e.g. "epoch 12/400") would
          // overwrite the "stepped" hint in the status strip — keep the hint.
          if (stepModeRef.current) return;
          setProgress(text);
        },
        onPrint: (text: string, blockId?: string) => {
          pushLine('out', text, blockId);
        },
        onVisual: (c: ChartSpec) => {
          setChart(c);
          setChartKey((k) => k + 1);
        },
        onError: (err: GradflowError) => {
          pushLine('error', err.hint ? `${err.message} — ${err.hint}` : err.message, err.blockId);
          if (err.blockId) h.markError(err.blockId);
          setRunState('error');
          setProgress('');
          setTab('console');
        },
        onFinish: () => {
          ws.highlightBlock(null);
          setProgress('');
          stepModeRef.current = false;
          setStepMode(false);
          setRunState((s) => (s === 'error' ? s : 'done'));
        },
      };

      const runner = new WorkspaceRunner(state, events, makeControl());
      runnerRef.current = runner;
      await runner.run();
      runnerRef.current = null;
      stepModeRef.current = false;
      pausedRef.current = false;
      setStepMode(false);
    },
    [backendReady, pushLine, showToast, ws],
  );

  const runProgram = useCallback(() => {
    void startRun('run');
  }, [startRun]);

  const stopProgram = useCallback((silent = false) => {
    stoppedRef.current = true;
    pausedRef.current = false;
    stepModeRef.current = false;
    stepFreePassRef.current = false;
    pauseResumeRef.current?.();
    pauseResumeRef.current = null;
    stepResumeRef.current?.();
    stepResumeRef.current = null;
    setStepMode(false);
    const h = handleRef.current;
    if (h) h.highlight(null);
    if (!silent) {
      setRunState('idle');
      setProgress('');
    }
  }, []);

  const pauseProgram = useCallback(() => {
    if (runState !== 'running') return;
    pausedRef.current = true;
    setRunState('paused');
    setProgress('paused');
  }, [runState]);

  const resumeProgram = useCallback(() => {
    pausedRef.current = false;
    const r = pauseResumeRef.current;
    pauseResumeRef.current = null;
    r?.();
    setProgress('');
    setRunState('running');
  }, []);

  const stepProgram = useCallback(() => {
    if (runState === 'paused' && stepModeRef.current) {
      // Advance one statement: unblock the gate and let exactly one statement run.
      setRunState('running');
      setProgress('step');
      const resume = stepResumeRef.current;
      stepResumeRef.current = null;
      resume?.();
      return;
    }
    if (runState === 'running' || runState === 'paused') {
      // Turn a live (or plain-paused) run into step-by-step mode: release any
      // plain pause and let the next gate stop.
      stepModeRef.current = true;
      setStepMode(true);
      pausedRef.current = false;
      const pr = pauseResumeRef.current;
      pauseResumeRef.current = null;
      pr?.();
      setRunState('running');
      setProgress('');
      return;
    }
    // idle / done / error: start a fresh program and pause at the first block.
    void startRun('step');
  }, [runState, startRun]);

  /* ------------------------------- project IO ------------------------------ */
  const exportProject = useCallback(() => {
    const h = handleRef.current;
    if (!h) return;
    const state = h.save();
    const payload = { format: 'gradflow-project', version: 1, name: projectName, state };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${projectName.replace(/[^a-z0-9_-]+/gi, '-').toLowerCase() || 'gradflow-project'}.gradflow.json`;
    a.click();
    URL.revokeObjectURL(url);
    showToast('Project exported');
  }, [projectName, showToast]);

  const importProject = useCallback(
    (file: File) => {
      const h = handleRef.current;
      if (!h) return;
      const reader = new FileReader();
      reader.onload = () => {
        try {
          const parsed = JSON.parse(String(reader.result)) as { format?: string; name?: string; state?: unknown };
          if (!parsed || parsed.format !== 'gradflow-project' || !parsed.state) {
            throw new Error('Not a Gradflow project file');
          }
          stopProgram(true);
          h.load(parsed.state);
          h.clearMarks();
          setProjectName(parsed.name ?? 'Imported program');
          setChart(null);
          refreshPython();
          persist();
          showToast('Project imported');
        } catch (e) {
          showToast(`Import failed: ${(e as Error).message}`);
        }
      };
      reader.readAsText(file);
    },
    [persist, refreshPython, showToast, stopProgram],
  );

  const clearWorkspace = useCallback(() => {
    const h = handleRef.current;
    if (!h) return;
    stopProgram(true);
    h.load({ blocks: { languageVersion: 0, blocks: [] } });
    setChart(null);
    setProjectName('Untitled');
    setExampleId('starter');
    refreshPython();
    persist();
  }, [persist, refreshPython, stopProgram]);

  /* ----------------------------- keyboard ------------------------------ */
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement)?.closest('input, textarea, [contenteditable]')) return;
      if (e.ctrlKey && e.key === 'Enter') {
        e.preventDefault();
        void runProgram();
      }
      if (e.key === 'Escape') {
        stopProgram();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [runProgram, stopProgram]);

  /* ----------------------------- renders ------------------------------- */
  const currentExample = useMemo(() => EXAMPLES.find((e) => e.id === exampleId), [exampleId]);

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
          <div className="menu-wrap">
            <button
              type="button"
              className="ghost-btn"
              aria-haspopup="menu"
              aria-expanded={menuOpen === 'examples'}
              onClick={() => setMenuOpen((m) => (m === 'examples' ? null : 'examples'))}
            >
              Examples <span className="caret">▾</span>
            </button>
            {menuOpen === 'examples' && (
              <>
                <div className="menu-backdrop" onClick={() => setMenuOpen(null)} />
                <div className="menu" role="menu">
                  {EXAMPLES.map((ex) => (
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
              </>
            )}
          </div>
          <button type="button" className="ghost-btn" onClick={exportProject} title="Download .gradflow.json">
            Export
          </button>
          <button type="button" className="ghost-btn" onClick={() => fileInputRef.current?.click()} title="Open a .gradflow.json">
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
          <button type="button" className="ghost-btn" onClick={clearWorkspace} title="Start from a blank workspace">
            Clear
          </button>
        </div>
      </header>

      <div className="body">
        <main className="stage">
          <div className="stage-toolbar">
            <div className="run-controls">
              {runState === 'running' ? (
                stepMode ? (
                  <button type="button" className="run-btn" disabled title="Step mode — use Step">
                    ▶ Running
                  </button>
                ) : (
                  <button type="button" className="run-btn is-pause" onClick={pauseProgram} title="Pause (Esc to stop)">
                    ❚❚ Pause
                  </button>
                )
              ) : runState === 'paused' ? (
                stepMode ? (
                  <button type="button" className="run-btn" onClick={stepProgram} title="Run the highlighted block, then pause again">
                    ▸ Next block
                  </button>
                ) : (
                  <button type="button" className="run-btn" onClick={resumeProgram} title="Resume">
                    ▶ Resume
                  </button>
                )
              ) : (
                <button
                  type="button"
                  className="run-btn"
                  onClick={() => void runProgram()}
                  disabled={!backendReady}
                  title="Run program (Ctrl+Enter)"
                >
                  {backendReady ? '▶ Run' : 'loading…'}
                </button>
              )}
              <button
                type="button"
                className="tool-btn"
                onClick={stepProgram}
                disabled={!backendReady}
                title="Run one statement at a time"
              >
                Step
              </button>
              <button
                type="button"
                className="tool-btn"
                onClick={() => stopProgram()}
                disabled={runState === 'idle' || runState === 'done' || runState === 'error'}
                title="Stop (Esc)"
              >
                ■ Stop
              </button>
            </div>

            <div className="stage-meta">
              {currentExample && <span className="meta-pill">{currentExample.name}</span>}
              <span className="meta-hint">Ctrl+Enter run · Esc stop</span>
            </div>
          </div>

          <div className="stage-workspace">
            <Workspace
              onWorkspaceReady={(w) => setWs(w)}
              onHandle={onHandle}
              onChanged={schedulePersist}
            />
            <Palette workspace={ws} onSpawned={refreshPython} />
            <div className="status-strip">
              <span className={`status-dot is-${runState}`} />
              <span className="status-text">
                {runState === 'running'
                  ? stepMode
                    ? 'running one block…'
                    : progress || 'running…'
                  : runState === 'paused'
                    ? stepMode
                      ? 'stepped — press “Next block” to run the highlighted block'
                      : progress || 'paused'
                    : runState === 'done'
                      ? 'finished — see Console for output'
                      : runState === 'error'
                        ? 'stopped on an error — see Console'
                        : 'ready'}
              </span>
              <span className="status-right mono">
                {python ? `${python.split('\n').length} lines of PyTorch` : 'PyTorch preview'}
              </span>
            </div>
          </div>
        </main>

        <div className={`panel-wrap${mobilePanel ? ' is-open' : ''}`}>
          <Panel
            tab={tab}
            onTab={setTab}
            chart={chart}
            chartKey={chartKey}
            python={python}
            consoleLines={lines}
            onClearConsole={() => setLines([])}
            onClearVisuals={() => {
              setChart(null);
              setProgress('');
            }}
            progress={progress}
            running={runState === 'running'}
            onSelectBlock={(id) => {
              const h = handleRef.current;
              if (!h || !ws) return;
              ws.centerOnBlock(id, true);
              h.highlight(id);
            }}
          />
        </div>
      </div>

      <button type="button" className="mobile-panel-btn" onClick={() => setMobilePanel((v) => !v)}>
        {mobilePanel ? 'Close panel' : tab === 'visuals' ? 'Visuals' : tab === 'python' ? 'Python' : 'Console'}
      </button>

      {toast && (
        <div className="toast" role="status">
          {toast}
        </div>
      )}
    </div>
  );
}
