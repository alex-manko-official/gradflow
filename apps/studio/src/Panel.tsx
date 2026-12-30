import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from 'react';
import { pythonHeader, pythonNotebook, parseInput, type ChartSpec, type InputRequest, type InputType, type Value } from '@eidovel/core';
import VisualsTab from './visuals';
import type { NetworkCheck } from '@eidovel/core';
import NetworkPreview from './NetworkPreview';
import { Eraser } from 'lucide-react';
import Variables, { type VariableRow } from './Variables';
import type { RunState } from './RunControl';
import './terminal.css';

export interface TerminalLine {
  id: number;
  kind: 'out' | 'error' | 'prompt' | 'answer';
  text: string;
  time: string;
  blockId?: string;
}

export type PanelTab = 'terminal' | 'visuals' | 'python' | 'variables';

export const TAB_LABELS = {
  terminal: 'Terminal',
  visuals: 'Visuals',
  python: 'Python',
  variables: 'Variables',
} as const;

export interface PendingInput extends InputRequest {
  id: number;
  answer: (text: string, value: Value) => void;
}

interface TerminalProps {
  lines: TerminalLine[];
  input: PendingInput | null;
  runState: RunState;
  progress: string;
  mobileOpen: boolean;
  preview?: NetworkCheck;
  dataPreview?: ReactNode;
  openNetwork: () => void;
  onClear: () => void;
  onSelectBlock: (blockId: string) => void;
}

interface Props extends TerminalProps {
  tab: PanelTab;
  onTab: (tab: PanelTab) => void;
  charts: ChartSpec[];
  onRemoveVisual: (chart: ChartSpec) => void;
  python: string;
  variables: VariableRow[];
  onClearVisuals: () => void;
}

export default function Panel({
  tab, onTab, charts, onRemoveVisual, python, variables, onClearVisuals, ...terminal
}: Props) {
  return (
    <aside className="panel" aria-label="Inspector">
      <div className="panel-tabs" role="tablist" aria-label="Program output">
        {(Object.keys(TAB_LABELS) as PanelTab[]).map((id) => (
          <button
            key={id}
            type="button"
            role="tab"
            aria-selected={tab === id}
            tabIndex={tab === id ? 0 : -1}
            onKeyDown={event => {
              const ids = Object.keys(TAB_LABELS) as PanelTab[];
              const i = ids.indexOf(tab);
              const step = event.key === 'ArrowLeft' ? -1 : event.key === 'ArrowRight' ? 1 : 0;
              if (!step) return;
              event.preventDefault();
              const next = (i + step + ids.length) % ids.length;
              onTab(ids[next]);
              (event.currentTarget.parentElement?.children[next] as HTMLButtonElement)?.focus();
            }}
            className={`panel-tab${tab === id ? ' is-active' : ''}`}
            onClick={() => onTab(id)}
          >
            {TAB_LABELS[id]}
            {id === 'terminal' && terminal.input && <span className="tab-signal" title="Waiting for input" />}
            {id === 'visuals' && charts.length > 0 && tab !== id && <span className="tab-signal has-chart" title="Chart available" />}
          </button>
        ))}
      </div>
      <div className="panel-body">
        {/* Keep the prompt mounted so checking a plot or variable preserves a partial reply. */}
        <TerminalTab {...terminal} active={tab === 'terminal'} />
        <VisualsTab
          active={tab === 'visuals'}
          charts={charts}
          onClear={onClearVisuals}
          onRemove={onRemoveVisual}
          onSelectBlock={terminal.onSelectBlock}
          progress={terminal.progress}
          running={terminal.runState === 'running'}
        />
        {tab === 'python' && <PythonTab code={python} />}
        {tab === 'variables' && <Variables rows={variables} />}
      </div>
    </aside>
  );
}

/* ------------------------------------------------------------------ */



function PythonTab({ code }: { code: string }) {
  const [copied, setCopied] = useState(false);
  const sklearn=code.startsWith(pythonHeader);
  const incomplete=code.startsWith('# Competition script incomplete');
  const viewer=useRef<HTMLPreElement>(null);
  const jump=(line:number)=>{
    const pre=viewer.current;
    const target=pre?.firstElementChild?.children[line] as HTMLElement|undefined;
    if(pre && target)pre.scrollTop=target.offsetTop-2;
  };
  const lines=code.split('\n'), main=lines.indexOf('def main():');
  const sections:[string,number][]=[['Imports',0],['Program',main],
    ['Estimator',lines.findIndex(l=>l.includes('train_table(')&&!l.startsWith('def '))],
    ['Fit',lines.findIndex(l=>l.includes('clone(pipeline).fit('))],
    ['Predict',lines.findIndex(l=>l.startsWith('def predict_one('))]];
  useLayoutEffect(()=>{jump(sklearn?main:0);},[sklearn,main]);
  const save=(ext:'py'|'ipynb')=>{
    const a=document.createElement('a');
    a.href=URL.createObjectURL(new Blob([ext==='py'?code:pythonNotebook(code)],{type:ext==='py'?'text/x-python':'application/x-ipynb+json'}));
    a.download='eidovel-competition.'+ext;
    a.click();window.setTimeout(()=>URL.revokeObjectURL(a.href),1000);
  };
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      /* clipboard unavailable */
    }
  };
  return (
    <div className="python-tab">
      <div className="python-head">
        <p>
          <strong>{sklearn?'Python · scikit-learn':incomplete?'Finish the program':'Python preview'}</strong><br/>
          {sklearn?'Runnable with your input CSVs.':'Updated as you edit the blocks.'}
        </p>
        <div className="python-actions">
          <button type="button" className="small-btn" onClick={copy} disabled={incomplete}>{copied?'Copied':'Copy'}</button>
          {sklearn&&<>
            <button type="button" className="small-btn" aria-label="Download Python script" onClick={()=>save('py')}>.py</button>
            <button type="button" className="small-btn" aria-label="Download notebook" onClick={()=>save('ipynb')}>.ipynb</button>
          </>}
        </div>
      </div>
      {sklearn && <nav className="python-jump" aria-label="Jump to Python code">
        {sections.filter(([,line])=>line>=0).map(([label,line])=>
          <button type="button" key={label} onClick={()=>jump(line)}>{label}</button>)}
      </nav>}
      <pre ref={viewer} className={'python-code'+(sklearn?' python-script':'')} tabIndex={0}>
        <code>{highlightPython(code)}</code>
      </pre>
    </div>
  );
}

/** Very light syntax colouring: comments, strings, keywords, numbers. */
function highlightPython(code: string): ReactNode[] {
  const out: ReactNode[] = [];
  const lines = code.split('\n');
  const KEYWORDS =
    /^(import|from|as|for|in|range|if|else|elif|def|return|print|True|False|None|break|continue|while|class|with|not|and|or)$/;
  const TOKEN = /"[^"]*"|'[^']*'|\b\d+(?:\.\d+)?\b|\b[A-Za-z_][A-Za-z0-9_]*\b/g;
  lines.forEach((line, li) => {
    const commentIndex = line.indexOf('#');
    const codePart = commentIndex >= 0 ? line.slice(0, commentIndex) : line;
    const comment = commentIndex >= 0 ? line.slice(commentIndex) : '';
    const rendered: ReactNode[] = [];
    let last = 0;
    let m: RegExpExecArray | null;
    let key = 0;
    while ((m = TOKEN.exec(codePart)) !== null) {
      if (m.index > last) rendered.push(codePart.slice(last, m.index));
      const tok = m[0];
      if (/^["']/.test(tok)) rendered.push(<span key={key++} className="py-str">{tok}</span>);
      else if (/^\d/.test(tok)) rendered.push(<span key={key++} className="py-num">{tok}</span>);
      else if (KEYWORDS.test(tok)) rendered.push(<span key={key++} className="py-kw">{tok}</span>);
      else rendered.push(tok);
      last = m.index + tok.length;
    }
    if (last < codePart.length) rendered.push(codePart.slice(last));
    if (comment) rendered.push(<span key="c" className="py-comment">{comment}</span>);
    out.push(
      <span key={li} className="py-line">
        {rendered}
        {'\n'}
      </span>,
    );
  });
  return out;
}

/* ------------------------------------------------------------------ */

const TERMINAL_STATUS: Record<RunState, string> = {
  idle: 'Ready',
  waiting: 'Waiting for input',
  paused: 'Paused',
  running: 'Running',
  stopped: 'Stopped',
  done: 'Finished',
  error: 'Error',
};

function TerminalTab({
  active, lines, input, mobileOpen, preview, dataPreview, openNetwork, runState, progress, onClear, onSelectBlock,
}: TerminalProps & { active: boolean }) {
  const log = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (active && log.current) log.current.scrollTop = log.current.scrollHeight;
  }, [active, lines, input]);

  return (
    <div className="console-tab terminal" hidden={!active}>
      {(lines.length > 0 || runState !== 'idle') && <div className="console-head">
        <span className="terminal-state" role="status">
          <span className={`status-dot is-${runState}`} />
          {runState === 'waiting' && !input ? 'Waiting for a file' : TERMINAL_STATUS[runState]}
        </span>
        <button type="button" className="link-btn" onClick={onClear} disabled={!lines.length}>
          <Eraser size={15}/> Clear
        </button>
      </div>}
      <div className="console-lines" ref={log} role="log" aria-live="polite">
        {!lines.length && !input && runState === 'idle' && (dataPreview ??
          <div className="empty-visuals terminal-empty">
            <NetworkPreview model={preview} open={openNetwork}/>
            <h3>Ready to run</h3>
            <p>Press <strong>Run</strong> or <kbd>Ctrl + Enter</kbd> to see output and answer prompts here.</p>
          </div>
        )}
        {lines.map((l) => (
          <button
            key={l.id}
            type="button"
            className={`console-line is-${l.kind}`}
            onClick={() => l.blockId && onSelectBlock(l.blockId)}
            disabled={!l.blockId}
            title={l.blockId ? 'Go to this block' : undefined}
          >
            <span className="console-time">{l.time}</span>
            <span className="console-text">{l.kind === 'answer' && '› '}{l.text}</span>
          </button>
        ))}
      </div>
      {runState === 'running' && progress && <div className="visual-progress">{progress}</div>}
      {input && <Reply key={input.id} request={input} active={active} mobileOpen={mobileOpen} />}
    </div>
  );
}

const EXAMPLES: Record<InputType, string> = {
  text: 'Type your answer',
  integer: 'e.g. 12',
  number: 'e.g. 3.5',
  list: 'e.g. [1, 2, 3]',
  boolean: 'yes or no',
};

function Reply({ request, active, mobileOpen }: { request: PendingInput; active: boolean; mobileOpen: boolean }) {
  const field = useRef<HTMLInputElement>(null);
  const [draft, setDraft] = useState('');
  const [error, setError] = useState('');

  useEffect(() => {
    if (active && (mobileOpen || !window.matchMedia('(max-width: 960px)').matches)) {
      field.current?.focus({ preventScroll: true });
    }
  }, [active, mobileOpen]);

  return (
    <form
      className="terminal-reply"
      onSubmit={(event) => {
        event.preventDefault();
        try {
          request.answer(draft, parseInput(draft, request.type));
        } catch (e) {
          setError((e as Error).message);
          field.current?.focus();
          field.current?.select();
        }
      }}
    >
      <div className="terminal-question">
        <label htmlFor="terminal-answer">{request.prompt || 'Enter a value'}</label>
        <span className="mono">{request.type}</span>
      </div>
      <div className="terminal-field">
        <span aria-hidden="true">›</span>
        <input
          id="terminal-answer"
          ref={field}
          type="text"
          autoComplete="off"
          spellCheck={false}
          placeholder={EXAMPLES[request.type]}
          value={draft}
          aria-invalid={Boolean(error)}
          aria-describedby={error ? 'input-error' : undefined}
          onChange={(event) => {
            setDraft(event.currentTarget.value);
            setError('');
          }}
          onKeyDown={(event) => {
            // Keep Ctrl+Enter reserved for Run, and let IME compositions finish first.
            if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) event.preventDefault();
          }}
        />
        <button type="submit" className="run-btn" title="Send answer (Enter)">Send ↵</button>
      </div>
      {error && <div id="input-error" role="alert">{error}</div>}
    </form>
  );
}
