import { useEffect, useRef, useState, type ReactNode } from 'react';
import type { ChartSpec } from '@gradflow/core';
import { drawAccuracy, drawBars, drawConfusion, drawLoss, drawProbabilities } from './charts';
import { COLORS } from './theme';

export interface ConsoleLine {
  id: number;
  kind: 'out' | 'error' | 'info';
  text: string;
  time: string;
  blockId?: string;
}

export type PanelTab = 'visuals' | 'python' | 'console';

interface Props {
  tab: PanelTab;
  onTab: (tab: PanelTab) => void;
  chart: ChartSpec | null;
  chartKey: number;
  python: string;
  consoleLines: ConsoleLine[];
  onClearConsole: () => void;
  onClearVisuals: () => void;
  progress: string;
  running: boolean;
  onSelectBlock?: (blockId: string) => void;
}

const TABS: { id: PanelTab; label: string }[] = [
  { id: 'visuals', label: 'Visuals' },
  { id: 'python', label: 'Python' },
  { id: 'console', label: 'Console' },
];

export default function Panel({
  tab,
  onTab,
  chart,
  chartKey,
  python,
  consoleLines,
  onClearConsole,
  onClearVisuals,
  progress,
  running,
  onSelectBlock,
}: Props) {
  return (
    <aside className="panel" aria-label="Inspector">
      <div className="panel-tabs" role="tablist">
        {TABS.map((t) => (
          <button
            key={t.id}
            type="button"
            role="tab"
            aria-selected={tab === t.id}
            className={`panel-tab${tab === t.id ? ' is-active' : ''}`}
            onClick={() => onTab(t.id)}
          >
            {t.label}
            {t.id === 'console' && consoleLines.length > 0 && <span className="tab-count">{consoleLines.length}</span>}
          </button>
        ))}
      </div>

      <div className="panel-body">
        {tab === 'visuals' && (
          <VisualsTab
            chart={chart}
            chartKey={chartKey}
            onClear={onClearVisuals}
            progress={progress}
            running={running}
          />
        )}
        {tab === 'python' && <PythonTab code={python} />}
        {tab === 'console' && (
          <ConsoleTab lines={consoleLines} onClear={onClearConsole} onSelectBlock={onSelectBlock} />
        )}
      </div>
    </aside>
  );
}

/* ------------------------------------------------------------------ */

function VisualsTab({
  chart,
  chartKey,
  onClear,
  progress,
  running,
}: {
  chart: ChartSpec | null;
  chartKey: number;
  onClear: () => void;
  progress: string;
  running: boolean;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const wrapRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    const wrap = wrapRef.current;
    if (!canvas || !wrap || !chart) return;
    const draw = () => {
      const width = Math.max(260, wrap.clientWidth - 2);
      const dpr = window.devicePixelRatio || 1;
      const height =
        chart.kind === 'confusion'
          ? Math.min(360, Math.max(220, width * 0.8))
          : chart.kind === 'probabilities'
            ? Math.max(160, Math.min(380, 40 + (chart.probs?.length ?? 0) * 34))
            : chart.kind === 'accuracy'
              ? 130
              : chart.kind === 'loss'
                ? 260
                : 200;
      const opts = { width, height, dpr };
      switch (chart.kind) {
        case 'loss':
          drawLoss(canvas, chart, opts);
          break;
        case 'probabilities':
          drawProbabilities(canvas, chart, opts);
          break;
        case 'confusion':
          drawConfusion(canvas, chart, opts);
          break;
        case 'accuracy':
          drawAccuracy(canvas, chart, opts);
          break;
        case 'bars':
        default:
          drawBars(canvas, chart, opts);
          break;
      }
    };
    draw();
    const ro = new ResizeObserver(draw);
    ro.observe(wrap);
    return () => ro.disconnect();
  }, [chart, chartKey]);

  if (!chart) {
    return (
      <div className="empty-visuals">
        <div className="empty-glyph" aria-hidden>
          <svg viewBox="0 0 120 80" width="120" height="80">
            <rect x="6" y="10" width="108" height="60" rx="4" fill="none" stroke={COLORS.rule} strokeWidth="1.5" />
            <path d="M18 56 L38 44 L55 48 L72 28 L90 34 L102 20" fill="none" stroke={COLORS.accent} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
            <circle cx="18" cy="56" r="2.5" fill={COLORS.accent} />
            <circle cx="102" cy="20" r="2.5" fill={COLORS.accent} />
          </svg>
        </div>
        <h3>Nothing plotted yet</h3>
        <p>
          Press <kbd>▶ Run</kbd> to execute the program. Datasets, loss curves, accuracy, confusion matrices and
          class probabilities will appear here as the program reaches them.
        </p>
      </div>
    );
  }

  return (
    <div className="visuals">
      <div className="visual-head">
        <div>
          <span className="visual-kind">{kindLabel(chart.kind)}</span>
          <h3 className="visual-title">{chart.title}</h3>
        </div>
        <button type="button" className="link-btn" onClick={onClear}>
          clear
        </button>
      </div>
      <div className="visual-canvas-wrap" ref={wrapRef}>
        <canvas ref={canvasRef} aria-label={chart.title} />
      </div>
      {chart.kind === 'loss' && (
        <div className="visual-legend">
          <span>
            <i style={{ background: COLORS.training }} /> loss
          </span>
          {chart.seriesAcc?.some((v) => Number.isFinite(v)) && (
            <span>
              <i className="dashed" style={{ background: COLORS.evaluate }} /> accuracy
            </span>
          )}
          <span className="mono muted">{chart.series?.length ?? 0} epochs</span>
        </div>
      )}
      {chart.kind === 'probabilities' && chart.classNames && (
        <div className="visual-legend wrap">
          {chart.classNames.map((n, i) => (
            <span key={n}>
              <i style={{ background: [COLORS.dataset, COLORS.training, COLORS.accent, COLORS.control, COLORS.events, COLORS.model][i % 6] }} />
              {n}
            </span>
          ))}
        </div>
      )}
      {running && progress && <div className="visual-progress">{progress}</div>}
    </div>
  );
}

function kindLabel(k: ChartSpec['kind']): string {
  switch (k) {
    case 'loss':
      return 'training curve';
    case 'probabilities':
      return 'class probabilities';
    case 'confusion':
      return 'confusion matrix';
    case 'accuracy':
      return 'accuracy';
    default:
      return 'overview';
  }
}

/* ------------------------------------------------------------------ */

function PythonTab({ code }: { code: string }) {
  const [copied, setCopied] = useState(false);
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
          <strong>The same program as PyTorch.</strong> Blocks on the left, the library code they stand for on the
          right — updated as you build.
        </p>
        <button type="button" className="small-btn" onClick={copy}>
          {copied ? 'copied ✓' : 'copy'}
        </button>
      </div>
      <pre className="python-code" tabIndex={0}>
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

function ConsoleTab({
  lines,
  onClear,
  onSelectBlock,
}: {
  lines: ConsoleLine[];
  onClear: () => void;
  onSelectBlock?: (blockId: string) => void;
}) {
  const endRef = useRef<HTMLDivElement | null>(null);
  useEffect(() => {
    endRef.current?.scrollIntoView({ block: 'end' });
  }, [lines.length]);
  return (
    <div className="console-tab">
      <div className="console-head">
        <span className="mono muted">output</span>
        <button type="button" className="link-btn" onClick={onClear}>
          clear
        </button>
      </div>
      {lines.length === 0 ? (
        <p className="console-empty">Lines printed by “show” blocks and error messages appear here.</p>
      ) : (
        <div className="console-lines" role="log" aria-live="polite">
          {lines.map((l) => (
            <button
              key={l.id}
              type="button"
              className={`console-line is-${l.kind}`}
              onClick={() => l.blockId && onSelectBlock?.(l.blockId)}
              disabled={!l.blockId}
              title={l.blockId ? 'Select the block that printed this' : undefined}
            >
              <span className="console-time">{l.time}</span>
              <span className="console-text">{l.text}</span>
            </button>
          ))}
          <div ref={endRef} />
        </div>
      )}
    </div>
  );
}
