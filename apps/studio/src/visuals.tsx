import { useEffect, useMemo, useRef, useState, type PointerEvent } from 'react';
import type { ChartSpec } from '@gradflow/core';
import { drawVisual, downloadVisual, type Figure, type Hit, type Legend, type Metric } from './charts';
import { COLORS } from './theme';
import './visuals.css';

type SelectBlock = (id: string) => void;

interface Props {
  charts: ChartSpec[];
  active: boolean;
  onClear: () => void;
  onRemove: (chart: ChartSpec) => void;
  onSelectBlock: SelectBlock;
  progress: string;
  running: boolean;
}

const kinds: Record<ChartSpec['kind'], string> = {
  loss: 'Training', probabilities: 'Class probabilities', confusion: 'Confusion matrix', accuracy: 'Accuracy',
  bars: 'Bars', scatter: 'Scatter', line: 'Line', histogram: 'Histogram', matrix: 'Matrix',
  heatmap: 'Heatmap', image: 'Image', architecture: 'Architecture',
};

const tools = {
  expand: 'M3 9V3h6 M15 3h6v6 M21 15v6h-6 M9 21H3v-6',
  close: 'M5 5l14 14 M5 19L19 5',
  style: 'M4 6h6m4 0h6M4 12h10m4 0h2M4 18h2m4 0h10 M10 4v4m4-4v4m0 2v4m4-4v4M6 16v4m4-4v4 M10 4h4m-4 4h4m0 2h4m-4 4h4M6 16h4m-4 4h4',
  source: 'M14 4h6v6 M20 4L9 15 M11 5H5v14h14v-6',
  remove: 'M4 6h16M9 6V3h6v3M6 6l1 15h10l1-15 M10 10v7m4-7v7',
  list: 'M4 5h16M4 12h16M4 19h16',
  grid: 'M4 4h6v6H4zM14 4h6v6h-6zM4 14h6v6H4zM14 14h6v6h-6z',
};

function Tool({ icon, label, onClick, pressed }: {
  icon: keyof typeof tools; label: string; onClick: () => void; pressed?: boolean;
}) {
  return (
    <button type="button" className={'plot-tool is-' + icon} title={label} aria-label={label}
      aria-pressed={pressed} onClick={onClick}>
      <svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor"
        strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
        <path d={tools[icon]} />
      </svg>
    </button>
  );
}

export function Plot({ chart, metric, expanded, onSelect }: {
  chart: ChartSpec; metric: Metric; expanded: boolean; onSelect: SelectBlock;
}) {
  const view = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const figure = useRef<Figure | null>(null);
  const [legend, setLegend] = useState<Legend[]>([]);
  const [hover, setHover] = useState<(Hit & { x: number; y: number })>();
  useEffect(() => {
    const host = view.current, surface = canvas.current;
    if (!host || !surface) return;
    let lastWidth = 0;
    const paint = () => {
      const width = host.clientWidth;
      if (!width || width === lastWidth) return;
      lastWidth = width;
      setHover(undefined);
      const next = drawVisual(surface, chart, width, metric, expanded);
      const previous = figure.current?.legend;
      figure.current = next;
      if (previous?.length !== next.legend.length || next.legend.some(({name,color,dashed}, i) =>
        previous[i].name !== name || previous[i].color !== color || previous[i].dashed !== dashed)) {
        setLegend(next.legend);
      }
    };
    // Training may deliver several updates in a frame. Draw the latest epoch
    // outside the commit effect and keep the last drawing until it is ready.
    const frame = requestAnimationFrame(paint);
    const observer = new ResizeObserver(paint);
    observer.observe(host);
    return () => { cancelAnimationFrame(frame); observer.disconnect(); };
  }, [chart, metric, expanded]);

  const probe = (e: PointerEvent<HTMLCanvasElement>) => {
    const frame = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - frame.left, y = e.clientY - frame.top;
    const hit = figure.current?.hit(x, y);
    const host = view.current!;
    setHover(hit && { ...hit, x: x - host.scrollLeft, y: y - host.scrollTop });
  };
  const rect = hover?.box;
  return (
    <>
      <div className="plot-frame">
        <div className="plot-viewport" ref={view} onScroll={() => setHover(undefined)}>
          <div className="plot-paper">
            <canvas ref={canvas} aria-label={chart.title} role="img"
              onPointerMove={probe} onPointerDown={probe} onPointerLeave={() => setHover(undefined)}
              style={{ cursor: hover?.blockId ? 'pointer' : 'crosshair' }}
              onClick={e => {
                const frame = e.currentTarget.getBoundingClientRect();
                const id = figure.current?.hit(e.clientX - frame.left, e.clientY - frame.top)?.blockId;
                if (id) onSelect(id);
              }} />
            {rect && <span className="plot-marker" style={{ left: rect[0], top: rect[1], width: rect[2], height: rect[3] }} />}
            {hover?.dot && <span className="plot-marker dot" style={{ left: hover.dot[0], top: hover.dot[1] }} />}
          </div>
        </div>
        {hover && <div className="plot-tip" role="tooltip" style={{
          [hover.x > (view.current?.clientWidth ?? 0) / 2 ? 'left' : 'right']: 6,
          [hover.y > (view.current?.clientHeight ?? 0) / 2 ? 'top' : 'bottom']: 6,
        }}>{hover.text}</div>}
      </div>
      {!!legend.length && <div className="visual-legend">
        {legend.map(({ name, color, dashed }, i) => <span key={i}>
          <i className={dashed ? 'dashed' : ''} style={dashed ? { color } : { background: color }} />{name}
        </span>)}
      </div>}
    </>
  );
}

type Overrides = NonNullable<ChartSpec['style']> & { title?: string };
type CardProps = Pick<Props, 'active' | 'onSelectBlock' | 'onRemove'> & { chart: ChartSpec };

function Card({ active, chart: source, onSelectBlock, onRemove }: CardProps) {
  const [expanded, setExpanded] = useState(false);
  const [settings, setSettings] = useState(false);
  const [changes, setChanges] = useState<Overrides>({});
  const [metric, setMetric] = useState<Metric>('both');
  const [message, setMessage] = useState('');
  const dialog = useRef<HTMLDialogElement>(null);
  const chart = useMemo(() => {
    const { title, ...style } = changes;
    return {
      ...source, title: title || source.title,
      style: { xLabel: source.featureNames?.[0], yLabel: source.featureNames?.[1], ...source.style, ...style },
      lines: changes.color && source.lines
        ? source.lines.map((s, i) => i ? s : { ...s, color: changes.color }) : source.lines,
    };
  }, [source, changes]);
  const { kind, style, architecture } = chart;
  const hasAxes = ['loss', 'line', 'scatter', 'histogram', 'bars'].includes(kind);
  const hasGrid = hasAxes || ['matrix', 'heatmap', 'confusion'].includes(kind);
  const hasLegend = ['line', 'loss', 'heatmap', 'probabilities'].includes(kind) || (kind === 'scatter' && chart.classNames);
  const hasColor = ['loss', 'line', 'bars', 'histogram', 'heatmap', 'accuracy'].includes(kind) || (kind === 'scatter' && !chart.classNames);
  const accuracy = chart.seriesAcc?.some(Number.isFinite) || chart.validationAcc?.some(Number.isFinite);
  const rate = chart.learningRates?.some(Number.isFinite);
  const options = [
    ...(accuracy ? [['both', 'Loss + accuracy']] : []), ['loss', 'Loss'],
    ...(accuracy ? [['accuracy', 'Accuracy']] : []), ...(rate ? [['rate', 'Learning rate']] : []),
  ];
  const mode = kind === 'loss' && !options.some(([m]) => m === metric) ? 'loss' : metric;
  const select = (id: string) => {
    setExpanded(false);
    onSelectBlock(id);
  };
  const save = async () => {
    setMessage('');
    try { await downloadVisual(chart, mode); }
    catch (e) { setMessage((e as Error).message); }
  };
  useEffect(() => {
    if (expanded && active) dialog.current?.showModal();
    else if (!active) setExpanded(false);
  }, [expanded, active]);
  if (!active) return null;
  const content = (
    <>
      <header className="plot-head">
        <div>
          <div className="visual-kind">{kinds[kind]}</div>
          <h3 className="visual-title">{chart.title}</h3>
        </div>
        <div className="plot-actions">
          <Tool icon="style" label="Chart settings" pressed={settings} onClick={() => setSettings(!settings)} />
          {chart.blockId && <Tool icon="source" label="Show source block" onClick={() => select(chart.blockId!)} />}
          <button type="button" className="plot-tool" title="Download PNG" aria-label="Download PNG" onClick={save}>PNG</button>
          {!expanded && <Tool icon="remove" label="Remove chart" onClick={() => onRemove(source)} />}
          <Tool icon={expanded ? 'close' : 'expand'} label={expanded ? 'Close full screen' : 'Full screen'}
            onClick={() => setExpanded(!expanded)} />
        </div>
      </header>
      {message && <div role="alert">{message}</div>}
      {settings && <div className="plot-options">
        <label>Title<input maxLength={100} value={changes.title ?? source.title}
          onChange={e => setChanges({ ...changes, title: e.target.value })} /></label>
        {hasAxes && (['xLabel', 'yLabel'] as const).map(key => (
          <label key={key}>{key === 'xLabel' ? 'X label' : 'Y label'}<input maxLength={80}
            value={style[key] ?? ''} onChange={e => setChanges({ ...changes, [key]: e.target.value })} /></label>
        ))}
        <div>
          {hasColor && <label>Color<input type="color" value={style.color || chart.lines?.[0]?.color ||
            (kind === 'loss' ? COLORS.training : kind === 'bars' ? COLORS.dataset : COLORS.accent)}
            onChange={e => setChanges({ ...changes, color: e.target.value })} /></label>}
          {hasGrid && <label><input type="checkbox" checked={style.grid !== false}
            onChange={e => setChanges({ ...changes, grid: e.target.checked })} />Grid</label>}
          {hasLegend && <label><input type="checkbox" checked={style.legend !== false}
            onChange={e => setChanges({ ...changes, legend: e.target.checked })} />Legend</label>}
          <button type="button" className="link-btn" onClick={() => setChanges({})}>Reset</button>
        </div>
      </div>}
      {kind === 'loss' && <div className="plot-summary">
        <span>{chart.series?.length ?? 0} epochs</span>
        {options.length > 1 && <select aria-label="Training metric" value={mode} onChange={e => setMetric(e.target.value as Metric)}>
          {options.map(([value, name]) => <option key={value} value={value}>{name}</option>)}
        </select>}
      </div>}
      {architecture && <div className="plot-summary">
        <span>{architecture.layers.length} layers · {architecture.params?.toLocaleString('en-US') ?? '?'} parameters</span>
        {architecture.layers.some(layer => layer.blockId) &&
          <select aria-label="Select layer block" value="" onChange={e => select(e.target.value)}>
            <option value="" disabled>Go to layer…</option>
            {architecture.layers.map(({ blockId, name }, i) =>
              blockId && <option key={i} value={blockId}>{i + 1}. {name}</option>)}
          </select>}
      </div>}
      <Plot chart={chart} metric={mode} expanded={expanded} onSelect={select} />
    </>
  );
  return expanded ? (
    <dialog ref={dialog} className="plot-card plot-dialog" aria-label={chart.title}
      onKeyDown={e => e.stopPropagation()} onCancel={() => setExpanded(false)}>
      {content}
    </dialog>
  ) : <article className="plot-card" aria-label={chart.title}>{content}</article>;
}

const chartKeys = new WeakMap<ChartSpec, number>();
let counter = 0;
function chartKey(chart: ChartSpec) {
  if (chart.slot) return chart.slot;
  if (!chartKeys.has(chart)) chartKeys.set(chart, ++counter);
  return chartKeys.get(chart);
}

export default function VisualsTab({ charts, active, onClear, onRemove, onSelectBlock, running, progress }: Props) {
  const [grid, setGrid] = useState(false);
  if (!charts.length) return active ? (
    <div className="empty-visuals">
      <svg viewBox="0 0 120 80" width="120" height="80" fill="none" aria-hidden="true">
        <rect x="6" y="10" width="108" height="60" rx="4" stroke={COLORS.rule} strokeWidth="1.5" />
        <path d="M18 56 L38 44 L55 48 L72 28 L90 34 L102 20" stroke={COLORS.accent} strokeWidth="2" strokeLinecap="round" />
        <circle cx="102" cy="20" r="2.5" fill={COLORS.accent} />
      </svg>
      <h3>Nothing plotted yet</h3>
      <p>Add a block from <strong>Visuals</strong> or train a model. Press <kbd>▶ Run</kbd> to see the results here.</p>
    </div>
  ) : null;
  return (
    <div className="plots" hidden={!active}>
      <div className="plot-toolbar">
        <strong>{charts.length} {charts.length === 1 ? 'figure' : 'figures'}</strong>
        <Tool icon="list" label="List view" pressed={!grid} onClick={() => setGrid(false)} />
        <Tool icon="grid" label="Grid view" pressed={grid} onClick={() => setGrid(true)} />
        <button type="button" className="link-btn" onClick={onClear}>clear all</button>
      </div>
      {running && progress && <div className="visual-progress">{progress}</div>}
      <div className={'plot-gallery' + (grid ? ' is-grid' : '')}>
        {charts.map(chart => <Card key={chartKey(chart)} chart={chart} active={active}
          onSelectBlock={onSelectBlock} onRemove={onRemove} />)}
      </div>
    </div>
  );
}
