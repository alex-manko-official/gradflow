import { useId, useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent, type MouseEvent } from 'react';
import type { ModelWeight } from '@gradflow/core';
import './parameterGrid.css';

interface Props {
  weight: ModelWeight;
  gradient?: Float32Array;
  showGradient: boolean;
  index: number;
  onSelect: (index: number) => void;
  frozen?: number[];
}

type View = { top: number; left: number; height: number; width: number };
const clamp = (n: number, last: number) => Math.max(0, Math.min(last, Math.trunc(n)));
const fmt = (n: number, digits = 5) => !Number.isFinite(n) ? '–' :
  (Math.abs(n) >= 1e5 || n !== 0 && Math.abs(n) < 1e-4) ? n.toExponential(2) : String(+n.toPrecision(digits));

/** Keep the largest absolute value in each tile. Store the original tensor
 * index so a click always selects the precise scalar represented by the color.
 */
function raster(data: Float32Array, origin: number, dy: number, dx: number, view: View, width: number, height: number) {
  const skipY = Math.max(1, Math.ceil(view.height / Math.max(1, Math.floor(height / 5))));
  const skipX = Math.max(1, Math.ceil(view.width / Math.max(1, Math.floor(width / 5))));
  const rows = Math.ceil(view.height / skipY), cols = Math.ceil(view.width / skipX);
  const indices = new Int32Array(rows * cols);
  let peak = 0;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const firstY = r * skipY, firstX = c * skipX;
      const endY = Math.min(firstY + skipY, view.height), endX = Math.min(firstX + skipX, view.width);
      let best = -1;
      for (let y = firstY; y < endY; y++) {
        const start = origin + (view.top + y) * dy + view.left * dx;
        for (let x = firstX; x < endX; x++) {
          const index = start + x * dx, magnitude = Math.abs(data[index]);
          if (magnitude > best) { best = magnitude; indices[r * cols + c] = index; }
        }
      }
      peak = Math.max(peak, best);
    }
  }
  return { rows, cols, skipX, skipY, indices, peak };
}

function shade(value: number, peak: number) {
  const t = peak ? Math.abs(value) / peak : 0;
  const channel = (a: number, b: number) => Math.round(a + (b - a) * t);
  return value >= 0
    ? `rgb(${channel(248, 28)},${channel(245, 100)},${channel(238, 79)})`
    : `rgb(${channel(248, 172)},${channel(245, 66)},${channel(238, 51)})`;
}

function Position({ name, value, size, change }: {
  name: string; value: number; size: number; change: (n: number) => void;
}) {
  // Match the workbench's element numbers. Flat offsets stay zero-based internally.
  const apply = (input: HTMLInputElement) => {
    const next = Number.isFinite(input.valueAsNumber) ? clamp(input.valueAsNumber - 1, size - 1) : value;
    input.value = String(next + 1);
    if (next !== value) change(next);
  };
  return <label className="pg-position">
    <span>{name}</span>
    <input type="number" key={value} defaultValue={value + 1} min={1} max={size}
      aria-label={name} onBlur={event => apply(event.currentTarget)}
      onKeyDown={event => {
        if (event.key === 'Enter') { event.preventDefault(); apply(event.currentTarget); }
      }} />
    <small>/ {size}</small>
  </label>;
}

export default function ParameterGrid(props: Props) {
  const { weight, showGradient, gradient } = props;
  const data = showGradient ? gradient : weight.values;
  if (!data || !data.length || data.length !== weight.values.length) {
    return <p className="pg-empty">No gradient available for this parameter.</p>;
  }
  // Retain the current slice and zoom when scrubbing through epochs.
  return <Grid key={[weight.layer, weight.name, ...weight.shape].join(':')} {...props} data={data} />;
}

function Grid({ weight, data, showGradient, index, onSelect, frozen }: Props & { data: Float32Array }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const description = useId();
  const [canvasWidth, setCanvasWidth] = useState(300);
  const [hover, setHover] = useState<number>();
  const [view, setView] = useState<View>();
  const { shape } = weight;
  const rank = shape.length;
  const defaultRow = rank > 4 ? rank - 2 : 0;
  const [[y, x], setAxes] = useState([rank < 2 ? -1 : defaultRow, rank < 2 ? 0 : defaultRow + 1]);
  const rows = shape[y] ?? 1, cols = shape[x] ?? 1;
  const stride = shape.map((_, i) => shape.slice(i + 1).reduce((a, b) => a * b, 1));
  const position = (i: number, axis: number) => shape[axis] ? Math.floor(i / stride[axis]) % shape[axis] : 0;
  const selected = clamp(index, data.length - 1);
  const row = position(selected, y), col = position(selected, x);
  const dy = stride[y] ?? 0, dx = stride[x] ?? 1;
  const origin = selected - row * dy - col * dx;
  const axisName = (axis: number) => {
    const names = rank === 4 ? ['Height', 'Width', 'In channel', 'Filter'] :
      rank === 3 ? ['Kernel', 'In channel', 'Filter'] : [];
    return names[axis] ?? 'Dimension ' + (axis + 1);
  };
  const full = { top: 0, left: 0, height: rows, width: cols };
  const window = view ?? full;
  // Follow keyboard moves and external selections without recentering on every click.
  const top = Math.max(row - window.height + 1, Math.min(window.top, row));
  const left = Math.max(col - window.width + 1, Math.min(window.left, col));
  const visible = { ...window, top, left };
  const canvasHeight = Math.min(244, Math.max(64, visible.height * 54));
  const canvas = useMemo(() => raster(data, origin, dy, dx, visible, canvasWidth, canvasHeight),
    [data, origin, dy, dx, top, left, visible.width, visible.height, canvasWidth, canvasHeight]);
  const { skipX, skipY, peak, indices } = canvas;
  const pooled = skipX > 1 || skipY > 1;
  const locked = useMemo(() => new Set(frozen), [frozen]);
  const inView = (i: number) => {
    const r = position(i, y), c = position(i, x);
    return origin === i - r * dy - c * dx && r >= top && r < top + visible.height && c >= left && c < left + visible.width;
  };
  const over = hover !== undefined && inView(hover) ? hover : undefined;
  const cursor = over ?? selected;
  const canZoom = visible.width > 1 || visible.height > 1;
  const zoom = (factor: number, center = selected) => {
    const height = Math.min(rows, Math.ceil(visible.height * factor));
    const width = Math.min(cols, Math.ceil(visible.width * factor));
    setHover(undefined);
    setView(height === rows && width === cols ? undefined : {
      top: clamp(position(center, y) - Math.floor(height / 2), rows - height),
      left: clamp(position(center, x) - Math.floor(width / 2), cols - width),
      height, width,
    });
  };

  useLayoutEffect(() => {
    const element = ref.current!;
    const size = () => setCanvasWidth(Math.max(1, Math.round(element.clientWidth)));
    size();
    const observer = new ResizeObserver(size);
    observer.observe(element);
    return () => observer.disconnect();
  }, []);
  useLayoutEffect(() => {
    if (view && (top !== view.top || left !== view.left)) setView(visible);
  }, [top, left, view]);

  useLayoutEffect(() => {
    const element = ref.current!;
    const ratio = Math.min(3, globalThis.devicePixelRatio || 1);
    element.width = Math.round(canvasWidth * ratio);
    element.height = Math.round(canvasHeight * ratio);
    const ctx = element.getContext('2d')!;
    ctx.scale(ratio, ratio);
    const w = canvasWidth / canvas.cols, h = canvasHeight / canvas.rows;
    const gutter = Math.min(w, h) > 8 ? 1 : 0;
    ctx.fillStyle = '#e7e0d2';
    ctx.fillRect(0, 0, canvasWidth, canvasHeight);
    ctx.font = '11px "IBM Plex Mono", monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    const frozenTiles = new Set<number>();
    for (const i of locked) if (inView(i)) {
      frozenTiles.add(Math.floor((position(i, y) - top) / skipY) * canvas.cols +
        Math.floor((position(i, x) - left) / skipX));
    }
    indices.forEach((offset, i) => {
      const px = i % canvas.cols * w, py = Math.floor(i / canvas.cols) * h;
      const value = data[offset];
      ctx.fillStyle = shade(value, peak);
      ctx.fillRect(px, py, w - gutter, h - gutter);
      if (w >= 49 && h >= 21) {
        const label = fmt(value, w < 62 ? 3 : 4);
        if (ctx.measureText(label).width + 6 < w) {
          ctx.fillStyle = Math.abs(value) > peak * 0.62 ? '#fff' : '#1f1b16';
          ctx.fillText(label, px + w / 2, py + h / 2);
        }
      }
      if (frozenTiles.has(i)) {
        const size = Math.min(7, w * 0.8, h * 0.8);
        ctx.fillStyle = '#e6b448';
        ctx.strokeStyle = '#604217';
        ctx.fillRect(px + 1, py + 1, size, size);
        ctx.strokeRect(px + 1, py + 1, size, size);
      }
    });
  }, [canvas, canvasWidth, canvasHeight, data, locked, y, x, left, top]);

  const point = (event: MouseEvent<HTMLCanvasElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    const r = clamp((event.clientY - box.top) * canvas.rows / box.height, canvas.rows - 1);
    const c = clamp((event.clientX - box.left) * canvas.cols / box.width, canvas.cols - 1);
    return indices[r * canvas.cols + c];
  };
  const keys = (event: KeyboardEvent<HTMLCanvasElement>) => {
    let r = row, c = col;
    const amount = event.shiftKey ? 10 : 1;
    switch (event.key) {
      case 'ArrowLeft': c -= amount; break;
      case 'ArrowRight': c += amount; break;
      case 'ArrowUp': r -= amount; break;
      case 'ArrowDown': r += amount; break;
      case 'Home': c = 0; if (event.ctrlKey) r = 0; break;
      case 'End': c = cols - 1; if (event.ctrlKey) r = rows - 1; break;
      case 'Enter': case '+': case '=': zoom(0.25); break;
      case '-': zoom(4); break;
      case '0': setView(undefined); break;
      default: return;
    }
    setHover(undefined);
    event.preventDefault();
    const next = origin + clamp(r, rows - 1) * dy + clamp(c, cols - 1) * dx;
    if (next !== selected) onSelect(next);
  };
  const box = (i: number) => ({
    top: Math.floor((position(i, y) - top) / skipY) * 100 / canvas.rows + '%',
    left: Math.floor((position(i, x) - left) / skipX) * 100 / canvas.cols + '%',
    width: 100 / canvas.cols + '%', height: 100 / canvas.rows + '%',
  });
  const axis = (name: string, a: number) => <label>{name}
    <select value={a} onChange={event => {
      const n = Number(event.target.value);
      setView(undefined);
      setAxes(n === (a === y ? x : y) ? [x, y] : a === y ? [n, x] : [y, n]);
      setHover(undefined);
    }}>
      {shape.map((size, i) => <option key={i} value={i}>{axisName(i)} · {size}</option>)}
    </select>
  </label>;
  const name = showGradient ? 'Gradient' : 'Weight';
  return <section className="pg-grid" aria-label={name + ' heatmap'}>
    {rank > 2 && <div className="pg-axes">{axis('Rows', y)}{axis('Columns', x)}</div>}
    {shape.map((size, i) => i !== y && i !== x && (
      <div className="pg-slice" key={i}>
        <Position name={axisName(i)} value={position(selected, i)} size={size}
          change={n => onSelect(selected + (n - position(selected, i)) * stride[i])} />
        <input type="range" min={1} max={size} value={position(selected, i) + 1} disabled={size === 1}
          aria-label={axisName(i) + ' slice'} onChange={e =>
            onSelect(selected + (Number(e.target.value) - 1 - position(selected, i)) * stride[i])} />
      </div>
    ))}
    <div className="pg-toolbar">
      <Position name="Index" size={data.length} value={selected} change={onSelect} />
      <div className="pg-zoom">
        <button type="button" aria-label={showGradient ? 'Zoom out of gradient matrix' : 'Zoom out'}
          disabled={!view} onClick={() => zoom(4)}>−</button>
        <button type="button" aria-label={showGradient ? 'Zoom in on gradient matrix' : 'Zoom in'}
          disabled={!canZoom} onClick={() => zoom(0.25)}>+</button>
        <button type="button" aria-label={showGradient ? 'Fit gradient matrix' : 'Fit'}
          disabled={!view} onClick={() => setView(undefined)}>Fit</button>
      </div>
    </div>
    <div className="pg-range">
      <span>{rows > 1 && 'Rows ' + (top + 1) + '–' + (top + visible.height) + ' · '}
        {cols > 1 ? 'Columns ' + (left + 1) + '–' + (left + visible.width) : 'Column 1'}</span>
      {pooled && <strong title="Each tile selects its largest absolute value. Zoom in to inspect individual cells.">Peak per tile</strong>}
    </div>
    <div className="pg-map" style={{ height: canvasHeight }}>
      <canvas ref={ref} tabIndex={0} role="application" aria-label={name + ' matrix'} aria-describedby={description}
        onKeyDown={keys} onMouseMove={e => setHover(point(e))} onMouseLeave={() => setHover(undefined)}
        onClick={e => onSelect(point(e))} onDoubleClick={e => zoom(0.25, point(e))} />
      <i aria-hidden className="pg-selection" style={box(selected)} />
      {over !== undefined && over !== selected && <i aria-hidden className="pg-hover" style={box(over)} />}
    </div>
    <div className="pg-legend">
      <span>{peak ? fmt(-peak, 3) : '0'}</span>
      <span className={'pg-scale' + (peak ? '' : ' is-zero')}><i>0</i></span>
      <span>{fmt(peak, 3)}</span>
      {!!locked.size && <span className="pg-frozen">Frozen</span>}
    </div>
    <output className="pg-readout" aria-live={over === undefined ? 'polite' : 'off'}>
      <span>{name} [{shape.map((_, i) => position(cursor, i) + 1).join(', ')}]{locked.has(cursor) ? ' · Frozen' : ''}</span>
      <strong title={String(data[cursor])}>{fmt(data[cursor], 7)}</strong>
    </output>
    <p id={description}>Click to select. Arrow keys move one cell. Double-click or press Enter to zoom.</p>
  </section>;
}
