import { useEffect, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent } from 'react';
import type { LayerSpec, ModelWeight, Tensor } from '@gradflow/core';

export interface LensProps {
  layer: LayerSpec;
  inputs: Tensor[];
  output?: Tensor;
  weights: ModelWeight[];
  gradients: (Float32Array | undefined)[];
  attention?: Tensor;
  attentionMask?: Tensor;
  attentionCausal?: boolean;
  selectedWeight?: { slot: number; index: number };
  onWeight: (slot: number, index: number) => void;
  mode: 'neurons' | 'activations' | 'gradients';
}

export type Values = ArrayLike<number>;
export const clamp = (n: number, size: number) => Math.min(Math.max(0, Math.trunc(n)), Math.max(0, size - 1));
export const fmt = (n?: number, digits = 4) => n === undefined || !Number.isFinite(n) ? '–' :
  (Math.abs(n) > 0 && Math.abs(n) < 0.0001 || Math.abs(n) >= 1e5) ? n.toExponential(2) : String(+n.toPrecision(digits));
export const percentage = (n: number) => (n * 100).toFixed(2) + '%';
export const slot = (p: LensProps, name: string) => p.weights.findIndex(w => w.name.split('/').at(-1) === name);
export const signColor = (value: number) => value < 0 ? '#ac4938' : '#23674f';

export function useIndex(size: number, initial = 0): [number, (n: number) => void] {
  const [chosen, setChosen] = useState(initial);
  return [clamp(chosen, size), n => setChosen(clamp(n, size))];
}

/** Keep internal tensor offsets zero-based and match the inspector's one-based labels. */
export function Slider({ label, value, size, set }: {
  label: string; value: number; size: number; set: (index: number) => void;
}) {
  if (size <= 1) return null;
  return <label className="lens-slider">
    <span>{label}</span>
    <input type="range" min={1} max={size} value={value + 1}
      onChange={event => set(Number(event.target.value) - 1)} aria-label={label} />
    <output>{value + 1} / {size}</output>
  </label>;
}

export function Measure({ label, value, tint = false, onClick }: {
  label: string; value?: number | string; tint?: boolean; onClick?: () => void;
}) {
  const content = <>
    <span>{label}</span>
    <strong style={tint && typeof value === 'number' ? { color: signColor(value) } : undefined}>
      {typeof value === 'string' ? value : fmt(value, 6)}
    </strong>
  </>;
  const title = value === undefined ? undefined : label + ' ' + value;
  return onClick ? <button className="lens-measure" type="button" onClick={onClick} title={title}>{content}</button>
    : <div className="lens-measure" title={title}>{content}</div>;
}

export function bounds(data: Values) {
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < data.length; i++) {
    const x = data[i];
    if (!Number.isFinite(x)) continue;
    if (x < lo) lo = x;
    if (x > hi) hi = x;
  }
  return lo > hi ? { lo: 0, hi: 0, max: 1 } : { lo, hi, max: Math.max(Math.abs(lo), Math.abs(hi)) || 1 };
}

function shade(value: number, max: number) {
  if (!Number.isFinite(value)) return '#d9d2c8';
  const k = Math.min(1, Math.abs(value) / max);
  const channel = (from: number, to: number) => Math.round(from + k * (to - from));
  return value >= 0
    ? 'rgb(' + channel(248, 28) + ',' + channel(245, 100) + ',' + channel(238, 79) + ')'
    : 'rgb(' + channel(248, 172) + ',' + channel(245, 66) + ',' + channel(238, 51) + ')';
}

interface HeatProps {
  label: string;
  rows: number;
  cols: number;
  data: Values;
  selected?: number;
  region?: { x: number; y: number; width: number; height: number };
  onPick?: (index: number) => void;
  onPreview?: (index?: number) => void;
  max?: number;
  probability?: boolean;
  compact?: boolean;
  short?: boolean;
  unavailable?: string;
}

/** Bounded raster, with indices always mapped back to the full sample. */
export function Heat({ label, data, rows, cols, selected, region, onPick, onPreview, max, probability, compact, short, unavailable }: HeatProps) {
  const ref = useRef<HTMLCanvasElement>(null);
  const [hover, setHover] = useState<number>();
  const [cursor, setCursor] = useIndex(rows * cols);
  const [focused, setFocused] = useState(false);
  const point = hover ?? (focused ? cursor : selected);
  const marker = point === undefined ? undefined : clamp(point, rows * cols);
  const value = marker === undefined ? undefined : data[marker];
  const format = (n: number) => !Number.isFinite(n) ? (unavailable ?? '–') : probability ? percentage(n) : fmt(n, 6);
  const scale = useMemo(() => bounds(data), [data]);
  const peak = max || scale.max;
  const ramp = scale.lo < 0 && scale.hi > 0
    ? 'linear-gradient(90deg, ' + shade(scale.lo, peak) + ', #f8f5ee ' +
      (-scale.lo * 100 / (scale.hi - scale.lo)) + '%, ' + shade(scale.hi, peak) + ')'
    : 'linear-gradient(90deg, ' + shade(scale.lo, peak) + ', ' + shade(scale.hi, peak) + ')';
  useEffect(() => {
    const surface = ref.current;
    const ctx = surface?.getContext('2d');
    if (!surface || !ctx) return;
    const paint = () => {
      const w = surface.clientWidth, h = surface.clientHeight;
      if (!w || !h) return;
      const ratio = Math.min(2, window.devicePixelRatio || 1);
      surface.width = Math.ceil(w * ratio);
      surface.height = Math.ceil(h * ratio);
      ctx.scale(ratio, ratio);
      const nx = Math.min(cols, surface.width);
      const ny = Math.min(rows, surface.height);
      const dx = w / nx, dy = h / ny;
      const gap = Math.min(dx, dy) >= 9 && !compact ? 1 : 0;
      const numbers = !compact && dx > 34 && dy > 19;
      ctx.fillStyle = '#e6ded1';
      ctx.fillRect(0, 0, w, h);
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.font = '500 ' + Math.min(12, Math.max(9, dx / 5)) + 'px "IBM Plex Mono", monospace';
      for (let r = 0; r < ny; r++) {
        const row = Math.floor(r * rows / ny) * cols;
        for (let c = 0; c < nx; c++) {
          const v = data[row + Math.floor(c * cols / nx)];
          ctx.fillStyle = shade(v, peak);
          ctx.fillRect(c * dx, r * dy, dx - gap + (gap ? 0 : .35), dy - gap + (gap ? 0 : .35));
          if (numbers) {
            ctx.fillStyle = Math.abs(v) / peak > .62 ? '#fffdf8' : '#332e26';
            const token = !Number.isFinite(v) ? '×' : probability ? Math.round(v * 100) + '%' : fmt(v, 3);
            ctx.fillText(token, (c + .5) * dx, (r + .5) * dy, dx - 5);
          }
        }
      }
    };
    paint();
    const observer = new ResizeObserver(paint);
    observer.observe(surface);
    return () => observer.disconnect();
  }, [data, rows, cols, peak, probability, compact]);

  const probe = (e: PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const row = clamp((e.clientY - rect.top) / rect.height * rows, rows);
    const col = clamp((e.clientX - rect.left) / rect.width * cols, cols);
    return row * cols + col;
  };
  const key = (event: KeyboardEvent) => {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      onPick?.(cursor);
      return;
    }
    const deltas: Record<string, number> = { ArrowRight: 1, ArrowLeft: -1, ArrowUp: -cols, ArrowDown: cols };
    if (Object.hasOwn(deltas, event.key)) {
      event.preventDefault();
      setHover(undefined);
      setCursor(cursor + deltas[event.key]);
    }
  };
  const area = (x: number, y: number, width: number, height: number) => ({
    left: x / cols * 100 + '%', top: y / rows * 100 + '%',
    width: width / cols * 100 + '%', height: height / rows * 100 + '%',
  });
  return <figure className={'lens-heat' + (compact ? ' is-mini' : '') + (short ? ' is-short' : '')}>
    {!compact && <figcaption>{label}<small>{rows} × {cols}</small></figcaption>}
    <div className="lens-raster" style={{ aspectRatio: String(cols / rows) }}>
      <canvas ref={ref} aria-label={compact ? undefined : label} aria-hidden={compact} role="img"
        tabIndex={compact ? undefined : 0}
        onPointerMove={e => {const i=probe(e);setHover(i);onPreview?.(i);}}
        onPointerLeave={() => {setHover(undefined);onPreview?.();}}
        onPointerDown={e => { if (e.button === 0 && onPick) { const i = probe(e); setCursor(i); onPick(i); } }}
        onFocus={() => { setCursor(selected ?? 0); setFocused(true); }}
        onBlur={() => setFocused(false)} onKeyDown={key} />
      {region && <i className="lens-window" style={area(region.x, region.y, region.width, region.height)} />}
      {marker !== undefined && !compact &&
        <i className="lens-cell" style={area(marker % cols, Math.floor(marker / cols), 1, 1)} />}
    </div>
    {!compact && <div className="lens-cell-detail" title={value === undefined ? undefined : String(value)}>
      {marker === undefined
        ? <><span>{fmt(scale.lo)}</span><i style={{ background: ramp }} /><span>{fmt(scale.hi)}</span></>
        : <><span>[{Math.floor(marker / cols) + 1}, {marker % cols + 1}]</span><strong>{format(data[marker])}</strong></>}
    </div>}
  </figure>;
}
