/** Canvas figures share the notebook's typography, axis rules, and hit-testing. */
import type { ChartSpec } from '@gradflow/core';
import { COLORS } from './theme';
import { architectureLayout } from './visualsArchitecture';

const SANS = '"IBM Plex Sans", system-ui, sans-serif';
const PAPER = '#FFFFFF';
const palette = [
  COLORS.accent, COLORS.training, COLORS.data, COLORS.control, COLORS.model, COLORS.output,
  COLORS.red, '#9F812B', '#525A80', '#608948', '#487E94', '#9B6747',
];

export type Metric = 'both' | 'loss' | 'accuracy' | 'rate';
export interface Hit {
  text: string;
  blockId?: string;
  box?: [number, number, number, number];
  dot?: [number, number];
}
export type HitTest = (x: number, y: number) => Hit | undefined;
export interface Legend { name: string; color: string; dashed?: boolean }
export interface Figure {
  hit: HitTest;
  width: number;
  height: number;
  legend: Legend[];
}
interface Curve extends Legend {
  x: number[];
  y: number[];
  blockId?: string;
}

type Context = CanvasRenderingContext2D;
type Bounds = [number, number];

const plain = (): undefined => undefined;
const number = (n: number) => Number.isInteger(n) && Math.abs(n) < 1e5 ? String(n)
  : (Math.abs(n) < 0.001 && n !== 0 || Math.abs(n) >= 1e5) ? n.toExponential(1) : String(+n.toPrecision(4));
const percent = (n: number) => (n * 100).toFixed(1) + '%';
const finite = (values?: number[]) => !!values?.some(Number.isFinite);

function range(values: Iterable<number>, zero = false, padding = 0.06): Bounds {
  let min = zero ? 0 : Infinity;
  let max = zero ? 0 : -Infinity;
  for (const value of values) {
    if (!Number.isFinite(value)) continue;
    if (value < min) min = value;
    if (value > max) max = value;
  }
  if (!Number.isFinite(min) || !Number.isFinite(max)) return [0, 1];
  if (min === max) {
    const delta = Math.abs(min * 0.1) || 1;
    return zero && min === 0 ? [0, 1] : [min - delta, max + delta];
  }
  const pad = (max - min) * padding;
  return [min - (zero && min === 0 ? 0 : pad), max + (zero && max === 0 ? 0 : pad)];
}

function shorten(ctx: Context, text: string, width: number): string {
  if (ctx.measureText(text).width <= width) return text;
  let cut = text.slice(0, Math.ceil(width / 4));
  while (cut.length && ctx.measureText(cut + '…').width > width) cut = cut.slice(0, -1);
  return cut + '…';
}

/** Align ticks to readable steps while keeping every sample in view. */
function axisRange(values: Iterable<number>, width: number, zero = false, padding = 0): Bounds {
  const [min, max] = range(values, zero, padding);
  const count = width < 220 ? 2 : 4;
  const unit = 10 ** Math.floor(Math.log10((max - min) / count));
  for (const step of [1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 12.5, 15, 20]) {
    const gap = step * unit;
    const start = Math.floor(min / gap);
    if ((start + count) * gap >= max) {
      const offset = max === 0 && zero ? -count : start;
      return [offset * gap, (offset + count) * gap];
    }
  }
  return [min, max];
}

function axes(ctx: Context, chart: ChartSpec, w: number, h: number, xRange: Bounds, yRange: Bounds,
  options: { bars?: boolean; accuracy?: boolean; epoch?: boolean } = {}) {
  const { grid = true, xLabel, yLabel } = chart.style ?? {};
  const tiny = w < 220;
  const left = (tiny ? 38 : 57) + (yLabel && !tiny ? 15 : 0);
  const right = w - 13;
  const bottom = h - (xLabel || options.epoch ? 42 : 27);
  const top = 14;
  const width = Math.max(1, right - left);
  const height = bottom - top;
  const x = (n: number) => left + (n - xRange[0]) / (xRange[1] - xRange[0]) * width;
  const y = (n: number) => bottom - (n - yRange[0]) / (yRange[1] - yRange[0]) * height;
  const count = tiny ? 2 : 4;
  ctx.font = '400 13px ' + SANS;
  ctx.textBaseline = 'middle';
  ctx.fillStyle = COLORS.inkSoft;
  ctx.lineWidth = 1;
  for (let i = 0; i <= count; i++) {
    const v = i / count;
    const dy = bottom - v * height;
    if (grid || !i) {
      ctx.strokeStyle = i ? COLORS.rule : '#99A8BF';
      ctx.beginPath(); ctx.moveTo(left, dy); ctx.lineTo(right, dy); ctx.stroke();
    }
    const raw = yRange[0] + v * (yRange[1] - yRange[0]);
    const label = Math.abs(raw) < (yRange[1] - yRange[0]) * 1e-10 ? 0 : raw;
    ctx.textAlign = 'right';
    ctx.fillText(options.accuracy ? Math.round(label * 100) + '%' : number(label), left - 6, dy, tiny ? 32 : 50);

  }
  ctx.strokeStyle = '#99A8BF';
  ctx.beginPath(); ctx.moveTo(left, top); ctx.lineTo(left, bottom); ctx.stroke();
  if (!options.bars) {
    const ticks = tiny ? 1 : width < 310 ? 2 : 4;
    for (let i = 0; i <= ticks; i++) {
      if (options.epoch && xRange[1] - xRange[0] < ticks && i !== 0 && i < ticks) continue;
      const n = xRange[0] + i / ticks * (xRange[1] - xRange[0]);
      const value = options.epoch ? Math.round(n) : n;
      ctx.textAlign = i === 0 ? 'left' : i === ticks ? 'right' : 'center';
      ctx.fillText(number(value), x(value), bottom + 12, Math.max(36, width / ticks - 3));
    }
  }
  ctx.font = '500 13px ' + SANS;
  ctx.textAlign = 'center';
  if (xLabel || options.epoch) ctx.fillText(xLabel || 'Epoch', left + width / 2, h - 9, width);
  if (yLabel && !tiny) {
    ctx.save(); ctx.translate(9, top + height / 2); ctx.rotate(-Math.PI / 2);
    ctx.fillText(yLabel, 0, 0, height); ctx.restore();
  }
  return { x, y, top, bottom, left, right, width, height };
}

function curves(spec: ChartSpec, metric: Metric): Curve[] {
  if (spec.kind === 'line') {
    return (spec.lines ?? []).map((s, i) => ({
      ...s, color: s.color || (!i && spec.style?.color) || palette[i % palette.length],
    }));
  }
  const lines: Curve[] = [];
  const curve = (y: number[] | undefined, name: string, color: string, dashed = false) => {
    if (y && finite(y)) lines.push({ name, color, y, x: y.map((_, i) => i + 1), dashed });
  };
  if (metric === 'rate') curve(spec.learningRates, 'Learning rate', spec.style?.color || COLORS.accent);
  if (metric === 'loss' || metric === 'both') {
    curve(spec.series, 'Loss', spec.style?.color || COLORS.accent);
    curve(spec.validationSeries, 'Validation loss', COLORS.training, true);
  }
  if (metric === 'accuracy' || metric === 'both') {
    curve(spec.seriesAcc, 'Accuracy', COLORS.evaluate);
    curve(spec.validationAcc, 'Validation accuracy', COLORS.control, true);
  }
  return lines;
}

function drawCurves(ctx: Context, chart: ChartSpec, width: number, height: number, traces: Curve[], metric: Metric,
  domain = traces): HitTest {
  const training = chart.kind === 'loss';
  const xRange = range(domain.flatMap(s => s.x), false, 0);
  if (training && xRange[0] < 1) { xRange[0] = 1; xRange[1] = 2; }
  const yRange: Bounds = metric === 'accuracy' ? [0, 1] : axisRange(traces.flatMap(s => s.y), width, training);
  const area = axes(ctx, chart, width, height, xRange, yRange, {
    accuracy: metric === 'accuracy', epoch: training,
  });
  const locateY = (s: Curve, i: number) => area.y(s.y[i]);
  for (const trace of traces) {
    const count = trace.x.length;
    ctx.save();
    ctx.strokeStyle = ctx.fillStyle = trace.color;
    ctx.lineWidth = 2;
    ctx.lineJoin = ctx.lineCap = 'round';
    if (trace.dashed) ctx.setLineDash([5, 4]);
    ctx.beginPath();
    let connected = false;
    for (let i = 0; i < count; i++) {
      if (!Number.isFinite(trace.y[i])) { connected = false; continue; }
      const x = area.x(trace.x[i]), y = locateY(trace, i);
      if (connected) ctx.lineTo(x, y); else ctx.moveTo(x, y);
      connected = true;
    }
    ctx.stroke();
    if (count < 28 || connected) {
      for (let i = count < 28 ? 0 : count - 1; i < count; i++) {
        if (!Number.isFinite(trace.y[i])) continue;
        ctx.beginPath();
        ctx.arc(area.x(trace.x[i]), locateY(trace, i), 2.7, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.restore();
  }
  return (mx, my) => {
    if (mx < area.left - 7 || mx > area.right + 7 || my < area.top - 10 || my > area.bottom + 5) return;
    let distance = Infinity;
    let trace: Curve | undefined;
    let index = 0;
    for (const line of traces) {
      for (let i = 0; i < line.x.length; i++) {
        const x = area.x(line.x[i]), y = locateY(line, i);
        const score = (mx - x) ** 2 + (my - y) ** 2;
        if (score < distance) {
          distance = score;
          trace = line;
          index = i;
        }
      }
    }
    if (!trace) return;
    const text = training
      ? ['Epoch ' + (index + 1), ...domain.filter(s => Number.isFinite(s.y[index])).map(s => s.name + '  ' + s.y[index])].join('\n')
      : trace.name + '\nx  ' + trace.x[index] + '\ny  ' + trace.y[index];
    return { text, dot: [area.x(trace.x[index]), locateY(trace, index)], blockId: trace.blockId };
  };
}

function scatter(ctx: Context, chart: ChartSpec, width: number, height: number): HitTest {
  const points = chart.points ?? [];
  const area = axes(ctx, chart, width, height, range(points.map(p => p.x), false, 0), axisRange(points.map(p => p.y), width));
  ctx.globalAlpha = 0.77;
  for (const point of points) {
    ctx.fillStyle = point.label === undefined ? chart.style?.color || palette[0] : palette[point.label % palette.length];
    ctx.beginPath();
    ctx.arc(area.x(point.x), area.y(point.y), points.length > 2000 ? 1.8 : 3.4, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.globalAlpha = 1;
  return (mx, my) => {
    let distance = 144;
    let hit: Hit | undefined;
    for (const point of points) {
      const x = area.x(point.x), y = area.y(point.y);
      const score = (mx - x) ** 2 + (my - y) ** 2;
      if (score < distance) {
        const name = point.label === undefined ? '' : (chart.classNames?.[point.label] ?? point.label) + '\n';
        hit = { text: name + 'x  ' + point.x + '\ny  ' + point.y, dot: [x, y] };
        distance = score;
      }
    }
    return hit;
  };
}


function bars(ctx: Context, chart: ChartSpec, width: number, height: number): HitTest {
  const values = chart.bars ?? [];
  if (!values.length) return plain;
  const edges = chart.binEdges;
  const bounds = axisRange(values.map(b => b.value), width, true, 0.07);
  const a = axes(ctx, chart, width, height, edges ? [edges[0], edges.at(-1)!] : [0, values.length], bounds, { bars: !edges });
  const spacing = a.width / values.length;
  const barW = Math.min(edges ? Infinity : 88, spacing * (edges ? 0.97 : 0.70));
  const baseline = a.y(0);
  ctx.strokeStyle = '#99A8BF';
  ctx.beginPath(); ctx.moveTo(a.left, baseline); ctx.lineTo(a.right, baseline); ctx.stroke();
  values.forEach((v, i) => {
    const center = a.left + (i + 0.5) * spacing;
    const end = a.y(v.value);
    ctx.fillStyle = chart.style?.color || (edges ? COLORS.accent : COLORS.dataset);
    ctx.globalAlpha = 0.86;
    ctx.fillRect(center - barW / 2, baseline, barW, end - baseline);
    ctx.globalAlpha = 1;
    ctx.textAlign = 'center';
    ctx.fillStyle = COLORS.inkSoft;
    if (spacing >= 26) {
      ctx.font = '400 13px ' + SANS;
      ctx.fillText(number(v.value), center, end + (v.value >= 0 ? -8 : 9), spacing - 4);
    }
    if (!edges && i % Math.max(1, Math.ceil(30 / spacing)) === 0) {
      ctx.font = '400 13px ' + SANS;
      ctx.fillText(shorten(ctx, v.label, Math.max(23, spacing - 2)), center, a.bottom + 12);
    }
  });
  return (mx, my) => {
    const i = Math.floor((mx - a.left) / spacing);
    const v = values[i];
    if (!v || my < a.top || my > a.bottom + 12) return;
    const name = edges ? '[' + edges[i] + ', ' + edges[i + 1] + (i === values.length - 1 ? ']' : ')') : v.label;
    return { text: name + '\n' + v.value, dot: [a.left + (i + 0.5) * spacing, a.y(v.value)] };
  };
}

function matrix(ctx: Context, chart: ChartSpec, w: number, h: number): HitTest {
  const grid = chart.matrix;
  if (!grid?.length || !grid[0].length) return plain;
  const names = chart.classNames;
  const n = grid.length, m = grid[0].length;
  const confusion = chart.kind === 'confusion';
  const table = chart.kind === 'matrix';
  const left = confusion ? Math.min(w * 0.26, 86) : 33;
  const top = 24;
  const cw = (w - left - 11) / m, ch = (h - top - (confusion ? 29 : 14)) / n;
  const [lo, hi] = range(grid.flat(), confusion, 0);
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.font = '400 13px ' + SANS;
  ctx.fillStyle = COLORS.inkSoft;
  for (let c = 0; c < m; c += Math.max(1, Math.ceil(27 / cw))) {
    ctx.fillText(shorten(ctx, names?.[c] ?? String(c), Math.max(24, cw - 3)), left + (c + 0.5) * cw, 13);
  }
  ctx.textAlign = 'right';
  for (let r = 0; r < n; r += Math.max(1, Math.ceil(14 / ch))) {
    ctx.fillText(shorten(ctx, names?.[r] ?? String(r), left - 6), left - 5, top + (r + 0.5) * ch);
  }
  ctx.textAlign = 'center';
  if (confusion) ctx.fillText('Rows: actual  ·  Columns: predicted', w / 2, h - 12, w - 12);
  ctx.font = '500 13px ' + SANS;
  const gap = chart.style?.grid !== false && cw > 8 && ch > 8 ? 1 : 0;
  if (table) {
    ctx.fillStyle = COLORS.rule;
    ctx.fillRect(left - 1, top - 1, m * cw + 1, n * ch + 1);
  }
  grid.forEach((row, r) => row.forEach((v, c) => {
    const intensity = (v - lo) / (hi - lo);
    const x = left + c * cw, y = top + r * ch;
    if (table) {
      ctx.fillStyle = r % 2 ? COLORS.paperDeep : PAPER;
    } else {
      ctx.fillStyle = confusion ? r === c ? COLORS.accent : COLORS.red : chart.style?.color || COLORS.accent;
      ctx.globalAlpha = 0.06 + intensity * 0.92;
    }
    ctx.fillRect(x, y, cw - gap, ch - gap);
    ctx.globalAlpha = 1;
    if (cw > 25 && ch > 18) {
      ctx.fillStyle = !table && intensity > 0.65 ? PAPER : COLORS.ink;
      ctx.fillText(number(v), x + cw / 2, y + ch / 2, cw - 6);
    }
  }));
  return (mx, my) => {
    const row = Math.floor((my - top) / ch), col = Math.floor((mx - left) / cw);
    if (row < 0 || row >= n || col < 0 || col >= m) return;
    const key = confusion
      ? 'Actual  ' + (names?.[row] ?? row) + '\nPredicted  ' + (names?.[col] ?? col)
      : '[' + row + ', ' + col + ']';
    return { text: key + '\n' + grid[row][col], box: [left + col * cw, top + row * ch, cw, ch] };
  };
}

function picture(ctx: Context, spec: ChartSpec, width: number, height: number): HitTest {
  const image = spec.image;
  if (!image) return plain;
  const { width: w, height: h, channels, scale, data } = image;
  const raw = document.createElement('canvas');
  raw.width = w; raw.height = h;
  const context = raw.getContext('2d');
  if (!context) return plain;
  const rgba = context.createImageData(w, h);
  for (let i = 0; i < w * h; i++) {
    for (let c = 0; c < 3; c++) rgba.data[i * 4 + c] = data[i * channels + (channels === 1 ? 0 : c)] * scale;
    rgba.data[i * 4 + 3] = channels === 4 ? data[i * channels + 3] * scale : 255;
  }
  context.putImageData(rgba, 0, 0);
  const zoom = Math.min((width - 16) / w, (height - 16) / h);
  const left = (width - w * zoom) / 2, top = (height - h * zoom) / 2;
  ctx.imageSmoothingEnabled = zoom < 1;
  ctx.drawImage(raw, left, top, w * zoom, h * zoom);
  return (mx, my) => {
    const x = Math.floor((mx - left) / zoom), y = Math.floor((my - top) / zoom);
    if (x < 0 || x >= w || y < 0 || y >= h) return;
    const start = (y * w + x) * channels;
    const values = Array.from(data.subarray(start, start + channels));
    return { text: 'x ' + x + '  y ' + y + '\n' + values.join(', '), box: [left + x * zoom, top + y * zoom, zoom, zoom] };
  };
}

function probabilities(ctx: Context, spec: ChartSpec, w: number, h: number): HitTest {
  const probs = spec.probs ?? [];
  const names = spec.classNames ?? [];
  const left = 31, width = w - left - (w < 230 ? 48 : 113);
  const dy = (h - 12) / probs.length;
  ctx.textBaseline = 'middle';
  ctx.font = '400 13px ' + SANS;
  probs.forEach((row, i) => {
    const y = 6 + dy * i;
    ctx.fillStyle = COLORS.inkSoft;
    ctx.textAlign = 'right';
    ctx.fillText('#' + (i + 1), left - 7, y + dy / 2);
    let at = left, best = 0;
    row.forEach((value, j) => {
      if (value > row[best]) best = j;
      ctx.fillStyle = palette[j % palette.length];
      ctx.fillRect(at, y + 5, width * value, dy - 10);
      at += width * value;
    });
    ctx.fillStyle = COLORS.ink;
    ctx.fillText(percent(row[best]), w - 5, y + dy / 2, 42);
    if (w >= 230) {
      ctx.textAlign = 'left';
      ctx.fillText(shorten(ctx, names[best] ?? 'class ' + best, 53), left + width + 6, y + dy / 2);
    }
  });
  return (x, y) => {
    const i = Math.floor((y - 6) / dy);
    if (!probs[i]) return;
    let at = left;
    for (const [j, p] of probs[i].entries()) {
      if (x >= at && x < at + width * p) return {
        text: '#' + (i + 1) + ' · ' + (names[j] ?? 'class ' + j) + '\n' + p,
        box: [at, 11 + i * dy, width * p, dy - 10],
      };
      at += width * p;
    }
  };
}

function accuracy(ctx: Context, spec: ChartSpec, w: number): HitTest {
  const value = spec.value ?? 0;
  ctx.fillStyle = COLORS.ink;
  ctx.font = '600 18px ' + SANS;
  ctx.fillText(percent(value), 14, 43);
  ctx.fillStyle = COLORS.paperDeep;
  ctx.fillRect(14, 59, w - 28, 15);
  ctx.fillStyle = spec.style?.color || COLORS.accent;
  ctx.fillRect(14, 59, (w - 28) * value, 15);
  ctx.fillStyle = COLORS.inkSoft;
  ctx.font = '500 13px ' + SANS;
  ctx.fillText('Correct predictions ÷ total', 14, 96, w - 28);
  return () => ({ text: 'Accuracy  ' + value });
}



/** A single drawing path for the gallery, expanded view and PNG export. */
export function drawVisual(canvas: HTMLCanvasElement, chart: ChartSpec, viewport: number,
  metric: Metric, expanded: boolean): Figure {
  const w = Math.max(130, Math.floor(viewport));
  let width = w;
  let height = expanded ? Math.min(640, Math.max(280, w * 0.53)) : w < 220 ? 160 : 246;
  const paired = chart.kind === 'loss' && metric === 'both' &&
    (finite(chart.seriesAcc) || finite(chart.validationAcc)) && (finite(chart.series) || finite(chart.validationSeries));
  if (paired) height = expanded ? Math.max(460, height) : w < 220 ? 304 : 390;
  const graph = chart.architecture && architectureLayout(chart.architecture, w);
  const rows = chart.matrix?.length || 1, cols = chart.matrix?.[0]?.length || 1;
  switch (chart.kind) {
    case 'architecture':
      if (graph) { width = graph.width; height = graph.height; }
      break;
    case 'matrix':
      width = Math.max(w, Math.min(4096, cols * 54 + 44));
      height = Math.min(4096, rows * 30 + 38);
      break;
    case 'heatmap':
    case 'confusion':
      height = Math.min(expanded ? 850 : 440, Math.max(118, (w - 44) * rows / cols + 38));
      break;
    case 'image':
      if (chart.image) height = Math.max(115, Math.min(expanded ? 750 : 425, (w - 16) * chart.image.height / chart.image.width + 16));
      break;
    case 'probabilities': height = 12 + Math.min(8192, (chart.probs?.length ?? 0) * 32); break;
    case 'accuracy': height = 110; break;
  }
  height = Math.ceil(height);
  const dpr = Math.min(window.devicePixelRatio || 1, 2, 12288 / width, 12288 / height,
    Math.sqrt((expanded ? 8_000_000 : 1_800_000) / (width * height)));
  canvas.width = Math.max(1, Math.floor(width * dpr));
  canvas.height = Math.max(1, Math.floor(height * dpr));
  canvas.style.width = width + 'px';
  canvas.style.height = height + 'px';
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Canvas is unavailable.');
  ctx.setTransform(canvas.width / width, 0, 0, canvas.height / height, 0, 0);
  ctx.fillStyle = PAPER;
  ctx.fillRect(0, 0, width, height);
  let hit: HitTest = plain;
  let legend: Legend[] = [];
  if ((chart.kind === 'scatter' || chart.kind === 'probabilities') && chart.classNames) {
    legend = chart.classNames.map((name, i) => ({ name, color: palette[i % palette.length] }));
  }
  switch (chart.kind) {
    case 'architecture': if (graph) hit = graph.draw(ctx); break;
    case 'line':
    case 'loss': {
      const traces = curves(chart, metric);
      legend = traces.map(({ name, color, dashed }) => ({ name, color, dashed }));
      if (!paired) {
        const onlyAccuracy = chart.kind === 'loss' && metric === 'both' && !(finite(chart.series) || finite(chart.validationSeries));
        hit = drawCurves(ctx, chart, width, height, traces, onlyAccuracy ? 'accuracy' : metric);
        break;
      }
      // Loss and accuracy share epoch positions, with a separate scale for each.
      // Keep tooltips in canvas coordinates and include both metrics at the chosen epoch.
      const offset = Math.floor(height / 2);
      const loss = drawCurves(ctx, {...chart, style: {...chart.style, yLabel: chart.style?.yLabel || 'Loss'}}, width, offset, curves(chart, 'loss'), 'loss', traces);
      ctx.save();
      ctx.translate(0, offset);
      const accuracy = drawCurves(ctx, {...chart, style: {...chart.style, yLabel: 'Accuracy'}},
        width, height - offset, curves(chart, 'accuracy'), 'accuracy', traces);
      ctx.restore();
      hit = (x, y) => {
        if (y < offset) return loss(x, y);
        const point = accuracy(x, y - offset);
        if (point?.dot) point.dot[1] += offset;
        return point;
      };
      break;
    }
    case 'histogram':
    case 'bars': hit = bars(ctx, chart, width, height); break;
    case 'scatter': hit = scatter(ctx, chart, width, height); break;
    case 'matrix':
    case 'heatmap':
    case 'confusion':
      hit = matrix(ctx, chart, width, height);
      if (chart.kind === 'heatmap' && chart.matrix) {
        const [min, max] = range(chart.matrix.flat(), false, 0);
        const color = chart.style?.color || COLORS.accent;
        legend = [{ name: number(min), color: color + '34' }, { name: number(max), color }];
      }
      break;
    case 'image': hit = picture(ctx, chart, width, height); break;
    case 'accuracy': hit = accuracy(ctx, chart, width); break;
    case 'probabilities': hit = probabilities(ctx, chart, width, height); break;
  }
  return { width, height, hit, legend: chart.style?.legend === false ? [] : legend };
}

export async function downloadVisual(chart: ChartSpec, metric: Metric): Promise<void> {
  const canvas = document.createElement('canvas');
  const { legend, width, height } = drawVisual(canvas, chart, 960, metric, true);
  const output = document.createElement('canvas');
  const columns = Math.max(1, Math.floor(width / 190));
  const rows = Math.ceil(legend.length / columns);
  const fullHeight = height + 60 + rows * 22;
  const ratio = Math.min(canvas.width / width, 14800 / fullHeight);
  output.width = Math.ceil(width * ratio);
  output.height = Math.ceil(fullHeight * ratio);
  const ctx = output.getContext('2d');
  if (!ctx) throw new Error('Canvas is unavailable.');
  ctx.scale(ratio, ratio);
  ctx.fillStyle = PAPER;
  ctx.fillRect(0, 0, width, fullHeight);
  ctx.font = '600 18px ' + SANS;
  ctx.fillStyle = COLORS.ink;
  ctx.fillText(chart.title, 20, 29, width - 40);
  ctx.drawImage(canvas, 0, 40, width, height);
  ctx.font = '500 13px ' + SANS;
  legend.forEach(({ name, color, dashed }, i) => {
    const x = 20 + i % columns * width / columns;
    const y = 55 + height + Math.floor(i / columns) * 22;
    ctx.fillStyle = color;
    ctx.fillRect(x, y - 6, dashed ? 6 : 16, 3);
    if (dashed) ctx.fillRect(x + 10, y - 6, 6, 3);
    ctx.fillStyle = COLORS.inkSoft;
    ctx.fillText(shorten(ctx, name, 145), x + 23, y);
  });
  const blob = await new Promise<Blob | null>(resolve => output.toBlob(resolve, 'image/png'));
  if (!blob) throw new Error('Could not encode the chart as PNG.');
  const link = document.createElement('a');
  link.href = URL.createObjectURL(blob);
  link.download = (chart.title.replace(/[^\p{L}\p{N}_. -]/gu, '_').slice(0, 90) || 'Gradflow') + '.png';
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 5000);
}
