/**
 * Tiny hand-drawn-on-canvas chart renderers for the Visuals panel.
 * No chart library: the visual language is "field notebook", thin ruled axes,
 * ink lines, muted category colours, tabular numbers.
 */
import type { ChartSpec } from '@gradflow/core';
import { COLORS } from './theme';

export interface DrawOptions {
  width: number;
  height: number;
  dpr: number;
}

function setupCanvas(canvas: HTMLCanvasElement, opts: DrawOptions): CanvasRenderingContext2D | null {
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;
  canvas.width = Math.round(opts.width * opts.dpr);
  canvas.height = Math.round(opts.height * opts.dpr);
  canvas.style.width = `${opts.width}px`;
  canvas.style.height = `${opts.height}px`;
  ctx.setTransform(opts.dpr, 0, 0, opts.dpr, 0, 0);
  ctx.clearRect(0, 0, opts.width, opts.height);
  return ctx;
}

const MONO = '"IBM Plex Mono", ui-monospace, monospace';
const SANS = '"Space Grotesk", system-ui, sans-serif';

function grid(ctx: CanvasRenderingContext2D, x0: number, y0: number, w: number, h: number, lines = 4): void {
  ctx.save();
  ctx.strokeStyle = COLORS.rule;
  ctx.lineWidth = 1;
  for (let i = 0; i <= lines; i++) {
    const y = y0 + (h * i) / lines;
    ctx.beginPath();
    ctx.moveTo(x0, Math.round(y) + 0.5);
    ctx.lineTo(x0 + w, Math.round(y) + 0.5);
    ctx.stroke();
  }
  ctx.restore();
}

function frame(ctx: CanvasRenderingContext2D, x0: number, y0: number, w: number, h: number): void {
  ctx.save();
  ctx.strokeStyle = COLORS.ink;
  ctx.lineWidth = 1.25;
  ctx.beginPath();
  ctx.moveTo(x0 + 0.5, y0);
  ctx.lineTo(x0 + 0.5, y0 + h + 0.5);
  ctx.lineTo(x0 + w, y0 + h + 0.5);
  ctx.stroke();
  ctx.restore();
}

/* ------------------------------------------------------------------ */

export function drawLoss(canvas: HTMLCanvasElement, spec: ChartSpec, opts: DrawOptions): void {
  const ctx = setupCanvas(canvas, opts);
  if (!ctx) return;
  const { width: W, height: H } = opts;
  const loss = spec.series ?? [];
  const acc = spec.seriesAcc ?? [];
  const hasAcc = acc.some((v) => Number.isFinite(v));

  const pad = { l: 46, r: 16, t: 18, b: 30 };
  const x0 = pad.l;
  const y0 = pad.t;
  const w = W - pad.l - pad.r;
  const h = H - pad.t - pad.b;
  grid(ctx, x0, y0, w, h, 4);
  frame(ctx, x0, y0, w, h);

  const finite = loss.filter((v) => Number.isFinite(v));
  const maxL = finite.length ? Math.max(...finite) : 1;
  const minL = finite.length ? Math.min(...finite) : 0;
  const lo = Math.min(0, minL * 0.98);
  const hi = maxL * 1.04 || 1;

  const xAt = (i: number) => x0 + (loss.length <= 1 ? 0 : (i / (loss.length - 1)) * w);
  const yAt = (v: number) => y0 + h - ((v - lo) / (hi - lo || 1)) * h;

  // Loss area
  if (loss.length > 1) {
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(xAt(0), y0 + h);
    loss.forEach((v, i) => ctx.lineTo(xAt(i), yAt(v)));
    ctx.lineTo(xAt(loss.length - 1), y0 + h);
    ctx.closePath();
    ctx.fillStyle = 'rgba(184, 83, 126, 0.10)';
    ctx.fill();
    ctx.restore();
  }

  // Loss line
  ctx.save();
  ctx.strokeStyle = COLORS.training;
  ctx.lineWidth = 2;
  ctx.lineJoin = 'round';
  ctx.beginPath();
  loss.forEach((v, i) => {
    const x = xAt(i);
    const y = yAt(v);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
  ctx.restore();

  // Accuracy line on a right-hand 0..1 axis
  if (hasAcc && acc.length > 1) {
    ctx.save();
    ctx.strokeStyle = COLORS.evaluate;
    ctx.lineWidth = 1.5;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    acc.forEach((v, i) => {
      const x = xAt(i);
      if (!Number.isFinite(v)) return;
      const y = yAt(lo + v * (hi - lo));
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.restore();
  }

  // Y labels
  ctx.save();
  ctx.fillStyle = COLORS.inkSoft;
  ctx.font = `500 10px ${MONO}`;
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let i = 0; i <= 4; i++) {
    const val = hi - ((hi - lo) * i) / 4;
    ctx.fillText(val >= 10 ? val.toFixed(0) : val.toFixed(3), x0 - 8, y0 + (h * i) / 4);
  }
  // X labels
  ctx.textAlign = 'left';
  ctx.textBaseline = 'top';
  ctx.fillText('epoch 0', x0, y0 + h + 8);
  ctx.textAlign = 'right';
  ctx.fillText(`epoch ${Math.max(0, loss.length - 1)}`, x0 + w, y0 + h + 8);
  ctx.restore();

  // Last value
  if (loss.length) {
    const last = loss[loss.length - 1];
    const lastAcc = acc[acc.length - 1];
    ctx.save();
    ctx.font = `600 12px ${MONO}`;
    ctx.fillStyle = COLORS.ink;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText(`loss ${last.toFixed(4)}`, x0 + 4, y0 - 14);
    if (hasAcc && Number.isFinite(lastAcc)) {
      ctx.fillStyle = COLORS.evaluate;
      ctx.textAlign = 'left';
      ctx.fillText(`acc ${(lastAcc * 100).toFixed(1)}%`, x0 + 110, y0 - 14);
    }
    ctx.restore();
  }
  void SANS;
}

export function drawBars(canvas: HTMLCanvasElement, spec: ChartSpec, opts: DrawOptions): void {
  const ctx = setupCanvas(canvas, opts);
  if (!ctx) return;
  const { width: W, height: H } = opts;
  const bars = spec.bars ?? [];
  const x0 = 16;
  const y0 = 18;
  const w = W - 32;
  const h = H - 42;
  if (bars.length === 0) return;
  const max = Math.max(1, ...bars.map((b) => b.value));
  const gap = 10;
  const barW = Math.max(10, (w - gap * (bars.length - 1)) / bars.length);
  bars.forEach((b, i) => {
    const bx = x0 + i * (barW + gap);
    const bh = (b.value / max) * (h - 18);
    ctx.save();
    ctx.fillStyle = COLORS.dataset;
    ctx.globalAlpha = 0.85;
    ctx.fillRect(bx, y0 + h - bh, barW, bh);
    ctx.globalAlpha = 1;
    ctx.fillStyle = COLORS.ink;
    ctx.font = `600 11px ${MONO}`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    ctx.fillText(String(b.value), bx + barW / 2, y0 + h - bh - 4);
    ctx.font = `500 10px ${SANS}`;
    ctx.fillStyle = COLORS.inkSoft;
    ctx.textBaseline = 'top';
    const label = b.label.length > 16 ? `${b.label.slice(0, 15)}…` : b.label;
    ctx.fillText(label, bx + barW / 2, y0 + h + 6);
    ctx.restore();
  });
  frame(ctx, x0, y0, w, h);
}

export function drawConfusion(canvas: HTMLCanvasElement, spec: ChartSpec, opts: DrawOptions): void {
  const ctx = setupCanvas(canvas, opts);
  if (!ctx) return;
  const { width: W, height: H } = opts;
  const matrix = spec.matrix ?? [];
  const names = spec.classNames ?? matrix.map((_, i) => `class ${i}`);
  const k = matrix.length;
  if (k === 0) return;
  const labelW = 86;
  const labelH = 30;
  const grid = Math.min(W - labelW - 16, H - labelH - 22);
  const cell = grid / k;
  const x0 = labelW + 6;
  const y0 = 14;
  const max = Math.max(1, ...matrix.flat());

  // Column labels (predicted)
  ctx.save();
  ctx.font = `500 10px ${SANS}`;
  ctx.fillStyle = COLORS.inkSoft;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'bottom';
  names.forEach((n, c) => {
    ctx.fillText(n.length > 9 ? n.slice(0, 8) + '…' : n, x0 + c * cell + cell / 2, y0 - 2);
  });
  // Row labels (true)
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  names.forEach((n, r) => {
    ctx.fillText(n.length > 11 ? n.slice(0, 10) + '…' : n, x0 - 6, y0 + r * cell + cell / 2);
  });
  ctx.restore();

  for (let r = 0; r < k; r++) {
    for (let c = 0; c < k; c++) {
      const v = matrix[r]?.[c] ?? 0;
      const t = v / max;
      ctx.save();
      // diagonal (correct) in accent green, mistakes in warm red
      const base = r === c ? [47, 111, 78] : [163, 59, 43];
      ctx.fillStyle = `rgba(${base[0]}, ${base[1]}, ${base[2]}, ${0.08 + 0.8 * t})`;
      ctx.fillRect(x0 + c * cell, y0 + r * cell, cell - 2, cell - 2);
      ctx.fillStyle = t > 0.55 ? '#FBF9F4' : COLORS.ink;
      ctx.font = `600 ${Math.min(18, cell * 0.34)}px ${MONO}`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(String(v), x0 + c * cell + (cell - 2) / 2, y0 + r * cell + (cell - 2) / 2);
      ctx.restore();
    }
  }
  // Axes note
  ctx.save();
  ctx.fillStyle = COLORS.inkSoft;
  ctx.font = `500 10px ${SANS}`;
  ctx.textAlign = 'left';
  ctx.textBaseline = 'top';
  ctx.fillText('rows: true · columns: predicted', x0, y0 + k * cell + 6);
  ctx.restore();
}

export function drawAccuracy(canvas: HTMLCanvasElement, spec: ChartSpec, opts: DrawOptions): void {
  const ctx = setupCanvas(canvas, opts);
  if (!ctx) return;
  const { width: W, height: H } = opts;
  const value = Math.max(0, Math.min(1, spec.value ?? 0));
  const x0 = 16;
  const y0 = H / 2 - 8;
  const w = W - 32;
  const h = 16;
  // track
  ctx.save();
  ctx.fillStyle = COLORS.paperDeep;
  ctx.fillRect(x0, y0, w, h);
  ctx.strokeStyle = COLORS.rule;
  ctx.strokeRect(x0 + 0.5, y0 + 0.5, w - 1, h - 1);
  // fill
  ctx.fillStyle = COLORS.accent;
  ctx.fillRect(x0, y0, w * value, h);
  // number
  ctx.fillStyle = COLORS.ink;
  ctx.font = `600 28px ${MONO}`;
  ctx.textAlign = 'left';
  ctx.textBaseline = 'bottom';
  ctx.fillText(`${(value * 100).toFixed(1)}%`, x0, y0 - 10);
  ctx.font = `500 11px ${SANS}`;
  ctx.fillStyle = COLORS.inkSoft;
  ctx.textBaseline = 'top';
  ctx.fillText('accuracy = correct predictions ÷ total', x0, y0 + h + 8);
  ctx.restore();
}

export function drawProbabilities(canvas: HTMLCanvasElement, spec: ChartSpec, opts: DrawOptions): void {
  const ctx = setupCanvas(canvas, opts);
  if (!ctx) return;
  const { width: W, height: H } = opts;
  const probs = spec.probs ?? [];
  const classNames = spec.classNames ?? [];
  if (probs.length === 0) return;
  const k = probs[0].length;
  const rowH = Math.max(26, Math.min(42, (H - 26) / probs.length));
  const labelW = 32;
  const valueW = 94;
  const x0 = labelW;
  const w = Math.max(60, W - labelW - valueW - 8);
  const y0 = 8;
  const palette = [COLORS.dataset, COLORS.training, COLORS.accent, COLORS.control, COLORS.events, COLORS.model];

  probs.forEach((row, r) => {
    const y = y0 + r * rowH;
    ctx.save();
    ctx.font = `500 10px ${MONO}`;
    ctx.fillStyle = COLORS.inkSoft;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.fillText(`#${r + 1}`, x0 - 8, y + rowH / 2 - 2);
    ctx.restore();

    row.forEach((p, c) => {
      const bw = w * Math.max(0, Math.min(1, p));
      const bh = (rowH - 8) / k;
      const by = y + c * bh;
      ctx.save();
      ctx.fillStyle = palette[c % palette.length];
      ctx.globalAlpha = 0.25;
      ctx.fillRect(x0, by, w, bh - 1);
      ctx.globalAlpha = 0.9;
      ctx.fillRect(x0, by, bw, bh - 1);
      ctx.restore();
    });

    // most likely class + value on the right, clipped with an ellipsis if needed
    let best = 0;
    for (let c = 1; c < row.length; c++) if (row[c] > row[best]) best = c;
    const name = classNames[best] ?? `class ${best}`;
    const pct = `${(row[best] * 100).toFixed(0)}%`;
    ctx.save();
    ctx.font = `600 10px ${MONO}`;
    ctx.fillStyle = COLORS.ink;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    // Reserve room for the percentage, trim the class name to fit.
    ctx.fillText(pct, W - 8 - ctx.measureText(pct).width, y + rowH / 2 - 2);
    const nameWidth = ctx.measureText(pct).width + 8;
    ctx.fillStyle = COLORS.inkSoft;
    let shown = name;
    while (shown.length > 1 && ctx.measureText(shown).width > valueW - nameWidth) {
      shown = shown.slice(0, -1);
    }
    ctx.fillText(shown, W - valueW, y + rowH / 2 - 2);
    ctx.restore();
  });
}

export { drawLoss as default };
