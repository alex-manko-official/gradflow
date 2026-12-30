import { EidovelError, type TableCell } from './ir';

export const classMetrics = ['Accuracy', 'F1', 'Precision', 'Recall', 'ROC-AUC', 'Log loss', 'IoU', 'Dice', 'mAP'] as const;
export const continuousMetrics = ['RMSE', 'RMSLE', 'MAE', 'R²'] as const;
export type ScoreName = typeof classMetrics[number] | typeof continuousMetrics[number];
export const foldMethods = ['K-fold', 'Stratified', 'Group', 'Time series'] as const;
export type FoldMethod = typeof foldMethods[number];
export const lowerIsBetter = (metric: ScoreName) => ['RMSE', 'RMSLE', 'MAE', 'Log loss'].includes(metric);
export const continuous = (metric: ScoreName) => continuousMetrics.some(m => m === metric);
export function seeded(seed: number) {
  let s = seed >>> 0;
  return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };
}
export function permute<T>(array: T[], random: () => number) {
  for (let i = array.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [array[i], array[j]] = [array[j], array[i]];
  }
  return array;
}

export const blank = (v: TableCell) => v == null || (typeof v === 'string' && !v.trim());

/** Row indices are always relative to the original table. Equal timestamps never straddle a boundary. */
export function validationFolds(labels: number[], method: FoldMethod, k: number, seed: number, keys?: TableCell[]) {
  const n = labels.length, random = seeded(seed);
  if (!Number.isInteger(k) || k < 2 || k > 20 || n < k) throw new EidovelError('Choose 2–20 folds, with at least one row per fold.');
  if (!foldMethods.includes(method) || !Number.isSafeInteger(seed)) throw new EidovelError('Check the split method and seed.');
  const order = labels.map((_, i) => i);
  const bins: number[][] = Array.from({ length: k }, () => []);
  if (method === 'Group' || method === 'Time series') {
    if (!keys || keys.length !== n || keys.some(blank)) throw new EidovelError('Choose a complete group or time column.');
    const groups = new Map<string, number[]>();
    for (const i of order) {
      const key = String(keys[i]);
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key)!.push(i);
    }
    const units = [...groups.keys()];
    if (method === 'Time series') {
      if (units.length < k + 1) throw new EidovelError('Time series needs one earlier time group plus one per fold.');
      const numeric = units.every(x => Number.isFinite(Number(x)));
      const timestamp = (s: string) => numeric ? Number(s) : Date.parse(s);
      if (units.some(x => !Number.isFinite(timestamp(x)))) throw new EidovelError('Use numbers or ISO dates for time.');
      const times = new Map<number, number[]>();
      for (const u of units) {
        const t = timestamp(u);
        times.set(t, (times.get(t) ?? []).concat(groups.get(u)!));
      }
      const sorted = [...times.keys()].sort((a,b) => a-b);
      if (sorted.length < k + 1) throw new EidovelError('Too few distinct timestamps.');
      const size = Math.floor(sorted.length / (k + 1));
      return bins.map((_, f) => {
        const end = sorted.length - (k - f) * size;
        return { train: sorted.slice(0, end).flatMap(t => times.get(t)!), valid: sorted.slice(end, end + size).flatMap(t => times.get(t)!) };
      });
    }
    if (units.length < k) throw new EidovelError('Use at least one distinct group per fold.');
    permute(units, random).sort((a,b) => groups.get(b)!.length - groups.get(a)!.length);
    for (const u of units) {
      const shortest = bins.reduce((a,b) => a.length <= b.length ? a : b);
      for (const i of groups.get(u)!) shortest.push(i);
    }
  } else {
    permute(order, random);
    if (method === 'Stratified') {
      const counts = new Map<number, number>();
      for (const y of labels) counts.set(y, (counts.get(y) ?? 0) + 1);
      if ([...counts.values()].some(count => count < k)) throw new EidovelError('Stratification needs at least one example of each class per fold. Reduce folds.');
      order.sort((a,b) => labels[a] - labels[b]);
    }
    order.forEach((row, i) => bins[i % k].push(row));
  }
  return bins.map((valid, f) => ({ train: bins.flatMap((rows,i) => i === f ? [] : rows), valid }));
}

export const bestClass = (row: number[]) => row.reduce((best,p,i) => p > row[best] ? i : best, 0);
const mean = (a: number[]) => a.reduce((s,x) => s + x, 0) / a.length;

/** Group tied probabilities before integrating ROC or precision at each recall step. */
function ranked(y: number[], p: number[][], c: number, auc: boolean) {
  const order = y.map((_, i) => i).sort((a,b) => p[b][c] - p[a][c]);
  const pos = y.reduce((n,t) => n + +(t === c), 0);
  if (!pos || (auc && pos === y.length)) throw new EidovelError('This fold lacks a class for the ranking metric. Try stratification.');
  let hits = 0, sum = 0;
  for (let i = 0; i < order.length;) {
    let end = i, delta = 0;
    while (end < order.length && p[order[end]][c] === p[order[i]][c]) delta += +(y[order[end++]] === c);
    sum += auc ? (hits + delta / 2) * (end - i - delta) / (y.length - pos) : delta * (hits + delta) / end;
    hits += delta;
    i = end;
  }
  return sum / pos;
}

/** Regression has one prediction per row. Classification uses class indices and probability vectors.
 * Binary metrics score the second class. Multiclass averages one-vs-rest scores. */
export function scoreRows(metric: ScoreName, y: number[], p: number[][]): number {
  const width = p[0]?.length;
  if (!y.length || y.length !== p.length || !width || y.some(x => !Number.isFinite(x)) ||
      p.some(row => row.length !== width || row.some(x => !Number.isFinite(x)))) throw new EidovelError('Expected matching, finite targets and predictions.');
  if (continuous(metric)) {
    if (width !== 1) throw new EidovelError('Regression needs one number per row.');
    if (metric === 'RMSLE' && (y.some(t => t < 0) || p.some(t => t[0] < 0))) throw new EidovelError('RMSLE needs nonnegative targets and predictions.');
    const errors = y.map((t,i) => metric === 'RMSLE' ? Math.log1p(t) - Math.log1p(p[i][0]) : t - p[i][0]);
    if (metric === 'MAE') return mean(errors.map(Math.abs));
    const mse = mean(errors.map(e => e * e));
    if (metric !== 'R²') return Math.sqrt(mse);
    const m = mean(y), variance = mean(y.map(x => (x - m) ** 2));
    return variance ? 1 - mse / variance : +(mse === 0);
  }
  if (!classMetrics.some(m => m === metric) || width < 2 || y.some(t => !Number.isInteger(t) || t < 0 || t >= width) ||
      p.some(r => r.some(x => x < 0 || x > 1) || Math.abs(r.reduce((a,b) => a+b,0)-1) > 1e-5)) throw new EidovelError('Use class indices and class probabilities summing to one.');
  if (metric === 'Log loss') return -mean(y.map((c,i) => Math.log(Math.max(1e-15, p[i][c]))));
  const pred = p.map(bestClass);
  if (metric === 'Accuracy') return mean(y.map((c,i) => +(pred[i] === c)));
  const classes = width === 2 ? [1] : p[0].map((_,i) => i);
  return mean(classes.map(c => {
    if (metric === 'ROC-AUC' || metric === 'mAP') return ranked(y,p,c,metric === 'ROC-AUC');
    let tp = 0, actual = 0, found = 0;
    for (let i = 0; i < y.length; i++) {
      if (y[i] === c) actual++;
      if (pred[i] === c) { found++; if (y[i] === c) tp++; }
    }
    if (!tp) return 0;
    if (metric === 'Precision') return tp / found;
    if (metric === 'Recall') return tp / actual;
    if (metric === 'IoU') return tp / (actual + found - tp);
    return 2 * tp / (actual + found);
  }));
}
