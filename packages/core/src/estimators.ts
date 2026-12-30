import { EidovelError } from './ir';
import { permute, seeded } from './validation';

export const estimators = ['Linear', 'Dense', 'Decision tree', 'Random forest', 'KNN', 'Linear SVM', 'SGD'] as const;
export type Estimator = typeof estimators[number];
export type Matrix = Float32Array[];
export type Checkpoint = () => Promise<void>;
type Predict = (x: Float32Array) => number[];

function softmax(logits: number[]) {
  const max = Math.max(...logits);
  const exp = logits.map(v => Math.exp(v - max));
  const sum = exp.reduce((a,b) => a+b, 0);
  return exp.map(v => v / sum);
}

function tree(x: Matrix, y: number[], classes: number, random: () => number, forest: boolean, limit:number): Predict {
  const width = x[0].length;
  const root = x.map((_,i) => forest ? Math.floor(random() * x.length) : i);
  const grow = (rows: number[], depth: number): Predict => {
    const total = new Array(classes || 1).fill(0) as number[];
    for (const i of rows) if (classes) total[y[i]]++; else total[0] += y[i];
    const result = total.map(v => v / rows.length);
    if (depth >= limit || rows.length < 4 || classes && total.includes(rows.length)) return () => result;
    // Maximizing the sum of squared counts / n minimizes weighted Gini or squared error.
    const quality = (counts: number[], n: number) => counts.reduce((q,v) => q + v*v, 0) / n;
    let best = quality(total, rows.length) + 1e-10, feature = -1, threshold = 0;
    const columns = Array.from({length: width}, (_,i) => i);
    if (forest) permute(columns, random).length = Math.ceil(Math.sqrt(width));
    for (const j of columns) {
      rows.sort((a,b) => x[a][j]-x[b][j]);
      const left = total.map(() => 0), right = total.slice();
      for (let r = 1; r < rows.length; r++) {
        const i = rows[r-1], c = classes ? y[i] : 0, v = classes ? 1 : y[i];
        left[c] += v;
        right[c] -= v;
        if (x[i][j] === x[rows[r]][j]) continue;
        const score = quality(left, r) + quality(right, rows.length-r);
        if (score > best) { best = score; feature = j; threshold = x[i][j]; }
      }
    }
    if (feature < 0) return () => result;
    const l = grow(rows.filter(i => x[i][feature] <= threshold), depth+1);
    const r = grow(rows.filter(i => x[i][feature] > threshold), depth+1);
    return sample => (sample[feature] <= threshold ? l : r)(sample);
  };
  return grow(root, 0);
}

function neighbors(x: Matrix, y: number[], classes: number,k:number): Predict {
  return row => {
    const top: { d: number; i: number }[] = [];
    for (let i=0; i<x.length; i++) {
      let d=0;
      for (let j=0; j<row.length; j++) d += (row[j]-x[i][j])**2;
      if (top.length < k || top[k-1].d > d) {
        top.push({ d, i });
        top.sort((a,b) => a.d-b.d);
        if (top.length > k) top.pop();
      }
    }
    const p = new Array(classes || 1).fill(0);
    for (const {i} of top) if (classes) p[y[i]]++; else p[0] += y[i];
    return p.map(v => v/top.length);
  };
}

function dot(row: Float32Array | number[], weights: Float32Array) {
  let s = weights[row.length];
  for (let i=0; i<row.length; i++) s += row[i] * weights[i];
  return s;
}

function adjust(row: Float32Array | number[], weights: Float32Array, step: number) {
  if (!step) return;
  for (let i=0; i<row.length; i++) weights[i] -= step * row[i];
  weights[row.length] -= step;
}

/** Small online models use one row at a time, never an N × features × classes tensor. */
export async function fitEstimator(model: Estimator, x: Matrix, y: number[], classes: number, seed: number, tick: Checkpoint, size?:number, depth=10): Promise<Predict> {
  const random = seeded(seed), width = x[0].length;
  if (!estimators.includes(model)) throw new EidovelError('Choose a model.');
  if (model === 'KNN') return neighbors(x, y, classes,size??5);
  if (model === 'Decision tree' || model === 'Random forest') {
    const many = model === 'Random forest';
    if (x.length * (many ? Math.sqrt(width) : width) > 3e6) throw new EidovelError('For wide tables use Linear or export this study to a notebook.');
    const trees: Predict[] = [];
    for (let i = 0; i < (many ? size??24 : 1); i++) {
      trees.push(tree(x,y,classes,random,many,depth));
      await tick();
    }
    return row => {
      const result = new Array(classes || 1).fill(0) as number[];
      for (const t of trees) t(row).forEach((v,i) => result[i] += v/trees.length);
      return result;
    };
  }
  const svm = model === 'Linear SVM';
  if (svm && !classes) throw new EidovelError('Linear SVM requires classification.');
  const center = classes ? 0 : y.reduce((a,b) => a+b,0)/y.length;
  const scale = classes ? 1 : Math.sqrt(y.reduce((a,b) => a+(b-center)**2,0)/y.length) || 1;
  const init = (n: number) => Float32Array.from({ length: n+1 }, () => (random()-.5) / Math.sqrt(n));
  const hidden = model === 'Dense' ? Array.from({length: size??24}, () => init(width)) : [];
  const out = Array.from({length: classes || 1}, () => init(hidden.length || width));
  const embed = (row: Float32Array) => hidden.length ? hidden.map(h => Math.tanh(dot(row,h))) : row;
  const forward = (row: Float32Array | number[]) => out.map(w => dot(row,w));
  const indices = x.map((_,i) => i);
  const epochs = model==='SGD' ? size??6 : Math.min(60, Math.max(4, Math.floor(40000 / x.length)));
  for (let epoch=0; epoch<epochs; epoch++) {
    const rate = (hidden.length ? .035 : Math.min(.09,.65/width)) / Math.sqrt(1+epoch);
    for (const i of permute(indices,random)) {
      if (!(i % 1024)) await tick();
      const a = embed(x[i]), scores = forward(a);
      const delta = !classes ? [scores[0]-(y[i]-center)/scale] :
        svm ? scores.map((s,k) => {const t = k === y[i] ? 1 : -1; return s*t < 1 ? -t : 0;}) :
        softmax(scores).map((p,k) => p - +(k === y[i]));
      hidden.forEach((h,j) => {
        const gradient = delta.reduce((s,d,k) => s+d*out[k][j],0) * (1-a[j]*a[j]);
        adjust(x[i],h,rate * gradient / Math.sqrt(width));
      });
      out.forEach((w,k) => adjust(a,w,rate * Math.max(-3,Math.min(3,delta[k]))));
    }
    if (svm) for (const w of out) for (let i=0; i<width; i++) w[i] *= .99;
    await tick();
  }
  return row => {
    const logits = forward(embed(row));
    return classes ? softmax(logits) : [center + scale*logits[0]];
  };
}
