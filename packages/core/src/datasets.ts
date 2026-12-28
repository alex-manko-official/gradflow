/**
 * Built-in datasets for the Gradflow language. Each one is returned as a fresh
 * Dataset value so learners can shuffle/split without touching the originals.
 */
import irisCsv from './data/iris.csv?raw';
import { GradflowError, type Dataset } from './ir';

export type BuiltinDatasetName = 'Iris' | 'XOR' | 'Spiral' | 'Blobs';

export const BUILTIN_DATASETS: BuiltinDatasetName[] = ['Iris', 'XOR', 'Spiral', 'Blobs'];

export function loadDataset(name: string): Dataset {
  switch (name) {
    case 'Iris':
      return loadIris();
    case 'XOR':
      return loadXor();
    case 'Spiral':
      return loadSpiral();
    case 'Blobs':
      return loadBlobs();
    default:
      throw new Error(`Unknown dataset: ${name}`);
  }
}

interface IrisRow {
  sepal_length: number;
  sepal_width: number;
  petal_length: number;
  petal_width: number;
  species: string;
}

function parseCsv(csv: string): IrisRow[] {
  const lines = csv.trim().split(/\r?\n/);
  const header = lines[0].split(',');
  return lines.slice(1).map((line) => {
    const cells = line.split(',');
    const row: Record<string, string | number> = {};
    header.forEach((h, i) => {
      row[h.trim()] = isNumeric(cells[i]) ? Number(cells[i]) : cells[i].trim();
    });
    return row as unknown as IrisRow;
  });
}

function isNumeric(s: string | undefined): boolean {
  return s !== undefined && s.trim() !== '' && Number.isFinite(Number(s));
}

export function loadIris(): Dataset {
  const rows = parseCsv(irisCsv);
  const featureNames = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width'];
  const classes = ['setosa', 'versicolor', 'virginica'];
  return {
    kind: 'dataset',
    id: 'iris',
    name: 'Iris',
    featureNames,
    features: rows.map((r) => featureNames.map((f) => r[f as keyof IrisRow] as number)),
    classes,
    labels: rows.map((r) => classes.indexOf(r.species)),
  };
}

export function loadXor(): Dataset {
  const points: [number, number, number][] = [
    [0, 0, 0],
    [0, 1, 1],
    [1, 0, 1],
    [1, 1, 0],
  ];
  return {
    kind: 'dataset',
    id: 'xor',
    name: 'XOR',
    featureNames: ['x1', 'x2'],
    features: points.map((p) => [p[0], p[1]]),
    classes: ['class 0', 'class 1'],
    labels: points.map((p) => p[2]),
  };
}

/** Deterministic PRNG (mulberry32) so class examples and tests are reproducible. */
export function seededRandom(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussian(rand: () => number): number {
  // Box–Muller
  const u = Math.max(rand(), 1e-12);
  const v = rand();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

export function loadSpiral(pointsPerClass = 50, seed = 7): Dataset {
  const rand = seededRandom(seed);
  const classes = ['class 0', 'class 1', 'class 2'];
  const features: number[][] = [];
  const labels: number[] = [];
  const k = classes.length;
  for (let c = 0; c < k; c++) {
    for (let i = 0; i < pointsPerClass; i++) {
      const t = (i / pointsPerClass) * 2.2 + 0.15;
      const angle = t * Math.PI + (c * 2 * Math.PI) / k + gaussian(rand) * 0.08;
      const radius = t + gaussian(rand) * 0.08;
      features.push([radius * Math.sin(angle), radius * Math.cos(angle)]);
      labels.push(c);
    }
  }
  return {
    kind: 'dataset',
    id: 'spiral',
    name: 'Spiral',
    featureNames: ['x1', 'x2'],
    features,
    classes,
    labels,
  };
}

export function loadBlobs(perClass = 30, seed = 11): Dataset {
  const rand = seededRandom(seed);
  const centers: [number, number][] = [
    [-1.2, -0.6],
    [1.1, -0.2],
    [0.1, 1.2],
  ];
  const classes = ['class 0', 'class 1', 'class 2'];
  const features: number[][] = [];
  const labels: number[] = [];
  centers.forEach(([cx, cy], c) => {
    for (let i = 0; i < perClass; i++) {
      features.push([cx + gaussian(rand) * 0.38, cy + gaussian(rand) * 0.38]);
      labels.push(c);
    }
  });
  return {
    kind: 'dataset',
    id: 'blobs',
    name: 'Blobs',
    featureNames: ['x1', 'x2'],
    features,
    classes,
    labels,
  };
}

/** Shuffle a dataset (Fisher–Yates) with an injectable RNG for deterministic tests. */
export function shuffleDataset(ds: Dataset, rand: () => number = Math.random): Dataset {
  const idx = ds.features.map((_, i) => i);
  for (let i = idx.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [idx[i], idx[j]] = [idx[j], idx[i]];
  }
  return {
    kind: 'dataset',
    id: ds.id,
    ...(ds.sampleShape && { sampleShape: ds.sampleShape.slice() }),
    name: ds.name,
    featureNames: ds.featureNames.slice(),
    features: idx.map((i) => ds.features[i].slice()),
    classes: ds.classes.slice(),
    labels: idx.map((i) => ds.labels[i]),
  };
}

export function sliceDataset(ds: Dataset, start: number, end: number): Dataset {
  return {
    kind: 'dataset',
    id: ds.id,
    ...(ds.sampleShape && { sampleShape: ds.sampleShape.slice() }),
    name: ds.name,
    featureNames: ds.featureNames.slice(),
    features: ds.features.slice(start, end).map((r) => r.slice()),
    classes: ds.classes.slice(),
    labels: ds.labels.slice(start, end),
  };
}

/** Shuffle first. Regression samples rows directly, classification keeps classes represented in training. */
export function splitDataset(ds: Dataset, testFraction: number, rand: () => number = Math.random, blockId?: string): { train: Dataset; test: Dataset } {
  if (ds.features.length < 2) throw new GradflowError('Splitting needs at least two rows.', { blockId });
  if (!(testFraction > 0 && testFraction < 1)) throw new GradflowError('The test fraction must be between 0 and 1.', { blockId });
  const shuffled = shuffleDataset(ds, rand);
  const n = shuffled.features.length;
  if (ds.classes.length === 0) {
    const testCount = Math.max(1, Math.min(n - 1, Math.round(n * testFraction)));
    return { train: sliceDataset(shuffled, testCount, n), test: sliceDataset(shuffled, 0, testCount) };
  }
  // Keep class balance when possible: stratify per class.
  const byClass = new Map<number, number[]>();
  shuffled.labels.forEach((label, i) => {
    if (!byClass.has(label)) byClass.set(label, []);
    byClass.get(label)!.push(i);
  });
  const trainIdx: number[] = [];
  const testIdx: number[] = [];
  for (const indices of byClass.values()) {
    const k = Math.max(1, Math.round(indices.length * testFraction));
    testIdx.push(...indices.slice(0, Math.min(k, indices.length - 1)));
    trainIdx.push(...indices.slice(Math.min(k, indices.length - 1)));
  }
  if (testIdx.length === 0) {
    throw new GradflowError('Every class has only one row.', {
      blockId, hint: 'Add more examples per class or choose regression for continuous numeric targets.',
    });
  }
  trainIdx.sort((a, b) => a - b);
  testIdx.sort((a, b) => a - b);
  const take = (indices: number[]) => sliceDatasetByIndices(shuffled, indices);
  return { train: take(trainIdx), test: take(testIdx) };
}

function sliceDatasetByIndices(ds: Dataset, indices: number[]): Dataset {
  return {
    kind: 'dataset',
    id: ds.id,
    ...(ds.sampleShape && { sampleShape: ds.sampleShape.slice() }),
    name: ds.name,
    featureNames: ds.featureNames.slice(),
    classes: ds.classes.slice(),
    features: indices.map((i) => ds.features[i].slice()),
    labels: indices.map((i) => ds.labels[i]),
  };
}
