import { WorkspaceRunner, type AstBlock, type WorkspaceState, type InspectionEvent } from './interpreter';
import { child, readNetworks } from './blueprint';
import { checkNetwork } from './networkCheck';
import { EidovelError, isModel, type Model, type Report } from './ir';
import { acceptsFile, type ProgramFile } from './files';
import { serializeModel } from './modelFile';
import { inspectModel } from './network';
import { confusionMatrix } from './engine';
import { asArray } from './graph';
import { sliceRows } from './tensor';

const labels: Record<string, string> = {
  LR: 'Learning rate', EPOCHS: 'Epochs', BATCH: 'Batch size', RATE: 'Rate', HEADS: 'Heads',
  UNITS: 'Units', FILTERS: 'Filters', TIMES: 'Repeats', DIM: 'Width', SCALE: 'Scale',
  FACTOR: 'Factor', KERNEL: 'Kernel size', PH: 'Patch height', PW: 'Patch width',
  AMOUNT: 'Amount', WEIGHT: 'Weight', CLIP: 'Clip norm', SEED: 'Seed', ACCUMULATE: 'Accumulation',
};
export interface SweepParameter { id: string; label: string; value: number }
export interface SweepAxis { id: string; values: number[] }
export type SweepPoint = Record<string, number>;
export const sweepLimit = 32;

// Discover literal inputs only. Each named dimension has one control shared
// by all its uses. Other controls refer to the owner, not a mutable array index.
function walk(state: WorkspaceState, visit: (option: SweepParameter, literal: AstBlock) => void) {
  const todo = [...state.blocks?.blocks ?? []].reverse();
  const names = new Map<string, number>();
  while (todo.length) {
    const b = todo.pop()!;
    if (b.next?.block) todo.push(b.next.block);
    for (const key of Object.keys(b.inputs ?? {})) {
      const field = child(b, key);
      if (!field) continue;
      todo.push(field);
      if (field.type !== 'math_number') continue;
      const value = Number(field.fields?.NUM);
      if (!Number.isFinite(value)) continue;
      if (b.type === 'eidovel_dimension' && b.fields?.MODE === 'value' && key === 'A') {
        const name = String(b.fields.NAME);
        visit({ id: 'size:' + name, label: name, value }, field);
      } else if (b.type === 'eidovel_module_setting' && key === 'DEFAULT') {
        visit({ id: b.id + ':' + key, label: String(b.fields?.KEY) + ' · module default', value }, field);
      } else if (Object.hasOwn(labels, key) && b.type.startsWith('eidovel_')) {
        const base = labels[key] + ' · ' + b.type.slice('eidovel_'.length).replaceAll('_', ' ');
        const index = (names.get(base) ?? 0) + 1;
        names.set(base, index);
        visit({ id: b.id + ':' + key, label: base + (index > 1 ? ' ' + index : ''), value }, field);
      }
    }
  }
}

export function sweepParameters(state: WorkspaceState) {
  const options = new Map<string, SweepParameter>();
  walk(state, option => options.set(option.id, option));
  return [...options.values()].sort((a, b) => a.label.localeCompare(b.label, 'en'));
}

export function sweepGrid(axes: SweepAxis[]) {
  const used = new Set<string>();
  let grid: SweepPoint[] = [{}];
  for (const { id, values } of axes) {
    if (!id || used.has(id)) throw new EidovelError('Choose a different setting for each row.');
    if (!values.length || !values.every(Number.isFinite)) throw new EidovelError('Enter numbers separated by commas.');
    const unique = [...new Set(values)];
    if (grid.length * unique.length > sweepLimit) throw new EidovelError('Keep the grid to ' + sweepLimit + ' runs or fewer.');
    grid = grid.flatMap(point => unique.map(v => ({ ...point, [id]: v })));
    used.add(id);
  }
  return grid;
}

export function experimentWorkspace(source: WorkspaceState, point: SweepPoint) {
  const state = structuredClone(source);
  const missing = new Set(Object.keys(point));
  walk(state, ({ id }, block) => {
    if (!Object.hasOwn(point, id)) return;
    if (!Number.isFinite(point[id])) throw new EidovelError('Enter a finite number for each setting.');
    block.fields = { ...block.fields, NUM: point[id] };
    missing.delete(id);
  });
  if (missing.size) throw new EidovelError('This setting changed. Choose a setting from the current program.');
  for (const plan of readNetworks(state)) {
    if (plan.locked) continue;
    const problem = checkNetwork(plan).problems[0];
    if (problem) throw new EidovelError(problem.message, { hint: problem.hint });
  }
  return state;
}

export interface Experiment {
  id: string;
  title: string;
  time: number;
  elapsed: number;
  modelName: string;
  state: WorkspaceState;
  report: Report;
  inspection: ReturnType<typeof inspectModel>;
  matrix?: number[][];
  checkpoint: string;
  splitSeed?: number;
  settings: Record<string, number>;
}

/** Only the observer borrows training batches. No native weights, optimizer
 * slots or sample tensors survive the run in the stored comparison. */
export function measureRun(title: string, state: WorkspaceState, publish: (result: Experiment) => void,
    settings: Record<string, number> = {}, splitSeed?: number) {
  const samples = new WeakMap<Model, Extract<InspectionEvent, { kind: 'epoch' }>>();
  const timing = new WeakMap<Model, { start: number; end: number }>();
  const time = Date.now();
  function inspect(model: Model, event: InspectionEvent) {
    if (event.kind !== 'epoch') return;
    const now = performance.now();
    timing.set(model, { start: timing.get(model)?.start ?? now, end: now });
    samples.set(model, event);
  }
  function capture(model: Model, checkpoint: string, modelName = 'model') {
    const report = model.history, sample = samples.get(model), clock = timing.get(model);
    if (!report?.losses.length || !clock) return;
    const inspection = inspectModel(model);
    const output = inspection.layers[model.graph?.outputs[0] ?? inspection.layers.length - 1]?.output;
    const loss = model.compile?.headLosses?.[0] ?? model.compile?.loss;
    let matrix: number[][] | undefined;
    if (sample && output?.length === 1 && output[0] <= 32 && (loss === 'crossentropy' || loss === 'bce')) {
      // Bounded diagnostic on the same first input rows for every run. This
      // is deliberately labelled separately from held-out validation metrics.
      try {
        const rows = asArray(sample.inputs).map(t => sliceRows(t, 0, 16));
        const classes = sliceRows(asArray(sample.targets)[0], 0, 16);
        matrix = confusionMatrix(model, rows, classes);
      } catch { /* Optional chart for supported classifiers only. */ }
    }
    publish({
      id: crypto.randomUUID(), title, time, elapsed: clock.end - clock.start, modelName,
      state, report: structuredClone(report), inspection, matrix, checkpoint, splitSeed, settings,
    });
  }
  return { inspect, capture };
}

export interface SweepOptions {
  title: string; state: WorkspaceState; splitSeed: number; settings: Record<string, number>;
  files: readonly ProgramFile[]; signal: AbortSignal;
  progress: (text: string) => void; publish: (experiment: Experiment) => void;
}

/** Execute copies sequentially in the same backend as Studio. Writes remain
 * private to one candidate. A cancelled or failed program publishes no run. */
export async function runCandidate(opts: SweepOptions) {
  const { signal, title, state, splitSeed } = opts;
  if (signal.aborted) return;
  const local = new Map(opts.files.map(f => [f.name, f]));
  const measurement = measureRun(title, state, opts.publish, opts.settings, splitSeed);
  let error: EidovelError | undefined;
  const interactive = async () => { throw new EidovelError('This program needs interactive input. Run it in Studio instead.'); };
  const runner = new WorkspaceRunner(state, {
    onInspect: measurement.inspect, onProgress: opts.progress, splitSeed, onInput: interactive, onImages: interactive,
    onReadFile: async request => {
      const file = local.get(request.name);
      if (!file || !acceptsFile(request, file.name)) throw new EidovelError('Use a named file available in Files before starting a sweep.');
      return file;
    },
    onWriteFile: file => { local.set(file.name, file); },
    onError: e => { error = e; },
  }, { isStopped: () => signal.aborted, waitIfPaused: async () => {} });
  try {
    await runner.run();
    if (signal.aborted) return;
    if (error) throw error;
    if (!runner.models.size) throw new EidovelError('Connect a Train block to collect an experiment.');
    const names = new Map([...runner.context.globals].flatMap(([name, v]) => isModel(v) ? [[v, name] as const] : []));
    for (const model of runner.models) {
      if (signal.aborted) return;
      const text = await serializeModel(model);
      if (!signal.aborted) measurement.capture(model, text, names.get(model));
    }
  } finally { runner.dispose(); }
}
