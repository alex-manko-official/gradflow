/**
 * Gradflow interpreter: runs a Blockly workspace AST without generating JS.
 *
 * It is a generator-based tree walker so the UI can pause, single-step and stop:
 *   - every statement yields before it executes (a "step point"),
 *   - reporters are evaluated synchronously (no yields inside expressions),
 *   - `train` is async and yields while awaiting TensorFlow.js.
 */
import {
  GradflowError,
  StopSignal,
  describeValue,
  formatShape,
  formatPercent,
  isDataset,
  isLayerSpec,
  isModel,
  isPrediction,
  isReport,
  isSplit,
  isTensor,
  shortType,
  toStringValue,
  toBoolean,
  toNumber,
  type Dataset,
  type Model,
  type Report,
  type ShapeInfo,
  type Tensor,
  type Value,
} from './ir';
import {
  addNoise,
  createIntTensor,
  createTensor,
  fromNested,
  normalise2D,
  numCols,
  numRows,
  row2D,
  shapeText,
  sliceRows,
  toNested,
} from './tensor';
import {
  BUILTIN_DATASETS,
  loadDataset,
  seededRandom,
  shuffleDataset,
  splitDataset,
} from './datasets';
import {
  addLayer,
  classNamesOf,
  compileModel,
  confusionMatrix,
  denseLayer,
  dropoutLayer,
  evaluateAccuracy,
  evaluateLoss,
  featuresTensor,
  flattenLayer,
  labelsTensor,
  newModel,
  probabilities,
  reshapeLayer,
  trainModel,
} from './engine';

/* ------------------------------------------------------------------ */
/* Blockly AST types (the subset we read)                              */
/* ------------------------------------------------------------------ */

export interface AstBlock {
  type: string;
  id: string;
  fields?: Record<string, unknown>;
  inputs?: Record<string, AstBlock | AstShadow | AstBlock[] | null>;
  next?: { block: AstBlock } | null;
  extraState?: Record<string, unknown>;
}

export interface AstShadow {
  shadow: true;
  type: string;
  id?: string;
  fields?: Record<string, unknown>;
  inputs?: Record<string, AstBlock | AstShadow | null>;
}

/** Serialised workspace state (Blockly.serialization.workspaces.save output). */
export interface WorkspaceState {
  blocks?: {
    languageVersion?: number;
    blocks?: AstBlock[];
  };
  variables?: { name: string; id: string }[];
}

/* ------------------------------------------------------------------ */
/* Events emitted to the UI                                            */
/* ------------------------------------------------------------------ */

export interface ChartSpec {
  kind: 'loss' | 'probabilities' | 'confusion' | 'accuracy' | 'bars' | 'scatter';
  title: string;
  /** Loss history, per epoch. */
  series?: number[];
  seriesAcc?: number[];
  epochs?: number;
  /** Class probabilities for the bar chart: one row per sample. */
  probs?: number[][];
  classNames?: string[];
  /** Optional true classes for sample rows. */
  trueLabels?: number[];
  /** Confusion matrix rows. */
  matrix?: number[][];
  /** Single accuracy value for a meter. */
  value?: number;
  /** Generic labelled bars (e.g. shape report). */
  bars?: { label: string; value: number }[];
  /** Scatter points (for dataset preview). */
  points?: { x: number; y: number; label?: number }[];
  featureNames?: string[];
}

export interface InterpreterEvents {
  /** Called right before a statement executes (for block highlighting). */
  onStep?: (blockId: string | undefined) => void;
  /** Console output from `show` / `print`. */
  onPrint?: (text: string, blockId?: string) => void;
  /** Visual output for the right-hand panel. */
  onVisual?: (chart: ChartSpec) => void;
  /** A reporter value was evaluated — used for live shape badges. */
  onValue?: (blockId: string, value: Value) => void;
  /** Called once when the run starts. */
  onStart?: () => void;
  /** Called once when the run finishes (no error). */
  onFinish?: () => void;
  /** Called on an error with the offending block id. */
  onError?: (err: GradflowError) => void;
  /** Called when training updates an epoch (progress text). */
  onProgress?: (text: string) => void;
}

export type PauseControl = {
  /** Resolves when the user allows running again. */
  waitIfPaused: () => Promise<void>;
  /**
   * Gate used between training epochs. Defaults to `waitIfPaused`; hosts can
   * override it so step mode steps over a whole `train` block instead of
   * pausing on every epoch.
   */
  waitBetweenEpochs?: () => Promise<void>;
  /** True once Stop was requested. */
  isStopped: () => boolean;
};

export interface RunContext {
  globals: Map<string, Value>;
  events: InterpreterEvents;
  control: PauseControl;
  blockState: Map<string, unknown>;
  /** The most recent training report (the `last report` block). */
  lastReport?: Report;
}

export class WorkspaceRunner {
  private readonly topBlocks: AstBlock[];
  private readonly events: InterpreterEvents;
  private readonly control: PauseControl;
  private ctx: RunContext;
  private aborted = false;
  private running = false;
  /** Blockly serialises variable fields as variable IDs; map them back to names. */
  private readonly varNames: Map<string, string>;

  constructor(state: WorkspaceState, events: InterpreterEvents, control: PauseControl) {
    this.topBlocks = state.blocks?.blocks ?? [];
    this.events = events;
    this.control = control;
    this.varNames = new Map((state.variables ?? []).map((v) => [v.id, v.name]));
    this.ctx = { globals: new Map(), events, control, blockState: new Map() };
  }

  /** Variable field may be a plain name or a Blockly variable ID object. */
  private varName(raw: unknown, fallback = 'x'): string {
    if (raw && typeof raw === 'object' && 'id' in (raw as object)) {
      const vid = String((raw as { id: unknown }).id);
      return this.varNames.get(vid) ?? vid;
    }
    const s = String(raw ?? fallback);
    return this.varNames.get(s) ?? s;
  }

  get context(): RunContext {
    return this.ctx;
  }

  /** Find the first hat block (`gradflow_when_clicked`) and run its body. */
  async run(): Promise<void> {
    this.running = true;
    this.aborted = false;
    this.events.onStart?.();
    try {
      const hat = this.topBlocks.find((b) => b.type === 'gradflow_when_clicked');
      if (!hat) {
        throw new GradflowError('No "when ▶ clicked" block found', {
          hint: 'Drag the amber "when ▶ clicked" block from Events to the top of the workspace.',
        });
      }
      const body = hat.next?.block;
      if (!body) {
        throw new GradflowError('The "when ▶ clicked" block has nothing attached under it', {
          hint: 'Connect your blocks right below it.',
          blockId: hat.id,
        });
      }
      const gen = this.execChain(body) as Generator<{ blockId: string } | Promise<unknown>, void, unknown>;
      let resumeValue: unknown = undefined;
      let resumeError: unknown = undefined;
      /** True while resuming the same statement after an awaited promise. */
      let resuming = false;
      while (true) {
        // Pause / single-step gate: hit once per statement, not between the
        // awaited promise of a statement and the rest of that same statement.
        if (!resuming) {
          await this.control.waitIfPaused();
          if (this.control.isStopped()) throw new StopSignal();
        } else if (this.control.isStopped()) {
          throw new StopSignal();
        }
        resuming = false;
        let r: IteratorResult<{ blockId: string } | Promise<unknown>, void>;
        if (resumeError !== undefined) {
          const err = resumeError;
          resumeError = undefined;
          r = gen.throw(err as Error);
        } else {
          r = gen.next(resumeValue as void);
          resumeValue = undefined;
        }
        if (r.done) break;
        const value = r.value;
        if (value instanceof Promise) {
          resuming = true;
          try {
            resumeValue = await value;
          } catch (err) {
            resumeError = err;
          }
        } else if (value && typeof value === 'object' && 'blockId' in value) {
          this.events.onStep?.((value as { blockId: string }).blockId);
        }
      }
      this.events.onFinish?.();
    } catch (err) {
      if (err instanceof StopSignal) {
        // silent stop
      } else if (err instanceof GradflowError) {
        this.events.onError?.(err);
      } else {
        const ge = new GradflowError(String((err as Error)?.message ?? err));
        this.events.onError?.(ge);
      }
    } finally {
      this.running = false;
    }
  }

  get isRunning(): boolean {
    return this.running;
  }

  /* ---------------------------------------------------------------- */
  /* Statements                                                         */
  /* ---------------------------------------------------------------- */

  /** Generator: executes a chain of connected statement blocks. */
  private *execChain(first: AstBlock | undefined | null): Generator<{ blockId: string } | Promise<unknown>, void, unknown> {
    if (!first) return;
    let block: AstBlock | undefined = first;
    while (block) {
      yield { blockId: block.id };
      yield* this.execStatement(block);
      block = block.next?.block ?? undefined;
    }
  }

  /** Executes the statement `block` (a generator because `train` awaits). */
  private *execStatement(block: AstBlock): Generator<{ blockId: string } | Promise<unknown>, Value, unknown> {
    const id = block.id;
    const fail = (msg: string, hint?: string): never => {
      throw new GradflowError(msg, { blockId: id, hint });
    };
    const input = (name: string, fallback?: Value): Value => this.evalInput(block, name, fallback);
    const needBlock = (name: string): AstBlock => {
      const b = block.inputs?.[name];
      const child = pickBlock(b);
      if (!child) fail(`This block is missing its "${humanizeInput(name)}" input`);
      return child!;
    };

    switch (block.type) {
      case 'gradflow_show':
      case 'gradflow_print': {
        const v = input('VALUE');
        this.ctx.events.onPrint?.(describeValue(v), id);
        return undefined;
      }
      case 'gradflow_set': {
        const name = this.varName(block.fields?.['NAME'], 'x');
        const value = input('VALUE');
        this.ctx.globals.set(name, value);
        return undefined;
      }
      case 'gradflow_change': {
        const name = this.varName(block.fields?.['NAME'], 'x');
        const delta = toNumber(input('VALUE', 1), id, 'the change amount');
        const current = this.ctx.globals.get(name) ?? 0;
        this.ctx.globals.set(name, toNumber(current, id, `variable "${name}"`) + delta);
        return undefined;
      }
      case 'gradflow_wait': {
        const secs = Math.max(0, toNumber(input('SECONDS', 0), id, 'seconds'));
        this.ctx.events.onProgress?.(`waiting ${secs}s…`);
        // Pause-aware sleep: check stop/pause every 50 ms.
        const end = Date.now() + secs * 1000;
        const sleeper = async (): Promise<void> => {
          while (Date.now() < end) {
            if (this.control.isStopped()) throw new StopSignal();
            await this.control.waitIfPaused();
            await sleep(50);
          }
        };
        yield sleeper();
        return undefined;
      }
      case 'gradflow_if': {
        const cond = toBoolean(input('COND'));
        const branch = cond ? block.inputs?.['DO'] : block.inputs?.['ELSE'];
        const child = pickBlock(branch);
        if (child) yield* this.execChain(child);
        return undefined;
      }
      case 'gradflow_repeat': {
        const times = Math.max(0, Math.trunc(toNumber(input('TIMES', 1), id, 'repeat count')));
        const body = pickBlock(block.inputs?.['DO']);
        for (let i = 0; i < times; i++) {
          if (!body) break;
          yield* this.execChain(body);
        }
        return undefined;
      }
      case 'gradflow_stop': {
        throw new StopSignal();
      }
      case 'gradflow_add_layer': {
        const model = input('MODEL');
        const layer = input('LAYER');
        if (!isModel(model)) {
          return fail(`"add layer" needs a model in the first slot, got ${shortType(model)}`, 'Use "new model" (violet).');
        }
        addLayer(model, layer);
        return model;
      }
      case 'gradflow_compile': {
        const model = input('MODEL');
        if (!isModel(model)) {
          return fail(`"compile" needs a model in the first slot, got ${shortType(model)}`);
        }
        const optimizer = String(block.fields?.['OPTIMIZER'] ?? 'adam');
        const lr = input('LR', 0.01);
        const loss = String(block.fields?.['LOSS'] ?? 'crossentropy');
        const classesHint = model.classNames?.length ?? 2;
        const compiled = compileModel(model, optimizer, lr, loss, classesHint);
        this.ctx.events.onProgress?.(
          `compiled: ${optimizer.toUpperCase()} · ${loss === 'mse' ? 'MSE' : 'cross-entropy'} · lr ${formatNumberSafe(toNumber(lr, id))}`,
        );
        return compiled;
      }
      case 'gradflow_train': {
        const model = input('MODEL');
        if (!isModel(model)) {
          return fail(`"train" needs a model in the first slot, got ${shortType(model)}`);
        }
        const inputs = input('X');
        const labels = input('Y');
        if (!isTensor(inputs)) {
          return fail(`"train" needs an inputs tensor, got ${shortType(inputs)}`, 'Use "features of dataset" (blue).');
        }
        if (!isTensor(labels)) {
          return fail(`"train" needs a labels tensor, got ${shortType(labels)}`, 'Use "labels of dataset" (blue).');
        }
        const epochs = toNumber(input('EPOCHS', 10), id, 'epochs');
        const batch = toNumber(input('BATCH', 16), id, 'batch size');
        const m: Model = model;
        const classNames = inputs.classNames?.slice() ?? labels.classNames?.slice() ?? m.classNames?.slice();
        if (classNames && classNames.length >= 2 && m.compile?.loss === 'crossentropy') {
          m.classNames = classNames;
        }
        const report = yield* this.runTraining(m, inputs, labels, epochs, batch, id);
        this.ctx.lastReport = report;
        this.ctx.events.onProgress?.(
          `trained ${report.epochs} epochs · loss ${report.losses[report.losses.length - 1]?.toFixed(4) ?? '—'}`,
        );
        return report;
      }
      case 'gradflow_plot': {
        const v = input('REPORT', this.ctx.lastReport);
        if (!isReport(v)) {
          fail(`"plot" expects a training report, got ${shortType(v)}`, 'Train a model first, then plot.');
        }
        this.emitReport(v as Report);
        return undefined;
      }
      case 'gradflow_show_probs': {
        const model = input('MODEL');
        if (!isModel(model)) fail(`"show probabilities" needs a model, got ${shortType(model)}`, 'Connect a model (violet).');
        const x = input('X');
        if (!isTensor(x)) fail(`"show probabilities" needs a tensor of inputs, got ${shortType(x)}`, 'Use "features of dataset" or the test part of a split.');
        const probs = probabilities(model as Model, x as Tensor, id);
        const sample = sampleRows(probs, 12);
        this.emitChart({
          kind: 'probabilities',
          title: `class probabilities · ${sample.length} of ${probs.length} samples`,
          probs: sample,
          classNames: classNamesOf(model as Model, probs[0]?.length),
        });
        return undefined;
      }
      case 'gradflow_clear_visuals': {
        this.events.onVisual?.({ kind: 'bars', title: 'visuals cleared' });
        return undefined;
      }
      default:
        fail(`I don't know how to run the block "${block.type}" yet.`, 'Remove it or replace it with a supported block.');
    }
  }

  /** Async training loop exposed as a generator step. */
  private *runTraining(
    model: Model,
    x: Tensor,
    y: Tensor,
    epochs: number,
    batch: number,
    blockId: string,
  ): Generator<Promise<unknown>, Report, unknown> {
    const classes = model.classNames;
    const label = modelLabel(model, x);
    const history: number[] = [];
    const historyAcc: number[] = [];
    const chartUpdateEvery = Math.max(1, Math.floor(epochs / 40));

    const pending = trainModel(model, x, y, {
      epochs,
      batchSize: batch,
      blockId,
      classes,
      label,
      shouldContinue: async () => {
        if (this.control.isStopped()) return false;
        if (this.control.waitBetweenEpochs) await this.control.waitBetweenEpochs();
        else await this.control.waitIfPaused();
        return !this.control.isStopped();
      },
      onEpoch: (epoch, loss, acc) => {
        history.push(loss);
        historyAcc.push(acc);
        if (epoch === 1 || epoch % chartUpdateEvery === 0 || epoch === epochs) {
          this.emitChart({
            kind: 'loss',
            title: label,
            series: history.slice(),
            seriesAcc: historyAcc.slice(),
            epochs,
            classNames: classes,
          });
        }
        this.events.onProgress?.(
          `epoch ${epoch}/${epochs} · loss ${loss.toFixed(4)}${Number.isFinite(acc) ? ` · acc ${(acc * 100).toFixed(1)}%` : ''}`,
        );
      },
    });

    const final = (yield pending) as Report;
    if (final.epochs > 0 && history.length > 0) {
      this.emitReport(final);
    }
    // Training stops gracefully at epoch boundaries; if the user pressed Stop,
    // end the whole program here instead of continuing to the next blocks.
    if (this.control.isStopped()) throw new StopSignal();
    return final;
  }

  private emitReport(report: Report): void {
    this.emitChart({
      kind: 'loss',
      title: report.label,
      series: report.losses.slice(),
      seriesAcc: report.accs.slice(),
      epochs: report.epochs,
      classNames: report.classes,
    });
    const lastLoss = report.losses[report.losses.length - 1];
    const lastAcc = report.accs[report.accs.length - 1];
    this.ctx.events.onPrint?.(
      `trained ${report.epochs} epochs · final loss ${Number.isFinite(lastLoss) ? lastLoss.toFixed(4) : '—'}` +
        (Number.isFinite(lastAcc) ? ` · accuracy ${(lastAcc * 100).toFixed(1)}%` : ''),
    );
  }

  private emitChart(chart: ChartSpec): void {
    this.ctx.events.onVisual?.(chart);
  }

  /* ---------------------------------------------------------------- */
  /* Reporters (synchronous, pure)                                      */
  /* ---------------------------------------------------------------- */

  evalInput(block: AstBlock, name: string, fallback?: Value): Value {
    const child = pickBlock(block.inputs?.[name]);
    if (!child) {
      if (fallback !== undefined) return fallback;
      throw new GradflowError(`Block "${block.type}" is missing its ${humanizeInput(name)} input`, {
        blockId: block.id,
      });
    }
    const value = this.evalReporter(child);
    this.ctx.events.onValue?.(child.id, value);
    return value;
  }

  evalReporter(block: AstBlock | AstShadow): Value {
    const r = this.evalBlock(block as AstBlock);
    return r;
  }

  evalBlock(block: AstBlock): Value {
    const id = block.id;
    const fail = (msg: string, hint?: string): never => {
      throw new GradflowError(msg, { blockId: id, hint });
    };
    const input = (name: string, fallback?: Value): Value => this.evalInput(block, name, fallback);
    const field = (name: string, fallback = ''): string => {
      if (name === 'NAME' || name === 'VAR') return this.varName(block.fields?.[name], fallback);
      return String(block.fields?.[name] ?? fallback);
    };

    switch (block.type) {
      /* --- literals --- */
      case 'math_number':
        return Number(field('NUM', '0')) || 0;
      case 'text':
        return field('TEXT', '');
      case 'logic_boolean':
        return field('BOOL') === 'TRUE';
      case 'math_whole_number':
      case 'math_integer':
        return Number(field('NUM', '0')) || 0;

      /* --- variables --- */
      case 'variables_get': {
        const name = field('VAR');
        if (this.ctx.globals.has(name)) return this.ctx.globals.get(name);
        return 0;
      }
      case 'variables_set': {
        const value = input('VALUE');
        this.ctx.globals.set(field('VAR'), value);
        return value;
      }
      case 'math_change': {
        const name = field('VAR');
        const delta = toNumber(input('DELTA', 1), id);
        const next = toNumber(this.ctx.globals.get(name) ?? 0, id, `variable "${name}"`) + delta;
        this.ctx.globals.set(name, next);
        return next;
      }

      /* --- operators --- */
      case 'math_arithmetic': {
        const a = toNumber(input('A', 0), id, 'the first operand');
        const b = toNumber(input('B', 0), id, 'the second operand');
        switch (field('OP')) {
          case 'ADD':
            return a + b;
          case 'MINUS':
            return a - b;
          case 'MULTIPLY':
            return a * b;
          case 'DIVIDE':
            if (b === 0) fail('Division by zero');
            return a / b;
          case 'POWER':
            return a ** b;
          default:
            return a + b;
        }
      }
      case 'math_modulo': {
        const a = toNumber(input('DIVIDEND', 0), id);
        const b = toNumber(input('DIVISOR', 1), id);
        if (b === 0) fail('Modulo by zero');
        return a % b;
      }
      case 'math_single': {
        const n = toNumber(input('NUM', 0), id);
        switch (field('OP')) {
          case 'ABS':
            return Math.abs(n);
          case 'NEG':
            return -n;
          case 'ROOT':
            return Math.sqrt(n);
          case 'ROUND':
            return Math.round(n);
          case 'ROUNDUP':
            return Math.ceil(n);
          case 'ROUNDDOWN':
            return Math.floor(n);
          case 'TRUE':
            return 1;
          case 'FALSE':
            return 0;
          case 'LN':
            return Math.log(n);
          case 'LOG10':
            return Math.log10(n);
          case 'EXP':
            return Math.exp(n);
          case 'POW10':
            return 10 ** n;
          default:
            return n;
        }
      }
      case 'math_round': {
        const n = toNumber(input('NUM', 0), id);
        switch (field('OP')) {
          case 'ROUNDUP':
            return Math.ceil(n);
          case 'ROUNDDOWN':
            return Math.floor(n);
          default:
            return Math.round(n);
        }
      }
      case 'math_trig': {
        const n = toNumber(input('NUM', 0), id);
        switch (field('OP')) {
          case 'SIN':
            return Math.sin(n);
          case 'COS':
            return Math.cos(n);
          case 'TAN':
            return Math.tan(n);
          case 'ASIN':
            return Math.asin(n);
          case 'ACOS':
            return Math.acos(n);
          case 'ATAN':
            return Math.atan(n);
          default:
            return n;
        }
      }
      case 'math_number_property': {
        const n = toNumber(input('NUMBER_TO_CHECK', 0), id);
        const prop = field('PROPERTY');
        switch (prop) {
          case 'EVEN':
            return n % 2 === 0;
          case 'ODD':
            return Math.abs(n % 2) === 1;
          case 'PRIME':
            return isPrime(n);
          case 'WHOLE':
            return Number.isInteger(n);
          case 'POSITIVE':
            return n > 0;
          case 'NEGATIVE':
            return n < 0;
          case 'DIVISIBLE_BY': {
            const d = toNumber(input('DIVISOR', 1), id);
            return d !== 0 && n % d === 0;
          }
          default:
            return false;
        }
      }
      case 'math_random_int': {
        const a = Math.trunc(toNumber(input('FROM', 0), id));
        const b = Math.trunc(toNumber(input('TO', 1), id));
        const lo = Math.min(a, b);
        const hi = Math.max(a, b);
        return lo + Math.floor(Math.random() * (hi - lo + 1));
      }
      case 'math_constrain': {
        const v = toNumber(input('VALUE', 0), id);
        const lo = toNumber(input('LOW', 0), id);
        const hi = toNumber(input('HIGH', 1), id);
        return Math.min(hi, Math.max(lo, v));
      }
      case 'logic_compare': {
        const a = input('A');
        const b = input('B');
        switch (field('OP')) {
          case 'EQ':
            return looseEqual(a, b);
          case 'NEQ':
            return !looseEqual(a, b);
          case 'LT':
            return toNumber(a, id) < toNumber(b, id);
          case 'LTE':
            return toNumber(a, id) <= toNumber(b, id);
          case 'GT':
            return toNumber(a, id) > toNumber(b, id);
          case 'GTE':
            return toNumber(a, id) >= toNumber(b, id);
          default:
            return false;
        }
      }
      case 'logic_operation': {
        const op = field('OP');
        if (op === 'AND') {
          const a = toBoolean(input('A'));
          return a ? toBoolean(input('B')) : false;
        }
        const a = toBoolean(input('A'));
        return a ? true : toBoolean(input('B'));
      }
      case 'logic_negate':
        return !toBoolean(input('BOOL'));
      case 'logic_ternary':
        return toBoolean(input('IF')) ? input('THEN') : input('ELSE');
      case 'text_join': {
        const count = itemCount(block) ?? 2;
        const parts: string[] = [];
        for (let i = 0; i < count; i++) parts.push(toStringValue(input(`ADD${i}`, '')));
        return parts.join('');
      }
      case 'text_length':
        return toStringValue(input('VALUE', '')).length;
      case 'text_isEmpty':
        return toStringValue(input('VALUE', '')).length === 0;
      case 'text_changeCase': {
        const s = toStringValue(input('TEXT', ''));
        switch (field('CASE')) {
          case 'UPPERCASE':
            return s.toUpperCase();
          case 'LOWERCASE':
            return s.toLowerCase();
          case 'TITLECASE':
            return s.replace(/\w\S*/g, (t) => t.charAt(0).toUpperCase() + t.slice(1).toLowerCase());
          default:
            return s;
        }
      }
      case 'text_trim':
        return toStringValue(input('TEXT', '')).trim();
      case 'text_charAt': {
        const s = toStringValue(input('VALUE', ''));
        const pos = field('WHERE') === 'FROM_END'
          ? s.length - 1 - Math.trunc(toNumber(input('AT', 0), id))
          : field('WHERE') === 'LAST'
            ? s.length - 1
            : field('WHERE') === 'RANDOM'
              ? Math.floor(Math.random() * s.length)
              : Math.trunc(toNumber(input('AT', 0), id));
        return s.charAt(pos) ?? '';
      }
      case 'text_indexOf': {
        const s = toStringValue(input('VALUE', ''));
        const find = toStringValue(input('FIND', ''));
        const i = s.indexOf(find);
        if (i < 0) return 0;
        return field('END') === 'LAST' || field('END') === 'FROM_END' ? i + 1 : i;
      }
      case 'text_getSubstring': {
        const s = toStringValue(input('STRING', ''));
        const from = Math.trunc(toNumber(input('FROM', 0), id));
        const to = Math.trunc(toNumber(input('TO', 0), id));
        return s.slice(from, to);
      }

      /* --- gradient / data blocks --- */
      case 'gradflow_dataset': {
        const name = field('DATASET', 'Iris');
        const ds = loadDataset(name);
        this.ctx.events.onVisual?.(datasetPreview(ds));
        return ds;
      }
      case 'gradflow_shuffle': {
        const ds = input('DATASET');
        if (!isDataset(ds)) fail(`shuffle needs a dataset, got ${shortType(ds)}`, 'Use "dataset …" (blue).');
        return shuffleDataset(ds as Dataset);
      }
      case 'gradflow_split': {
        const ds = input('DATASET');
        if (!isDataset(ds)) fail(`split needs a dataset, got ${shortType(ds)}`, 'Use "dataset …" (blue).');
        const pct = toNumber(input('PERCENT', 20), id, 'test percent');
        if (!(pct > 0 && pct < 100)) {
          fail(`Test percent must be between 1 and 99, got ${pct}`, 'Try 20%.');
        }
        const { train, test } = splitDataset(ds as Dataset, pct / 100);
        this.events.onVisual?.({
          kind: 'bars',
          title: `split · train vs test`,
          bars: [
            { label: 'train', value: train.features.length },
            { label: 'test', value: test.features.length },
          ],
        });
        return { kind: 'split', train, test };
      }
      case 'gradflow_split_part': {
        const split = input('SPLIT');
        if (!isSplit(split)) fail(`split part needs a split (from "split …"), got ${shortType(split)}`);
        return field('PART') === 'test' ? (split as { test: Dataset }).test : (split as { train: Dataset }).train;
      }
      case 'gradflow_features': {
        const ds = input('DATASET');
        if (!isDataset(ds)) fail(`"features" needs a dataset, got ${shortType(ds)}`, 'Use "dataset …" or the train/test part of a split.');
        return featuresTensor(ds as Dataset);
      }
      case 'gradflow_labels': {
        const ds = input('DATASET');
        if (!isDataset(ds)) fail(`"labels" needs a dataset, got ${shortType(ds)}`);
        return labelsTensor(ds as Dataset);
      }
      case 'gradflow_classes': {
        const ds = input('DATASET');
        if (!isDataset(ds)) return fail(`"classes of" needs a dataset, got ${shortType(ds)}`);
        return ds.classes.slice();
      }
      case 'gradflow_ds_info': {
        const ds = input('DATASET');
        if (!isDataset(ds)) return fail(`"rows" needs a dataset, got ${shortType(ds)}`);
        return field('INFO') === 'features'
          ? ds.featureNames.slice()
          : field('INFO') === 'classes'
            ? ds.classes.length
            : ds.features.length;
      }
      case 'gradflow_normalise': {
        const t = input('TENSOR');
        if (!isTensor(t)) fail(`"normalise" needs a tensor [rows, features], got ${shortType(t)}`, 'Use "features of dataset".');
        return normalise2D(t as Tensor, id);
      }
      case 'gradflow_slice': {
        const t = input('TENSOR');
        if (!isTensor(t)) fail(`"slice rows" needs a tensor, got ${shortType(t)}`);
        const from = toNumber(input('FROM', 0), id);
        const to = toNumber(input('TO', 1), id);
        return sliceRows(t as Tensor, from, to, id);
      }
      case 'gradflow_noise': {
        const t = input('TENSOR');
        if (!isTensor(t)) fail(`"add noise" needs a tensor, got ${shortType(t)}`);
        const amount = toNumber(input('AMOUNT', 0.1), id);
        return addNoise(t as Tensor, Math.max(0, amount));
      }
      case 'gradflow_tensor': {
        const list = input('LIST');
        return fromNested(list, 'float32', id);
      }
      case 'lists_create_with': {
        const count = itemCount(block) ?? 0;
        const items: Value[] = [];
        for (let i = 0; i < count; i++) items.push(input(`ADD${i}`, 0));
        return items;
      }
      case 'gradflow_list_matrix': {
        const count = (block.extraState as { rows_?: number } | undefined)?.rows_ ?? 3;
        const rows: number[][] = [];
        for (let r = 0; r < count; r++) {
          const rowVal = input(`ROW${r}`, []);
          if (Array.isArray(rowVal)) rows.push(rowVal.map((x) => toNumber(x as Value, id)));
        }
        return rows;
      }
      case 'gradflow_shape': {
        const v = input('VALUE');
        return { kind: 'shape', text: shapeText(v) || '—' };
      }
      case 'gradflow_tensor_rows': {
        const v = input('TENSOR');
        if (!isTensor(v)) return fail(`"rows" needs a tensor, got ${shortType(v)}`);
        return v.shape[0] ?? 0;
      }
      case 'gradflow_tensor_cols': {
        const v = input('TENSOR');
        if (!isTensor(v)) fail(`"cols" needs a tensor, got ${shortType(v)}`);
        return numCols(v as Tensor);
      }
      case 'gradflow_list_item': {
        const idx = Math.trunc(toNumber(input('INDEX', 1), id));
        const list = input('LIST');
        if (isTensor(list)) {
          const nested = toNested(list) as unknown[];
          if (idx < 1 || idx > nested.length) fail(`Row ${idx} is out of range (tensor has ${nested.length} rows)`);
          const row = nested[idx - 1];
          if (Array.isArray(row)) return row;
          return [row] as unknown[];
        }
        if (!Array.isArray(list)) fail(`"item" needs a list or tensor, got ${shortType(list)}`);
        const arr = list as unknown[];
        if (idx < 1 || idx > arr.length) fail(`Item ${idx} is out of range (list has ${arr.length} items)`);
        return arr[idx - 1] as Value;
      }
      case 'gradflow_list_length': {
        const list = input('LIST');
        if (isTensor(list)) return list.shape[0] ?? 0;
        if (!Array.isArray(list)) fail(`"length" needs a list or tensor, got ${shortType(list)}`);
        return (list as unknown[]).length;
      }

      /* --- model blocks --- */
      case 'gradflow_new_model':
        return newModel();
      case 'gradflow_dense':
        return denseLayer(input('UNITS', 8), field('ACTIVATION', 'relu'));
      case 'gradflow_dropout':
        return dropoutLayer(input('RATE', 0.2));
      case 'gradflow_flatten':
        return flattenLayer();
      case 'gradflow_reshape': {
        const v = input('SHAPE');
        const dims = Array.isArray(v) ? v.map((d) => toNumber(d as Value, id)) : String(v).split(/[,×x\s]+/).filter(Boolean).map(Number);
        return reshapeLayer(dims);
      }
      case 'gradflow_model_info': {
        const m = input('MODEL');
        if (!isModel(m)) return fail(`"layers" needs a model, got ${shortType(m)}`);
        return m.layers.length;
      }

      /* --- evaluation blocks --- */
      case 'gradflow_accuracy': {
        const model = input('MODEL');
        const x = input('X');
        const y = input('Y');
        if (!isModel(model)) fail(`"accuracy" needs a model, got ${shortType(model)}`);
        if (!isTensor(x)) fail(`"accuracy" needs inputs (tensor), got ${shortType(x)}`);
        if (!isTensor(y)) fail(`"accuracy" needs labels (tensor), got ${shortType(y)}`);
        const acc = evaluateAccuracy(model as Model, x as Tensor, y as Tensor, id);
        this.emitChart({
          kind: 'accuracy',
          title: 'accuracy',
          value: acc,
        });
        this.events.onPrint?.(`accuracy ${formatPercent(acc)}`, id);
        return acc;
      }
      case 'gradflow_loss': {
        const model = input('MODEL');
        const x = input('X');
        const y = input('Y');
        if (!isModel(model)) fail(`"loss" needs a model, got ${shortType(model)}`);
        if (!isTensor(x) || !isTensor(y)) fail(`"loss" needs inputs and labels tensors`);
        return evaluateLoss(model as Model, x as Tensor, y as Tensor, id);
      }
      case 'gradflow_confusion': {
        const model = input('MODEL');
        const x = input('X');
        const y = input('Y');
        if (!isModel(model)) return fail(`"confusion" needs a model, got ${shortType(model)}`);
        if (!isTensor(x) || !isTensor(y)) return fail(`"confusion" needs inputs and labels tensors`);
        const k = model.classNames?.length ?? y.classNames?.length ?? 2;
        const matrix = confusionMatrix(model, x, y, k, id);
        const names = classNamesOf(model, k);
        this.emitChart({ kind: 'confusion', title: 'confusion matrix', matrix, classNames: names });
        return matrix;
      }
      case 'gradflow_predict': {
        const model = input('MODEL');
        const x = input('X');
        if (!isModel(model)) fail(`"predict" needs a model, got ${shortType(model)}`);
        if (!isTensor(x)) fail(`"predict" needs inputs (tensor), got ${shortType(x)}`);
        const probs = probabilities(model as Model, x as Tensor, id);
        const names = classNamesOf(model as Model, probs[0]?.length);
        const shown = sampleRows(probs, 10);
        this.emitChart({
          kind: 'probabilities',
          title: `prediction · ${names[argmax(shown[0] ?? [])] ?? ''}`,
          probs: shown,
          classNames: names,
        });
        return {
          kind: 'prediction',
          probs: shown,
          index: argmax(shown[0] ?? []),
          classNames: names,
        } satisfies import('./ir').Prediction;
      }

      /* --- report blocks --- */
      case 'gradflow_last_report': {
        if (!this.ctx.lastReport) {
          fail('No training report yet', 'Run a "train" block before this one.');
        }
        return this.ctx.lastReport as Report;
      }
      case 'gradflow_final_loss': {
        const r = input('REPORT', this.ctx.lastReport);
        if (!isReport(r)) fail(`"final loss" needs a training report, got ${shortType(r)}`, 'Train a model first.');
        const losses = (r as Report).losses;
        return losses[losses.length - 1] ?? NaN;
      }
      case 'gradflow_final_acc': {
        const r = input('REPORT', this.ctx.lastReport);
        if (!isReport(r)) fail(`"final accuracy" needs a training report, got ${shortType(r)}`, 'Train a model first.');
        const accs = (r as Report).accs;
        return accs[accs.length - 1] ?? NaN;
      }
      case 'gradflow_losses': {
        const r = input('REPORT', this.ctx.lastReport);
        if (!isReport(r)) fail(`"losses" needs a training report, got ${shortType(r)}`, 'Train a model first.');
        return (r as Report).losses.slice();
      }
      case 'gradflow_epochs': {
        const r = input('REPORT', this.ctx.lastReport);
        if (!isReport(r)) fail(`"epochs" needs a training report, got ${shortType(r)}`, 'Train a model first.');
        return (r as Report).epochs;
      }
      default:
        fail(`I don't know the block "${block.type}" yet.`, 'This block is not supported in this version.');
    }
  }
}

/* ------------------------------------------------------------------ */
/* Helpers                                                             */
/* ------------------------------------------------------------------ */

export function pickBlock(v: unknown): AstBlock | null {
  if (!v) return null;
  if (Array.isArray(v)) return (v[0] as AstBlock | undefined) ?? null;
  if (typeof v === 'object') {
    const o = v as { block?: AstBlock; shadow?: AstShadow };
    if (o.block) return o.block;
    if (o.shadow) return o.shadow as unknown as AstBlock;
  }
  return null;
}

function humanizeInput(name: string): string {
  const map: Record<string, string> = {
    VALUE: 'value',
    LIST: 'list',
    TENSOR: 'tensor',
    DATASET: 'dataset',
    SPLIT: 'split',
    MODEL: 'model',
    LAYER: 'layer',
    X: 'inputs',
    Y: 'labels',
    EPOCHS: 'epochs',
    BATCH: 'batch size',
    REPORT: 'report',
    UNITS: 'units',
    RATE: 'rate',
    PERCENT: 'percent',
    COND: 'condition',
    TIMES: 'times',
    SECONDS: 'seconds',
    NUM: 'number',
    TEXT: 'text',
    A: 'first value',
    B: 'second value',
    DELTA: 'amount',
    INDEX: 'position',
    LR: 'learning rate',
  };
  return map[name] ?? name.toLowerCase();
}

/** Blockly mutators store their mutable item count as `extraState.itemCount`. */
function itemCount(block: AstBlock): number | undefined {
  const es = block.extraState as { itemCount?: number; itemCount_?: number; rows_?: number } | undefined;
  const fromExtra = es?.itemCount ?? es?.itemCount_ ?? es?.rows_;
  if (typeof fromExtra === 'number') return fromExtra;
  const byInputs = countInputs(block, /^ADD(\d+)$/);
  return byInputs;
}

function countInputs(block: AstBlock, re: RegExp): number | undefined {
  const keys = Object.keys(block.inputs ?? {});
  let max = -1;
  for (const k of keys) {
    const m = k.match(re);
    if (m) max = Math.max(max, Number(m[1]));
  }
  return max >= 0 ? max + 1 : undefined;
}

function looseEqual(a: Value, b: Value): boolean {
  if (isTensor(a) || isTensor(b) || isDataset(a) || isDataset(b) || isModel(a) || isModel(b)) {
    return a === b;
  }
  if (typeof a === 'number' || typeof b === 'number') {
    const na = Number(a);
    const nb = Number(b);
    if (!Number.isNaN(na) && !Number.isNaN(nb) && a !== '' && b !== '' && a !== null && b !== null && a !== undefined && b !== undefined) {
      // Avoid coercing booleans to numbers ("true == 1" stays false).
      if (typeof a === 'boolean' || typeof b === 'boolean') return a === b;
      return na === nb;
    }
  }
  return a === b;
}

function isPrime(n: number): boolean {
  if (!Number.isInteger(n) || n < 2) return false;
  for (let i = 2; i * i <= n; i++) if (n % i === 0) return false;
  return true;
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function argmax(values: number[]): number {
  let best = 0;
  for (let i = 1; i < values.length; i++) if (values[i] > values[best]) best = i;
  return best;
}

function formatNumberSafe(n: number): string {
  return Number.isInteger(n) ? String(n) : n.toFixed(4);
}

/** Downsample rows for the probability chart so it stays readable. */
function sampleRows(probs: number[][], maxRows: number): number[][] {
  if (probs.length <= maxRows) return probs;
  const step = probs.length / maxRows;
  const out: number[][] = [];
  for (let i = 0; i < maxRows; i++) out.push(probs[Math.floor(i * step)]);
  return out;
}

function modelLabel(model: Model, x: Tensor): string {
  const arch = model.layers
    .map((l) => (l.type === 'dense' ? `Dense(${l.units}${l.activation !== 'relu' ? ', ' + l.activation : ''})` : l.type))
    .join(' → ');
  const ds = x.classNames ? `${x.classNames.length}-class` : '';
  return [ds, arch].filter(Boolean).join(' · ');
}

/** Preview of a dataset: class balance bars + first rows (for the visuals panel). */
export function datasetPreview(ds: Dataset): ChartSpec {
  const counts = new Map<number, number>();
  ds.labels.forEach((l) => counts.set(l, (counts.get(l) ?? 0) + 1));
  return {
    kind: 'bars',
    title: `${ds.name} · ${ds.features.length} rows × ${ds.featureNames.length} features`,
    bars: ds.classes.map((c, i) => ({ label: c, value: counts.get(i) ?? 0 })),
  };
}

/** Find the active hat block in a saved workspace state (for tests / export). */
export function findStartBlock(state: WorkspaceState): AstBlock | undefined {
  return (state.blocks?.blocks ?? []).find((b) => b.type === 'gradflow_when_clicked');
}

export { BUILTIN_DATASETS };

