/**
 * Eidovel interpreter: runs a Blockly workspace AST without generating JS.
 *
 * It is a generator-based tree walker so the UI can pause, single-step and stop:
 *   - every statement yields before it executes (a "step point"),
 *   - expressions can call functions, which can step, train or wait for input,
 *   - `train` is async and yields while awaiting TensorFlow.js.
 */
import { calculateSize } from './dimensions';
import {
  EidovelError,
  layerName,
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
import { arity, asDictionary, asList, evaluateLanguage, mutateCollection } from './language';
import {
  addLayer,
  classNamesOf,
  compileModel,
  confusionMatrix,
  denseLayer,
  disposeModel,
  dropoutLayer,
  evaluateAccuracy,
  evaluateLoss,
  featuresTensor,
  flattenLayer,
  labelsTensor,
  newModel,
  probabilities,
  regressionValues,
  reshapeLayer,
  trainModel,
} from './engine';
import { INPUT_TYPES, type InputRequest, type InputType } from './input';
import { compileNetwork, isNetworkBlock, newNetworkValue, isRegression } from './network';
import { evalTensorOp, isTensorOp } from './tensorOps';
import { asTable } from './tableData';
import { isTable } from './ir';
import { competitionReport, competitionValue, compactFit, type FitHost } from './competition';
import type { ScoreName } from './validation';
import { studySettings } from './studyBlocks';
import { runStudy, type StudyReport } from './study';
import { evalDataOp, isDataOp } from './dataOps';
import { evalTableBlock, isTableBlock } from './table';
import { graphValue, batches, asArray, type Batches } from './graph';
import { layerData } from './nativeNetwork';
import { configureTraining, trainingValue } from './training';
import { autoValue } from './auto';
import { isWorkshopBlock, workshopValue } from './workshop';
import { isAdvancedBlock, advancedValue } from './advancedLayers';
import { isManualStatement, isManualReporter, manualValue } from './manual';
import { evalImageBlock, isImageBlock, imageLoader, type ImageLoader, type ImageHost } from './images';
import { architectureChart, isVisualBlock, VisualCommands, type ChartExtra } from './visuals';
import { ComponentFrame, componentDefinitions } from './components';
import { moduleDefinitions, ModuleRuntime } from './modules';
import { hasStructuredOutput, predictHeads } from './engine';
import { checkFileName, dataFormat, readProgramFile, writeProgramFile, type FileHost } from './files';

/* ------------------------------------------------------------------ */
/* Blockly AST types (the subset we read)                              */
/* ------------------------------------------------------------------ */

export interface AstBlock {
  type: string;
  id: string;
  fields?: Record<string, unknown>;
  inputs?: Record<string, { block?: AstBlock; shadow?: AstShadow } | AstBlock | AstShadow | AstBlock[] | null>;
  next?: { block: AstBlock } | null;
  extraState?: Record<string, unknown>;
}

export interface AstShadow {
  shadow?: true;
  type: string;
  id?: string;
  fields?: Record<string, unknown>;
  inputs?: AstBlock['inputs'];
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

export interface ChartSpec extends ChartExtra {
  kind: 'loss' | 'probabilities' | 'confusion' | 'accuracy' | 'bars' | 'scatter' | 'line' | 'histogram' | 'heatmap' | 'image' | 'matrix' | 'architecture';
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

export interface InterpreterEvents extends FileHost, ImageHost {
  /** Reuse dataset partitions in a parameter sweep. Never reseed global Math.random. */
  splitSeed?: number;
  /** The host owns the prompt and cancels an outstanding request on Stop. */
  onInput?: (request: InputRequest) => Promise<Value>;
  onClear?: () => void;
  /** Current frame overlaid on globals. Changes are visible at statement boundaries. */
  onVariables?: (variables: ReadonlyMap<string, Value>) => void;
  onStop?: () => void;
  /** Called right before a statement executes (for block highlighting). */
  onStep?: (blockId: string | undefined) => void;
  /** Console output from `show` / `print`. */
  onPrint?: (text: string, blockId?: string) => void;
  /** Visual output for the right-hand panel. */
  onVisual?: (chart: ChartSpec) => void;
  /** Synchronous observer. The native model is borrowed for this callback only. */
  onInspect?: (model:Model, event:InspectionEvent) => void;
  /** A reporter value was evaluated — used for live shape badges. */
  onValue?: (blockId: string, value: Value) => void;
  /** Called once when the run starts. */
  onStart?: () => void;
  /** Called once when the run finishes (no error). */
  onFinish?: () => void;
  /** Called on an error with the offending block id. */
  onError?: (err: EidovelError) => void;
  /** Called when training updates an epoch (progress text). */
  onProgress?: (text: string) => void;
  onStudy?: (report: StudyReport) => void;
  fitCompetition?: FitHost;
}

export type InspectionEvent =
  | { kind: 'epoch'; epoch:number; end:number; inputs:Batches; targets:Batches }
  | { kind: 'backward'; inputs:Batches; targets:Batches }
  | { kind: 'step' };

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

type Execution<T> = Generator<{ blockId: string } | Promise<unknown>, T, unknown>;

class FunctionReturn {
  constructor(readonly value: Value) {}
}

class LoopControl {
  constructor(readonly action: 'break' | 'continue', readonly id: string) {}
}

export class WorkspaceRunner {
  private readonly visuals = new VisualCommands();
  private readonly topBlocks: AstBlock[];
  private readonly events: InterpreterEvents;
  private readonly control: PauseControl;
  private ctx: RunContext;
  private readonly functions = new Map<string, AstBlock>();
  private components = new Map<string, AstBlock>();
  private modules?: ModuleRuntime;
  private readonly componentFrames: ComponentFrame[] = [];
  private readonly frames: Map<string, Value>[] = [];
  private failedFrame?: Map<string, Value>;
  // A function may train a local model and return a scalar. Track models by
  // identity so the browser also releases those no longer present in globals.
  private readonly trainedModels = new Set<Model>();

  dispose(): void {
    for (const model of this.trainedModels) disposeModel(model);
    this.trainedModels.clear();
  }
  private running = false;
  /** Blockly serialises variable fields as variable IDs; map them back to names. */
  private readonly varNames: Map<string, string>;

  private readonly splitRandom: () => number;

  constructor(state: WorkspaceState, events: InterpreterEvents, control: PauseControl) {
    this.splitRandom = events.splitSeed === undefined ? Math.random : seededRandom(events.splitSeed);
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

  /** Trained models can outlive a function call. Snapshot them before disposal. */
  get models(): ReadonlySet<Model> {
    return this.trainedModels;
  }

  /** Assignments inside a function stay local. Reads can also see globals. */
  private get scope(): Map<string, Value> {
    return this.frames.at(-1) ?? this.ctx.globals;
  }

  private readVariable(name: string): Value {
    if (this.scope.has(name)) return this.scope.get(name);
    return this.ctx.globals.has(name) ? this.ctx.globals.get(name) : 0;
  }

  private publishVariables(scope = this.scope): void {
    if (!this.events.onVariables) return;
    const snapshot = new Map(this.ctx.globals);
    if (scope !== this.ctx.globals) for (const [k, v] of scope) snapshot.set(k, v);
    this.events.onVariables(snapshot);
  }

  /** Find the first hat block (`eidovel_when_clicked`) and run its body. */
  async run(): Promise<void> {
    this.running = true;
    this.functions.clear();
    this.componentFrames.length = 0;
    this.frames.length = 0;
    this.events.onStart?.();
    try {
      const hat = this.topBlocks.find((b) => b.type === 'eidovel_when_clicked');
      if (!hat) {
        throw new EidovelError('No "when ▶ clicked" block found', {
          hint: 'Drag the amber "when ▶ clicked" block from Events to the top of the workspace.',
        });
      }
      const body = hat.next?.block;
      if (!body) {
        throw new EidovelError('The "when ▶ clicked" block has nothing attached under it', {
          hint: 'Connect your blocks right below it.',
          blockId: hat.id,
        });
      }
      this.components = componentDefinitions(this.topBlocks);
      this.modules = new ModuleRuntime(moduleDefinitions(this.topBlocks));
      for (const def of this.topBlocks.filter((b) => b.type === 'eidovel_define')) {
        const name = String(def.fields?.NAME ?? '').trim();
        if (!name) throw new EidovelError('Give your function a name.', { blockId: def.id });
        if (this.functions.has(name)) {
          throw new EidovelError(`Two functions are named "${name}". Rename one of them.`, { blockId: def.id });
        }
        this.functions.set(name, def);
      }
      const gen = this.execChain(body);
      let lastPaint = Date.now();
      let resumeValue: unknown = undefined;
      let resumeError: unknown = undefined;
      /** True while resuming the same statement after an awaited promise. */
      let resuming = false;
      while (true) {
        // Pause / single-step gate: hit once per statement, not between the
        // awaited promise of a statement and the rest of that same statement.
        if (!resuming) {
          // A chain of resolved promises starves browser input/paint forever.
          if (Date.now() - lastPaint >= 12) {
            await sleep(0);
            lastPaint = Date.now();
          }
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
          this.publishVariables();
          this.events.onStep?.(value.blockId);
        }
      }
      this.publishVariables();
      this.events.onFinish?.();
    } catch (err) {
      this.publishVariables(this.failedFrame);
      if (err instanceof StopSignal) {
        this.events.onStop?.();
      } else if (err instanceof LoopControl) {
        this.events.onError?.(new EidovelError(`Use "${err.action}" inside a loop.`, { blockId: err.id }));
      } else if (err instanceof EidovelError) {
        this.events.onError?.(err);
      } else {
        const ge = new EidovelError(String((err as Error)?.message ?? err));
        this.events.onError?.(ge);
      }
    } finally {
      this.frames.length = 0;
      this.failedFrame = undefined;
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
  private *execChain(first: AstBlock | undefined | null): Execution<void> {
    if (!first) return;
    let block: AstBlock | undefined = first;
    while (block) {
      yield { blockId: block.id };
      yield* this.execStatement(block);
      block = block.next?.block ?? undefined;
    }
  }

  /** Resolve children once, in socket order, for synchronous library functions. */
  private *collectInputs(block: AstBlock): Execution<(name: string, fallback?: Value) => Value> {
    const values = new Map<string, Value>();
    for (const name of Object.keys(block.inputs ?? {})) {
      if (pickBlock(block.inputs?.[name])) values.set(name, yield* this.readInput(block, name));
    }
    return (name, fallback) => {
      if (values.has(name)) return values.get(name);
      if (fallback !== undefined) return fallback;
      throw new EidovelError(`Missing ${humanizeInput(name)} input.`, { blockId: block.id });
    };
  }

  private *call(block: AstBlock): Execution<Value> {
    const name = String(block.fields?.NAME ?? '').trim();
    const def = this.functions.get(name);
    if (!def) {
      throw new EidovelError(`Function "${name}" is not defined.`, { blockId: block.id, hint: 'Add a define block with the same name.' });
    }
    if (this.frames.length >= 100) {
      throw new EidovelError(`Too many nested calls to "${name}". Check your stopping condition.`, { blockId: block.id });
    }
    const argc = arity(def);
    if (arity(block) !== argc) {
      throw new EidovelError(`"${name}" expects ${argc} arguments, got ${arity(block)}.`, { blockId: block.id });
    }
    // Arguments are evaluated in the calling frame, before binding any parameter.
    const locals = new Map<string, Value>();
    for (let i = 0; i < argc; i++) {
      const key = this.varName(def.fields?.[`ARG${i}`], `arg${i + 1}`);
      if (locals.has(key)) throw new EidovelError(`Duplicate parameter "${key}" in "${name}".`, { blockId: def.id });
      locals.set(key, yield* this.readInput(block, `ARG${i}`));
    }
    this.frames.push(locals);
    try {
      yield* this.execChain(pickBlock(def.inputs?.DO));
      return null;
    } catch (signal) {
      if (signal instanceof FunctionReturn) return signal.value;
      // The stack unwinds before run() reports an error. Preserve the innermost
      // arguments and local values for the Variables inspector.
      this.failedFrame ??= locals;
      if (signal instanceof LoopControl) {
        throw new EidovelError(`Use "${signal.action}" inside a loop in this function.`, { blockId: signal.id });
      }
      throw signal;
    } finally {
      this.frames.pop();
    }
  }

  /** Only the innermost loop consumes break / continue. */
  private *iteration(body: AstBlock): Execution<boolean> {
    try {
      yield* this.execChain(body);
      return true;
    } catch (signal) {
      if (signal instanceof LoopControl) return signal.action === 'continue';
      throw signal;
    }
  }

  private *execStatement(block: AstBlock): Execution<Value> {
    const id = block.id;
    const fail = (msg: string, hint?: string): never => {
      throw new EidovelError(msg, { blockId: id, hint });
    };
    const input = (name: string, fallback?: Value) => this.readInput(block, name, fallback);
    const needBlock = (name: string): AstBlock => {
      const b = block.inputs?.[name];
      const child = pickBlock(b);
      if (!child) fail(`This block is missing its "${humanizeInput(name)}" input`);
      return child!;
    };

    if (isManualStatement(block.type)) {
      const params = yield* this.collectInputs(block);
      const result = manualValue(block, params, model => this.trainedModels.add(model));
      if (this.events.onInspect) {
        const model = params('MODEL');
        if (isModel(model)) {
          if (block.type === 'eidovel_backward') this.events.onInspect(model,
            {kind:'backward', inputs:batches(params('X')), targets:batches(params('Y'))});
          else if (['eidovel_optimizer_step','eidovel_formula_step','eidovel_set_parameter'].includes(block.type))
            this.events.onInspect(model, {kind:'step'});
        }
      }
      return result;
    }
    if (block.type.startsWith('eidovel_fit_')) {
      configureTraining(block, yield* this.collectInputs(block));
      return undefined;
    }
    if (isVisualBlock(block.type)) {
      this.visuals.execute(block, yield* this.collectInputs(block), chart => this.emitChart(chart));
      return undefined;
    }
    switch (block.type) {
      case 'eidovel_ml_evaluate': {
        const model=yield* input('MODEL');
        try {
          const report=competitionReport(model,block.fields?.METRIC as ScoreName);
          this.events.onStudy?.(report);
          this.events.onPrint?.(report.scored+' of '+report.rows+' rows validated · '+report.features+' features · '+report.settings.split,id);
          if(report.classes.length===2)this.events.onPrint?.('Positive class · '+report.classes[1],id);
          for(const result of report.scores) {
            const title=result.name+' · '+report.settings.metric;
            this.events.onPrint?.(title+' '+result.score.toFixed(5)+' · folds '+result.folds.map(x=>x.toFixed(4)).join(' / '),id);
            this.emitChart({kind:'bars',title,bars:result.folds.map((value,i)=>({label:'Fold '+(i+1),value}))});
          }
          return undefined;
        }catch(e){throw new EidovelError((e as Error).message,{blockId:id});}
      }
      case 'eidovel_cross_validate': {
        const train=asTable(yield* input('TRAIN'),id), test=asTable(yield* input('TEST'),id);
        const sample=yield* input('SAMPLE',null);
        const pred=this.varName(block.fields?.PRED,'predictions'), oof=this.varName(block.fields?.OOF,'validation');
        if (pred===oof) return fail('Choose different variables for predictions and validation.');
        let last=0;
        const tick=async()=>{
          if (Date.now()-last>=16) { await sleep(0);last=Date.now(); }
          if (this.control.isStopped()) throw new StopSignal();
          if (this.control.waitBetweenEpochs) await this.control.waitBetweenEpochs();
          else await this.control.waitIfPaused();
          if (this.control.isStopped()) throw new StopSignal();
        };
        try {
          const s=studySettings(block);
          const result=(yield runStudy(train,test,s,sample===null ? undefined : asTable(sample,id),this.events.onProgress,tick)) as Awaited<ReturnType<typeof runStudy>>;
          if (this.control.isStopped()) throw new StopSignal();
          this.scope.set(pred,result.predictions);
          this.scope.set(oof,result.validation);
          const { report } = result;
          this.events.onStudy?.(report);
          this.events.onPrint?.(report.scored+' of '+report.rows+' rows validated · '+report.features+' features · '+s.split,id);
          if (s.output==='Probability') this.events.onPrint?.('Positive class · '+report.classes[1],id);
          for (const score of report.scores) {
            this.events.onPrint?.(score.name+' · '+s.metric+' '+score.score.toFixed(5)+' · folds '+score.folds.map(x=>x.toFixed(4)).join(' / '),id);
            this.emitChart({kind:'bars',title:score.name+' · '+s.metric,bars:score.folds.map((value,i)=>({label:'Fold '+(i+1),value}))});
          }
          this.events.onPrint?.('Checked '+result.predictions.rows.length+' predictions · '+result.predictions.columns.join(', '),id);
          return undefined;
        } catch(e) {
          if (e instanceof StopSignal) throw e;
          throw new EidovelError((e as Error).message,{blockId:id});
        }
      }
      case 'eidovel_read_file':
      case 'eidovel_load_model':
      case 'eidovel_load_weights': {
        const name = checkFileName(yield* input('FILE', ''), id);
        const rawFormat = block.fields?.FORMAT ?? 'auto';
        const kind = block.type === 'eidovel_load_model' ? 'model'
          : block.type === 'eidovel_load_weights' ? 'weights'
          : rawFormat === 'auto' ? 'auto' : dataFormat(rawFormat, id);
        const target = kind === 'weights' ? yield* input('MODEL') : undefined;
        if (kind === 'weights' && (!isModel(target) || !target.compile)) {
          return fail('Load weights into a compiled model.', 'Build and compile the same architecture first.');
        }
        this.publishVariables();
        const loaded = (yield readProgramFile(this.events, { name, kind, blockId: id },
          m => this.trainedModels.add(m), () => this.control.isStopped(), isModel(target) ? target : undefined,
        )) as Value;
        if (kind !== 'weights') {
          this.scope.set(this.varName(block.fields?.NAME, kind === 'model' ? 'model' : 'data'), loaded);
          if (isModel(loaded) && loaded.history) {
            this.ctx.lastReport = loaded.history;
            this.events.onPrint?.(`Loaded epoch ${loaded.trainedEpoch} · Resume for more epochs`, id);
            } else if (isModel(loaded) && loaded.warmStart) {
              this.events.onPrint?.('Loaded transferred weights · Resume to begin training from these parameters', id);
          }
        }
        return loaded;
      }
      case 'eidovel_write_file':
      case 'eidovel_save_model':
      case 'eidovel_save_weights': {
        const kind = block.type === 'eidovel_save_model' ? 'model'
          : block.type === 'eidovel_save_weights' ? 'weights' : dataFormat(block.fields?.FORMAT ?? 'csv', id);
        const value = yield* input(kind === 'model' || kind === 'weights' ? 'MODEL' : 'VALUE');
        const filename = checkFileName(yield* input('FILE'), id);
        const saved = yield writeProgramFile(this.events, filename, value, kind, id, () => this.control.isStopped());
        this.events.onPrint?.(`Saved ${saved} · Files → Download`, id);
        return undefined;
      }
      case 'eidovel_clear_terminal':
        this.events.onClear?.();
        return undefined;
      case 'eidovel_ask': {
        const prompt = toStringValue(yield* input('PROMPT', 'Enter a value'));
        const type = String(block.fields?.TYPE ?? 'text') as InputType;
        if (!INPUT_TYPES.includes(type)) return fail('Unknown input type.');
        if (!this.events.onInput) return fail('Open the Terminal to answer this question.');
        this.publishVariables();
        const answer = (yield this.events.onInput({ prompt, type, blockId: id })) as Value;
        if (this.control.isStopped()) throw new StopSignal();
        this.scope.set(this.varName(block.fields?.NAME, 'answer'), answer);
        return undefined;
      }
      case 'eidovel_show':
      case 'eidovel_print': {
        const v = yield* input('VALUE');
        this.ctx.events.onPrint?.(describeValue(v), id);
        return undefined;
      }
      case 'eidovel_set': {
        const name = this.varName(block.fields?.['NAME'], 'x');
        const value = yield* input('VALUE');
        this.scope.set(name, value);
        return undefined;
      }
      case 'eidovel_change': {
        const name = this.varName(block.fields?.['NAME'], 'x');
        const delta = toNumber((yield* input('VALUE', 1)), id, 'the change amount');
        this.scope.set(name, toNumber(this.readVariable(name), id, `variable "${name}"`) + delta);
        return undefined;
      }
      case 'eidovel_wait': {
        const secs = Math.max(0, toNumber((yield* input('SECONDS', 0)), id, 'seconds'));
        this.ctx.events.onProgress?.(`waiting ${secs}s…`);
        // Pause-aware sleep: check stop/pause every 50 ms.
        const end = Date.now() + secs * 1000;
        const sleeper = async (): Promise<void> => {
          while (Date.now() < end) {
            if (this.control.isStopped()) throw new StopSignal();
            await (this.control.waitBetweenEpochs?.() ?? this.control.waitIfPaused());
            await sleep(50);
          }
        };
        yield sleeper();
        return undefined;
      }
      case 'controls_if': {
        let i = 0;
        do {
          if (toBoolean(yield* input(`IF${i}`))) {
            yield* this.execChain(pickBlock(block.inputs?.[`DO${i}`]));
            return undefined;
          }
          i++;
        } while (block.inputs?.[`IF${i}`]);
        yield* this.execChain(pickBlock(block.inputs?.ELSE));
        return undefined;
      }
      case 'eidovel_if': {
        const cond = toBoolean((yield* input('COND')));
        const branch = cond ? block.inputs?.['DO'] : block.inputs?.['ELSE'];
        const child = pickBlock(branch);
        if (child) yield* this.execChain(child);
        return undefined;
      }
      case 'eidovel_repeat': {
        const times = Math.max(0, Math.trunc(toNumber((yield* input('TIMES', 1)), id, 'repeat count')));
        const body = pickBlock(block.inputs?.['DO']);
        if (body) for (let i = 0; i < times; i++) if (!(yield* this.iteration(body))) break;
        return undefined;
      }
      case 'eidovel_while':
      case 'eidovel_until':
      case 'eidovel_forever': {
        const body = needBlock('DO');
        while (block.type === 'eidovel_forever' || toBoolean(yield* input('COND')) === (block.type === 'eidovel_while')) {
          if (!(yield* this.iteration(body))) break;
        }
        return undefined;
      }
      case 'eidovel_for': {
        const from = toNumber(yield* input('FROM', 1), id);
        const to = toNumber(yield* input('TO', 5), id);
        const step = toNumber(yield* input('STEP', 1), id);
        if (![from, to, step].every(Number.isSafeInteger) || !step) {
          return fail('For requires whole numbers and a nonzero step.');
        }
        const body = needBlock('DO');
        const name = this.varName(block.fields?.VAR, 'i');
        for (let i = from; step > 0 ? i <= to : i >= to; i += step) {
          this.scope.set(name, i);
          if (!(yield* this.iteration(body))) break;
        }
        return undefined;
      }
      case 'eidovel_for_each': {
        const items = asList(yield* input('LIST'), id);
        const body = needBlock('DO');
        for (const item of items.slice()) {
          this.scope.set(this.varName(block.fields?.VAR, 'item'), item);
          if (!(yield* this.iteration(body))) break;
        }
        return undefined;
      }
      case 'eidovel_for_dict': {
        const dictionary = asDictionary(yield* input('DICT'), id);
        const body = needBlock('DO');
        const key = this.varName(block.fields?.KEY, 'key');
        const value = this.varName(block.fields?.VAR, 'value');
        if (key === value) return fail('Choose different variables for the key and value.');
        for (const [k, v] of Array.from(dictionary)) {
          this.scope.set(key, k);
          this.scope.set(value, v);
          if (!(yield* this.iteration(body))) break;
        }
        return undefined;
      }
      case 'eidovel_break':
      case 'eidovel_continue':
        throw new LoopControl(block.type === 'eidovel_break' ? 'break' : 'continue', id);
      case 'eidovel_call_stmt':
        return yield* this.call(block);
      case 'eidovel_return':
        if (!this.frames.length) return fail('Use "return" inside a function definition.');
        throw new FunctionReturn(yield* input('VALUE', null));
      case 'eidovel_dict_set':
      case 'eidovel_dict_remove':
      case 'eidovel_list_append':
      case 'eidovel_list_insert':
      case 'eidovel_list_remove':
      case 'eidovel_list_replace':
      case 'eidovel_list_sort':
      case 'eidovel_list_reverse': {
        mutateCollection(block, yield* this.collectInputs(block));
        return undefined;
      }
      case 'eidovel_stop': {
        throw new StopSignal();
      }
      case 'eidovel_add_layer': {
        const model = yield* input('MODEL');
        const layer = yield* input('LAYER');
        if (!isModel(model)) {
          return fail(`"add layer" needs a model in the first slot, got ${shortType(model)}`, 'Use "new model" (violet).');
        }
        addLayer(model, layer, pickBlock(block.inputs?.LAYER)?.id ?? id);
        return model;
      }
      case 'eidovel_compile_network': {
        const model = compileNetwork(block, yield* this.collectInputs(block));
        this.emitChart(architectureChart(model, id));
        this.events.onProgress?.(`compiled · ${model.compile!.optimizer} · ${model.compile!.loss} · lr ${model.compile!.lr}`);
        return model;
      }
      case 'eidovel_compile': {
        const model = yield* input('MODEL');
        if (!isModel(model)) {
          return fail(`"compile" needs a model in the first slot, got ${shortType(model)}`);
        }
        const optimizer = String(block.fields?.['OPTIMIZER'] ?? 'adam');
        const lr = yield* input('LR', 0.01);
        const loss = String(block.fields?.['LOSS'] ?? 'crossentropy');
        const classesHint = model.classNames?.length ?? 2;
        const compiled = compileModel(model, optimizer, lr, loss, classesHint);
        this.ctx.events.onProgress?.(
          `compiled: ${optimizer.toUpperCase()} · ${loss === 'mse' ? 'MSE' : 'cross-entropy'} · lr ${formatNumberSafe(toNumber(lr, id))}`,
        );
        return compiled;
      }
      case 'eidovel_train_loader': {
        const model = yield* input('MODEL');
        if (!isModel(model)) return fail('Connect a compiled image classifier.');
        const loader = imageLoader(yield* input('LOADER'),id);
        const epochs = toNumber(yield* input('EPOCHS',10),id,'epochs');
        const resume = block.fields?.MODE === 'resume';
        // A stable, unaugmented sample is used for model initialization and the inspector.
        const first = (yield loader.read('train',0,0,true)) as Awaited<ReturnType<ImageLoader['read']>>;
        if (!resume) model.classNames=loader.classes.slice();
        const report = yield* this.runTraining(model,first.images,first.labels,epochs,loader.batchSize,id,resume,loader);
        this.ctx.lastReport = report;
        return report;
      }
      case 'eidovel_resume':
      case 'eidovel_train': {
        const resume = block.type === 'eidovel_resume';
        const model = yield* input('MODEL');
        if (!isModel(model)) {
          return fail(`"train" needs a model in the first slot, got ${shortType(model)}`);
        }
        const inputs = batches(yield* input('X'), id);
        const labels = batches(yield* input('Y'), id);
        const epochs = toNumber((yield* input('EPOCHS', 10)), id, 'epochs');
        const batch = toNumber((yield* input('BATCH', 16)), id, 'batch size');
        const m: Model = model;
        const classNames = asArray(labels)[0].classNames?.slice() ?? asArray(inputs)[0].classNames?.slice() ?? m.classNames?.slice();
        if (!resume && classNames && classNames.length >= 2 && !isRegression(m)) {
          m.classNames = classNames;
        }
        const report = yield* this.runTraining(m, inputs, labels, epochs, batch, id, resume);
        this.ctx.lastReport = report;
        this.ctx.events.onProgress?.(
          `trained ${report.epochs} epochs · loss ${report.losses[report.losses.length - 1]?.toFixed(4) ?? '—'}`,
        );
        return report;
      }
      case 'eidovel_plot': {
        const v = yield* input('REPORT', this.ctx.lastReport);
        if (!isReport(v)) {
          fail(`"plot" expects a training report, got ${shortType(v)}`, 'Train a model first, then plot.');
        }
        this.emitReport(v as Report);
        return undefined;
      }
      case 'eidovel_show_probs': {
        const model = yield* input('MODEL');
        if (!isModel(model)) fail(`"show probabilities" needs a model, got ${shortType(model)}`, 'Connect a model (violet).');
        const x = batches(yield* input('X'), id);
        const probs = probabilities(model as Model, x, id);
        const sample = sampleRows(probs, 12);
        this.emitChart({
          kind: 'probabilities',
          title: `class probabilities · ${sample.length} of ${probs.length} samples`,
          probs: sample,
          classNames: classNamesOf(model as Model, probs[0]?.length),
        });
        return undefined;
      }
      case 'eidovel_clear_visuals': {
        this.visuals.reset();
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
    x: Batches,
    y: Batches,
    epochs: number,
    batch: number,
    blockId: string,
    resume = false,
    imageLoader?: ImageLoader,
  ): Generator<Promise<unknown>, Report, unknown> {
    const classes = model.classNames;
    const label = modelLabel(model, asArray(x)[0]);
    const start = resume ? model.trainedEpoch ?? 0 : 0;
    const prior = resume ? model.history : undefined;
    const end = start + Math.trunc(epochs);
    const validationSeries = prior?.validationLosses?.slice(0, start) ?? [];
    const validationAcc = prior?.validationAccs?.slice(0, start) ?? [];
    const learningRates = prior?.learningRates?.slice(0, start) ?? [];
    let checkpoint = '';
    const history = prior?.losses.slice(0, start) ?? [];
    const historyAcc = prior?.accs.slice(0, start) ?? [];
    const chartUpdateEvery = Math.max(1, Math.floor(epochs / 40));
    let lastYield = Date.now();

    this.trainedModels.add(model);
    if(resume && model.native && start>0)
      this.events.onInspect?.(model,{kind:'epoch',epoch:start,end,inputs:x,targets:y});
    const pending = trainModel(model, x, y, {
      imageLoader,
      onBatch: (index,total) => this.events.onProgress?.('image batch ' + index + '/' + total),
      splitSeed: this.events.splitSeed,
      beforeEpochReport:this.events.onInspect ? (network,epoch) =>
        this.events.onInspect!(network,{kind:'epoch',epoch,end,inputs:x,targets:y}) : undefined,
      resume,
      epochs,
      batchSize: batch,
      blockId,
      classes,
      label,
      shouldContinue: async () => {
        // A CPU optimizer can resolve every promise in the same event-loop
        // turn. Let Studio and parameter sweeps paint and handle Stop/Pause.
        if (Date.now() - lastYield >= 16) {
          await sleep(0);
          lastYield = Date.now();
        }
        if (this.control.isStopped()) return false;
        if (this.control.waitBetweenEpochs) await this.control.waitBetweenEpochs();
        else await this.control.waitIfPaused();
        return !this.control.isStopped();
      },
      onCheckpoint: async (name, epoch) => {
        const path = await writeProgramFile(this.events, name, model, 'model', blockId, () => this.control.isStopped());
        checkpoint = 'Saved ' + path + ' · best at epoch ' + epoch + ' · Files → Download';
      },
      onEpoch: (epoch, loss, acc, info) => {
        learningRates.push(info.rate);
        if (Number.isFinite(info.valLoss)) {
          validationSeries.push(info.valLoss);
          validationAcc.push(info.valAcc);
        }
        if (epoch === start + 1) this.publishVariables();
        history.push(loss);
        historyAcc.push(acc);
        if (epoch === start + 1 || epoch % chartUpdateEvery === 0 || epoch === end) {
          this.emitChart({
            kind: 'loss', slot: 'loss:' + blockId, blockId,
            validationSeries: validationSeries.slice(), validationAcc: validationAcc.slice(), learningRates: learningRates.slice(),
            title: label,
            series: history.slice(),
            seriesAcc: historyAcc.slice(),
            epochs: end,
            classNames: classes,
          });
        }
        this.events.onProgress?.(
          `epoch ${epoch}/${end} · loss ${loss.toFixed(4)}${Number.isFinite(acc) ? ` · acc ${(acc * 100).toFixed(1)}%` : ''}`,
        );
      },
    });

    const final = (yield pending) as Report;
    if (final.epochs > 0 && history.length > 0) {
      this.emitChart(architectureChart(model, blockId));
      this.emitReport(final, blockId);
      if (checkpoint) this.events.onPrint?.(checkpoint, blockId);
      if (final.earlyStopped) this.events.onPrint?.('Early stopping · best epoch ' + final.bestEpoch +
        (model.training?.stopping?.restore ? ' · restored best weights' : ''), blockId);
    }
    // Training stops gracefully at epoch boundaries; if the user pressed Stop,
    // end the whole program here instead of continuing to the next blocks.
    if (this.control.isStopped()) throw new StopSignal();
    return final;
  }

  private emitReport(report: Report, blockId?: string): void {
    this.emitChart({
      kind: 'loss', slot: blockId ? 'loss:' + blockId : undefined, blockId,
      validationSeries: report.validationLosses, validationAcc: report.validationAccs, learningRates: report.learningRates,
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
        (report.validationLosses?.length ? ' · validation loss ' + report.validationLosses.at(-1)!.toFixed(4) : '') +
        (Number.isFinite(lastAcc) ? ` · accuracy ${(lastAcc * 100).toFixed(1)}%` : ''),
    );
  }

  private emitChart(chart: ChartSpec): void {
    this.ctx.events.onVisual?.(chart);
  }

  /* ---------------------------------------------------------------- */
  /* Expressions and nested calls                                      */
  /* ---------------------------------------------------------------- */

  evalInput(block: AstBlock, name: string, fallback?: Value): Value {
    return this.immediate(this.readInput(block, name, fallback), block.id);
  }

  /** Keep the original API for inspecting a standalone, synchronous expression. */
  private immediate(expression: Execution<Value>, blockId: string): Value {
    const result = expression.next();
    if (!result.done) {
      expression.return(undefined);
      throw new EidovelError('This expression needs a running program.', { blockId });
    }
    return result.value;
  }

  private *readInput(block: AstBlock, name: string, fallback?: Value): Execution<Value> {
    const child = pickBlock(block.inputs?.[name]);
    if (!child) {
      if (fallback !== undefined) return fallback;
      throw new EidovelError(`Block "${block.type}" is missing its ${humanizeInput(name)} input`, {
        blockId: block.id,
      });
    }
    const value = yield* this.expression(child);
    this.ctx.events.onValue?.(child.id, value);
    return value;
  }

  evalReporter(block: AstBlock | AstShadow): Value {
    const r = this.evalBlock(block as AstBlock);
    return r;
  }

  evalBlock(block: AstBlock): Value {
    return this.immediate(this.expression(block), block.id);
  }

  /** Only local assignments and graph expressions belong in a reusable module. */
  private moduleBody(def: AstBlock): Value {
    const locals = new Map<string, Value>();
    this.frames.push(locals);
    try {
      let count = 0;
      for (let line = pickBlock(def.inputs?.BODY); line; line = line.next?.block ?? null) {
        if (++count > 256) throw new EidovelError('Limit a module to 256 local assignments.', { blockId: def.id });
        if (line.type !== 'eidovel_set' && line.type !== 'variables_set') {
          throw new EidovelError('Use Set variable to name a local connection inside a module.', { blockId: line.id });
        }
        const child = pickBlock(line.inputs?.VALUE);
        if (!child) throw new EidovelError('Connect a value to this local variable.', { blockId: line.id });
        locals.set(this.varName(line.fields?.[line.type === 'eidovel_set' ? 'NAME' : 'VAR']), this.evalBlock(child));
      }
      const result = pickBlock(def.inputs?.RESULT);
      if (!result) throw new EidovelError('Return a graph connection or list of connections.', { blockId: def.id });
      return this.evalBlock(result);
    } finally {
      this.frames.pop();
    }
  }

  private *expression(block: AstBlock): Execution<Value> {
    if (block.type.startsWith('eidovel_module_')) {
      this.modules ??= new ModuleRuntime(moduleDefinitions(this.topBlocks));
      return this.modules.value(block, yield* this.collectInputs(block), def => this.moduleBody(def));
    }
    if (block.type === 'eidovel_component_width') {
      const current = this.componentFrames.at(-1);
      if (!current) throw new EidovelError('Use component width inside a component definition.', { blockId: block.id });
      return current.width;
    }
    if (block.type === 'eidovel_component') {
      const name = String(block.fields?.NAME ?? '').trim();
      if (!this.components.size) this.components = componentDefinitions(this.topBlocks);
      const def = this.components.get(name);
      if (!def) throw new EidovelError(`Component "${name}" is not defined.`, {
        blockId: block.id, hint: 'Create a matching definition in Components or choose another name.',
      });
      if (this.componentFrames.some(f => f.definition === def) || this.componentFrames.length >= 32) {
        throw new EidovelError('Components cannot call themselves or nest more than 32 levels deep.', { blockId: block.id });
      }
      const current = new ComponentFrame(def, block, yield* this.readInput(block, 'WIDTH', Number(def.fields?.DEFAULT_WIDTH ?? 8)));
      this.componentFrames.push(current);
      try {
        for (let i = 0; i < current.count; i++) {
          const child = pickBlock(def.inputs?.['LAYER' + i]);
          const value = yield* this.readInput(def, 'LAYER' + i, null);
          current.append(value, i, child?.id ?? def.id);
        }
        return current.value;
      } finally {
        this.componentFrames.pop();
      }
    }
    if (block.type === 'eidovel_auto_shape' || block.type === 'eidovel_auto_size') {
      return autoValue(block, yield* this.readInput(block, 'DATA'));
    }
    if (block.type === 'eidovel_choose_file') return '';
    if (isManualReporter(block.type)) return manualValue(block, yield* this.collectInputs(block));
    if (isWorkshopBlock(block.type)) return workshopValue(block, yield* this.collectInputs(block));
    if (isAdvancedBlock(block.type)) return advancedValue(block, yield* this.collectInputs(block));
    if (block.type.startsWith('eidovel_graph_')) return graphValue(block, yield* this.collectInputs(block));
    if (isImageBlock(block.type)) {
      const result = evalImageBlock(block, yield* this.collectInputs(block), this.events);
      const value = result instanceof Promise ? (yield result) as Value : result;
      if (isDataset(value)) this.emitChart(datasetPreview(value));
      return value;
    }
    if (['eidovel_three_way','eidovel_mask_numeric','eidovel_mask_targets','eidovel_final_metric','eidovel_metric_history','eidovel_best_epoch'].includes(block.type)) {
      const value = trainingValue(block, yield* this.collectInputs(block), this.ctx.lastReport, this.splitRandom);
      if (isSplit(value) && value.validation) this.emitChart({
        kind: 'bars', title: 'split · train, validation and test', blockId: block.id,
        bars: [
          { label: 'train', value: value.train.features.length },
          { label: 'validation', value: value.validation.features.length },
          { label: 'test', value: value.test.features.length },
        ],
      });
      return value;
    }
    if (isTensorOp(block.type)) return evalTensorOp(block, yield* this.collectInputs(block));
    if(block.type.startsWith('eidovel_ml_')) {
      const inputs=yield* this.collectInputs(block);
      let last=0;
      const tick=async()=>{
        if(Date.now()-last>=16){await sleep(0);last=Date.now();}
        if(this.control.isStopped())throw new StopSignal();
        await (this.control.waitBetweenEpochs?.()??this.control.waitIfPaused());
        if(this.control.isStopped())throw new StopSignal();
      };
      try {
        const result=(yield competitionValue(block,inputs,this.events.fitCompetition??compactFit,tick)) as Value;
        if(this.control.isStopped())throw new StopSignal();
        if(block.type==='eidovel_ml_predict' && isTable(result)){
          const model=inputs('MODEL');
          if(model&&typeof model==='object'&&'kind' in model&&model.kind==='competition'&&model.type==='fitted'&&model.value.spec.task==='Clustering'){
            const counts=Array<number>(model.value.spec.size).fill(0);
            for(const row of result.rows)counts[Number(row[1])]++;
            this.events.onPrint?.('Assigned '+result.rows.length+' rows to '+counts.filter(Boolean).length+' clusters · '+result.columns[1],block.id);
            this.emitChart({kind:'bars',title:'Rows per cluster',blockId:block.id,bars:counts.map((value,i)=>({label:'Cluster '+i,value}))});
          }
        }
        if(block.type==='eidovel_ml_align' && isTable(result))this.events.onPrint?.('Checked '+result.rows.length+' predictions · '+result.columns.join(', '),block.id);
        return result;
      }catch(e){
        if(e instanceof StopSignal)throw e;
        throw new EidovelError((e as Error).message,{blockId:block.id});
      }
    }
    if (isDataOp(block.type)) {
      const values=yield* this.collectInputs(block);
      try { return evalDataOp(block,values); }
      catch(e) { throw new EidovelError((e as Error).message,{blockId:block.id}); }
    }
    if (isTableBlock(block.type)) {
      const value = evalTableBlock(block, yield* this.collectInputs(block));
      if (isDataset(value)) this.emitChart(datasetPreview(value));
      return value;
    }
    if (isNetworkBlock(block.type)) return newNetworkValue(block, yield* this.collectInputs(block));
    const id = block.id;
    const fail = (msg: string, hint?: string): never => {
      throw new EidovelError(msg, { blockId: id, hint });
    };
    const input = (name: string, fallback?: Value) => this.readInput(block, name, fallback);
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
        return this.readVariable(field('VAR'));
      }
      case 'variables_set': {
        const value = yield* input('VALUE');
        this.scope.set(field('VAR'), value);
        return value;
      }
      case 'math_change': {
        const name = field('VAR');
        const delta = toNumber((yield* input('DELTA', 1)), id);
        const next = toNumber(this.readVariable(name), id, `variable "${name}"`) + delta;
        this.scope.set(name, next);
        return next;
      }

      case 'eidovel_call':
        return yield* this.call(block);
      case 'logic_null':
        return null;
      case 'eidovel_type':
      case 'eidovel_is_type':
      case 'eidovel_convert':
      case 'eidovel_dict':
      case 'eidovel_dict_get':
      case 'eidovel_dict_has':
      case 'eidovel_dict_keys':
      case 'eidovel_dict_values':
      case 'eidovel_dict_length':
      case 'eidovel_empty_list':
      case 'eidovel_list_slice':
      case 'eidovel_list_contains':
      case 'eidovel_split_text':
      case 'eidovel_replace_text':
      case 'eidovel_text_slice':
      case 'eidovel_character':
        return evaluateLanguage(block, yield* this.collectInputs(block));

      /* --- operators --- */
      case 'eidovel_dimension': {
        const mode=String(field('MODE')||'value');
        const a=toNumber(yield* input('A',1),id);
        const b=mode==='value'||mode==='round'?1:toNumber(yield* input('B',1),id);
        return calculateSize(mode,a,b,id);
      }
      case 'math_arithmetic': {
        const a = toNumber((yield* input('A', 0)), id, 'the first operand');
        const b = toNumber((yield* input('B', 0)), id, 'the second operand');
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
        const a = toNumber((yield* input('DIVIDEND', 0)), id);
        const b = toNumber((yield* input('DIVISOR', 1)), id);
        if (b === 0) fail('Modulo by zero');
        return a % b;
      }
      case 'math_single': {
        const n = toNumber((yield* input('NUM', 0)), id);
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
        const n = toNumber((yield* input('NUM', 0)), id);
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
        const n = toNumber((yield* input('NUM', 0)), id);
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
        const n = toNumber((yield* input('NUMBER_TO_CHECK', 0)), id);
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
            const d = toNumber((yield* input('DIVISOR', 1)), id);
            return d !== 0 && n % d === 0;
          }
          default:
            return false;
        }
      }
      case 'math_random_int': {
        const a = Math.trunc(toNumber((yield* input('FROM', 0)), id));
        const b = Math.trunc(toNumber((yield* input('TO', 1)), id));
        const lo = Math.min(a, b);
        const hi = Math.max(a, b);
        return lo + Math.floor(Math.random() * (hi - lo + 1));
      }
      case 'math_constrain': {
        const v = toNumber((yield* input('VALUE', 0)), id);
        const lo = toNumber((yield* input('LOW', 0)), id);
        const hi = toNumber((yield* input('HIGH', 1)), id);
        return Math.min(hi, Math.max(lo, v));
      }
      case 'logic_compare': {
        const a = yield* input('A');
        const b = yield* input('B');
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
          const a = toBoolean((yield* input('A')));
          return a ? toBoolean((yield* input('B'))) : false;
        }
        const a = toBoolean((yield* input('A')));
        return a ? true : toBoolean((yield* input('B')));
      }
      case 'logic_negate':
        return !toBoolean((yield* input('BOOL')));
      case 'logic_ternary':
        return toBoolean((yield* input('IF'))) ? (yield* input('THEN')) : (yield* input('ELSE'));
      case 'text_join': {
        const count = itemCount(block) ?? 2;
        const parts: string[] = [];
        for (let i = 0; i < count; i++) parts.push(toStringValue((yield* input(`ADD${i}`, ''))));
        return parts.join('');
      }
      case 'text_length':
        return Array.from(toStringValue(yield* input('VALUE', ''))).length;
      case 'text_isEmpty':
        return toStringValue((yield* input('VALUE', ''))).length === 0;
      case 'text_changeCase': {
        const s = toStringValue((yield* input('TEXT', '')));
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
      case 'text_trim': {
        const text = toStringValue(yield* input('TEXT', ''));
        return field('MODE') === 'LEFT' ? text.trimStart() : field('MODE') === 'RIGHT' ? text.trimEnd() : text.trim();
      }
      case 'text_charAt': {
        const s = toStringValue((yield* input('VALUE', '')));
        const pos = field('WHERE') === 'FROM_END'
          ? s.length - 1 - Math.trunc(toNumber((yield* input('AT', 0)), id))
          : field('WHERE') === 'LAST'
            ? s.length - 1
            : field('WHERE') === 'RANDOM'
              ? Math.floor(Math.random() * s.length)
              : Math.trunc(toNumber((yield* input('AT', 0)), id));
        return s.charAt(pos) ?? '';
      }
      case 'text_indexOf': {
        const s = toStringValue((yield* input('VALUE', '')));
        const find = toStringValue((yield* input('FIND', '')));
        const i = s.indexOf(find);
        if (i < 0) return 0;
        return field('END') === 'LAST' || field('END') === 'FROM_END' ? i + 1 : i;
      }
      case 'text_getSubstring': {
        const s = toStringValue((yield* input('STRING', '')));
        const from = Math.trunc(toNumber((yield* input('FROM', 0)), id));
        const to = Math.trunc(toNumber((yield* input('TO', 0)), id));
        return s.slice(from, to);
      }

      /* --- gradient / data blocks --- */
      case 'eidovel_dataset': {
        const name = field('DATASET', 'Iris');
        const ds = loadDataset(name);
        this.ctx.events.onVisual?.(datasetPreview(ds));
        return ds;
      }
      case 'eidovel_shuffle': {
        const ds = yield* input('DATASET');
        if (!isDataset(ds)) fail(`shuffle needs a dataset, got ${shortType(ds)}`, 'Use "dataset …" (blue).');
        return shuffleDataset(ds as Dataset, this.splitRandom);
      }
      case 'eidovel_split': {
        const ds = yield* input('DATASET');
        if (!isDataset(ds)) fail(`split needs a dataset, got ${shortType(ds)}`, 'Use "dataset …" (blue).');
        const pct = toNumber((yield* input('PERCENT', 20)), id, 'test percent');
        if (!(pct > 0 && pct < 100)) {
          fail(`Test percent must be between 1 and 99, got ${pct}`, 'Try 20%.');
        }
        const { train, test } = splitDataset(ds as Dataset, pct / 100, this.splitRandom, id);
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
      case 'eidovel_split_part': {
        const split = yield* input('SPLIT');
        if (!isSplit(split)) return fail('Connect a split.');
        if (field('PART') === 'validation') return split.validation ?? fail('Use a three-way split for validation data.');
        return field('PART') === 'test' ? split.test : split.train;
      }
      case 'eidovel_features': {
        const ds = yield* input('DATASET');
        if (!isDataset(ds)) fail(`"features" needs a dataset, got ${shortType(ds)}`, 'Use "dataset …" or the train/test part of a split.');
        return featuresTensor(ds as Dataset);
      }
      case 'eidovel_labels': {
        const ds = yield* input('DATASET');
        if (!isDataset(ds)) fail(`"labels" needs a dataset, got ${shortType(ds)}`);
        return labelsTensor(ds as Dataset);
      }
      case 'eidovel_classes': {
        const ds = yield* input('DATASET');
        if (!isDataset(ds)) return fail(`"classes of" needs a dataset, got ${shortType(ds)}`);
        return ds.classes.slice();
      }
      case 'eidovel_ds_info': {
        const ds = yield* input('DATASET');
        if (!isDataset(ds)) return fail(`"rows" needs a dataset, got ${shortType(ds)}`);
        return field('INFO') === 'features'
          ? ds.featureNames.slice()
          : field('INFO') === 'classes'
            ? ds.classes.length
            : ds.features.length;
      }
      case 'eidovel_normalise': {
        const t = yield* input('TENSOR');
        if (!isTensor(t)) fail(`"normalise" needs a tensor [rows, features], got ${shortType(t)}`, 'Use "features of dataset".');
        return normalise2D(t as Tensor, id);
      }
      case 'eidovel_slice': {
        const t = yield* input('TENSOR');
        if (!isTensor(t)) fail(`"slice rows" needs a tensor, got ${shortType(t)}`);
        const from = toNumber((yield* input('FROM', 0)), id);
        const to = toNumber((yield* input('TO', 1)), id);
        return sliceRows(t as Tensor, from, to, id);
      }
      case 'eidovel_noise': {
        const t = yield* input('TENSOR');
        if (!isTensor(t)) fail(`"add noise" needs a tensor, got ${shortType(t)}`);
        const amount = toNumber((yield* input('AMOUNT', 0.1)), id);
        return addNoise(t as Tensor, Math.max(0, amount));
      }
      case 'eidovel_tensor': {
        const list = yield* input('LIST');
        return fromNested(list, 'float32', id);
      }
      case 'lists_create_with': {
        const count = itemCount(block) ?? 0;
        const items: Value[] = [];
        for (let i = 0; i < count; i++) items.push((yield* input(`ADD${i}`, 0)));
        return items;
      }
      case 'eidovel_list_matrix': {
        const count = (block.extraState as { rows_?: number } | undefined)?.rows_ ?? 3;
        const rows: number[][] = [];
        for (let r = 0; r < count; r++) {
          const rowVal = yield* input(`ROW${r}`, []);
          if (Array.isArray(rowVal)) rows.push(rowVal.map((x) => toNumber(x as Value, id)));
        }
        return rows;
      }
      case 'eidovel_shape': {
        const v = yield* input('VALUE');
        return { kind: 'shape', text: shapeText(v) || '—' };
      }
      case 'eidovel_tensor_rows': {
        const v = yield* input('TENSOR');
        if (!isTensor(v)) return fail(`"rows" needs a tensor, got ${shortType(v)}`);
        return v.shape[0] ?? 0;
      }
      case 'eidovel_tensor_cols': {
        const v = yield* input('TENSOR');
        if (!isTensor(v)) fail(`"cols" needs a tensor, got ${shortType(v)}`);
        return numCols(v as Tensor);
      }
      case 'eidovel_list_item': {
        const idx = Math.trunc(toNumber((yield* input('INDEX', 1)), id));
        const list = yield* input('LIST');
        if (isTensor(list)) {
          const nested = toNested(list, id) as unknown[];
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
      case 'eidovel_list_length': {
        const list = yield* input('LIST');
        if (isTensor(list)) return list.shape[0] ?? 0;
        if (!Array.isArray(list)) fail(`"length" needs a list or tensor, got ${shortType(list)}`);
        return (list as unknown[]).length;
      }

      /* --- model blocks --- */
      case 'eidovel_new_model':
        return newModel();
      case 'eidovel_dense':
        return denseLayer((yield* input('UNITS', 8)), field('ACTIVATION', 'relu'));
      case 'eidovel_dropout':
        return dropoutLayer((yield* input('RATE', 0.2)));
      case 'eidovel_flatten':
        return flattenLayer();
      case 'eidovel_reshape': {
        const v = yield* input('SHAPE');
        const dims = Array.isArray(v) ? v.map((d) => toNumber(d as Value, id)) : String(v).split(/[,×x\s]+/).filter(Boolean).map(Number);
        return reshapeLayer(dims);
      }
      case 'eidovel_model_info': {
        const m = yield* input('MODEL');
        if (!isModel(m)) return fail(`"layers" needs a model, got ${shortType(m)}`);
        return m.layers.length;
      }

      /* --- evaluation blocks --- */
      case 'eidovel_loss': {
        const model = yield* input('MODEL');
        if (!isModel(model)) return fail('Connect a trained model to calculate its loss.');
        return evaluateLoss(model, batches(yield* input('X'), id), batches(yield* input('Y'), id), id);
      }
      case 'eidovel_accuracy_head':
      case 'eidovel_confusion_head':
      case 'eidovel_accuracy':
      case 'eidovel_confusion': {
        const model = yield* input('MODEL');
        if (!isModel(model)) return fail('Connect a trained classification model.');
        const indexed = block.type.endsWith('_head');
        const head = indexed ? toNumber(yield* input('INDEX', 1), id) - 1 : 0;
        const x = batches(yield* input('X'), id);
        const y = yield* input('Y');
        if (!isTensor(y)) return fail('Connect the labels tensor for a single classification output.');
        const suffix = (model.graph?.outputs.length ?? 1) > 1 ? ' · output ' + (head + 1) : '';
        if (block.type.startsWith('eidovel_accuracy')) {
          const acc = evaluateAccuracy(model, x, y, id, head);
          this.emitChart({ kind: 'accuracy', title: 'accuracy' + suffix, value: acc });
          this.events.onPrint?.('accuracy ' + formatPercent(acc) + suffix, id);
          return acc;
        }
        const matrix = confusionMatrix(model, x, y, undefined, id, head);
        const names = classNamesOf(model, matrix.length, head);
        this.emitChart({ kind: 'confusion', title: 'confusion matrix' + suffix, matrix, classNames: names });
        return matrix;
      }
      case 'eidovel_layer_values':
      case 'eidovel_layer_activation': {
        const model = yield* input('MODEL');
        if (!isModel(model)) return fail('Connect a trained model.');
        const index = toNumber(yield* input('INDEX', 1), id);
        const source = block.type === 'eidovel_layer_activation' ? batches(yield* input('X'), id) : undefined;
        return layerData(model, index, field('KEY', 'weights'), id, source);
      }
      case 'eidovel_predict_head':
      case 'eidovel_predict': {
        const model = yield* input('MODEL');
        const x = batches(yield* input('X'), id);
        if (!isModel(model)) return fail('Connect a trained model.');
        if (block.type === 'eidovel_predict_head' || (model.graph?.outputs.length ?? 1) > 1 || hasStructuredOutput(model) ||
            (model.graph && isRegression(model))) {
          const values = predictHeads(model, x, id);
          if (block.type === 'eidovel_predict_head') {
            const index = toNumber(yield* input('INDEX', 1), id);
            return values[index - 1] ?? fail('Choose an output from 1 to ' + values.length + '.');
          }
          return values.length === 1 ? values[0] : values;
        }
        if (isRegression(model)) {
          const values = regressionValues(model, x, id);
          return values.length === 1 ? values[0] : values;
        }
        const probs = probabilities(model, x, id);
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
          // Subsample only the chart. Exported predictions keep the original row order.
          probs,
          index: argmax(probs[0] ?? []),
          classNames: names,
        } satisfies import('./ir').Prediction;
      }

      /* --- report blocks --- */
      case 'eidovel_last_report': {
        if (!this.ctx.lastReport) {
          fail('No training report yet', 'Run a "train" block before this one.');
        }
        return this.ctx.lastReport as Report;
      }
      case 'eidovel_final_loss': {
        const r = yield* input('REPORT', this.ctx.lastReport);
        if (!isReport(r)) fail(`"final loss" needs a training report, got ${shortType(r)}`, 'Train a model first.');
        const losses = (r as Report).losses;
        return losses[losses.length - 1] ?? NaN;
      }
      case 'eidovel_final_acc': {
        const r = yield* input('REPORT', this.ctx.lastReport);
        if (!isReport(r)) fail(`"final accuracy" needs a training report, got ${shortType(r)}`, 'Train a model first.');
        const accs = (r as Report).accs;
        return accs[accs.length - 1] ?? NaN;
      }
      case 'eidovel_losses': {
        const r = yield* input('REPORT', this.ctx.lastReport);
        if (!isReport(r)) fail(`"losses" needs a training report, got ${shortType(r)}`, 'Train a model first.');
        return (r as Report).losses.slice();
      }
      case 'eidovel_epochs': {
        const r = yield* input('REPORT', this.ctx.lastReport);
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
    if ('type' in v && typeof v.type === 'string') return v as AstBlock;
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
  if (model.graph) {
    const count = (n: number, name: string) => n + ' ' + name + (n === 1 ? '' : 's');
    return [count(model.graph.inputs.length, 'input'), count(model.layers.length, 'layer'),
      count(model.graph.outputs.length, 'output')].join(' · ');
  }
  const arch = model.layers.map(layerName).join(' → ');
  const ds = x.classNames?.length ? `${x.classNames.length}-class` : '';
  return [ds, arch].filter(Boolean).join(' · ');
}

/** Show class balance or a small histogram of regression targets. */
export function datasetPreview(ds: Dataset): ChartSpec {
  const title = ds.sampleShape ? `${ds.name} · ${ds.features.length} samples [${ds.sampleShape.join(' × ')}]`
    : `${ds.name} · ${ds.features.length} rows × ${ds.featureNames.length} features`;
  if (!ds.classes.length) {
    let min = Infinity, max = -Infinity;
    for (const x of ds.labels) {
      min = Math.min(min, x);
      max = Math.max(max, x);
    }
    const n = min === max ? 1 : 5;
    const width = (max - min) / n;
    const bars = Array.from({ length: n }, (_, i) => ({
      label: width ? '≥ ' + Number((min + i * width).toPrecision(3)) : String(min), value: 0,
    }));
    for (const x of ds.labels) bars[width ? Math.min(n - 1, Math.floor((x - min) / width)) : 0].value++;
    return { kind: 'bars', title: title + ' · target distribution', bars };
  }
  const counts = new Map<number, number>();
  ds.labels.forEach((l) => counts.set(l, (counts.get(l) ?? 0) + 1));
  const bars = ds.classes.slice(0, 10).map((label, i) => ({ label, value: counts.get(i) ?? 0 }));
  if (ds.classes.length > bars.length) {
    bars.push({ label: 'Others', value: ds.labels.length - bars.reduce((sum, b) => sum + b.value, 0) });
  }
  return { kind: 'bars', title, bars };
}

/** Find the active hat block in a saved workspace state (for tests / export). */
export function findStartBlock(state: WorkspaceState): AstBlock | undefined {
  return (state.blocks?.blocks ?? []).find((b) => b.type === 'eidovel_when_clicked');
}

export { BUILTIN_DATASETS };

