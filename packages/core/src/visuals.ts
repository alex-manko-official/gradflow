import type { AstBlock, ChartSpec } from './interpreter';
import {
  GradflowError, isDictionary, isModel, isTensor, toNumber, toStringValue,
  type Model, type Tensor, type Value,
} from './ir';
import { inspectModel } from './network';
import { fromNested } from './tensor';

export interface ChartStyle {
  xLabel?: string;
  yLabel?: string;
  color?: string;
  grid?: boolean;
  legend?: boolean;
}

export interface ChartLine {
  name: string;
  x: number[];
  y: number[];
  color?: string;
  blockId?: string;
}

export interface Architecture {
  inputs: (number[] | null)[];
  outputs: number[];
  params: number | null;
  layers: {
    name: string;
    input: number[] | null;
    output: number[] | null;
    params: number | null;
    parents: number[];
    blockId?: string;
  }[];
}

/** Charts are self-contained snapshots. Never retain a model or its native weights. */
export interface ChartExtra {
  blockId?: string;
  slot?: string;
  validationSeries?: number[];
  validationAcc?: number[];
  learningRates?: number[];
  style?: ChartStyle;
  lines?: ChartLine[];
  binEdges?: number[];
  image?: { width: number; height: number; channels: number; data: Tensor['data']; scale: number };
  architecture?: Architecture;
}

const prefix = 'gradflow_visual_';
const commands = new Set([
  'line', 'point', 'scatter', 'histogram', 'bars', 'heatmap', 'matrix', 'image', 'architecture', 'style',
].map(op => prefix + op));

export function isVisualBlock(type: string): boolean {
  return commands.has(type);
}

type Input = (name: string, fallback?: Value) => Value;
type Emit = (chart: ChartSpec) => void;

const limit = 50_000;
const maxTrace = 4096;
const maxSlots = 24;
const defaultTitle: Record<string, string> = {
  line: 'Chart', point: 'Chart', style: 'Chart', scatter: 'Scatter',
  histogram: 'Distribution', bars: 'Bars', heatmap: 'Heatmap', image: 'Image', matrix: 'Matrix',
};

function invalid(message: string, hint?: string): never {
  throw new GradflowError(message, { hint });
}

function label(v: Value, fallback = '') {
  return toStringValue(v).trim().slice(0, 100) || fallback;
}

function numbers(value: Value, name: string): number[] {
  if (typeof value === 'number' && Number.isFinite(value)) return [value];
  const values = isTensor(value) ? value.data : value;
  if (!Array.isArray(values) && !(values instanceof Float32Array || values instanceof Int32Array)) {
    return invalid(`Expected numbers for ${name}.`, 'Connect a list or tensor.');
  }
  if (!values.length || values.length > limit) invalid(`${name} needs 1–50,000 values. Slice large datasets first.`);
  if (isTensor(value) && value.shape.filter(size => size > 1).length > 1) {
    invalid(`${name} needs a vector.`, 'Select one column or flatten the tensor.');
  }
  return Array.from(values as ArrayLike<Value>, n => toNumber(n, undefined, name));
}

function labels(value: Value, length: number): string[] | undefined {
  if (value === null || value === undefined || value === '') return;
  const raw = isTensor(value) ? value.data : Array.isArray(value) ? value : String(value).split(',');
  if (raw.length !== length) invalid(`Got ${raw.length} labels for ${length} values.`);
  return Array.from(raw as ArrayLike<Value>, item => label(item));
}

function numericGrid(input: Value): Tensor {
  if (isTensor(input)) return input;
  if (Array.isArray(input)) return fromNested(input);
  return invalid('Connect a tensor or a rectangular list of numbers.');
}

function matrix(value: Value): number[][] {
  const t = numericGrid(value);
  if (t.shape.length !== 2) invalid('A matrix needs exactly two dimensions.', 'Connect a tensor with shape [rows, columns].');
  const [rows, cols] = t.shape;
  if (rows > 1024 || cols > 1024 || rows * cols > 262144) {
    invalid('The matrix is too large to display.', 'Slice it to at most 1,024 rows or columns and 262,144 cells.');
  }
  return Array.from({ length: rows }, (_, r) => Array.from(t.data.subarray(r * cols, (r + 1) * cols)));
}

function imageData(block: AstBlock, input: Input): ChartExtra['image'] {
  const image = numericGrid(input('IMAGE'));
  const batched = image.shape.length === 4;
  const index = toNumber(input('INDEX', 0));
  const [height, width, channels = 1] = image.shape.slice(batched ? 1 : 0);
  if (![2, 3, 4].includes(image.shape.length) || ![1, 3, 4].includes(channels)) {
    invalid('Use a grayscale, RGB or RGBA image.', 'Expected [H, W], [H, W, channels] or [N, H, W, channels].');
  }
  if (!Number.isInteger(index) || index < 0 || index >= (batched ? image.shape[0] : 1)) {
    invalid(`No image at index ${index}.`, 'Count from zero. For a single image use index 0.');
  }
  if (width > 4096 || height > 4096 || width * height > 1048576) {
    invalid('An image preview supports up to 1,048,576 pixels and 4,096 pixels per side.');
  }
  const size = width * height * channels;
  const data = image.data.slice(index * size, (index + 1) * size);
  const mode = block.fields?.SCALE ?? 'auto';
  const unit = mode === 'unit' || (mode === 'auto' && data.every(x => x >= 0 && x <= 1));
  return { width, height, channels, data, scale: unit ? 255 : 1 };
}

function histogram(values: number[], count: number): Pick<ChartSpec, 'binEdges' | 'bars'> {
  if (!Number.isInteger(count) || count < 1 || count > 128) invalid('Use 1–128 bins for a histogram.');
  let min = Infinity, max = -Infinity;
  for (const x of values) { min = Math.min(min, x); max = Math.max(max, x); }
  if (min === max) { min -= 0.5; max += 0.5; }
  const width = (max - min) / count;
  if (!(width > 0) || !Number.isFinite(width)) invalid('Rescale these numbers before plotting a histogram.');
  const binEdges = Array.from({ length: count + 1 }, (_, i) => i === count ? max : min + i * width);
  const bars = binEdges.slice(0, -1).map(x => ({ value: 0, label: String(+x.toPrecision(4)) }));
  for (const v of values) bars[Math.min(count - 1, Math.floor((v - min) / width))].value++;
  return { bars, binEdges };
}

/** Node references are layer positions, with negative numbers reserved for inputs. */
export function architectureChart(model: Model, blockId?: string): ChartSpec {
  const inspection = inspectModel(model);
  const graph = model.graph;
  const layers = inspection.layers.map((layer, index) => ({
    ...layer,
    input: layer.input?.slice() ?? null,
    output: layer.output?.slice() ?? null,
    parents: graph?.parents[index]?.slice() ?? [index - 1],
    blockId: layer.blockId,
  }));
  const inputs = graph?.inputs.map(shape => shape.slice()) ??
    [model.inputShape?.slice() ?? (model.inputDim ? [model.inputDim] : null)];
  return {
    kind: 'architecture', title: 'Model architecture', blockId, slot: 'architecture:' + model.id,
    architecture: { inputs, outputs: graph?.outputs.slice() ?? [layers.length - 1], params: inspection.params, layers },
  };
}

function remember<T>(map: Map<string, T>, key: string, value: T): void {
  map.delete(key);
  map.set(key, value);
  if (map.size > maxSlots) map.delete(map.keys().next().value!);
}

/** A run owns its named figures. Calling a block again updates its slot. */
export class VisualCommands {
  private charts = new Map<string, ChartSpec>();
  private styles = new Map<string, ChartStyle>();

  reset(): void {
    this.charts.clear();
    this.styles.clear();
  }

  execute(block: AstBlock, input: Input, emit: Emit): void {
    try {
      this.dispatch(block, input, emit);
    } catch (e) {
      if (e instanceof GradflowError && !e.blockId) {
        throw new GradflowError(e.message, { blockId: block.id, hint: e.hint });
      }
      throw e;
    }
  }

  private dispatch(block: AstBlock, input: Input, emit: Emit): void {
    const kind = block.type.slice(prefix.length);
    const blockId = block.id;
    if (kind === 'architecture') {
      const model = input('MODEL');
      if (!isModel(model)) invalid('Connect a model to display its architecture.');
      emit(architectureChart(model, blockId));
      return;
    }
    const fallback = defaultTitle[kind];
    const title = label(input('TITLE', fallback), fallback);
    const color = /^#[\da-f]{6}$/i.test(String(block.fields?.COLOR)) ? String(block.fields?.COLOR) : undefined;
    if (kind === 'style') {
      const style: ChartStyle = {
        xLabel: label(input('X_LABEL', '')), yLabel: label(input('Y_LABEL', '')), color,
        grid: block.fields?.GRID !== 'off', legend: block.fields?.LEGEND !== 'off',
      };
      remember(this.styles, title, style);
      for (const [slot, chart] of this.charts) {
        if (chart.title !== title) continue;
        const updated = { ...chart, style };
        this.charts.set(slot, updated);
        emit(updated);
      }
      return;
    }

    const slot = (kind === 'point' ? 'line' : kind) + ':' + title;
    const plot = (payload: Omit<ChartSpec, 'title'>) => {
      const chart = { title, blockId, slot, style: this.styles.get(title), ...payload };
      remember(this.charts, slot, chart);
      emit(chart);
    };
    switch (kind) {
      case 'line':
      case 'point':
      case 'scatter': {
        const y = numbers(input('Y'), 'y');
        const rawX = input('X', null);
        const x = rawX == null ? y.map((_, i) => i) : numbers(rawX, 'x');
        if (x.length !== y.length) invalid(`X has ${x.length} values and Y has ${y.length}. Use equal lengths.`);
        if (kind === 'scatter') {
          const groups = labels(input('GROUPS', null), x.length);
          const classNames = groups ? [...new Set(groups)] : undefined;
          if (classNames && classNames.length > 64) invalid('Use up to 64 scatter groups.');
          plot({ kind, classNames, points: x.map((v, i) => ({ x: v, y: y[i], label: groups ? classNames!.indexOf(groups[i]) : undefined })) });
          return;
        }
        const lines = [...(this.charts.get(slot)?.lines ?? [])];
        const name = label(input('SERIES', 'Series 1'), 'Series 1');
        const at = lines.findIndex(line => line.name === name);
        const previous = lines[at];
        const line: ChartLine = { name, x, y, color, blockId };
        if (kind === 'point') {
          if (y.length !== 1) invalid('Append one point at a time.', 'Use a line block for a whole list.');
          if (rawX == null) x[0] = (previous?.x.at(-1) ?? -1) + 1;
          if (previous) {
            line.x = [...previous.x.slice(1 - maxTrace), x[0]];
            line.y = [...previous.y.slice(1 - maxTrace), y[0]];
            line.color ??= previous.color;
          }
        }
        if (at >= 0) lines[at] = line;
        else lines.push(line);
        if (lines.length > 12 || lines.reduce((n, l) => n + l.y.length, 0) > 100_000) {
          invalid('Use at most 12 series and 100,000 total points per chart.');
        }
        plot({ kind: 'line', lines });
        return;
      }
      case 'bars': {
        const source = input('VALUES');
        const values = numbers(isDictionary(source) ? [...source.values()] : source, 'bars');
        if (values.length > 256) invalid('Use at most 256 bars per chart.');
        const names = labels(input('LABELS', isDictionary(source) ? [...source.keys()] : null), values.length);
        plot({ kind, bars: values.map((value, i) => ({ value, label: names?.[i] ?? String(i) })) });
        return;
      }
      case 'histogram':
        plot({ kind, ...histogram(numbers(input('VALUES'), 'histogram'), toNumber(input('BINS', 10))) });
        return;
      case 'heatmap':
      case 'matrix': plot({ kind, matrix: matrix(input('MATRIX')) }); return;
      case 'image': plot({ kind, image: imageData(block, input) }); return;
      default: invalid('Unknown visualization block.');
    }
  }
}

/** Matplotlib sketch for the Python preview, including named figures for shared lines. */
export function visualPython(block: AstBlock, expr: (b: AstBlock | null) => string): string | undefined {
  if (!isVisualBlock(block.type)) return;
  const kind = block.type.slice(prefix.length);
  const arg = (key: string, fallback = 'None') => {
    const input = block.inputs?.[key];
    if (!input) return fallback;
    if (Array.isArray(input)) return expr(input[0] ?? null);
    if ('type' in input) return expr(input as AstBlock);
    return expr((input.block ?? input.shadow ?? null) as AstBlock | null);
  };
  if (kind === 'architecture') return `plot_architecture(${arg('MODEL')})`;
  const title = arg('TITLE', JSON.stringify(defaultTitle[kind]));
  const series = arg('SERIES', '"Series 1"');
  const color = /^#[\da-f]{6}$/i.test(String(block.fields?.COLOR)) ? `, color=${JSON.stringify(block.fields?.COLOR)}` : '';
  const lines = [`_gf_figure = plt.figure(${title})`, 'plt.title(_gf_figure.get_label())'];
  const legend = 'if getattr(plt.gca(), "_gf_legend", True): plt.legend()';
  switch (kind) {
    case 'line':
      lines.push(`plt.plot(${block.inputs?.X ? arg('X') + ', ' : ''}${arg('Y')}, label=${series}${color})`, legend);
      break;
    case 'point':
      lines.push(
        `_gf_series = ${series}`,
        '_gf_line = next((line for line in plt.gca().lines if line.get_label() == _gf_series), None)',
        `if _gf_line is None: _gf_line, = plt.plot([], [], label=_gf_series${color})`,
        '_gf_x, _gf_y = _gf_line.get_data()',
        `_gf_line.set_data([*list(_gf_x)[-4095:], ${arg('X', '(_gf_x[-1] + 1 if len(_gf_x) else 0)')}], [*list(_gf_y)[-4095:], ${arg('Y')}])`,
        'plt.gca().relim()', 'plt.gca().autoscale_view()', legend, 'plt.pause(0.001)',
      );
      break;
    case 'scatter':
      if (!block.inputs?.GROUPS) lines.push(`plt.scatter(${arg('X')}, ${arg('Y')})`);
      else lines.push(
        'import numpy as np',
        `_gf_x, _gf_y = np.ravel(${arg('X')}), np.ravel(${arg('Y')})`,
        `_gf_groups = ${arg('GROUPS')}`,
        'if isinstance(_gf_groups, str): _gf_groups = [s.strip() for s in _gf_groups.split(",")]',
        '_gf_groups = np.ravel(_gf_groups)',
        'for _gf_group in dict.fromkeys(_gf_groups):',
        '    _gf_mask = _gf_groups == _gf_group',
        '    plt.scatter(_gf_x[_gf_mask], _gf_y[_gf_mask], label=_gf_group)',
        legend,
      );
      break;
    case 'histogram':
      lines.push(`plt.hist(${arg('VALUES')}, bins=${arg('BINS', '10')})`);
      break;
    case 'bars':
      lines.push(
        'import numpy as np',
        `_gf_values, _gf_labels = ${arg('VALUES')}, ${arg('LABELS')}`,
        'if isinstance(_gf_values, dict):',
        '    if _gf_labels is None: _gf_labels = list(_gf_values.keys())',
        '    _gf_values = list(_gf_values.values())',
        'if isinstance(_gf_labels, str): _gf_labels = [s.strip() for s in _gf_labels.split(",")]',
        '_gf_values = np.ravel(_gf_values)',
        'plt.bar(range(len(_gf_values)), _gf_values, tick_label=_gf_labels)',
      );
      break;
    case 'matrix': lines.push('import numpy as np', `plt.table(cellText=np.asarray(${arg('MATRIX')}).tolist(), loc="center")`, 'plt.axis("off")'); break;
    case 'heatmap': lines.push(`plt.imshow(${arg('MATRIX')}, cmap="viridis", aspect="auto")`, 'plt.colorbar()'); break;
    case 'image': {
      lines.push(
        'import numpy as np', `_gf_image = np.asarray(${arg('IMAGE')}, dtype=float)`,
        `if _gf_image.ndim == 4: _gf_image = _gf_image[${arg('INDEX', '0')}]`,
        'if _gf_image.ndim == 3 and _gf_image.shape[-1] == 1: _gf_image = _gf_image[..., 0]',
      );
      if (block.fields?.SCALE === 'byte') lines.push('_gf_image = _gf_image / 255');
      else if (block.fields?.SCALE !== 'unit') lines.push('if _gf_image.min() < 0 or _gf_image.max() > 1: _gf_image = _gf_image / 255');
      lines.push('plt.imshow(_gf_image.clip(0, 1), cmap="gray", interpolation="nearest", vmin=0, vmax=1)', 'plt.axis("off")');
      break;
    }
    case 'style':
      lines.push(`plt.xlabel(${arg('X_LABEL', '""')})`, `plt.ylabel(${arg('Y_LABEL', '""')})`,
        `plt.grid(${block.fields?.GRID === 'off' ? 'False' : 'True'})`);
      if (color) {
        const hex = JSON.stringify(block.fields?.COLOR);
        lines.push(`plt.gca().set_prop_cycle(color=[${hex}])`, `if plt.gca().lines: plt.gca().lines[0].set_color(${hex})`);
      }
      lines.push(`plt.gca()._gf_legend = ${block.fields?.LEGEND === 'off' ? 'False' : 'True'}`);
      if (block.fields?.LEGEND !== 'off') lines.push('if plt.gca().get_legend_handles_labels()[0]: plt.legend()');
      else lines.push('if plt.gca().get_legend(): plt.gca().get_legend().remove()');
      break;
  }
  lines.push('plt.show(block=False)');
  return lines.join('\n');
}
