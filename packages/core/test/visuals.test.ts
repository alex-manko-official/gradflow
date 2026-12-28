import { describe, expect, it } from 'vitest';
import { WorkspaceRunner, type AstBlock, type ChartSpec } from '../src/interpreter';
import { GradflowError, type Model, type Value } from '../src/ir';
import { createTensor } from '../src/tensor';
import { architectureChart, isVisualBlock, VisualCommands, visualPython } from '../src/visuals';
import { VISUAL_EXAMPLES } from '../src/visualExamples';

function fixture() {
  const commands = new VisualCommands();
  const events: ChartSpec[] = [];
  let counter = 0;
  const draw = (kind: string, inputs: Record<string, Value>, fields: Record<string, unknown> = {}) => {
    const block: AstBlock = { type: 'gradflow_visual_' + kind, id: 'command' + ++counter, fields };
    commands.execute(block, (name, fallback) => inputs[name] ?? fallback, c => events.push(c));
    return events.at(-1)!;
  };
  return { commands, events, draw };
}

describe('visualization commands', () => {
  it('updates independent named lines, snapshots their data and resets on clear', () => {
    const { draw, commands, events } = fixture();
    const y = [2, 1];
    draw('style', { TITLE: 'A', X_LABEL: 'Examples' }, { GRID: 'off' });
    expect(events).toHaveLength(0);
    const first = draw('line', { TITLE: 'A', SERIES: 'Train', Y: y }, { COLOR: '#2F6F4E' });
    y.push(0);
    draw('line', { TITLE: 'A', SERIES: 'Test', X: [0, 3], Y: [4, 3] });
    draw('point', { TITLE: 'B', SERIES: 'Train', Y: 7 });
    const updated = draw('point', { TITLE: 'A', SERIES: 'Train', Y: 0.5 });
    expect(first.lines).toHaveLength(1);
    expect(first.lines?.[0].y).toEqual([2, 1]);
    expect(updated).toMatchObject({
      kind: 'line', slot: first.slot, style: { xLabel: 'Examples', grid: false },
      lines: [
        { name: 'Train', x: [0, 1, 2], y: [2, 1, 0.5], color: '#2F6F4E', blockId: 'command5' },
        { name: 'Test', x: [0, 3], y: [4, 3] },
      ],
    });
    const overwrite = draw('line', { TITLE: 'A', SERIES: 'Test', Y: [5] });
    expect(overwrite.lines?.[1].y).toEqual([5]);
    const styled = draw('style', { TITLE: 'A', Y_LABEL: 'Error' }, { LEGEND: 'off' });
    expect(styled.style).toMatchObject({ yLabel: 'Error', legend: false });
    expect(styled.lines).toEqual(overwrite.lines);
    commands.reset();
    const fresh = draw('point', { TITLE: 'A', SERIES: 'Train', Y: 0 });
    expect(fresh.style).toBeUndefined();
    expect(fresh.lines).toMatchObject([{ x: [0], y: [0] }]);
  });

  it('aligns grouped scatter points, dictionary bars, and inclusive final histogram edges', () => {
    const { draw } = fixture();
    const scatter = draw('scatter', {
      X: createTensor([1, 2, 3], [3, 1]), Y: [-1, 1, 2], GROUPS: 'left, right, left',
    });
    expect(scatter.classNames).toEqual(['left', 'right']);
    expect(scatter.points?.map(p => p.label)).toEqual([0, 1, 0]);
    const bars = draw('bars', { VALUES: new Map([['Fall', -3], ['Rise', 5]]) });
    expect(bars.bars).toEqual([{ label: 'Fall', value: -3 }, { label: 'Rise', value: 5 }]);
    const histogram = draw('histogram', { VALUES: [-1, 0, 0, 1], BINS: 2 });
    expect(histogram.binEdges).toEqual([-1, 0, 1]);
    expect(histogram.bars?.map(b => b.value)).toEqual([1, 3]);
    const constant = draw('histogram', { VALUES: [7, 7, 7], BINS: 4 });
    expect(constant.bars?.map(b => b.value)).toEqual([0, 0, 3, 0]);
  });

  it('reads rectangular values and isolates selected images from batched data', () => {
    const { draw } = fixture();
    const grid = [[0, 0.25], [0.5, 1]];
    expect(draw('matrix', { MATRIX: grid }).matrix).toEqual(grid);
    expect(draw('heatmap', { MATRIX: createTensor(grid.flat(), [2, 2]) }).matrix).toEqual(grid);
    expect(draw('image', { IMAGE: grid }).image).toMatchObject({ width: 2, height: 2, channels: 1, scale: 255 });
    const input = createTensor([255, 0, 0, 0, 1, 0], [2, 1, 1, 3]);
    const rgb = draw('image', { IMAGE: input, INDEX: 1 }, { SCALE: 'byte' }).image!;
    input.data.fill(0);
    expect(rgb.scale).toBe(1);
    expect([...rgb.data]).toEqual([0, 1, 0]);
  });

  it('reports the responsible block for invalid data and excessive sizes', () => {
    const cases: [string, Record<string, Value>][] = [
      ['line', { X: [1], Y: [2, 3] }], ['point', { Y: [2, 3] }],
      ['scatter', { X: [1], Y: [0], GROUPS: ['A', 'B'] }],
      ['histogram', { VALUES: [1], BINS: 0 }], ['histogram', { VALUES: [1], BINS: 3.5 }],
      ['bars', { VALUES: [1, 'not a number'] }], ['bars', { VALUES: Array(257).fill(0) }],
      ['matrix', { MATRIX: [1, 2] }], ['matrix', { MATRIX: [Array(1025).fill(0)] }],
      ['image', { IMAGE: [[1]], INDEX: 1 }], ['image', { IMAGE: [[[0, 1]]] }],
      ['architecture', { MODEL: null }],
    ];
    cases.forEach(([kind, inputs]) => {
      const { draw, events } = fixture();
      expect(() => draw(kind, inputs)).toThrowError(expect.objectContaining({ blockId: 'command1' }));
      expect(events).toHaveLength(0);
    });
  });

  it('preserves independent input nodes, merges, heads and exact source IDs', () => {
    const graph: Model = {
      kind: 'model', id: 'graph', compile: null, status: 'draft',
      inputShape: [2], layerIds: ['left', 'right', 'merge'],
      layers: [
        { type: 'linear', units: 3 }, { type: 'linear', units: 3 }, { type: 'merge', op: 'add', axis: -1 },
      ],
      graph: { inputs: [[2], [4]], parents: [[-1], [-2], [0, 1]], outputs: [0, 2] },
    };
    const chart = architectureChart(graph, 'caller');
    expect(chart).toMatchObject({ slot: 'architecture:graph', kind: 'architecture', blockId: 'caller' });
    expect(chart.architecture).toMatchObject({
      params: 24, inputs: [[2], [4]], outputs: [0, 2],
      layers: [
        { input: [2], output: [3], params: 9, parents: [-1], blockId: 'left' },
        { input: [4], output: [3], params: 15, parents: [-2], blockId: 'right' },
        { output: [3], params: 0, parents: [0, 1], blockId: 'merge' },
      ],
    });
    graph.graph!.parents[2].pop();
    expect(chart.architecture?.layers[2].parents).toEqual([0, 1]);
    const sequential = architectureChart({ ...graph, graph: undefined, layers: graph.layers.slice(0, 2) });
    expect(sequential.architecture?.layers.map(l => l.parents)).toEqual([[-1], [0]]);
  });

  it('exports named Matplotlib figures and rejects unrelated commands', () => {
    const block = { type: 'gradflow_visual_line', id: 'line', inputs: {
      TITLE: { block: { type: 'text', id: 'title' } }, Y: { block: { type: 'variables_get', id: 'ys' } },
    } };
    expect(isVisualBlock(block.type)).toBe(true);
    const code = visualPython(block, b => b?.id ?? 'None');
    expect(code).toContain('plt.figure(title)');
    expect(code).toContain('plt.plot(ys, label=');
    expect(visualPython({ ...block, type: 'gradflow_visual_missing' }, () => '')).toBeUndefined();
  });

  it.each(VISUAL_EXAMPLES)('runs the $id example through the interpreter', async example => {
    const charts: ChartSpec[] = [];
    const errors: GradflowError[] = [];
    const runner = new WorkspaceRunner(example.workspace(), {
      onVisual: chart => charts.push(chart), onError: error => errors.push(error),
    }, { waitIfPaused: async () => {}, isStopped: () => false });
    await runner.run();
    expect(errors).toEqual([]);
    if (example.id === 'live-curves') {
      expect(charts).toHaveLength(22);
      expect(charts.at(-1)?.lines?.map(s => s.y.at(-1))).toEqual([50, 100]);
    } else {
      expect(charts.map(c => c.kind)).toEqual(['line', 'scatter', 'histogram', 'bars', 'matrix', 'heatmap', 'image']);
    }
  });
});
