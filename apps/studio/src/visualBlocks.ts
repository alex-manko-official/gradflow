import * as Blockly from 'blockly';
import type { CategoryDef } from './blocks';

const colour = '#397A77';
const input = (name: string, check?: string) => ({ type: 'input_value', name, check });
const title = input('TITLE');
const toggle = (name: string) => ({ type: 'field_dropdown', name, options: [['on', 'on'], ['off', 'off']] });
const color = {
  type: 'field_dropdown', name: 'COLOR',
  options: [
    ['auto', 'auto'], ['emerald', '#2F6F4E'], ['blue', '#3E6FA8'], ['berry', '#B8537E'],
    ['amber', '#C8743C'], ['plum', '#7A5AA6'], ['teal', '#3F8F8C'], ['ink', '#1F1B16'],
  ],
};
const lineInputs = [title, input('SERIES'), input('X'), input('Y'), color];
const defs = [
  {
    type: 'gradflow_visual_line', message0: 'line chart %1 series %2 x %3 y %4 color %5',
    args0: lineInputs, tooltip: 'Connect lists or vectors. Leave X empty to count from 0. Use the same chart name and different series names to compare curves.',
  },
  {
    type: 'gradflow_visual_point', message0: 'add point to %1 series %2 x %3 y %4 color %5',
    args0: lineInputs, tooltip: 'Add a point to a named line inside a loop. Keeps the latest 4,096 points per series.',
  },
  {
    type: 'gradflow_visual_scatter', message0: 'scatter %1 x %2 y %3 groups (optional) %4',
    args0: [title, input('X'), input('Y'), input('GROUPS')],
    tooltip: 'Plot two lists or tensor columns of equal length. Add optional group names or class labels to color the points.',
  },
  {
    type: 'gradflow_visual_histogram', message0: 'histogram %1 values %2 bins %3',
    args0: [title, input('VALUES'), input('BINS', 'Number')], tooltip: 'Count values in 1 to 128 equal-width intervals.',
  },
  {
    type: 'gradflow_visual_bars', message0: 'bars %1 values %2 labels (optional) %3',
    args0: [title, input('VALUES'), input('LABELS')], tooltip: 'Use a list, tensor or dictionary. Labels may be a list or comma-separated text.',
  },
  {
    type: 'gradflow_visual_heatmap', message0: 'heatmap %1 values %2',
    args0: [title, input('MATRIX')], tooltip: 'Map a rectangular grid of numbers to a color scale.',
  },
  {
    type: 'gradflow_visual_matrix', message0: 'matrix %1 values %2',
    args0: [title, input('MATRIX')], tooltip: 'Read the numbers in a 2D tensor or nested list, with row and column indices.',
  },
  {
    type: 'gradflow_visual_image', message0: 'show image %1 from %2 index %3 scale %4',
    args0: [title, input('IMAGE'), input('INDEX', 'Number'), {
      type: 'field_dropdown', name: 'SCALE', options: [['auto', 'auto'], ['0–1', 'unit'], ['0–255', 'byte']],
    }],
    tooltip: 'Connect grayscale, RGB or RGBA pixels. Choose a zero-based batch index or leave 0 for a single image.',
  },
  {
    type: 'gradflow_visual_architecture', message0: 'show architecture of %1',
    args0: [input('MODEL', 'Model')], tooltip: 'Inspect the inputs, layer connections, output shapes and trainable parameters. Click a layer to find its block.',
  },
  {
    type: 'gradflow_visual_style', message0: 'style chart %1 x label %2 y label %3 color %4 grid %5 legend %6',
    args0: [title, input('X_LABEL'), input('Y_LABEL'), color, toggle('GRID'), toggle('LEGEND')],
    tooltip: 'Set appearance by chart name. Use before or after a plot. Series colors override the chart color.',
  },
];

export const VISUAL_CATEGORIES: CategoryDef[] = [{
  id: 'visuals', label: 'Visuals', hint: 'Plots, images, architecture and chart settings', colour,
  blocks: defs.map(def => def.type),
}];

export function defineVisualBlocks(): void {
  Blockly.defineBlocksWithJsonArray(defs.filter(def => !Blockly.Blocks[def.type]).map(def => ({
    ...def, previousStatement: null, nextStatement: null, colour,
    inputsInline: !['gradflow_visual_style', 'gradflow_visual_image', 'gradflow_visual_scatter', 'gradflow_visual_line', 'gradflow_visual_point'].includes(def.type),
  })));
}

export function visualShadow(type: string, name: string): Blockly.serialization.blocks.State | undefined {
  if (!type.startsWith('gradflow_visual_')) return;
  const op = type.slice('gradflow_visual_'.length);
  const text = (TEXT: string) => ({ type: 'text', fields: { TEXT } });
  const num = (NUM: number) => ({ type: 'math_number', fields: { NUM } });
  const names: Record<string, string> = {
    scatter: 'Scatter', bars: 'Bars', histogram: 'Distribution', heatmap: 'Heatmap', image: 'Image', matrix: 'Matrix',
  };
  if (name === 'TITLE') return text(names[op] ?? 'Chart');
  if (name === 'SERIES') return text('Series 1');
  if (name === 'X_LABEL') return text('x');
  if (name === 'Y_LABEL') return text('y');
  if (name === 'BINS') return num(10);
  if (name === 'INDEX') return num(0);
  if (op === 'point' && (name === 'X' || name === 'Y')) return num(0);
}
