import type { ChartSpec } from '@gradflow/core';
import type { HitTest } from './charts';
import { COLORS } from './theme';

type Network = NonNullable<ChartSpec['architecture']>;
type Draw = CanvasRenderingContext2D;

interface Node {
  ref: number;
  title: string;
  detail: string;
  params?: string;
  hover: string;
  parents: number[];
  level: number;
  kind: 'input' | 'layer' | 'output';
  blockId?: string;
  x: number;
  y: number;
}

const shape = (s?: number[] | null) => s?.length ? '[' + s.join(' × ') + ']' : '[?]';
const format = (n: number | null) => n === null ? '?' : n.toLocaleString('en-US');
const boxH = 62;
const rowH = 96;
const gap = 14;
const margin = 14;

/** The graph is topologically sorted. A merge sits one rank after its deepest parent. */
export function architectureLayout(network: Network, viewport: number) {
  const byId = new Map<number, Node>();
  const levels: Node[][] = [];
  function add(data: Omit<Node, 'x' | 'y'>) {
    const node: Node = { ...data, x: 0, y: 0 };
    (levels[node.level] ??= []).push(node);
    byId.set(node.ref, node);
  }

  network.inputs.forEach((s, i) => {
    const title = network.inputs.length > 1 ? 'Input ' + (i + 1) : 'Input';
    add({ ref: -i - 1, title, detail: shape(s), hover: title + '  ' + shape(s), parents: [], level: 0, kind: 'input' });
  });
  network.layers.forEach((layer, ref) => {
    const parents = layer.parents.length ? layer.parents : [ref - 1];
    const level = parents.reduce((d, p) => Math.max(d, byId.get(p)?.level ?? 0), 0) + 1;
    const inputs = parents.map(i => i < 0 ? network.inputs[-i - 1] : network.layers[i]?.output);
    const from = inputs.map(s => shape(s)).join(' + ');
    const title = (ref + 1) + '. ' + layer.name;
    const params = format(layer.params) + ' params';
    add({
      title, ref, parents, level, kind: 'layer', params, blockId: layer.blockId, detail: shape(layer.output),
      hover: [title, from + ' → ' + shape(layer.output), params, layer.blockId && 'Select source block'].filter(Boolean).join('\n'),
    });
  });
  const last = levels.length;
  network.outputs.forEach((parent, i) => {
    const title = network.outputs.length > 1 ? 'Output ' + (i + 1) : 'Output';
    const detail = shape(parent < 0 ? network.inputs[-parent - 1] : network.layers[parent]?.output);
    add({ title, detail, ref: network.layers.length + i, parents: [parent], kind: 'output', level: last,
      hover: title + '  ' + detail, blockId: byId.get(parent)?.blockId });
  });

  const columns = levels.reduce((max, row) => Math.max(max, row.length), 1);
  const boxW = Math.min(256, Math.max(130, Math.floor((viewport - 2 * margin - (columns - 1) * gap) / columns)));
  const width = Math.max(viewport, 2 * margin + columns * (gap + boxW) - gap);
  const height = rowH * levels.length - (rowH - boxH) + margin * 2;
  const parentCenter = (node: Node) =>
    node.parents.reduce((sum, ref) => sum + byId.get(ref)!.x, 0) / node.parents.length;
  for (const row of levels) {
    // Keep input/output numbering stable. Position parallel layers under their own sources.
    if (row.length > 1 && row[0].kind === 'layer') row.sort((a, b) => parentCenter(a) - parentCenter(b));
    const start = (width - row.length * (boxW + gap) + gap) / 2;
    row.forEach((node, i) => {
      node.x = start + i * (boxW + gap);
      node.y = margin + node.level * rowH;
    });
  }

  const draw = (ctx: Draw): HitTest => {
    // Residual connections run along a side track so they never cut through a layer.
    for (const node of byId.values()) node.parents.forEach((ref, i) => {
      const parent = byId.get(ref);
      if (!parent) return;
      const x0 = parent.x + boxW / 2;
      const x1 = node.x + boxW * (i + 1) / (node.parents.length + 1);
      const y0 = parent.y + boxH;
      const y1 = node.y;
      const skip = node.level > parent.level + 1;
      ctx.strokeStyle = skip ? COLORS.training : '#8091aa';
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      if (skip) {
        const rail = x0 > width / 2 ? width - 6 : 6;
        ctx.bezierCurveTo(x0, y0 + 14, rail, y0 + 6, rail, y0 + 20);
        ctx.lineTo(rail, y1 - 20);
        ctx.bezierCurveTo(rail, y1 - 6, x1, y1 - 14, x1, y1 - 2);
      } else {
        const middle = (y0 + y1) / 2;
        ctx.bezierCurveTo(x0, middle + 4, x1, middle - 4, x1, y1 - 2);
      }
      ctx.stroke();
      ctx.fillStyle = ctx.strokeStyle;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x1 - 3.5, y1 - 6);
      ctx.lineTo(x1 + 3.5, y1 - 6);
      ctx.fill();
    });

    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    for (const node of byId.values()) {
      const { x, y, kind } = node;
      const center = x + boxW / 2;
      const color = kind === 'input' ? COLORS.dataset : kind === 'output' ? COLORS.accent : COLORS.model;
      ctx.fillStyle = color + '0E';
      ctx.strokeStyle = color + '79';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(x + 0.5, y + 0.5, boxW - 1, boxH - 1, 7);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = color;
      ctx.font = '600 13px "IBM Plex Sans", sans-serif';
      ctx.fillText(node.title, center, y + (node.params ? 15 : 21), boxW - 12);
      ctx.font = '500 13px "IBM Plex Sans", sans-serif';
      ctx.fillStyle = COLORS.ink;
      ctx.fillText(node.detail, center, y + (node.params ? 32 : 41), boxW - 12);
      if (node.params) {
        ctx.fillStyle = COLORS.inkSoft;
        ctx.font = '400 13px "IBM Plex Sans", sans-serif';
        ctx.fillText(node.params, center, y + 48, boxW - 12);
      }
    }
    return (x, y) => {
      const row = levels[Math.floor((y - margin) / rowH)];
      const node = row?.find(n => x >= n.x && x <= n.x + boxW && y >= n.y && y <= n.y + boxH);
      return node && { text: node.hover, blockId: node.blockId, box: [node.x, node.y, boxW, boxH] };
    };
  };
  return { width, height, draw };
}
