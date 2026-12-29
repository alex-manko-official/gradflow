import { ArrowUpRight, Terminal } from "lucide-react";
import { inputNode, opKey, type NetworkCheck } from "@gradflow/core";

// Only draw individual neurons for a fully connected chain with known widths.
// A folded, branched or spatial model should never appear to be a dense network.
function denseWidths(model?: NetworkCheck) {
  if (!model || model.problems.length || !model.order.length || !inputNode(model.order[0])) return;
  const widths: number[] = [];
  for (const [index, node] of model.order.entries()) {
    if (index && (node.parents.length !== 1 || node.parents[0] !== model.order[index - 1].id)) return;
    if (/^(relu|leaky_relu|tanh|softmax|sigmoid|gelu|elu|dropout)$/.test(opKey(node))) continue;
    if (index && !['linear', 'dense'].includes(opKey(node))) return;
    const shape = model.details.get(node.id)?.shape;
    if (shape?.length !== 1 || shape[0] < 1 || shape[0] > 24) return;
    widths.push(shape[0]);
  }
  if (widths.length >= 2 && widths.length <= 5) return widths;
}

export default function NetworkPreview({ model, open }: {model?: NetworkCheck; open: () => void}) {
  const widths = denseWidths(model);
  if (!widths) return <Terminal className="empty-glyph" size={40} strokeWidth={1.6} aria-hidden/>;
  const height = Math.max(100, Math.max(...widths) * 9 + 12);
  const layers = widths.map((count, i) => Array.from({length: count}, (_, row) => ({
    x: 14 + i * 198 / (widths.length - 1),
    y: height / 2 + (row - (count - 1) / 2) * Math.min(42, (height - 20) / Math.max(1, count - 1)),
  })));
  return <button className="network-preview" type="button" onClick={open} aria-label={'View network, layer sizes ' + widths.join(', ')}>
    <svg viewBox={'0 0 226 ' + height} width="226" aria-hidden>
      <g stroke="currentColor" strokeOpacity=".35" strokeWidth="1">
        {layers.slice(1).map((layer, i) => layer.map((to, j) => layers[i].map((from, k) =>
          <line key={[i,j,k].join('-')} x1={from.x} x2={to.x} y1={from.y} y2={to.y}/>)))}
      </g>
      {layers.map((layer, i) => layer.map(({x,y}, j) =>
        <circle key={i+'-'+j} cx={x} cy={y} r={layer.length > 10 ? 3 : 5}
          fill={i === 0 ? 'white' : 'currentColor'} stroke="currentColor" strokeWidth="1.5"/>))}
    </svg>
    <span>View network <ArrowUpRight size={16}/></span>
  </button>;
}
