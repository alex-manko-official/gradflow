import { useMemo, useState } from 'react';
import { ACTIVATIONS, runFormula, type Tensor } from '@gradflow/core';
import * as tf from '@tensorflow/tfjs-core';
import { Heat, Measure, Slider, bounds, fmt, percentage, slot, useIndex, type LensProps } from './lensShared';
import { AttentionLens, EmbeddingLens, RecurrentLens } from './lensSequence';
import SpatialLens from './lensSpatial';
import './layerLens.css';

export type { LensProps } from './lensShared';

function vector(t: Tensor, i: number) {
  const size = t.shape.at(-1)!;
  return t.data.subarray(i * size, (i + 1) * size);
}

function tensorView(t: Tensor) {
  const cols = t.shape.at(-1) ?? 1;
  return { data:t.data, rows:t.data.length / cols, cols };
}

/** Per-channel parameters apply at every position. Retain the selected position when the channel changes. */
function useChannelElement(p: LensProps): [number, (i:number) => void] {
  const input = p.inputs[0], width = input.shape.at(-1)!;
  const [offset, choose] = useIndex(input.data.length);
  const active = p.selectedWeight;
  if (!active || p.weights[active.slot]?.values.length !== width) return [offset, choose];
  return [Math.floor(offset / width) * width + active.index, i => {
    choose(i);
    if (i % width !== active.index) p.onWeight(active.slot, i % width);
  }];
}

/** For softmax only the selected logit varies. The others stay fixed. */
export function activationCurve(p: LensProps, index: number, xMax: number) {
  const layer = p.layer;
  const n = 181;
  const xs = Float32Array.from({ length:n }, (_, i) => (2 * i / (n - 1) - 1) * xMax);
  if (layer.type === 'activation' && layer.name === 'softmax') {
    const input = p.inputs[0], width = input.shape.at(-1)!;
    const peers = vector(input, Math.floor(index / width));
    let maximum = -Infinity;
    for (let j = 0; j < width; j++) if (j !== index % width) maximum = Math.max(maximum, peers[j]);
    let sum = 0;
    for (let j = 0; j < width; j++) if (j !== index % width) sum += Math.exp(peers[j] - maximum);
    return Float32Array.from(xs, x => 1 / (1 + sum * Math.exp(maximum - x)));
  }
  if (layer.type === 'activation' && layer.name !== 'gelu') {
    return Float32Array.from(xs, x => {
      switch (layer.name) {
        case 'relu': return Math.max(0, x);
        case 'leaky_relu': return x >= 0 ? x : x * 0.01;
        case 'tanh': return Math.tanh(x);
        case 'sigmoid': return 1 / (1 + Math.exp(-x));
        case 'elu': return x >= 0 ? x : Math.expm1(x);
        default: return x;
      }
    });
  }
  const weights = p.weights[slot(p, 'coefficient')]?.values;
  if (layer.type === 'formula_activation' && layer.formula.includes('weight') && !weights) return;
  return tf.tidy(() => {
    const x = tf.tensor1d(xs);
    const y = layer.type === 'formula_activation'
      ? runFormula(layer.formula, {x, weight: weights ? tf.scalar(weights[index % weights.length]) : undefined})
      : tf.mul(tf.mul(x, 0.5), tf.add(1, tf.erf(tf.div(x, Math.SQRT2))));
    return new Float32Array(y.dataSync());
  });
}

function ActivationLens({ p }: { p: LensProps }) {
  const input = p.inputs[0], output = p.output!;
  const [index, setIndex] = useChannelElement(p);
  const x = input.data[index], y = output.data[index];
  const radius = Math.max(4, Math.ceil(Math.abs(x) * 1.14));
  const coefficient = slot(p, 'coefficient');
  const weights = p.weights[coefficient]?.values;
  const channel = weights ? index % weights.length : 0;
  const layer = p.layer;
  const name = layer.type === 'activation' ? ACTIVATIONS[layer.name] : 'Custom activation';
  const values = useMemo(() => activationCurve(p, index, radius), [p.inputs[0], p.weights, layer, radius, index]);
  const { lo, hi } = bounds(values ?? [y]);
  const min = Math.min(lo, y, 0), max = Math.max(hi, y, 0);
  const px = (value: number) => 50 + (value / radius + 1) * 218;
  const py = (value: number) => 176 - 156 * (value - min) / (max - min || 1);
  let curve = '', gap = true;
  values?.forEach((value, i) => {
    if (!Number.isFinite(value)) { gap = true; return; }
    curve += (gap ? 'M' : 'L') + px(radius * (2 * i / (values.length - 1) - 1)) + ' ' + py(value);
    gap = false;
  });
  return <>
    <div className="lens-summary"><b>{name}</b><span>Input → activation</span></div>
    <div className="lens-controls"><Slider label="Element" value={index} size={output.data.length} set={setIndex} /></div>
    {curve && <svg viewBox="0 0 506 205" className="lens-curve" role="img" aria-label={name + ' response curve'}>
      {[0,.25,.5,.75,1].map(t => <path key={t} d={'M50 ' + (20 + 156 * t) + ' h436'} stroke="var(--rule)" />)}
      <path d={`M50 ${py(0)} H486 M268 15 V180`} stroke="#9cabbd" />
      <path d={curve} stroke="var(--accent)" strokeWidth="2.4" fill="none" strokeLinejoin="round" />
      <path d={`M50 ${py(y)} H${px(x)} V176`} stroke="var(--red)" strokeDasharray="3,3" fill="none" />
      <circle cx={px(x)} cy={py(y)} r="5" fill="var(--red)" stroke="white" strokeWidth="2" />
      <text x="50" y="195">{fmt(-radius)}</text>
      <text x="268" y="195" textAnchor="middle">0</text>
      <text x="486" y="195" textAnchor="end">{fmt(radius)}</text>
      <text x="44" y="23" textAnchor="end">{fmt(max, 3)}</text>
      <text x="44" y="179" textAnchor="end">{fmt(min, 3)}</text>
    </svg>}
    <div className="lens-measures">
      <Measure label="Input" value={x} tint />
      {weights && <Measure label="Coefficient" value={weights[channel]} onClick={() => p.onWeight(coefficient, channel)} />}
      {p.mode === 'gradients' && p.gradients[coefficient] && <Measure label="Gradient" value={p.gradients[coefficient]![channel]} tint />}
      <Measure label="Output" value={y} tint />
    </div>
    {layer.type === 'activation' && layer.name === 'softmax' &&
      <p className="lens-note">Only logit {index % input.shape.at(-1)! + 1} varies along the curve. The other logits in this row stay fixed.</p>}
    <Heat short label="Activations" {...tensorView(output)} selected={index} onPick={setIndex} />
  </>;
}

function NormalizationLens({ p }: { p: LensProps }) {
  const input = p.inputs[0], output = p.output!;
  const width = input.shape.at(-1)!;
  const [i, setIndex] = useChannelElement(p);
  const channel = i % width;
  const batch = p.layer.type === 'batchnorm';
  const sample = vector(input, Math.floor(i / width));
  const read = (name:string) => p.weights[slot(p,name)]?.values[channel];
  let mean = read('moving_mean'), variance = read('moving_variance');
  if (!batch) {
    mean = 0;
    for (const value of sample) mean += value;
    mean /= width;
    variance = 0;
    for (const value of sample) variance += (value - mean) ** 2;
    variance /= width;
  }
  const standardized = mean === undefined || variance === undefined ? undefined :
    (input.data[i] - mean) / Math.sqrt(variance + 0.00001);
  return <>
    <div className="lens-summary"><b>{batch ? 'Batch normalization' : 'Layer normalization'}</b>
      <span>{batch ? 'Running statistics' : 'Statistics across features'} · channel {channel + 1}</span></div>
    <div className="lens-controls"><Slider label="Element" size={input.data.length} value={i} set={setIndex} /></div>
    <div className="lens-grids">
      <Heat label="Input" {...tensorView(input)} selected={i} onPick={setIndex} />
      <Heat label="Output" {...tensorView(output)} selected={i} onPick={setIndex} />
    </div>
    <div className="lens-measures">
      <Measure label="Mean" value={mean} />
      <Measure label="Variance" value={variance} />
      <Measure label="Normalized" value={standardized} tint />
      {['gamma','beta'].map((key,j) => {
        const s = slot(p,key);
        return s < 0 ? null : <Measure key={key} label={j ? 'Shift β' : 'Scale γ'}
          value={read(key)} onClick={() => p.onWeight(s,channel)} />;
      })}
      <Measure label="Output" value={output.data[i]} tint />
    </div>
  </>;
}

function DropoutLens({ p, rate }: { p: LensProps; rate: number }) {
  const input = p.inputs[0], output = p.output!;
  const [selected, setSelected] = useIndex(input.data.length);
  const [preview, setPreview] = useState<{ rate: number; mask: Uint8Array; dropped: number }>();
  const sample = (r: number) => {
    const mask = new Uint8Array(input.data.length);
    let dropped = 0;
    for (let i = 0; i < mask.length; i++) {
      if (Math.random() < r) dropped++;
      else mask[i] = 1;
    }
    setPreview({rate:r, mask, dropped});
  };
  // Hold the mask steady across samples and epochs. The probe always stays in inference mode.
  const scale = preview ? 1 / (1 - preview.rate) : 1;
  const values = useMemo(() => preview
    ? Float32Array.from(input.data, (x, i) => preview.mask[i] ? x * scale : 0)
    : output.data, [input, output, preview, scale]);
  const maximum = useMemo(() => Math.max(bounds(input.data).max, bounds(values).max), [input, values]);
  const { rows, cols } = tensorView(input);
  const inspect = { rows, cols, selected, onPick:setSelected };
  return <>
    <div className="lens-summary"><b>Dropout · {preview ? 'Training preview' : 'Inference'}</b>
      <span>Layer rate {percentage(rate)}</span></div>
    <div className="lens-dropout">
      {preview ? <>
        <label className="lens-slider"><span>Preview rate</span>
          <input type="range" min={0} max={99} step={1}
            value={Math.min(99, Math.round(preview.rate * 100))} aria-label="Preview rate"
            onChange={e => sample(e.currentTarget.valueAsNumber / 100)} />
          <output>{percentage(preview.rate)}</output>
        </label>
        <button type="button" onClick={() => sample(preview.rate)}>Resample</button>
        <button type="button" onClick={() => setPreview(undefined)}>Reset to inference</button>
      </> : <button type="button" onClick={() => sample(rate)}>Preview training mask</button>}
    </div>
    <p className="lens-note">{preview
      ? 'Illustration only. Green cells are kept and scaled by 1 / (1 − rate). The model and prediction stay unchanged.'
      : 'Inference passes every activation through. During training each activation has a ' +
        percentage(rate) + ' chance of being set to zero.'}</p>
    <div className="lens-controls">
      <Slider label="Element" value={selected} size={values.length} set={setSelected} />
    </div>
    <div className="lens-grids">
      <Heat label="Input" data={input.data} {...inspect} max={maximum} />
      {preview && <Heat label="Keep mask" data={preview.mask} {...inspect} />}
      <Heat label={preview ? 'Preview' : 'Output'} data={values} {...inspect} max={maximum} />
    </div>
    <div className="lens-measures">
      <Measure label="Input" value={input.data[selected]} tint />
      {preview && <>
        <Measure label="Dropped" value={preview.dropped + ' / ' + values.length} />
        <Measure label="Element" value={preview.mask[selected] ? 'Kept' : 'Dropped'} />
        <Measure label="Multiplier" value={preview.mask[selected] ? scale : 0} />
      </>}
      <Measure label={preview ? 'Preview only' : 'Output'} value={values[selected]} tint />
    </div>
  </>;
}

function OtherLens({ p }: { p: LensProps }) {
  const { layer, inputs } = p;
  const output = p.output!, input = inputs[0];
  const [selected, setSelected] = useIndex(output.data.length);
  const [part, setPart] = useIndex(inputs.length);
  const same = input.data.length === output.data.length;
  const align = same && layer.type !== 'dense' && layer.type !== 'linear';
  const [step, setStep] = useIndex(input.shape[1]);
  const masked = layer.type === 'masked_mean';
  const positional = layer.type === 'positional_encoding';
  const name = layer.type === 'merge' ? layer.op : positional ? 'Positional encoding' :
    masked ? 'Masked mean' : layer.type === 'linear' ? 'Dense' : layer.type;
  return <>
    <div className="lens-summary"><b>{name}</b>
      <span>{inputs.map(t => '[' + t.shape.slice(1).join(' × ') + ']').join(' + ')} → [{output.shape.slice(1).join(' × ')}]</span>
    </div>
    <div className="lens-controls">
      {masked ? <Slider label="Time step" value={step} size={input.shape[1]} set={setStep} />
        : <Slider label="Source" value={part} size={inputs.length} set={setPart} />}
      <Slider label="Output element" value={selected} size={output.data.length} set={setSelected} />
    </div>
    {masked && inputs[1] && <Heat short label="Mask · 1 keeps a step" rows={1} cols={inputs[1].data.length}
      data={inputs[1].data} selected={step} onPick={setStep} />}
    <div className="lens-grids">
      <Heat label="Input" {...tensorView(inputs[masked ? 0 : part])}
        selected={masked ? step * output.data.length + selected : align ? selected : undefined}
        onPick={masked ? i => { setStep(Math.floor(i / output.data.length)); setSelected(i % output.data.length); }
          : align ? setSelected : undefined} />
      <Heat label="Output" {...tensorView(output)} selected={selected} onPick={setSelected} />
    </div>
    <div className="lens-measures">
      {align && inputs.map((t, i) => <Measure key={i} label={inputs.length === 1 ? 'Input' : 'Input ' + (i + 1)}
        value={t.data[selected]} tint />)}
      {masked && <Measure label={'Step ' + (step + 1)} value={input.data[step * output.data.length + selected]} />}
      {positional && <Measure label="Position signal" value={output.data[selected] - input.data[selected]} tint />}
      <Measure label="Output" value={output.data[selected]} tint />
    </div>
    {(layer.type === 'flatten' || layer.type === 'reshape') &&
      <p className="lens-note">The shape changes while the order of the values stays the same.</p>}
  </>;
}

function Content({ p }: { p: LensProps }) {
  if (!p.inputs[0] || !p.output) return <>
    <p className="lens-note">Select an input sample to inspect this layer.</p>
  </>;
  switch (p.layer.type) {
    case 'op_matmul': return p.attention ? <AttentionLens p={p} /> : <OtherLens p={p} />;
    case 'conv1d': case 'conv2d': case 'maxpool1d': case 'maxpool2d': case 'avgpool1d': case 'avgpool2d':
    case 'globalavgpool1d': case 'globalavgpool2d': return <SpatialLens p={p} />;
    case 'attention': case 'self_attention': case 'multihead_attention': case 'masked_attention':
      return <AttentionLens p={p} />;
    case 'rnn': case 'lstm': case 'gru': return <RecurrentLens p={p} />;
    case 'embedding': return <EmbeddingLens p={p} />;
    case 'activation': case 'formula_activation': return <ActivationLens p={p} />;
    case 'batchnorm': case 'layernorm': return <NormalizationLens p={p} />;
    case 'dropout': return <DropoutLens p={p} rate={p.layer.rate} key={p.layer.rate + ':' + p.output.data.length} />;
    default: return <OtherLens p={p} />;
  }
}

export default function LayerLens(props: LensProps) {
  const selected = props.selectedWeight;
  const valid = selected && selected.index >= 0 && selected.index < props.weights[selected.slot]?.values.length;
  return <section className="layer-lens" aria-label="Layer detail">
    <Content p={valid ? props : { ...props, selectedWeight:undefined }} key={props.layer.type} />
  </section>;
}
