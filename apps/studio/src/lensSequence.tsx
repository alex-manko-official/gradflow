import { useMemo } from 'react';
import { Heat, Measure, Slider, percentage, slot, useIndex, type LensProps } from './lensShared';

export function AttentionLens({ p }: { p: LensProps }) {
  const attention = p.attention;
  const [, heads, queries, keys] = attention?.shape ?? [1, 1, 1, 1];
  const [head, setHead] = useIndex(heads);
  const [query, setQuery] = useIndex(queries);
  const [key, setKey] = useIndex(keys);
  const layer = p.layer;
  const causal = layer.type === 'masked_attention' ? layer.causal : p.attentionCausal;
  const mask = layer.type === 'masked_attention' ? p.inputs.at(-1) : undefined;
  const sample = useMemo(() => {
    if (!attention) return;
    const start = head * queries * keys;
    const values = new Float32Array(attention.data.subarray(start, start + queries * keys));
    if (p.attentionMask) {
      for (let i = 0; i < values.length; i++) if (!p.attentionMask.data[start + i]) values[i] = NaN;
    } else if (mask) {
      const byQuery = mask.shape.length === 3;
      for (let i = 0; i < values.length; i++) {
        const q = Math.floor(i / keys), k = i % keys;
        const hiddenQuery = !byQuery && p.inputs.length === 2 && !mask.data[q];
        if (hiddenQuery || !mask.data[byQuery ? i : k] || (causal && k > q)) values[i] = NaN;
      }
    }
    return values;
  }, [attention, head, queries, keys, causal, mask, p.inputs.length, p.attentionMask]);
  if (!sample) return <p className="lens-note">No attention scores were captured for this sample.</p>;
  let best = -1, sum = 0, visible = 0;
  for (let k = 0; k < keys; k++) {
    const score = sample[query * keys + k];
    if (!Number.isFinite(score)) continue;
    if (best < 0 || score > sample[query * keys + best]) best = k;
    sum += score;
    visible++;
  }
  const score = sample[query * keys + key];
  const width = p.output?.shape.at(-1);
  const outputRow = p.output?.shape.length === 4 ? head * queries + query : query;
  return <>
    <div className="lens-summary"><b>Attention distribution</b><span>{heads} {heads === 1 ? 'head' : 'heads'}{causal && ' · causal'}</span></div>
    <div className="lens-controls">
      <Slider label="Head" size={heads} set={setHead} value={head} />
      <Slider label="Query" size={queries} set={setQuery} value={query} />
      <Slider label="Key" size={keys} set={setKey} value={key} />
    </div>
    <div className="lens-attention">
      <Heat label="Queries ↓ · keys →" rows={queries} cols={keys} data={sample} probability
        selected={query * keys + key} onPick={i => { setQuery(Math.floor(i / keys)); setKey(i % keys); }}
        region={{ x: 0, y: query, width: keys, height: 1 }} unavailable="Masked" />
      <div>
        <div className="lens-measures">
          <Measure label={'Query ' + (query + 1) + ' → key ' + (key + 1)} value={Number.isFinite(score) ? percentage(score) : 'Masked'} />
          <Measure label="Highest weight" value={best < 0 ? 'None' : 'Key ' + (best + 1)} onClick={best < 0 ? undefined : () => setKey(best)} />
          <Measure label="Visible keys" value={visible + ' / ' + keys} />
          <Measure label="Row sum" value={sum} />
        </div>
        <Heat short label={'Weights for query ' + (query + 1)} rows={1} cols={keys}
          data={sample.subarray(query * keys, (query + 1) * keys)} selected={key} probability onPick={setKey} unavailable="Masked" />
      </div>
    </div>
    <p className="lens-note">Darker cells carry more attention for this head.{(mask || p.attentionMask) && ' Grey cells are masked.'}</p>
    {width && p.output && <Heat short label={'Output at query ' + (query + 1) +
      (p.output.shape.length === 4 ? ' · head ' + (head + 1) : ' · all heads')} rows={1} cols={width}
      data={p.output.data.subarray(outputRow * width, (outputRow + 1) * width)} />}
  </>;
}

type Recurrent = Extract<LensProps['layer'], { returnSequences: boolean }>;
const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));

/** Recover the hidden states for layers returning only a final vector. The gate
 * ordering and the GRU's reset-before update follow the engine's TF.js cells.
 * Discard the replay if its final vector disagrees with the captured sample. */
export function replay(p: LensProps, layer: Recurrent) {
  const input = p.inputs[0], output = p.output;
  const kernel = p.weights[slot(p, 'kernel')]?.values;
  const recurrent = p.weights[slot(p, 'recurrent_kernel')]?.values;
  const bias = p.weights[slot(p, 'bias')]?.values;
  if (!input || !output || !kernel || !recurrent || !bias) return;
  const [, steps, features] = input.shape;
  const { type, units } = layer;
  const gates = type === 'lstm' ? 4 : type === 'gru' ? 3 : 1;
  const cols = units * gates;
  if (kernel.length !== features * cols || recurrent.length !== units * cols ||
      bias.length !== cols || steps * (features + units) * cols > 50_000_000) return;
  const sequence = new Float32Array(units * steps);
  const names = type === 'lstm' ? ['Input gate', 'Forget gate', 'Candidate', 'Output gate', 'Cell state'] :
    type === 'gru' ? ['Update gate', 'Reset gate', 'Candidate'] : ['Pre-activation'];
  const traces = names.map(name => ({ name, values: new Float32Array(sequence.length) }));
  const gatesAt = traces.map(t => t.values);
  const cell = new Float32Array(units);
  const previous = new Float32Array(units);
  const z = new Float32Array(cols);
  for (let t = 0; t < steps; t++) {
    const start = t * units;
    z.set(bias);
    for (let k = 0; k < features; k++) {
      const x = input.data[t * features + k];
      for (let j = 0; j < cols; j++) z[j] += x * kernel[k * cols + j];
    }
    for (let k = 0; k < units; k++) {
      const end = type === 'gru' ? 2 * units : cols;
      for (let j = 0; j < end; j++) z[j] += previous[k] * recurrent[k * cols + j];
    }
    if (type === 'gru') {
      for (let k = 0; k < units; k++) {
        const reset = sigmoid(z[units + k]);
        gatesAt[1][start + k] = reset;
        const state = reset * previous[k];
        for (let j = 2 * units; j < cols; j++) z[j] += state * recurrent[k * cols + j];
      }
    }
    for (let j = 0; j < units; j++) {
      const i = start + j;
      if (type === 'gru') {
        const update = gatesAt[0][i] = sigmoid(z[j]);
        const candidate = gatesAt[2][i] = Math.tanh(z[2 * units + j]);
        previous[j] = update * previous[j] + (1 - update) * candidate;
      } else if (type === 'lstm') {
        const take = gatesAt[0][i] = sigmoid(z[j]);
        const keep = gatesAt[1][i] = sigmoid(z[units + j]);
        const candidate = gatesAt[2][i] = Math.tanh(z[2 * units + j]);
        const out = gatesAt[3][i] = sigmoid(z[3 * units + j]);
        gatesAt[4][i] = cell[j] = keep * cell[j] + take * candidate;
        previous[j] = out * Math.tanh(cell[j]);
      } else {
        gatesAt[0][i] = z[j];
        previous[j] = Math.tanh(z[j]);
      }
      sequence[i] = previous[j];
    }
  }
  const offset = sequence.length - output.data.length;
  if (offset < 0 || output.data.some((v, i) => !Number.isFinite(sequence[offset + i]) ||
      Math.abs(sequence[offset + i] - v) > 0.003)) return;
  sequence.set(output.data, offset);
  return { sequence, traces };
}

export function RecurrentLens({ p }: { p: LensProps }) {
  const layer = p.layer as Recurrent;
  const [, steps, width] = p.inputs[0].shape;
  const { units } = layer;
  const [step, setStep] = useIndex(steps, steps - 1);
  const [localUnit, chooseUnit] = useIndex(units);
  // Kernel columns contain one contiguous group of units per gate.
  const active = p.selectedWeight;
  const unit = active ? active.index % units : localUnit;
  const setUnit = (next: number) => {
    chooseUnit(next);
    if (active) p.onWeight(active.slot, active.index - unit + next);
  };
  // The host filters the list of weights on every render. Replaying a long
  // sequence is only necessary when one of the three buffers changes.
  const result = useMemo(() => replay(p, layer), [
    layer, p.inputs[0], p.output, p.weights[0]?.values, p.weights[1]?.values, p.weights[2]?.values,
  ]);
  const states = result?.sequence ?? (layer.returnSequences ? p.output?.data : undefined);
  const at = step * units + unit;
  return <>
    <div className="lens-summary"><b>Recurrent state</b><span>{steps} steps · {units} units · {layer.returnSequences ? 'full sequence' : 'final state'}</span></div>
    <div className="lens-controls">
      <Slider label="Time step" value={step} size={steps} set={setStep} />
      <Slider label="Unit" value={unit} size={units} set={setUnit} />
    </div>
    <div className="lens-grids">
      <Heat label="Input sequence" data={p.inputs[0].data} rows={steps} cols={width}
        region={{x:0, y:step, width, height:1}} onPick={i => setStep(Math.floor(i / width))} />
      <Heat label={states ? 'Hidden state · time ↓' : 'Final state'} data={states ?? p.output!.data}
        rows={states ? steps : 1} cols={units} selected={states ? at : unit}
        onPick={i => { setUnit(i % units); if (states) setStep(Math.floor(i / units)); }} />
    </div>
    {states && <div className="lens-measures">
      <Measure label="Previous state" value={step ? states[at - units] : 0} tint />
      {result?.traces.map(t => <Measure key={t.name} label={t.name} value={t.values[at]} tint />)}
      <Measure label="Hidden state" value={states[at]} tint />
    </div>}
    <p className="lens-note">{result
      ? 'Intermediate states are replayed from the captured weights and checked against the sample output.'
      : 'Only the states returned by this layer are available.'}</p>
  </>;
}

export function EmbeddingLens({ p }: { p: LensProps }) {
  const input = p.inputs[0], output = p.output!;
  const steps = input.shape[1], width = output.shape.at(-1)!;
  const [localStep, chooseStep] = useIndex(steps);
  const [localDim, chooseDim] = useIndex(width);
  const parameter = slot(p, 'embeddings');
  const active = p.selectedWeight?.slot === parameter ? p.selectedWeight.index : undefined;
  const id = active === undefined ? undefined : Math.floor(active / width);
  const match = id === undefined || input.data[localStep] === id ? localStep : input.data.indexOf(id);
  const step = match < 0 ? localStep : match;
  const dim = active === undefined || match < 0 ? localDim : active % width;
  const token = input.data[step];
  const index = token * width + dim;
  const gradients = p.gradients[parameter];
  const gradient = p.mode === 'gradients';
  const values = useMemo(() => gradient && gradients
    ? Float32Array.from({ length: steps * width }, (_, i) => gradients[input.data[Math.floor(i / width)] * width + i % width])
    : output.data, [input, output, gradients, gradient, steps, width]);
  const select = (i: number) => {
    const t = Math.floor(i / width), d = i % width;
    chooseStep(t); chooseDim(d);
    if (parameter >= 0) p.onWeight(parameter, input.data[t] * width + d);
  };
  const setStep = (t: number) => select(t * width + dim);
  const setDim = (d: number) => select(step * width + d);
  return <>
    <div className="lens-summary"><b>Embedding lookup</b><span>{steps} tokens · {width} dimensions</span></div>
    <div className="lens-controls">
      <Slider label="Time step" value={step} size={steps} set={setStep} />
      <Slider label="Dimension" value={dim} size={width} set={setDim} />
    </div>
    <Heat short label="Token IDs" data={input.data} rows={1} cols={steps} selected={step} onPick={setStep} />
    <Heat label={gradient && gradients ? 'Embedding gradients · time ↓' : 'Token vectors · time ↓'} data={values}
      rows={steps} cols={width} selected={step * width + dim} onPick={select} />
    <div className="lens-measures">
      <Measure label="Token ID" value={token} />
      <Measure label={'ID ' + token + ' · dim ' + (dim + 1)} value={output.data[step * width + dim]} tint
        onClick={parameter < 0 ? undefined : () => p.onWeight(parameter, index)} />
      {gradients && <Measure label="Gradient" value={gradients[index]} tint />}
    </div>
    <p className="lens-note">{match < 0
      ? 'Token ' + id + ' is absent from this sample. Choose a token above to inspect its embedding.'
      : 'Every occurrence of token ' + token + ' reads the same row of the embedding table.'}</p>
  </>;
}
