import { useMemo } from 'react';
import { Heat, Measure, Slider, bounds, clamp, fmt, signColor, slot, useIndex, type LensProps, type Values } from './lensShared';

type Spatial = Extract<LensProps['layer'], {stride: number; padding:string}> |
  { type: 'globalavgpool1d' | 'globalavgpool2d' };

function channelMap(data: Values, length: number, channels: number, channel: number) {
  return Float32Array.from({ length }, (_, i) => data[i * channels + channel]);
}

function before(length: number, kernel: number, stride: number, outputs: number, same: boolean) {
  return same ? Math.floor(Math.max(0, (outputs - 1) * stride + kernel - length) / 2) : 0;
}

/** TF.js applies channels-last cross-correlation. Padding belongs to the window
 * geometry, so kernel taps beyond an image border remain selectable weights. */
export function receptiveField(p: LensProps, spec: Spatial, filter: number, channel: number, row: number, col: number) {
  const x = p.inputs[0], y = p.output!;
  const one = spec.type.endsWith('1d');
  const channels = x.shape.at(-1)!;
  const filters = y.shape.at(-1)!;
  const height = one ? 1 : x.shape[1], width = x.shape.at(-2)!;
  const global = !('stride' in spec);
  const convolution = 'kernel' in spec;
  const stride = global ? 1 : spec.stride;
  const same = !global && spec.padding === 'same';
  const size = convolution ? spec.kernel : global ? width : spec.size;
  const kh = one ? 1 : global ? height : size, kw = size;
  const outH = one || global ? 1 : y.shape[1], outW = global ? 1 : y.shape.at(-2)!;
  const top = before(height, kh, stride, outH, same);
  const left = before(width, kw, stride, outW, same);
  const x0 = col * stride - left, y0 = row * stride - top;
  const input = channelMap(x.data, height * width, channels, channel);
  const output = channelMap(y.data, outH * outW, filters, filter);
  const kernelSlot = slot(p, 'kernel'), biasSlot = slot(p, 'bias');
  const weights = p.weights[kernelSlot]?.values, grad = p.gradients[kernelSlot];
  const bias = p.weights[biasSlot]?.values[filter];
  const offset = (tap: number) => (tap * channels + channel) * filters + filter;
  const coord = (tap: number) => [y0 + Math.floor(tap / kw), x0 + tap % kw];
  const patch = new Float32Array(kh * kw);
  const kernel = new Float32Array(kh * kw);
  const gradients = grad ? new Float32Array(kh * kw) : undefined;
  let sum = 0, count = 0, winner = -1;
  for (let i = 0; i < patch.length; i++) {
    const [r, c] = coord(i);
    const valid = r >= 0 && r < height && c >= 0 && c < width;
    patch[i] = valid ? input[r * width + c] : NaN;
    if (gradients) gradients[i] = grad![offset(i)];
    if (weights) kernel[i] = weights[offset(i)];
    if (valid) {
      count++;
      if (winner < 0 || patch[i] > patch[winner]) winner = i;
      sum += patch[i] * (convolution ? kernel[i] : 1);
    }
  }
  const value = output[row * outW + col];
  const region = {
    x: Math.max(0, x0), y: Math.max(0, y0),
    width: Math.min(width, x0 + kw) - Math.max(0, x0),
    height: Math.min(height, y0 + kh) - Math.max(0, y0),
  };
  return { input, output, height, width, outH, outW, top, left, stride, kh, kw, region, convolution,
    kernelSlot, biasSlot, bias, kernel, gradients, offset, coord, patch, sum, count, winner, value };
}

type Window = ReturnType<typeof receptiveField>;

function Connections({ field, tap, choose, maximum }: {
  field: Window; tap: number; choose: (index: number) => void; maximum: boolean;
}) {
  const { patch, kernel, convolution, winner, sum, count, value } = field;
  const center = clamp(tap, patch.length);
  const start = Math.max(0, Math.min(center - 4, patch.length - 9));
  const indices = Array.from({ length: Math.min(9, patch.length) }, (_, i) => i + start);
  if (maximum && winner >= 0 && !indices.includes(winner)) {
    indices[center === start ? indices.length - 1 : 0] = winner;
    indices.sort((a, b) => a - b);
  }
  const strongest = Math.max(1e-8, ...indices.map(i => Math.abs(kernel[i])));
  const h = Math.max(76, indices.length * 28);
  const target = convolution ? sum : value;
  return <div className="lens-links">
    <div className="lens-link-key">
      <strong>{convolution ? 'Input × weight' : maximum ? 'Largest input' : 'Average of inputs'}</strong>
      <span>{patch.length > 9 ? 'Showing ' + indices.length + ' of ' + patch.length + ' taps' : 'Receptive field'}</span>
    </div>
    <div className="lens-link-body">
      <div className="lens-taps">
        {indices.map(i => (
          <button type="button" key={i} aria-pressed={i === center} onClick={() => choose(i)}
            title={'Tap [' + (Math.floor(i / field.kw) + 1) + ', ' + (i % field.kw + 1) + ']'}>
            <span>{i + 1}</span>{Number.isFinite(patch[i]) ? fmt(patch[i], 3) : 'pad'}
            {convolution && <> × <b style={{color:signColor(kernel[i])}}>{fmt(kernel[i], 3)}</b></>}
          </button>
        ))}
      </div>
      <svg viewBox={'0 0 170 ' + h} preserveAspectRatio="none" style={{ height: h }} aria-hidden="true">
        {indices.map((i, j) => {
          const y = h / indices.length * (j + .5);
          const weight = convolution ? kernel[i] : maximum ? Number(i === winner) : 1 / count;
          return <path key={i} d={`M0 ${y} C65 ${y} 95 ${h / 2} 170 ${h / 2}`}
            stroke={signColor(weight)} fill="none" strokeLinecap="round" vectorEffect="non-scaling-stroke"
            opacity={!Number.isFinite(patch[i]) || (maximum && !weight) ? .16 : i === center ? 1 : .53}
            strokeWidth={convolution ? .6 + 3.2 * Math.abs(weight) / strongest : maximum && weight ? 3 : 1.4} />;
        })}
      </svg>
      <Measure label={convolution ? 'Channel sum' : 'Output'} value={target} tint />
    </div>
  </div>;
}

export default function SpatialLens({ p }: { p: LensProps }) {
  const layer = p.layer as Spatial;
  const input = p.inputs[0], output = p.output!;
  const conv = 'kernel' in layer;
  const max = layer.type.startsWith('max');
  const global = !('stride' in layer);
  const one = layer.type.endsWith('1d');
  const channels = input.shape.at(-1)!, filters = output.shape.at(-1)!;
  const rows = one || global ? 1 : output.shape[1], cols = global ? 1 : output.shape.at(-2)!;
  const [localFilter, chooseFilter] = useIndex(filters);
  const featureScale = useMemo(() => bounds(output.data).max, [output]);
  const [plane, choosePlane] = useIndex(channels);
  const active = p.selectedWeight;
  const kernelIndex = conv && active?.slot === slot(p, 'kernel') ? active.index : undefined;
  const biasIndex = conv && active?.slot === slot(p, 'bias') ? active.index : undefined;
  const filter = kernelIndex !== undefined ? kernelIndex % filters : biasIndex ?? localFilter;
  const channel = !conv ? filter : kernelIndex === undefined ? plane : Math.floor(kernelIndex / filters) % channels;
  const [row, setRow] = useIndex(rows, Math.floor(rows / 2));
  const [col, setCol] = useIndex(cols, Math.floor(cols / 2));
  const field = useMemo(() => receptiveField(p, layer, filter, channel, row, col),
    [p.inputs, p.output, p.weights, p.gradients, layer, filter, channel, row, col]);
  const { kw, kh, kernelSlot, biasSlot, bias, kernel, patch, gradients, sum, value, count } = field;
  const [localTap, setTap] = useIndex(patch.length, conv ? 0 : max ? field.winner : 0);
  const tap = kernelIndex === undefined ? localTap : Math.floor(kernelIndex / (channels * filters));
  const setFilter = (f: number) => {
    chooseFilter(f);
    if (biasIndex !== undefined) p.onWeight(biasSlot, f);
    else if (conv && kernelSlot >= 0) p.onWeight(kernelSlot, (tap * channels + channel) * filters + f);
  };
  const setPlane = (n: number) => {
    choosePlane(n);
    if (kernelSlot >= 0) p.onWeight(kernelSlot, (tap * channels + n) * filters + filter);
  };
  const [r, c] = field.coord(tap);
  const padded = !Number.isFinite(patch[tap]);
  const gradient = p.mode === 'gradients';
  const pick = (i: number) => {
    setTap(i);
    if (conv && kernelSlot >= 0) p.onWeight(kernelSlot, field.offset(i));
  };
  const page = Math.floor(filter / 8) * 8;
  const selectedPixel = row * cols + col;
  return <>
    <div className="lens-summary">
      <b>{conv ? 'Convolution' : max ? 'Max pooling' : 'Average pooling'}</b>
      <span>{one ? kw : kh + ' × ' + kw} window{!global ? ' · stride ' + layer.stride + ' · ' + layer.padding + ' padding' : ' · all positions'}</span>
    </div>
    {filters > 1 && <div className="lens-filmstrip" aria-label="Feature maps">
      {Array.from({length:Math.min(8, filters - page)}, (_, i) => {
        const f = i + page;
        return <button type="button" key={f} onClick={() => setFilter(f)} aria-pressed={f === filter}
          aria-label={'Feature map ' + (f + 1)}>
          <Heat compact label={'Feature map ' + (f + 1)} data={channelMap(output.data, rows * cols, filters, f)}
            rows={rows} cols={cols} max={featureScale} />
          {f + 1}
        </button>;
      })}
    </div>}
    <div className="lens-controls">
      <Slider label={conv ? 'Filter' : 'Channel'} value={filter} set={setFilter} size={filters} />
      {conv && <Slider label="Input channel" value={channel} set={setPlane} size={channels} />}
      <Slider label="Output row" value={row} set={setRow} size={rows} />
      <Slider label={one ? 'Output step' : 'Output column'} value={col} set={setCol} size={cols} />
    </div>
    <div className="lens-grids">
      <Heat label={'Input · ch ' + (channel + 1)} rows={field.height} cols={field.width} data={field.input}
        region={field.region} selected={padded ? undefined : r * field.width + c} onPick={i => {
          const x = i % field.width, y = Math.floor(i / field.width);
          setRow(Math.round((y + field.top - (kh - 1) / 2) / field.stride));
          setCol(Math.round((x + field.left - (kw - 1) / 2) / field.stride));
        }} />
      {conv
        ? (kernelSlot >= 0 && (!gradient || gradients)
          ? <Heat label={gradient ? 'Kernel gradient' : 'Kernel'} rows={kh} cols={kw}
              data={gradient ? gradients! : kernel} selected={tap} onPick={pick} />
          : <p className="lens-note">{gradient ? 'No kernel gradient captured.' : 'No kernel captured.'}</p>)
        : <Heat label="Window" rows={kh} cols={kw} data={patch} selected={tap} onPick={pick} unavailable="Padding" />}
      <Heat label={'Output · ' + (filter + 1)} rows={rows} cols={cols} data={field.output} selected={selectedPixel}
        onPick={i => { setRow(Math.floor(i / cols)); setCol(i % cols); }} />
    </div>
    <p className="lens-note">Choose an output position to move the highlighted input window.
      {conv && ' Select a kernel cell to inspect its weight.'}</p>
    {(!conv || kernelSlot >= 0) && <>
      <Connections field={field} tap={tap} choose={pick} maximum={max} />
      <div className="lens-measures">
        {conv ? <>
          <Measure label="Tap product" value={padded ? 0 : patch[tap] * kernel[tap]} tint />
          {channels > 1 && <Measure label="Other channels" value={value - sum - (bias ?? 0)} tint />}
          {bias !== undefined && <Measure label="Bias" value={bias} onClick={() => p.onWeight(biasSlot, filter)} />}
          {gradient && gradients && <Measure label="Tap gradient" value={gradients[tap]} tint />}
        </> : max
          ? <Measure label="Maximum at" value={'[' + field.coord(field.winner).map(n => n + 1).join(', ') + ']'}
              onClick={() => setTap(field.winner)} />
          : <><Measure label="Window sum" value={sum} /><Measure label="Valid inputs" value={count} /></>}
        <Measure label="Output" value={value} tint />
      </div>
    </>}
  </>;
}
