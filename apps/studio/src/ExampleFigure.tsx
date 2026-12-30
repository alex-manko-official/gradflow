import { memo, type ReactNode } from 'react';
import { loadIris, loadDigits } from '@eidovel/core';
import { COLORS } from './theme';
import startIcon from './start.svg';

// Small, deterministic illustrations. Opening the library never runs a program.
// All geometry is in a 300 × 148 view box, including labels and plot margins.
const {
  accent: green,
  training: rose,
  model: purple,
  dataset: blue,
  control: orange,
  data: teal,
  inkSoft: ink,
  rule,
  value: muted,
  events: gold,
} = COLORS;
const paper = '#fff';
const range = (n: number) => Array.from({ length: n }, (_, i) => i);
let irisData: ReturnType<typeof loadIris> | undefined;
let digits: number[][] | undefined;
function digitSamples() {
  if (!digits) {
    const data = loadDigits();
    digits = [3, 7, 9].map((n) => data.features[data.labels.indexOf(n)]);
  }
  return digits;
}

function text(x: number, y: number, value: string | number, color: string = ink, size = 11, weight = 500) {
  return (
    <text
      x={x}
      y={y}
      textAnchor="middle"
      dominantBaseline="central"
      style={{ fill: color, fontSize: size > 15 ? 18 : size > 13 ? 14 : 13, fontWeight: weight }}
    >
      {value}
    </text>
  );
}

function Caption({ items }: { items: [string, string][] }) {
  const gap = items.length === 3 ? 87 : 106;
  return (
    <>
      {items.map(([name, color], i) => (
        <g key={name} transform={'translate(' + (150 + (i - (items.length - 1) / 2) * gap) + ',15)'}>
          <circle cx={-name.length * 3.1 - 5} cy={0} r={3.5} fill={color} />
          {text(5, 0, name, ink, 10)}
        </g>
      ))}
    </>
  );
}

function Axes({ xs, ys, children }: { xs: (number | string)[]; ys: (number | string)[]; children: ReactNode }) {
  return (
    <>
      {xs.map((v, i) => {
        const x = 36 + (i * 238) / (xs.length - 1);
        return (
          <g key={i}>
            <path d={'M' + x + ' 30V120'} stroke={i === 0 ? rule : '#dce2ed'} />
            {text(x, 133, v, muted, 10)}
          </g>
        );
      })}
      {ys.map((v, i) => {
        const y = 120 - (i * 90) / (ys.length - 1);
        return (
          <g key={i}>
            <path d={'M36 ' + y + 'h238'} stroke={i === 0 ? rule : '#dce2ed'} />
            {text(21, y, v, muted, 10)}
          </g>
        );
      })}
      {children}
    </>
  );
}

function curve(values: number[], color: string, points = false, dashed = false, steps = values.length - 1) {
  const coords = values.map((v, i) => [36 + (i * 238) / steps, 120 - v * 90]);
  return (
    <g>
      <polyline
        points={coords.map((p) => p.join(',')).join(' ')}
        stroke={color}
        fill="none"
        strokeWidth="2.35"
        strokeLinejoin="round"
        strokeLinecap="round"
        strokeDasharray={dashed ? '5 4' : undefined}
      />
      {points &&
        coords.map(([x, y], i) => (
          <circle key={i} cx={x} cy={y} r={3.8} fill={color} stroke={paper} strokeWidth="1.2" />
        ))}
    </g>
  );
}

function plot(id: string) {
  switch (id) {
    case 'titanic':
      return <>
        {[0,1,2].map(r=><g key={r}>
          {text(45,40+r*34,'Fold '+(r+1),muted)}
          {[0,1,2].map(c=><rect key={c} x={83+c*65} y={24+r*34} width="60" height="25" rx="4" fill={r===c?green:blue} opacity={r===c?.91:.28}/>)}
        </g>)}
      </>;
    case 'house-prices': return plot('regression');
    case 'customer-groups': return <>
      <path d="M27 15V130H281" fill="none" stroke={rule} strokeWidth={1.4}/>
      {[blue,teal,purple].map((color,j)=><g key={j} transform={'translate('+[67,114,225][j]+' '+[102,35,78][j]+')'}>
        <ellipse rx={37} ry={23} stroke={color} fill={color} fillOpacity={.06} strokeOpacity={.45} strokeDasharray="3 3"/>
        {range(12).map(i=><circle key={i} cx={26*Math.cos(i*2.4+j)*Math.sqrt((i+2)/13)}
          cy={17*Math.sin(i*2.4+j)*Math.sqrt((i+2)/13)} r={3.1} fill={color} opacity={.8}/>)}
        <path d="M-5 0H5M0 -5V5" stroke={color} strokeWidth={2.2} strokeLinecap="round"/>
      </g>)}
    </>;
    case 'spaceship': return <>
      {[blue,purple,green].map((c,i)=><g key={i}>
        {grid(34+88*i,26,4,4,15,(r,k)=>.25+((r*k+2*i)%5)*.16,c)}
        {text(64+88*i,112,'Group '+(i+1),c)}
      </g>)}
    </>;
    case 'neural-submission': return <>
      {grid(20,35,8,8,10,(r,c)=>digitSamples()[1][r*8+c],blue)}
      <path d="M108 74H124M204 74H222" stroke={muted} strokeWidth={1.5}/>
      {box(164,74,78,'Dense',purple,40)}
      {[0,1,2].map((r)=><rect key={r} x={224} y={46+r*20} rx={3} width={r===1?52:18} height={15} fill={green} opacity={r===1?1:.4}/>)}
    </>;
    case 'digit-submission': return imageFigure('digits-cnn');
    case 'photo-submission': return <>
      {grid(38,34,8,8,10,(r,c)=>(r+c>4&&r+c<10&&Math.abs(r-c)<6)?.85:.08,green)}
      {text(200,40,'Leaf',green)}
      <rect x="150" y="52" width="102" height="16" rx="3" fill={green}/>
      <rect x="150" y="78" width="32" height="16" rx="3" fill={purple}/>
      {text(200,114,'Flower',purple)}
    </>;
    case 'iris': {
      const iris = (irisData ??= loadIris());
      return (
        <>
          <Caption
            items={[
              ['setosa', green],
              ['versicolor', blue],
              ['virginica', rose],
            ]}
          />
          <Axes xs={[1, 2, 3, 4, 5, 6, 7]} ys={[0, 1, 2, 3]}>
            {iris.features.map((row, i) => (
              <circle
                key={i}
                cx={36 + ((row[2] - 1) * 238) / 6}
                cy={120 - row[3] * 30}
                fill={[green, blue, rose][iris.labels[i]]}
                r={3.3}
                fillOpacity={0.76}
                stroke={paper}
                strokeWidth={0.45}
              />
            ))}
          </Axes>
        </>
      );
    }
    case 'regression':
      return (
        <>
          <Axes xs={[0, 1, 2, 3, 4, 5]} ys={[0, 3, 6, 9, 12]}>
            {text(91, 44, 'y = 2x + 1', green, 13)}
            {curve([1 / 12, 11 / 12], green)}
            {range(6).map((i) => (
              <circle
                key={i}
                cx={36 + (i * 238) / 5}
                cy={120 - (i * 2 + 1) * 7.5}
                r="5"
                stroke={paper}
                strokeWidth="1.7"
                fill={blue}
              />
            ))}
          </Axes>
        </>
      );
    case 'plot-gallery':
      return (
        <>
          <Caption
            items={[
              ['Round', green],
              ['Score', blue],
            ]}
          />
          <Axes xs={range(8).map((i) => i + 1)} ys={[0, 5, 10]}>
            {[2, 4, 3, 5, 6, 6, 9, 8].map((v, i) => (
              <rect
                key={i}
                x={27 + i * 34}
                y={120 - v * 9}
                width={18}
                height={v * 9}
                rx="2"
                fill={green}
                opacity=".53"
              />
            ))}
            {curve([0.2, 0.4, 0.3, 0.5, 0.6, 0.6, 0.9, 0.8], blue, true)}
          </Axes>
        </>
      );
    case 'overfitting':
      return (
        <>
          <Caption
            items={[
              ['Training', green],
              ['Validation', rose],
            ]}
          />
          <Axes xs={[0, 20, 40, 60, 80, 100]} ys={[0, 0.5, 1]}>
            <path d="M155 30V120" stroke={muted} strokeDasharray="3 4" />
            {curve(
              range(61).map((i) => 0.89 * Math.exp(-i * 0.076) + 0.04),
              green,
            )}
            {curve(
              range(61).map(
                (i) =>
                  0.7 * Math.exp(-i * 0.106) +
                  0.226 +
                  0.48 * Math.pow(Math.max(0, i - 29) / 31, 1.4) +
                  0.017 * Math.sin(i * 1.35),
              ),
              rose,
            )}
            <circle cx="155" cy="98" r="4.3" fill={rose} stroke={paper} strokeWidth="1.5" />
          </Axes>
        </>
      );
    case 'time-series':
      return (
        <>
          <Caption
            items={[
              ['Sequence', blue],
              ['Prediction', orange],
            ]}
          />
          <Axes xs={[0, 2, 4, 6, 8, 10]} ys={[-1, 0, 1]}>
            {curve(
              range(10).map((i) => 0.5 + 0.5 * Math.sin((i * Math.PI) / 2)),
              blue,
              true,
              false,
              10,
            )}
            <path d="M250 30 274 75" stroke={orange} strokeWidth="2.5" strokeDasharray="4 4" />
            <circle cx="274" cy="75" r="5" stroke={paper} strokeWidth="1.2" fill={orange} />
          </Axes>
        </>
      );
    case 'rate':
      return (
        <>
          <Caption
            items={[
              ['Learning rate', purple],
              ['Loss', green],
            ]}
          />
          <Axes xs={[0, 10, 20, 30, 40]} ys={['0', '.5', '1']}>
            {curve(
              range(41).map((i) => 0.5 + 0.46 * Math.cos((i / 40) * Math.PI)),
              purple,
            )}
            {curve(
              range(41).map(
                (i) => 0.08 + 0.82 * Math.exp(-i * 0.198) + 0.05 * Math.cos(i * 1.7) * Math.exp(-i * 0.08),
              ),
              green,
            )}
          </Axes>
        </>
      );
    case 'live-curves':
      return (
        <>
          <Caption
            items={[
              ['5 × x', blue],
              ['x²', rose],
            ]}
          />
          <Axes xs={[0, 2, 4, 6, 8, 10]} ys={[0, 50, 100]}>
            {curve(
              range(11).map((i) => i / 20),
              blue,
              true,
            )}
            {curve(
              range(11).map((i) => (i * i) / 100),
              rose,
              true,
            )}
          </Axes>
        </>
      );
    case 'resume':
      return (
        <>
          <Caption
            items={[
              ['Loss', green],
              ['Checkpoint', orange],
            ]}
          />
          <Axes xs={[0, 2, 4, 6, 8, 10]} ys={['0', '.5', '1']}>
            {curve([0.94, 0.76, 0.58, 0.48, 0.39, 0.31, 0.25, 0.19, 0.16, 0.12, 0.08], green, true)}
            <path d="M131.2 30V120" stroke={orange} strokeWidth="1.6" strokeDasharray="4 3" />
            <circle cx="131.2" cy="85" r="5" fill={orange} stroke={paper} />
            {text(174, 41, 'Epoch 4', orange)}
          </Axes>
        </>
      );
    case 'manual-training':
      return (
        <>
          <Axes xs={[-2, -1, 0, 1, 2]} ys={[0, 2, 4]}>
            {curve(
              range(41).map((i) => Math.pow((i - 20) / 20, 2)),
              purple,
            )}
            {[-1.88, -1.47, -1.02, -0.58, -0.16, 0.19, 0.45].map((x, i) => (
              <circle
                key={i}
                cx={155 + x * 59.5}
                cy={120 - x * x * 22.5}
                fill={orange}
                r={5 - i * 0.25}
                stroke={paper}
              />
            ))}
            {text(155, 43, 'Loss', purple, 12)}
          </Axes>
        </>
      );
  }
}

function grid(
  x: number,
  y: number,
  rows: number,
  cols: number,
  cell: number,
  sample: (r: number, c: number) => number,
  color: string,
  negative: string = rose,
  gap = 1,
) {
  return (
    <g transform={'translate(' + x + ',' + y + ')'}>
      {range(rows * cols).map((i) => {
        const row = Math.floor(i / cols),
          col = i % cols,
          v = sample(row, col);
        return (
          <rect
            key={i}
            x={col * cell}
            y={row * cell}
            width={cell - gap}
            height={cell - gap}
            rx={gap * 0.7}
            fill={v < 0 ? negative : color}
            fillOpacity={Math.min(1, 0.07 + Math.abs(v) * 0.93)}
          />
        );
      })}
    </g>
  );
}

function arrow(x: number, y: number, length: number, color: string = muted) {
  return (
    <path
      d={'M' + x + ' ' + y + 'h' + length + 'm-5 -5 5 5-5 5'}
      fill="none"
      stroke={color}
      strokeWidth="1.6"
      strokeLinecap="round"
      strokeLinejoin="round"
    />
  );
}

function imageFigure(id: string) {
  switch (id) {
    case 'digits-cnn':
      return digitSamples().map((row, i) => (
        <g key={i}>
          {grid(22 + i * 92, 28, 8, 8, 9, (r, c) => row[r * 8 + c], [green, blue, purple][i], rose, 0.6)}
          {text(58 + i * 92, 117, [3, 7, 9][i], ink, 13)}
        </g>
      ));
    case 'mini-unet': {
      const inside = (r: number, c: number) => Math.hypot(r - 3.5, c - 3.5) < 2.7;
      return (
        <>
          {grid(
            33,
            19,
            8,
            8,
            11,
            (r, c) => (inside(r, c) ? 0.66 : 0.05) + (0.26 * (Math.sin(r * 78 + c * 543) + 1)) / 2,
            blue,
          )}
          {arrow(132, 63, 36)}
          {grid(180, 19, 8, 8, 11, (r, c) => (inside(r, c) ? 1 : 0), green)}
          {text(77, 124, 'Input')}
          {text(224, 124, 'Mask')}
        </>
      );
    }
    case 'inside':
      return (
        <>
          {grid(
            33,
            29,
            6,
            13,
            18,
            (r, c) => Math.sin(r * 2.7 - c * 3.8) * Math.cos(c * 0.31 + r * 0.7),
            green,
            rose,
            1.4,
          )}
          {text(150, 15, 'Hidden activations')}
        </>
      );
    case 'image-classifier':
      return (
        <>
          {grid(
            26,
            26,
            12,
            12,
            8,
            (r, c) => (Math.abs(r + c - 10) < 2 || Math.abs(r - c) < 2 ? 0.88 : 0.06),
            blue,
            rose,
            0.6,
          )}
          {arrow(134, 74, 23)}
          {['A', 'B', 'C'].map((v, i) => (
            <g key={v}>
              {text(175, 46 + i * 28, v)}
              <rect x={189} y={40 + i * 28} width="87" height="12" rx="3" fill={COLORS.paperDeep} />
              <rect
                x={189}
                y={40 + i * 28}
                width={[12, 64, 11][i]}
                height="12"
                rx="3"
                fill={[purple, green, blue][i]}
              />
            </g>
          ))}
        </>
      );
    case 'custom-attention':
    case 'masked-attention': {
      const masked = id === 'masked-attention';
      return (
        <>
          {text(72, 59, masked ? 'Causal' : 'Query', ink, 12)}
          {text(72, 82, masked ? 'mask' : '× Keyᵀ', purple, 12)}
          {grid(
            131,
            18,
            6,
            6,
            19,
            (r, c) => (masked ? Number(c <= r) : 0.48 + 0.44 * Math.cos(r * 3.4 + c * 1.5)),
            masked ? teal : purple,
          )}
        </>
      );
    }
  }
}

function network(widths: number[], labels: string[], scheme: string[] = [blue, purple, green]) {
  const dx = 204 / (widths.length - 1);
  const x = (i: number) => 48 + i * dx;
  const y = (i: number, j: number) =>
    65 + (j - (widths[i] - 1) / 2) * Math.min(46, 102 / Math.max(1, widths[i] - 1));
  return (
    <>
      {widths.slice(1).map((count, i) =>
        range(count).map((b) =>
          range(widths[i]).map((a) => {
            const w = Math.sin(13 * a + 5 * b + i * 2.8 + 1);
            return (
              <line
                key={[i, a, b].join('-')}
                x1={x(i)}
                x2={x(i + 1)}
                y1={y(i, a)}
                y2={y(i + 1, b)}
                stroke={w > 0 ? green : rose}
                strokeWidth={0.85 + 1.25 * Math.abs(w)}
                opacity={0.32 + 0.41 * Math.abs(w)}
              />
            );
          }),
        ),
      )}
      {widths.map((count, i) => (
        <g key={i}>
          {range(count).map((j) => (
            <g key={j} transform={`translate(${x(i)},${y(i, j)})`}>
              <circle r={count > 5 ? 6.6 : 8} fill={paper} />
              <circle
                r={count > 5 ? 6.6 : 8}
                stroke={scheme[i]}
                fill={scheme[i]}
                fillOpacity={0.13 + 0.66 * Math.pow(Math.cos(i * 4 + j * 5), 2)}
                strokeWidth={1.6}
              />
            </g>
          ))}
          {text(x(i), 134, labels[i], muted, 10)}
        </g>
      ))}
    </>
  );
}

function box(x: number, y: number, w: number, label: string, color: string = purple, h = 28) {
  return (
    <g>
      <rect x={x - w / 2} y={y - h / 2} width={w} height={h} rx={5} fill={paper} />
      <rect
        x={x - w / 2}
        y={y - h / 2}
        width={w}
        height={h}
        rx={5}
        fill={color}
        fillOpacity=".095"
        stroke={color}
        strokeOpacity=".7"
      />
      {text(x, y, label, color, 12, 600)}
    </g>
  );
}

function diagram(id: string) {
  switch (id) {
    case 'xor':
      return network([2, 6, 2], ['Input', 'Hidden', 'Output']);
    case 'autoencoder':
      return network([4, 2, 4], ['Input', 'Code', 'Reconstruction'], [blue, orange, teal]);
    case 'dynamic-network':
      return network([2, 4, 5, 3], ['Input', 'Layer 1', 'Layer 2', 'Output'], [blue, purple, purple, green]);
    case 'two-inputs':
      return network([2, 5, 3], ['A + B', 'Shared', '2 heads'], [teal, purple, blue]);
    case 'hand-weights':
      return (
        <>
          <path d="M65 36 198 74" stroke={green} strokeWidth="2.5" />
          <path d="M65 112 198 74" stroke={COLORS.red} strokeWidth="2.5" />
          {box(54, 36, 38, 'x₁', blue)}
          {box(54, 112, 38, 'x₂', blue)}
          {text(123, 36, '+1', green, 14)}
          {text(123, 112, '−1', COLORS.red, 14)}
          {box(225, 74, 74, 'x₁ − x₂', green, 36)}
        </>
      );
    case 'multi-task':
      return (
        <>
          <path
            d="M118 74H139Q154 74 154 59V53Q154 37 170 37H192M138 74Q154 74 154 89V95Q154 111 170 111H192"
            stroke={muted}
            strokeWidth="1.7"
            fill="none"
          />
          {box(72, 74, 96, 'Encoder', purple, 40)}
          {box(231, 37, 96, 'Sum', blue, 34)}
          {box(231, 111, 96, 'Different?', green, 34)}
          {text(231, 66, 'MSE', muted, 10)}
          {text(231, 82, 'Cross-entropy', muted, 10)}
        </>
      );
    case 'residual':
    case 'residual-module': {
      const gated = id === 'residual-module';
      return (
        <>
          <path d="M36 77V31H260V77" fill="none" stroke={rose} strokeWidth="1.8" strokeLinejoin="round" />
          <path d="M36 77H260" stroke={muted} strokeWidth="1.6" />
          {gated && <path d="M73 77V116H197V77" stroke={teal} fill="none" strokeWidth="1.8" />}
          {text(150, 18, 'Skip', rose)}
          {box(36, 77, 32, 'x', blue)}
          {box(gated ? 121 : 110, 77, 62, gated ? 'Tanh' : 'Dense')}
          {gated ? box(131, 116, 76, 'Sigmoid', teal) : box(193, 77, 54, 'ReLU', orange)}
          {gated && box(197, 77, 27, '×', green)}
          {box(260, 77, 32, '+', green)}
        </>
      );
    }
    case 'shared-encoder':
      return (
        <>
          <path
            d="M45 40C88 40 77 74 127 74M45 108C88 108 77 74 127 74M173 74C223 74 212 40 255 40M173 74C223 74 212 108 255 108"
            stroke={muted}
            strokeWidth="1.7"
            fill="none"
          />
          {box(41, 40, 38, 'x₁', blue)}
          {box(41, 108, 38, 'x₂', blue)}
          {box(150, 74, 94, 'Shared W', purple, 40)}
          {box(259, 40, 38, 'y₁', green)}
          {box(259, 108, 38, 'y₂', green)}
        </>
      );
    case 'component-stack':
      return (
        <>
          {[0, 1].map((i) => (
            <g key={i} transform={'translate(' + i * 138 + ' 0)'}>
              <rect
                x="26"
                y="24"
                width="110"
                height="100"
                rx="9"
                stroke={purple}
                strokeDasharray="4 3"
                fill="none"
              />
              {box(81, 52, 84, 'Dense', purple)}
              {box(81, 96, 84, 'ReLU', rose)}
            </g>
          ))}
          {arrow(141, 74, 20)}
        </>
      );
    case 'custom-rnn':
      return (
        <>
          {range(3).map((i) => (
            <g key={i} transform={'translate(' + i * 91 + ' 0)'}>
              <path d="M59 37V110" stroke={muted} strokeWidth="1.5" />
              {box(59, 25, 40, 'x' + (i + 1), blue, 24)}
              {box(59, 74, 64, 'Tanh', purple, 32)}
              {box(59, 123, 40, 'h' + (i + 1), green, 24)}
              {i < 2 && arrow(93, 74, 22)}
            </g>
          ))}
        </>
      );
    case 'dense-from-scratch':
      return (
        <>
          {box(46, 68, 46, 'x', blue, 40)}
          {text(86, 68, '×', ink, 19)}
          {box(125, 68, 44, 'W', purple, 40)}
          {text(163, 68, '+', ink, 17)}
          {box(196, 68, 36, 'b', rose, 40)}
          {text(227, 68, '=', ink, 16)}
          {box(259, 68, 37, 'y', green, 40)}
          {text(150, 113, 'MatMul + bias', muted)}
        </>
      );
    case 'encoder-decoder':
      return (
        <>
          {box(77, 44, 106, 'Encoder', blue, 36)}
          {box(223, 44, 106, 'Decoder', purple, 36)}
          <path d="M77 62V82Q77 90 85 90H215Q223 90 223 82V62" fill="none" stroke={muted} strokeWidth="1.5" />
          {box(150, 100, 92, 'Attention', green, 36)}
        </>
      );
  }
}

function tokens(id: string) {
  switch (id) {
    case 'mini-transformer':
      return (
        <>
          {[0, 1, 2, 3].map((i) => (
            <g key={i}>
              <path
                d={'M' + (38 + i * 56) + ' 85Q' + (150 + i * 28) + ' ' + (-46 + i * 25) + ' 262 85'}
                fill="none"
                stroke={[purple, blue, rose, teal][i]}
                strokeWidth={2}
                strokeOpacity=".72"
              />
              {box(38 + i * 56, 94, 34, 'abca'[i], purple, 34)}
            </g>
          ))}
          {box(262, 94, 34, 'b', green, 34)}
          {text(122, 127, 'Context', muted)}
          {text(262, 127, 'Next', green)}
        </>
      );
    case 'attention-demo':
      return (
        <>
          {range(3).map((i) =>
            range(3).map((j) => (
              <path
                key={i + '-' + j}
                d={'M' + (60 + 90 * i) + ' 39L' + (60 + 90 * j) + ' 110'}
                stroke={i + j === 2 ? purple : blue}
                strokeWidth={i + j === 2 ? 3 : 1.3}
                opacity={i + j === 2 ? 0.86 : 0.33}
              />
            )),
          )}
          {range(3).map((i) => (
            <g key={i}>
              {box(60 + 90 * i, 31, 43, String([1, 1, 2][i]), blue)}
              {box(60 + 90 * i, 117, 43, String([2, 1, 1][i]), purple)}
            </g>
          ))}
        </>
      );
    case 'text-classification':
      return (
        <>
          {box(49, 43, 34, 'We', blue)}
          {box(112, 43, 64, 'like', blue)}
          {box(194, 43, 77, 'music', blue)}
          <path d="M49 57V76H194V57M112 57V95" stroke={muted} strokeWidth="1.4" fill="none" />
          {box(112, 108, 65, 'GRU', purple)}
          {arrow(152, 108, 26)}
          {box(228, 108, 86, 'Positive', green)}
        </>
      );
    case 'summary':
      return (
        <>
          {['3', '4', '5'].map((s, i) => (
            <g key={s}>{box(99 + 51 * i, 44, 40, s, blue, 33)}</g>
          ))}
          {text(150, 74, '↓', muted, 16)}
          {box(150, 105, 205, '{ count: 3, sum: 12 }', green, 34)}
        </>
      );
    case 'interactive':
      return (
        <>
          {box(85, 39, 48, '0', blue, 34)}
          {text(150, 39, 'XOR', purple, 14, 600)}
          {box(215, 39, 48, '1', blue, 34)}
          {['0', '1'].map((s, i) => (
            <g key={s}>
              {text(46, 86 + 26 * i, s)}
              <rect x="63" y={79 + 26 * i} width="192" height="14" rx="3" fill={COLORS.paperDeep} />
              <rect
                x="63"
                y={79 + 26 * i}
                width={i === 0 ? 7 : 185}
                height="14"
                rx="3"
                fill={i === 0 ? blue : green}
              />
            </g>
          ))}
        </>
      );
    case 'csv-workshop':
      return (
        <>
          {['hours', 'method', 'target'].map((name, col) => (
            <g key={name}>
              {[
                name,
                ...[
                  ['2', '—', '1'],
                  ['solo', 'group', 'solo'],
                  ['retry', 'pass', 'retry'],
                ][col],
              ].map((v, row) => (
                <g key={row}>
                  <rect
                    x={34 + col * 78}
                    y={21 + row * 27}
                    width="77"
                    height="26"
                    rx="2"
                    fill={row === 0 ? green : v === '—' ? 'var(--amber-soft)' : COLORS.paperDeep}
                  />
                  {text(72 + col * 78, 34 + row * 27, v, row === 0 ? paper : ink, 11)}
                </g>
              ))}
            </g>
          ))}
        </>
      );
    case 'tensor-math':
      return (
        <>
          {grid(25, 49, 2, 3, 23, (r, c) => (r * 3 + c) / 5, blue)}
          {text(113, 73, '×', ink, 18)}
          {grid(131, 38, 3, 2, 23, (r, c) => (c * 3 + r) / 5, purple)}
          {text(197, 73, '=', ink, 16)}
          {grid(
            218,
            49,
            2,
            2,
            23,
            (r, c) =>
              [
                [0.1, 0.28],
                [0.28, 1],
              ][r][c],
            green,
          )}
          {text(60, 119, '2 × 3')}
          {text(154, 119, '3 × 2')}
          {text(241, 119, '2 × 2')}
        </>
      );
    case 'save-reload':
      return (
        <>
          {box(52, 74, 68, 'Model', purple, 36)}
          {arrow(92, 74, 22)}
          {box(150, 74, 60, 'Save', green, 36)}
          {arrow(186, 74, 22)}
          {box(248, 74, 68, 'Reload', blue, 36)}
        </>
      );
    case 'starter':
      return (
        <>
          <path d="M76 61c30-27 86-27 116 0h26q6 0 6 6v32q0 6-6 6h-89l-7 7h-20l-7-7H82q-6 0-6-6Z" fill={gold} />
          {text(104, 83, 'when', paper, 14, 600)}
          <image href={startIcon} x={131} y={71} width={24} height={24}/>
          {text(187, 83, 'clicked', paper, 14, 600)}
        </>
      );
  }
}

function visionFigure(id: string) {
  const digit = (r: number, c: number) => digitSamples()[1][r * 8 + c];
  const patches = (x: number, y: number, scale: number) => range(16).map(i => {
    const row = Math.floor(i / 4), col = i % 4;
    return <g key={i}>
      {grid(x + col * (scale * 2 + 3), y + row * (scale * 2 + 3), 2, 2, scale,
        (r, c) => digit(row * 2 + r, col * 2 + c), [blue, green, purple, teal][row], rose, 0.6)}
    </g>;
  });
  const piece = (r: number, c: number) => Math.hypot(r - 3.5, c - 3.5) <= 2.7 ? 0.92 : 0;
  switch (id) {
    case 'patch-explorer':
      return <>
        {grid(33, 22, 8, 8, 11, digit, blue)}
        {arrow(134, 66, 27)}
        {patches(178, 22, 10)}
        {text(77, 128, '8 × 8')}{text(223, 128, '16 patches')}
      </>;
    case 'patch-embedding':
      return <>
        {grid(23, 45, 2, 2, 22, (r, c) => [0.2, 0.8, 1, 0.54][r * 2 + c], blue)}
        {arrow(76, 67, 19)}{box(144, 67, 79, 'xW + b', green, 36)}{arrow(194, 67, 18)}
        {grid(226, 19, 8, 3, 12, (r, c) => Math.sin(2 * r + 0.5 * c), purple)}
        {text(46, 126, 'Patch')}{text(144, 126, 'Projection')}{text(244, 126, 'Features')}
      </>;
    case 'mini-vit':
      return <>
        {patches(16, 29, 8)}{arrow(98, 65, 17)}
        {box(166, 46, 85, 'Encoder', purple, 30)}
        {box(166, 85, 85, 'Encoder', purple, 30)}
        <path d="M166 61v9" stroke={purple} strokeWidth={2}/>
        {arrow(219, 65, 17)}{box(263, 65, 34, '7', green, 34)}
        {text(52, 124, 'Patches')}{text(166, 124, 'CLS + tokens')}{text(263, 124, 'Class')}
      </>;
    case 'vit-from-scratch':
      return <>
        {['Q','K','V'].map((s, i) => <g key={s}>{box(44, 35 + 39 * i, 50, s, [blue,green,rose][i])}</g>)}
        <path d="M69 35H81L105 53M69 74H81L105 53M69 113H209L229 88M183 53H209L229 62"
          fill="none" stroke={muted} strokeWidth={1.5}/>
        {grid(105, 16, 6, 6, 13, (r, c) => Math.cos(r * 0.8 - c * 2) * 0.8, purple)}
        {grid(229, 36, 6, 4, 13, (r, c) => Math.sin(r + c), teal)}
        {text(143, 132, 'QKᵀ / √d')}{text(256, 132, 'Output')}
      </>;
    case 'attention-explorer':
      return <>
        {range(4).map(i => <g key={i}>
          {grid(18 + i * 69, 37, 4, 4, 14, (r, c) => Math.exp(-((r - i) ** 2 + (c - [1,3,2,0][i]) ** 2) / 2.4),
            [blue, purple, green, orange][i], rose, 1.4)}
          {text(46 + i * 69, 111, 'Head ' + (i + 1))}
        </g>)}
      </>;
    case 'cnn-transformer':
      return <>
        {[0,1,2].map(i => <g key={i}>
          <rect x={20 + i * 10} y={45 - i * 9} width="64" height="64" fill={paper}/>
          {grid(20 + i * 10, 45 - i * 9, 8, 8, 8, (r, c) => digit(r, c), [purple,green,blue][i])}
        </g>)}
        {arrow(116, 67, 19)}{grid(146, 36, 4, 4, 16, (r, c) => digit(r * 2, c * 2), teal)}
        {arrow(218, 67, 17)}{grid(249, 19, 8, 2, 12, (r, c) => Math.sin(r + 3 * c), purple)}
        {text(63, 130, 'Features')}{text(177, 130, 'Pool')}{text(260, 130, 'Tokens')}
      </>;
    case 'mlp-mixer':
      return <>
        {grid(27, 24, 5, 5, 18, (r,c) => r === 2 ? 1 : 0.13, green)}
        {arrow(134, 68, 32)}
        {grid(184, 24, 5, 5, 18, (r,c) => c === 2 ? 1 : 0.13, purple)}
        {text(72, 131, 'Mix tokens')}{text(229, 131, 'Mix channels')}
      </>;
    case 'mini-swin':
      return <>
        {['Local', 'Shifted', 'Merged'].map((s, i) => <g key={s} transform={'translate(' + (19 + 96 * i) + ',30)'}>
          {grid(0, 0, i === 2 ? 2 : 4, i === 2 ? 2 : 4, i === 2 ? 36 : 18,
            (r,c) => 0.15 + 0.65 * (Math.cos(r + c * 2) + 1) / 2, i === 2 ? green : blue, rose, 2)}
          {i === 0 && <path d="M35 0V70M0 35H70" stroke={ink} strokeWidth={2}/>}
          {i === 1 && <rect x={17} y={17} width={36} height={36} stroke={rose} fill="none" strokeWidth={2}/>}
          {i < 2 && arrow(77, 35, 12)}
          {text(35, 93, s)}
        </g>)}
      </>;
    case 'masked-autoencoder':
      return <>
        {grid(30, 21, 8, 8, 11, (r,c) => [1,5,7,10].includes(4 * Math.floor(r/2) + Math.floor(c/2)) ? piece(r,c) : 0, blue)}
        {arrow(135, 66, 30)}
        {grid(182, 21, 8, 8, 11, piece, green)}
        {text(74, 128, 'Visible')}{text(226, 128, 'Reconstruction')}
      </>;
    case 'vit-segmentation':
      return <>
        {grid(21, 29, 4, 4, 18, (r,c) => piece(r*2,c*2), purple, rose, 2)}
        {arrow(101, 65, 15)}{box(152, 65, 56, '2 × 2', blue)}
        {arrow(187, 65, 15)}{grid(210, 29, 8, 8, 9, piece, green)}
        {text(56, 122, 'Tokens')}{text(152, 122, 'Decode')}{text(246, 122, 'Mask')}
      </>;
    case 'custom-vision-attention':
      return <>
        {text(72, 45, 'cos(Q, K)', blue, 13, 600)}
        {text(72, 68, '+ bias', purple, 12)}
        {text(72, 91, '+ mask', teal, 12)}
        {grid(151, 19, 10, 10, 11, (r,c) => Math.abs(r-c) <= 2 ? 0.55 + 0.43 * Math.cos(r+c*4) : 0, purple)}
      </>;
    case 'architecture-comparison':
      return <>
        {grid(25, 34, 8, 8, 10, digit, blue)}
        <path d="M116 74h18l32-30h16M134 74l32 30h16" stroke={muted} strokeWidth={1.7} fill="none"/>
        {box(227, 44, 88, 'CNN', green, 35)}{box(227, 104, 88, 'ViT', purple, 35)}
      </>;
    case 'multi-task-vision':
      return <>
        {box(74, 74, 105, 'Encoder', purple, 38)}
        <path d="M126 74H149L175 37H205M149 74L175 106H211" stroke={muted} strokeWidth={1.6} fill="none"/>
        {box(239, 37, 67, 'Circle', blue, 30)}
        {grid(212, 78, 8, 8, 7, piece, green)}
      </>;
  }
}

export default memo(function ExampleFigure({ id }: { id: string }) {
  return (
    <svg viewBox="0 0 300 148" aria-hidden="true" focusable="false">
      {plot(id) ?? imageFigure(id) ?? diagram(id) ?? tokens(id) ?? visionFigure(id) ?? tokens('starter')}
    </svg>
  );
});
