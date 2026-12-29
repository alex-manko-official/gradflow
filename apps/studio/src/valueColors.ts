// A shared diverging scale for the neuron map, parameter grid and activation lenses.
// Precompute the ramp once so pixel-sized heatmaps need no per-sample string allocation.
const positive: [number, number, number] = [36, 85, 220];
const negative: [number, number, number] = [177, 46, 70];
const neutral: [number, number, number] = [112, 127, 150];
export const signRGB = (value: number) => value > 0 ? positive : value < 0 ? negative : neutral;
export const signColor = (value: number) => value < 0 ? '#b12e46' : value > 0 ? '#2455dc' : '#49566c';

const ramp = Array.from({length: 511}, (_, i) => {
  const ratio = Math.abs(i - 255) / 255;
  const rgb = signRGB(i - 255).map(v => Math.round(255 + (v - 255) * ratio));
  const [r, g, b] = rgb.map(n => n <= 10 ? n / 3294.6 : ((n / 255 + .055) / 1.055) ** 2.4);
  return {
    fill: 'rgb(' + rgb.join(',') + ')',
    text: .2126 * r + .7152 * g + .0722 * b < .179 ? '#fff' : '#000',
  };
});

export function cellPaint(value: number, peak: number) {
  if (!Number.isFinite(value)) return {fill: '#dce1eb', text: '#141c2c'};
  const t = peak ? Math.max(-1, Math.min(1, value / peak)) : 0;
  return ramp[Math.round(t * 255) + 255];
}
