export type Stroke = {
  x: number; y: number; toX: number; toY: number;
  width: number;
  /** RGB in 0..255, opacity in 0..1. */
  color: [number, number, number, number];
};

// One instanced quad per edge. A signed distance to the finite segment keeps
// round ends and fractional widths even where WebGL only supports 1px lines.
const vertex = '#version 300 es\n' + [
  'layout(location=0) in vec4 endpoints;',
  'layout(location=1) in float thickness;',
  'layout(location=2) in vec4 color;',
  'uniform vec2 viewport;',
  'uniform vec2 scale;',
  'out vec2 local;',
  'flat out vec2 size;',
  'flat out vec4 paint;',
  'void main() {',
  '  vec2 start = endpoints.xy * scale;',
  '  vec2 delta = endpoints.zw * scale - start;',
  '  float len = length(delta);',
  '  vec2 dir = len > 0.0 ? delta / len : vec2(1.0, 0.0);',
  '  float radius = thickness * 0.5 * min(scale.x, scale.y);',
  '  float pad = radius + 1.0;',
  '  local = vec2(gl_VertexID % 2 == 0 ? -pad : len + pad, gl_VertexID < 2 ? -pad : pad);',
  '  vec2 pos = start + dir * local.x + vec2(-dir.y, dir.x) * local.y;',
  '  gl_Position = vec4(pos / viewport * vec2(2.0, -2.0) + vec2(-1.0, 1.0), 0.0, 1.0);',
  '  size = vec2(len, radius);',
  '  paint = color;',
  '}',
].join('\n');

const fragment = '#version 300 es\n' + [
  'precision highp float;',
  'in vec2 local;',
  'flat in vec2 size;',
  'flat in vec4 paint;',
  'out vec4 pixel;',
  'void main() {',
  '  float dx = local.x - clamp(local.x, 0.0, size.x);',
  '  float distanceToLine = length(vec2(dx, local.y));',
  '  float coverage = clamp(size.y + 0.5 - distanceToLine, 0.0, min(1.0, 2.0 * size.y));',
  '  float alpha = paint.a * coverage;',
  '  pixel = vec4(paint.rgb * alpha, alpha);',
  '}',
].join('\n');

const MAX_SIDE = 4096;
const MAX_PIXELS = 4 * 1024 * 1024; // Each of the two RGBA surfaces is at most 16 MiB.
const CHUNK = 16384;
const STRIDE = 9;

function resize(canvas: HTMLCanvasElement, width: number, height: number) {
  // Shrink the height first when changing portrait to landscape. Otherwise
  // the intermediate buffer could exceed both the old and new pixel budgets.
  if (height < canvas.height) canvas.height = height;
  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;
}

function visible(s: Stroke) {
  return s.width > 0 && s.color[3] > 0 && Number.isFinite(s.width) && Number.isFinite(s.x) && Number.isFinite(s.y)
    && Number.isFinite(s.toX) && Number.isFinite(s.toY) && s.color.every(Number.isFinite);
}

/** Keep the displayed canvas available for 2D even if a driver rejects a shader or loses its context. */
function createGPU(surface: HTMLCanvasElement) {
  const gl = surface.getContext('webgl2', {
    alpha: true, premultipliedAlpha: true, antialias: false, depth: false, stencil: false,
    failIfMajorPerformanceCaveat: true, powerPreference: 'low-power',
  });
  if (!gl) return;
  let program: WebGLProgram | null = null;
  let buffer: WebGLBuffer | null = null;
  function dispose() {
    gl!.useProgram(null);
    gl!.deleteBuffer(buffer);
    gl!.deleteProgram(program);
    gl!.getExtension('WEBGL_lose_context')?.loseContext();
    resize(surface, 1, 1);
  }
  try {
    const info = gl.getExtension('WEBGL_debug_renderer_info');
    if (info && /swiftshader|llvmpipe|softpipe|software (rasterizer|renderer|adapter)|microsoft basic render/i.test(
      String(gl.getParameter(info.UNMASKED_RENDERER_WEBGL)))) {
      dispose();
      return;
    }
    program = gl.createProgram();
    buffer = gl.createBuffer();
    if (!program || !buffer) throw new Error('WebGL allocation failed.');
    for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]] as const) {
      const shader = gl.createShader(type);
      if (!shader) throw new Error('WebGL shader unavailable.');
      try {
        gl.shaderSource(shader, source);
        gl.compileShader(shader);
        gl.attachShader(program, shader);
      } finally { gl.deleteShader(shader); }
    }
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error('WebGL program unavailable.');
    gl.useProgram(program);
    const viewport = gl.getUniformLocation(program, 'viewport');
    const scale = gl.getUniformLocation(program, 'scale');
    const data = new Float32Array(CHUNK * STRIDE);
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.bufferData(gl.ARRAY_BUFFER, data.byteLength, gl.DYNAMIC_DRAW);
    for (const [index, count, offset] of [[0, 4, 0], [1, 1, 4], [2, 4, 5]]) {
      gl.enableVertexAttribArray(index);
      gl.vertexAttribPointer(index, count, gl.FLOAT, false, STRIDE * 4, offset * 4);
      gl.vertexAttribDivisor(index, 1);
    }
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    const flush = (count: number) => {
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, data, 0, count * STRIDE);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, count);
    };
    return {
      draw(ctx: CanvasRenderingContext2D, lines: Stroke[], sx: number, sy: number) {
        const { width, height } = ctx.canvas;
        resize(surface, width, height);
        if (gl.drawingBufferWidth !== width || gl.drawingBufferHeight !== height || gl.isContextLost()) return false;
        gl.viewport(0, 0, width, height);
        gl.uniform2f(viewport, width, height);
        gl.uniform2f(scale, sx, sy);
        gl.clear(gl.COLOR_BUFFER_BIT);
        let count = 0;
        for (const s of lines) {
          if (!visible(s)) continue;
          let i = count * STRIDE;
          data[i++] = s.x; data[i++] = s.y;
          data[i++] = s.toX; data[i++] = s.toY;
          data[i++] = s.width;
          data[i++] = s.color[0] / 255; data[i++] = s.color[1] / 255; data[i++] = s.color[2] / 255;
          data[i] = s.color[3];
          if (++count === CHUNK) { flush(count); count = 0; }
        }
        if (count) flush(count);
        if (gl.isContextLost()) return false;
        ctx.drawImage(surface, 0, 0);
        return true;
      },
      dispose,
    };
  } catch {
    dispose();
    return;
  }
}

export function edgeRenderer(canvas: HTMLCanvasElement): {
  draw: (lines: Stroke[], width: number, height: number) => void; dispose: () => void;
} {
  const ctx = canvas.getContext('2d', { alpha: true });
  let gpu: ReturnType<typeof createGPU>;
  let attempted = false;
  let disposed = false;
  return {
    draw(lines, width, height) {
      if (!ctx || disposed) return;
      if (!(width > 0 && height > 0 && Number.isFinite(width) && Number.isFinite(height))) {
        resize(canvas, 1, 1);
        ctx.clearRect(0, 0, 1, 1);
        return;
      }
      const dpr = canvas.ownerDocument.defaultView?.devicePixelRatio || 1;
      const ratio = Math.min(dpr, 2, MAX_SIDE / width, MAX_SIDE / height, Math.sqrt(MAX_PIXELS / width / height));
      resize(canvas, Math.max(1, Math.floor(width * ratio)), Math.max(1, Math.floor(height * ratio)));
      const sx = canvas.width / width, sy = canvas.height / height;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      if (!lines.length) return;
      if (!attempted) {
        attempted = true;
        try { gpu = createGPU(canvas.ownerDocument.createElement('canvas')); }
        catch { gpu = undefined; }
      }
      if (gpu) {
        try { if (gpu.draw(ctx, lines, sx, sy)) return; }
        catch { /* Continue with the same frame on Canvas2D. */ }
        gpu.dispose();
        gpu = undefined;
      }
      ctx.save();
      ctx.scale(sx, sy);
      ctx.lineCap = 'round';
      for (const s of lines) {
        if (!visible(s)) continue;
        const [r, g, b, a] = s.color;
        ctx.strokeStyle = 'rgba(' + r + ',' + g + ',' + b + ',' + a + ')';
        ctx.lineWidth = s.width;
        ctx.beginPath();
        ctx.moveTo(s.x, s.y);
        ctx.lineTo(s.toX, s.toY);
        ctx.stroke();
      }
      ctx.restore();
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      gpu?.dispose();
      gpu = undefined;
      resize(canvas, 1, 1);
      ctx?.clearRect(0, 0, 1, 1);
    },
  };
}
