import { materials, opacityPerPixel, Presenter, RHRC, Scene, type Material, type Outside, type Precision, type RGB, type Shape, type ToneMap } from '../src/index.ts';

// ---------------------------------------------------------------- state

type Tool = 'light' | 'wall' | 'fog' | 'glow' | 'erase';
/** a pen stroke in world units (the view spans origin … origin + 1), replayed whenever the resolution changes */
interface Stroke {
  tool: Tool;
  color: RGB;
  intensity: number;
  opacity: number;
  size: number;
  points: [number, number][];
}
/** a lamp or wall of a world, in world units: drawn into the scene where it overlaps the view, lit from outside where not */
type WorldShape = ({ kind: 'rect'; x0: number; y0: number; x1: number; y1: number } | { kind: 'circle'; x: number; y: number; r: number }) & {
  light?: RGB;
  intensity?: number;
};
interface Preset {
  name: string;
  ambient?: number;
  sun?: { irradiance: number; angle: number; size?: number; haze?: number };
  draw?: (s: Scene, N: number, m: Materials) => void;
  /** lamps and walls inside and outside the view; the view pans over them (shift- or right-drag, arrow keys) */
  world?: WorldShape[];
}
/** materials at the scene's resolution (media keep their look across sizes: opacity is per 1/256 of the scene) */
interface Materials {
  light: (c: RGB | number, k?: number) => Material;
  wall: (c?: RGB | number) => Material;
  fog: (opacity: number, glow?: RGB | number) => Material;
}

const state = {
  N: 512,
  precision: 'f16' as Precision,
  tent: false,
  ambient: 0,
  ambientColor: [0.61, 0.76, 1] as RGB,
  sun: 0,
  sunAngle: 60, // degrees: 0 to the right, 90 above
  sunSize: 0.02, // angular radius, radians
  sunColor: [1, 0.85, 0.65] as RGB,
  haze: 0,
  origin: [0, 0] as [number, number], // the view's top-left, in world units
  exposure: 0.5, // stops
  tone: 'aces' as ToneMap,
  tool: 'light' as Tool,
  color: [1, 0.77, 0.54] as RGB,
  intensity: 2,
  opacity: 0.06,
  size: 6, // in 1/256 of the scene
  preset: 0,
};
let strokes: Stroke[] = [];

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const hexToRGB = (hex: string): RGB => {
  const n = parseInt(hex.slice(1), 16);
  const lin = (c: number) => ((c /= 255) <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
  return [lin((n >> 16) & 255), lin((n >> 8) & 255), lin(n & 255)];
};

// ---------------------------------------------------------------- scenes

const presets: Preset[] = [
  {
    name: 'Lamp & pillars',
    draw: (s, N, m) => {
      s.circle(0.5 * N, 0.5 * N, 0.018 * N, m.light([1, 0.78, 0.55], 6));
      for (let k = 0; k < 9; k++) {
        const a = (k / 9) * 2 * Math.PI + 0.3;
        s.circle((0.5 + 0.24 * Math.cos(a)) * N, (0.5 + 0.24 * Math.sin(a)) * N, 0.028 * N, m.wall());
      }
      s.rect(0.08 * N, 0.08 * N, 0.012 * N, 0.012 * N, m.light([0.4, 0.6, 1], 4));
    },
  },
  {
    name: 'Light through fog',
    draw: (s, N, m) => {
      s.rect(0.1 * N, 0.47 * N, 0.03 * N, 0.06 * N, m.light(1, 5));
      s.rect(0.34 * N, 0, 0.22 * N, N, m.fog(0.03));
      s.rect(0.72 * N, 0.12 * N, 0.02 * N, 0.36 * N, m.wall());
      s.rect(0.72 * N, 0.6 * N, 0.02 * N, 0.28 * N, m.wall());
    },
  },
  {
    name: 'RGB slits',
    draw: (s, N, m) => {
      const lights: RGB[] = [[1, 0.15, 0.1], [0.15, 1, 0.25], [0.2, 0.35, 1]];
      lights.forEach((c, k) => s.circle((0.12 + 0.02 * k) * N, (0.3 + 0.2 * k) * N, 0.025 * N, m.light(c, 5)));
      for (let y = 0; y < N; y++) if (Math.floor((y / N) * 14) % 3 !== 1) s.set(Math.floor(0.4 * N), y, m.wall());
    },
  },
  {
    name: 'Glowing medium',
    draw: (s, N, m) => {
      s.rect(0.2 * N, 0.3 * N, 0.18 * N, 0.4 * N, m.fog(0.25, [1, 0.5, 0.15]));
      s.rect(0.55 * N, 0.18 * N, 0.02 * N, 0.64 * N, m.wall());
      s.rect(0.78 * N, 0.46 * N, 0.04 * N, 0.04 * N, m.light([0.3, 0.55, 1], 4));
    },
  },
  {
    name: 'Sky through windows',
    ambient: 0.9,
    draw: (s, N, m) => {
      const t = Math.max(1, Math.round(0.02 * N)), a = 0.15 * N, b = 0.85 * N;
      s.rect(a, a, b - a, t, m.wall()).rect(a, b - t, b - a, t, m.wall()).rect(a, a, t, b - a, m.wall()).rect(b - t, a, t, b - a, m.wall());
      for (const [x, y, w, h] of [[0.3, 0.15, 0.08, 0.02], [0.62, 0.15, 0.08, 0.02], [0.15, 0.55, 0.02, 0.1], [0.83, 0.3, 0.02, 0.06]])
        s.rect(x * N, y * N, w * N, h * N, materials.empty);
      s.rect(0.42 * N, 0.45 * N, 0.16 * N, 0.1 * N, m.wall());
      s.rect(0.45 * N, 0.7 * N, 0.1 * N, 0.12 * N, m.fog(0.05));
    },
  },
  {
    name: 'Maze',
    draw: (s, N, m) => {
      let seed = 7;
      const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
      // R-HRC lights directly (no bounces), so a maze needs a light in many of its rooms
      const cells = 8, w = N / cells, t = Math.max(1, Math.round(N / 160));
      for (let i = 0; i <= cells; i++)
        for (let j = 0; j <= cells; j++) {
          if (rnd() < 0.4) s.rect(i * w, j * w, w + t, t, m.wall());
          if (rnd() < 0.4) s.rect(i * w, j * w, t, w + t, m.wall());
        }
      const colours: RGB[] = [[1, 0.8, 0.55], [0.45, 0.65, 1], [1, 0.4, 0.3], [0.5, 1, 0.6], [0.9, 0.5, 1]];
      for (let k = 0; k < 12; k++) {
        const i = Math.floor(rnd() * cells), j = Math.floor(rnd() * cells);
        s.circle((i + 0.3 + 0.4 * rnd()) * w, (j + 0.3 + 0.4 * rnd()) * w, w * 0.06, m.light(colours[k % colours.length], 6));
      }
    },
  },
  {
    name: 'Sunlit room',
    ambient: 0.12,
    sun: { irradiance: 2.5, angle: 62, size: 0.02, haze: 0.4 },
    world: [
      // walls with windows: three in the top wall, one at each side
      ...[[0.1, 0.1, 0.26, 0.12], [0.36, 0.1, 0.62, 0.12], [0.72, 0.1, 0.9, 0.12], [0.1, 0.1, 0.12, 0.45], [0.1, 0.55, 0.12, 0.9], [0.1, 0.88, 0.9, 0.9], [0.88, 0.1, 0.9, 0.62], [0.88, 0.72, 0.9, 0.9]].map(
        ([x0, y0, x1, y1]) => ({ kind: 'rect' as const, x0, y0, x1, y1 }),
      ),
      { kind: 'circle', x: 0.52, y: 0.5, r: 0.06 },
      { kind: 'rect', x0: 0.24, y0: 0.66, x1: 0.42, y1: 0.7 },
      // outside: a tree shading one window, a street lamp by the right-hand door
      { kind: 'circle', x: 0.55, y: -0.2, r: 0.07 },
      { kind: 'circle', x: 1.18, y: 0.8, r: 0.025, light: [1, 0.62, 0.32], intensity: 12 },
    ],
  },
  {
    name: 'World (drag to pan)',
    ambient: 0.02,
    world: (() => {
      let seed = 11;
      const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
      const shapes: WorldShape[] = [];
      const colours: RGB[] = [[1, 0.72, 0.42], [0.4, 0.6, 1], [1, 0.35, 0.3], [0.45, 1, 0.55], [0.85, 0.45, 1], [0.4, 0.95, 1], [1, 0.9, 0.5]];
      const lamps = [[0.5, 0.5], [1.45, 0.25], [-0.45, 0.8], [0.3, -0.55], [1.55, 1.45], [-0.6, -0.45], [0.85, 1.65]];
      lamps.forEach(([x, y], k) => shapes.push({ kind: 'circle', x, y, r: 0.018, light: colours[k], intensity: 4 }));
      for (let k = 0; k < 22; k++) {
        const x = -1 + 3 * rnd(), y = -1 + 3 * rnd();
        if (lamps.some(([lx, ly]) => Math.hypot(x - lx, y - ly) < 0.12)) continue;
        if (rnd() < 0.6) shapes.push({ kind: 'circle', x, y, r: 0.02 + 0.03 * rnd() });
        else if (rnd() < 0.5) shapes.push({ kind: 'rect', x0: x, y0: y, x1: x + 0.2 + 0.2 * rnd(), y1: y + 0.015 });
        else shapes.push({ kind: 'rect', x0: x, y0: y, x1: x + 0.015, y1: y + 0.2 + 0.2 * rnd() });
      }
      return shapes;
    })(),
  },
  { name: 'Empty' },
];

function materialsAt(N: number): Materials {
  return {
    light: (c, k = 1) => materials.light(c, k),
    wall: (c = 0) => materials.wall(c),
    fog: (opacity, glow = 0) => materials.medium(opacityPerPixel(opacity, N / 256), glow),
  };
}

function strokeMaterial(st: Stroke, N: number): Material {
  const m = materialsAt(N);
  switch (st.tool) {
    case 'light': return m.light(st.color, st.intensity);
    case 'wall': return m.wall();
    case 'fog': return m.fog(st.opacity);
    case 'glow': return m.fog(st.opacity, [st.color[0] * st.intensity, st.color[1] * st.intensity, st.color[2] * st.intensity]);
    case 'erase': return materials.empty;
  }
}

function drawStroke(s: Scene, st: Stroke, from = 0) {
  const N = s.size, m = strokeMaterial(st, N), w = (st.size / 256) * N, [ox, oy] = state.origin;
  const p = st.points.map(([x, y]) => [(x - ox) * N, (y - oy) * N]);
  for (let i = Math.max(from, 1); i < p.length; i++) s.line(p[i - 1][0], p[i - 1][1], p[i][0], p[i][1], w, m);
  if (p.length === 1 && from === 0) s.line(p[0][0], p[0][1], p[0][0], p[0][1], w, m);
}

const worldMaterial = (w: WorldShape) => (w.light ? materials.light(w.light, w.intensity ?? 1) : materials.wall());

function rasterise(s: Scene) {
  s.clear();
  const p = presets[state.preset], N = s.size, [ox, oy] = state.origin;
  p.draw?.(s, N, materialsAt(N));
  for (const w of p.world ?? [])
    if (w.kind === 'rect') s.rect((w.x0 - ox) * N, (w.y0 - oy) * N, (w.x1 - w.x0) * N, (w.y1 - w.y0) * N, worldMaterial(w));
    else s.circle((w.x - ox) * N, (w.y - oy) * N, w.r * N, worldMaterial(w));
  for (const st of strokes) drawStroke(s, st);
}

/** the light from outside the view: the sky (with a haze around the sun), the sun, and the world's shapes beyond the view */
function outside(N: number): Outside {
  const [ox, oy] = state.origin, shapes: Shape[] = [];
  for (const w of presets[state.preset].world ?? []) {
    const radiance = w.light ? (w.light.map((c) => c * (w.intensity ?? 1)) as unknown as RGB) : 0;
    if (w.kind === 'rect') {
      const x0 = w.x0 - ox, y0 = w.y0 - oy, x1 = w.x1 - ox, y1 = w.y1 - oy;
      if (x0 >= 0 && y0 >= 0 && x1 <= 1 && y1 <= 1) continue; // wholly in view: it is in the scene
      shapes.push({ kind: 'rect', x0: x0 * N, y0: y0 * N, x1: x1 * N, y1: y1 * N, radiance });
    } else {
      const x = w.x - ox, y = w.y - oy;
      if (x - w.r >= 0 && y - w.r >= 0 && x + w.r <= 1 && y + w.r <= 1) continue;
      shapes.push({ kind: 'circle', x: x * N, y: y * N, r: w.r * N, radiance });
    }
  }
  const a = (state.sunAngle * Math.PI) / 180, toSun: [number, number] = [Math.cos(a), -Math.sin(a)];
  const suns = state.sun > 0 ? [{ direction: toSun, irradiance: state.sunColor.map((c) => c * state.sun) as unknown as RGB, radius: state.sunSize }] : [];
  // haze: sky brightening toward the sun, as radiance (the sun's irradiance spread over about a radian)
  const haze = state.haze * state.sun, sky = ambientRGB();
  const skyFn = (dx: number, dy: number): RGB => {
    const k = haze * Math.max(0, (dx * toSun[0] + dy * toSun[1]) / Math.hypot(dx, dy)) ** 6;
    return [sky[0] + k * state.sunColor[0], sky[1] + k * state.sunColor[1], sky[2] + k * state.sunColor[2]];
  };
  return { sky: haze > 0 ? skyFn : sky, suns, shapes };
}
const relight = () => (solver?.setOutside(outside(solver.size)), (dirty = true), (timed = 0));

// ---------------------------------------------------------------- GPU

const canvas = $<HTMLCanvasElement>('view');
const fail = (msg: string) => {
  $('error').textContent = msg;
  $('error').classList.add('open');
};

const adapter = await navigator.gpu?.requestAdapter();
if (!adapter) {
  fail('This browser has no WebGPU. Try a recent Chrome, Edge, Safari or Firefox.');
  throw new Error('no WebGPU');
}
const device = await adapter.requestDevice({
  requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize },
});
device.addEventListener('uncapturederror', (e) => fail((e as GPUUncapturedErrorEvent).error.message));
device.lost.then((info) => info.reason !== 'destroyed' && fail(`The GPU device was lost: ${info.message}`));
const context = canvas.getContext('webgpu')!;
const format = navigator.gpu.getPreferredCanvasFormat();
context.configure({ device, format, alphaMode: 'opaque' });
const presenter = new Presenter(device, context, format);

let solver: RHRC | null = null;
let scene = new Scene(state.N);
let building: Promise<void> | null = null;
let dirty = true, redraw = true;

async function rebuild() {
  const { N, precision, tent } = state;
  const limits = RHRC.requiredLimits(N, precision);
  if (limits.maxBufferSize > device.limits.maxBufferSize) {
    fail(`${N}² in ${precision} needs ${(limits.maxBufferSize / 2 ** 20).toFixed(0)} MiB buffers; this GPU allows ${(device.limits.maxBufferSize / 2 ** 20).toFixed(0)} MiB.`);
    return;
  }
  $('error').classList.remove('open');
  const next = await RHRC.create(device, { size: N, precision, tent, outside: outside(N) });
  solver?.destroy();
  solver = next;
  scene = new Scene(N);
  rasterise(scene);
  timed = 0;
  dirty = true;
  layout();
}
const ensure = () => (building ??= rebuild().finally(() => (building = null)));
const current = () => solver && solver.size === state.N && solver.precision === state.precision && solver.tent === state.tent;
const ambientRGB = (): RGB => state.ambientColor.map((c) => c * state.ambient) as unknown as RGB;

function layout() {
  const r = canvas.parentElement!.getBoundingClientRect();
  const d = Math.max(64, Math.floor(Math.min(r.width, r.height) - 32));
  canvas.style.width = canvas.style.height = `${d}px`;
  canvas.width = canvas.height = Math.round(d * devicePixelRatio);
  redraw = true;
}
new ResizeObserver(layout).observe(canvas.parentElement!);

let frameMs = 0, timed = 0, inFlight = false;
async function frame() {
  requestAnimationFrame(frame);
  if (!current()) {
    void ensure();
    return;
  }
  if (inFlight || !(dirty || redraw)) return;
  const s = solver!;
  const encoder = device.createCommandEncoder();
  const t0 = performance.now(), solved = dirty;
  if (dirty) {
    s.setScene(scene);
    s.encode(encoder);
  }
  dirty = redraw = false;
  presenter.draw(s.output, { exposure: 2 ** state.exposure, toneMap: state.tone }, encoder);
  device.queue.submit([encoder.finish()]);
  inFlight = true;
  await device.queue.onSubmittedWorkDone();
  inFlight = false;
  if (solved) frameMs = frameMs ? frameMs + (performance.now() - t0 - frameMs) * 0.2 : performance.now() - t0;
  showStats();
}

async function time() {
  if (!current()) return;
  const s = solver!;
  for (let k = 0; k < 2; k++) (s.solve(), await device.queue.onSubmittedWorkDone());
  const encoder = device.createCommandEncoder(), solves = 30;
  for (let k = 0; k < solves; k++) s.encode(encoder);
  const t0 = performance.now();
  device.queue.submit([encoder.finish()]);
  await device.queue.onSubmittedWorkDone();
  timed = (performance.now() - t0) / solves;
  showStats();
}

function showStats() {
  if (!solver) return;
  $('stats').textContent =
    `${solver.size}² · ${solver.precision}${solver.tent ? ' · tent' : ''}\n` +
    `${(solver.byteSize / 2 ** 20).toFixed(0)} MiB · ${solver.dispatches} dispatches\n` +
    (timed ? `${timed.toFixed(2)} ms / solve (30 back to back)` : `${frameMs.toFixed(1)} ms / frame while drawing`) +
    (solver.outside.shapes?.length ? `\n${solver.outside.shapes.length} shapes outside the view` : '');
}

// ---------------------------------------------------------------- controls

function segmented<T extends string | number>(id: string, options: [T, string][], get: () => T, set: (v: T) => void) {
  const root = $(id), buttons: HTMLButtonElement[] = [];
  for (const [value, label] of options) {
    const b = document.createElement('button');
    b.textContent = label;
    b.onclick = () => (set(value), sync());
    root.append(b);
    buttons.push(b);
  }
  const sync = () => buttons.forEach((b, i) => b.classList.toggle('on', options[i][0] === get()));
  sync();
  return sync;
}
function slider(id: string, get: () => number, set: (v: number) => void, show: (v: number) => string) {
  const input = $<HTMLInputElement>(id), out = input.parentElement!.querySelector('output')!;
  const sync = () => ((input.value = String(get())), (out.textContent = show(get())));
  input.oninput = () => (set(Number(input.value)), sync());
  sync();
  return sync;
}

const TOOLS: [Tool, string][] = [['light', 'light'], ['wall', 'wall'], ['fog', 'fog'], ['glow', 'glow'], ['erase', 'erase']];
const syncTool = segmented('tools', TOOLS, () => state.tool, (t) => (state.tool = t));
segmented('sizes', [256, 512, 1024, 2048].map((n) => [n, String(n)] as [number, string]), () => state.N, (n) => ((state.N = n), void ensure()));
segmented('precision', [['f16', 'f16'], ['f32', 'f32']] as [Precision, string][], () => state.precision, (p) => ((state.precision = p), void ensure()));
segmented('tone', [['aces', 'aces'], ['reinhard', 'reinhard'], ['clamp', 'clamp']] as [ToneMap, string][], () => state.tone, (t) => ((state.tone = t), (redraw = true)));
const tent = $<HTMLInputElement>('tent');
tent.onchange = () => ((state.tent = tent.checked), void ensure());
slider('intensity', () => state.intensity, (v) => (state.intensity = v), (v) => v.toFixed(2));
slider('opacity', () => state.opacity, (v) => (state.opacity = v), (v) => v.toFixed(3));
const syncSize = slider('size', () => state.size, (v) => (state.size = v), (v) => String(v));
const syncAmbient = slider('ambient', () => state.ambient, (v) => ((state.ambient = v), relight()), (v) => v.toFixed(2));
const syncSun = slider('sun', () => state.sun, (v) => ((state.sun = v), relight()), (v) => v.toFixed(2));
const syncSunAngle = slider('sunAngle', () => state.sunAngle, (v) => ((state.sunAngle = v), relight()), (v) => `${v.toFixed(0)}°`);
const syncSunSize = slider('sunSize', () => state.sunSize, (v) => ((state.sunSize = v), relight()), (v) => `${((v * 180) / Math.PI).toFixed(1)}°`);
const syncHaze = slider('haze', () => state.haze, (v) => ((state.haze = v), relight()), (v) => v.toFixed(2));
slider('exposure', () => state.exposure, (v) => ((state.exposure = v), (redraw = true)), (v) => `${v > 0 ? '+' : ''}${v.toFixed(1)}`);
$<HTMLInputElement>('color').oninput = (e) => (state.color = hexToRGB((e.target as HTMLInputElement).value));
$<HTMLInputElement>('ambientColor').oninput = (e) => ((state.ambientColor = hexToRGB((e.target as HTMLInputElement).value)), relight());
$<HTMLInputElement>('sunColor').oninput = (e) => ((state.sunColor = hexToRGB((e.target as HTMLInputElement).value)), relight());
state.color = hexToRGB($<HTMLInputElement>('color').value);
state.ambientColor = hexToRGB($<HTMLInputElement>('ambientColor').value);
state.sunColor = hexToRGB($<HTMLInputElement>('sunColor').value);

const presetButtons = presets.map((p, i) => {
  const b = document.createElement('button');
  b.textContent = p.name;
  b.onclick = () => loadPreset(i);
  $('presets').append(b);
  return b;
});
function loadPreset(i: number) {
  const p = presets[i];
  state.preset = i;
  strokes = [];
  state.origin = [0, 0];
  state.ambient = p.ambient ?? 0;
  state.sun = p.sun?.irradiance ?? 0;
  if (p.sun) ((state.sunAngle = p.sun.angle), (state.sunSize = p.sun.size ?? state.sunSize), (state.haze = p.sun.haze ?? 0));
  [syncAmbient, syncSun, syncSunAngle, syncSunSize, syncHaze].forEach((sync) => sync());
  presetButtons.forEach((b, k) => b.classList.toggle('on', k === i));
  $('pan').hidden = !p.world;
  rasterise(scene);
  relight();
}
const clearStrokes = () => ((strokes = []), rasterise(scene), (dirty = true));
$('clear').onclick = clearStrokes;
$('time').onclick = () => void time();

// ---------------------------------------------------------------- drawing

let active: Stroke | null = null;
let panning: { x: number; y: number; origin: [number, number] } | null = null;
const toWorld = (e: PointerEvent): [number, number] => {
  const r = canvas.getBoundingClientRect();
  return [state.origin[0] + (e.clientX - r.left) / r.width, state.origin[1] + (e.clientY - r.top) / r.height];
};
/** move the view over the world (presets made of shapes): the scene is redrawn, and what left it lights it from outside */
function panTo(origin: [number, number]) {
  if (!presets[state.preset].world) return;
  state.origin = origin;
  rasterise(scene);
  relight();
}
canvas.addEventListener('contextmenu', (e) => e.preventDefault());
canvas.addEventListener('pointerdown', (e) => {
  canvas.setPointerCapture(e.pointerId);
  if (presets[state.preset].world && (e.shiftKey || e.button === 2 || e.button === 1)) {
    panning = { x: e.clientX, y: e.clientY, origin: [...state.origin] };
    return;
  }
  active = { tool: state.tool, color: state.color, intensity: state.intensity, opacity: state.opacity, size: state.size, points: [toWorld(e)] };
  strokes.push(active);
  drawStroke(scene, active);
  dirty = true;
  timed = 0;
});
canvas.addEventListener('pointermove', (e) => {
  if (panning) {
    const r = canvas.getBoundingClientRect();
    return panTo([panning.origin[0] - (e.clientX - panning.x) / r.width, panning.origin[1] - (e.clientY - panning.y) / r.height]);
  }
  if (!active) return;
  active.points.push(toWorld(e));
  drawStroke(scene, active, active.points.length - 1);
  dirty = true;
});
const end = () => ((active = null), (panning = null));
canvas.addEventListener('pointerup', end);
canvas.addEventListener('pointercancel', end);

document.addEventListener('keydown', (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey || e.target instanceof HTMLInputElement) return;
  const n = Number(e.key);
  if (n >= 1 && n <= TOOLS.length) return ((state.tool = TOOLS[n - 1][0]), syncTool());
  if (e.key === '[') return ((state.size = Math.max(1, state.size - 1)), syncSize());
  if (e.key === ']') return ((state.size = Math.min(40, state.size + 1)), syncSize());
  if (e.key === 'k') return ((state.tent = tent.checked = !state.tent), void ensure());
  if (e.key === 'c') return clearStrokes();
  if (e.key === 't') return void time();
  const step = e.shiftKey ? 0.2 : 0.04, arrows: Record<string, [number, number]> = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] };
  if (arrows[e.key] && presets[state.preset].world) {
    e.preventDefault();
    panTo([state.origin[0] + arrows[e.key][0], state.origin[1] + arrows[e.key][1]]);
  }
});

loadPreset(0);
await ensure();
requestAnimationFrame(frame);
Object.assign(globalThis, { rhrcDemo: { state, device, get solver() { return solver; }, time } });
