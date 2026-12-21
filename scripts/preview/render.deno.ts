// The art for the demo's social preview (demo/public/preview.png), rendered by the library itself: a scene in a
// 1200×630 band of an N×N domain, tone mapped as the demo does. To rebuild the preview, from the repository root:
//   deno run --allow-read --allow-write --allow-env scripts/preview/render.deno.ts
//   "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --hide-scrollbars \
//     --force-device-scale-factor=1 --window-size=1200,630 --screenshot=demo/public/preview.png \
//     "file://$PWD/scripts/preview/card.html"
// card.html sets the title over art.png. Arguments: [N] [out.png] [exposure in stops]; the knobs P(...) read env vars.
import { deflateSync } from 'node:zlib';
import { materials, opacityPerPixel, RHRC, Scene, type Outside, type RGB, type Shape } from '../../src/index.ts';

const N = Number(Deno.args[0] ?? 2048);
const out = Deno.args[1] ?? new URL('art.png', import.meta.url).pathname;
const stops = Number(Deno.args[2] ?? -2.8);
const W = 1200, H = 630, band = H / W, oy = (1 - band) / 2;
const X = (u: number) => u * N, Y = (v: number) => (oy + v) * N, L = (d: number) => d * N;
const fog = (opacity: number, glow: RGB | number = 0) => materials.medium(opacityPerPixel(opacity, N / 256), glow);
const scale = (c: RGB, k: number) => c.map((x) => x * k) as unknown as RGB;

// ------------------------------------------------------------------ the scene (u across, v down the band, both × N)
const P = (k: string, d: number) => Number(Deno.env.get(k) ?? d); // tuning knobs
const s = new Scene(N);
const wall = materials.wall();
const t = 0.011; // wall thickness
// the top wall, at the top edge, with narrow windows on the right; a right wall with one window
const windows = [0.51, 0.63, 0.75, 0.87], w = P('WIN', 0.036);
let from = 0;
for (const a of windows) (s.rect(X(from), Y(-0.004), L(a - from), L(t), wall), (from = a + w));
s.rect(X(from), Y(-0.004), L(1 - from), L(t), wall);
s.rect(X(0.97), Y(-0.004), L(t), L(0.33), wall).rect(X(0.97), Y(0.4), L(t), L(0.2), wall);
// the hero: a warm lamp in a ring of pillars
const lamp = [P('LX', 0.32), P('LY', 0.375)], ring = 0.09;
s.circle(X(lamp[0]), Y(lamp[1]), L(0.012), materials.light([1, 0.6, 0.25], P('WARM', 14)));
for (let k = 0; k < 9; k++) {
  const a = (k / 9) * 2 * Math.PI + 0.35;
  s.circle(X(lamp[0] + ring * Math.cos(a)), Y(lamp[1] + ring * Math.sin(a)), L(0.012), wall);
}
// a cool lamp: where one lamp is hidden, the other's colour shows
s.circle(X(P('CX', 0.6)), Y(P('CY', 0.455)), L(0.009), materials.light([0.3, 0.4, 1], P('COOL', 18)));
// a glowing nebula: a participating medium, painted per pixel with a soft edge
const blobs = [[0.84, 0.3, 0.07], [0.79, 0.37, 0.05], [0.88, 0.4, 0.045]];
for (let y = Math.floor(Y(0.15)); y < Y(0.55); y++)
  for (let x = Math.floor(X(0.68)); x < X(0.97); x++) {
    let d = 0;
    for (const [bu, bv, r] of blobs) d += Math.exp(-((x / N - bu) ** 2 + (y / N - oy - bv) ** 2) / (r * r));
    if (d < 0.02) continue;
    const k = Math.min(d, 1.4);
    s.set(x, y, materials.medium(opacityPerPixel(P('NEB', 0.22) * k, N / 256), scale([1, 0.2, 0.62], P('GLOW', 1.6) * k)));
  }

// ------------------------------------------------------------------ outside: the sky, the moon, a street lamp
const sunAngle = (P('SUN_DEG', 60) * Math.PI) / 180, toSun: [number, number] = [Math.cos(sunAngle), -Math.sin(sunAngle)];
const sunColor: RGB = [0.55, 0.75, 1], skyColor: RGB = [0.35, 0.5, 1];
const shapes: Shape[] = [
  { kind: 'circle', x: X(1.05), y: Y(0.37), r: L(0.01), radiance: scale([1, 0.45, 0.15], P('STREET', 30)) }, // a street lamp
];
const outside: Outside = {
  sky: (dx, dy) => {
    const k = 0.4 * Math.max(0, (dx * toSun[0] + dy * toSun[1]) / Math.hypot(dx, dy)) ** 8;
    return [0.03 * skyColor[0] + k * sunColor[0], 0.03 * skyColor[1] + k * sunColor[1], 0.03 * skyColor[2] + k * sunColor[2]];
  },
  suns: [{ direction: toSun, irradiance: scale(sunColor, P('SUN', 2.6)), radius: P('MOON_R', 0.03) }],
  shapes,
};

// ------------------------------------------------------------------ solve and read back
const adapter = (await navigator.gpu.requestAdapter())!;
const device = await adapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize } });
const solver = await RHRC.create(device, { size: N, precision: 'f32', tent: true, outside });
solver.setScene(s);
solver.solve();
const f = await solver.read();
solver.destroy();

// ------------------------------------------------------------------ resample the band to W×H, tone map (ACES), sRGB, dither
const exposure = 2 ** stops;
const at = (x: number, y: number, c: number) => {
  // bilinear, in pixel centres
  x = Math.min(Math.max(x - 0.5, 0), N - 1);
  y = Math.min(Math.max(y - 0.5, 0), N - 1);
  const x0 = Math.floor(x), y0 = Math.floor(y), x1 = Math.min(x0 + 1, N - 1), y1 = Math.min(y0 + 1, N - 1), fx = x - x0, fy = y - y0;
  const p = (xx: number, yy: number) => f[4 * (yy * N + xx) + c];
  return (p(x0, y0) * (1 - fx) + p(x1, y0) * fx) * (1 - fy) + (p(x0, y1) * (1 - fx) + p(x1, y1) * fx) * fy;
};
const aces = (x: number) => Math.min(Math.max((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0), 1);
const srgb = (c: number) => (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055);
const px = N / W, S = 3; // source pixels per output pixel; S×S samples each
const rgb = new Uint8Array(W * H * 3);
let seed = 1;
const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
for (let j = 0; j < H; j++)
  for (let i = 0; i < W; i++)
    for (let c = 0; c < 3; c++) {
      let sum = 0;
      for (let a = 0; a < S; a++) for (let b = 0; b < S; b++) sum += at((i + (a + 0.5) / S) * px, Y(0) + (j + (b + 0.5) / S) * px, c);
      const v = srgb(aces(Math.max(sum / (S * S), 0) * exposure)) * 255 + rnd() + rnd() - 1;
      rgb[3 * (j * W + i) + c] = Math.min(255, Math.max(0, Math.round(v)));
    }

// ------------------------------------------------------------------ PNG
const crcTable = new Uint32Array(256).map((_, n) => {
  let c = n;
  for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  return c >>> 0;
});
const crc = (b: Uint8Array) => {
  let c = 0xffffffff;
  for (const x of b) c = crcTable[(c ^ x) & 255] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
};
const chunk = (type: string, data: Uint8Array) => {
  const b = new Uint8Array(12 + data.length), d = new DataView(b.buffer);
  d.setUint32(0, data.length);
  b.set(new TextEncoder().encode(type), 4);
  b.set(data, 8);
  d.setUint32(8 + data.length, crc(b.subarray(4, 8 + data.length)));
  return b;
};
const ihdr = new Uint8Array(13), dv = new DataView(ihdr.buffer);
dv.setUint32(0, W), dv.setUint32(4, H), (ihdr[8] = 8), (ihdr[9] = 2);
const raw = new Uint8Array(H * (1 + 3 * W));
for (let j = 0; j < H; j++) raw.set(rgb.subarray(3 * W * j, 3 * W * (j + 1)), j * (1 + 3 * W) + 1);
const parts = [new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', ihdr), chunk('IDAT', new Uint8Array(deflateSync(raw, { level: 9 }))), chunk('IEND', new Uint8Array())];
const png = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
parts.reduce((o, p) => (png.set(p, o), o + p.length), 0);
Deno.writeFileSync(out, png);
console.log(`wrote ${out} (${(png.length / 1024).toFixed(0)} KiB) from ${N}²`);
