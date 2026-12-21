// Light from outside the domain. Outside is open space: every line that crosses the domain carries in, at each end,
// the light that arrives along it from beyond the edge. That light comes from
//   - the sky: far away, it depends only on direction;
//   - suns: far away, small and bright (a point sun casts sharp parallel shadows);
//   - shapes: opaque rectangles and circles at any distance outside the domain, glowing or dark (walls).
// The cascade receives it at its top rays, as their adjoints: a top ray's (∂E/∂F, ∂E/∂B) is the light arriving at its
// front and back ends, integrated over its lines with the cone's weights. See docs/algorithm.md §6.
//
// Frames. Orientation 0 runs along x (u = x, v = y), orientation 1 along y (u = y, v = x), in pixel units with y down.
// A top ray starts at row y and rises R over N columns. Its back end is the point (0, y + ½), its front end
// (N, y + R + ½), and its lines are those through each end with slopes s near R / N, weighted by
// hat(N s − R) · ds / ((1 + s²) chord(s)): the same measure as the cone table. Side 0 is the light arriving at the
// back end (looking out along −u), side 1 the light arriving at the front end (looking out along +u).

import type { RGB } from './scene.ts';
import { DEFAULT_CHORDS, gaussLegendre } from './tables.ts';

/** radiance seen looking in a direction (a unit vector in pixel axes, y down) */
export type SkyFunction = (dx: number, dy: number) => RGB;

export interface Sun {
  /** toward the sun, in pixel axes (y down); need not be unit length */
  direction: readonly [number, number];
  /** irradiance: radiance × the angle the sun spans. A uniform disc of radiance S and angular radius r gives 2 r S. */
  irradiance: RGB | number;
  /** angular radius in radians. Default 0: a point, for sharp shadows. */
  radius?: number;
}

/** An opaque shape outside the domain, in the domain's pixel coordinates (the domain is [0, N] × [0, N], y down). It
 * shows `radiance` (default 0: a wall) and blocks what lies behind it. The part of a shape inside the domain is ignored:
 * draw it into the scene. */
export type Shape =
  | { kind: 'rect'; x0: number; y0: number; x1: number; y1: number; radiance?: RGB | number }
  | { kind: 'circle'; x: number; y: number; r: number; radiance?: RGB | number };

export interface Outside {
  /** the radiance of the sky: a color, or a function of the direction looked in. Default 0. */
  sky?: RGB | number | SkyFunction;
  suns?: readonly Sun[];
  shapes?: readonly Shape[];
}

/** Directions sampled around the circle to tabulate the sky (linearly interpolated between them). */
export const SKY_SAMPLES = 1024;
/** Gauss–Legendre nodes per side of a top ray's hat: the lines tested against shapes. */
export const HAT_NODES = 4;
/** Gauss–Legendre nodes per side of a top ray's hat inside a sun's disc. */
export const SUN_NODES = 2;
/** Gauss–Legendre order of the sky's integral over a top ray's hat (the cone table's). */
export const SKY_ORDER = 16;

const rgb = (c: RGB | number | undefined): RGB => (c === undefined ? [0, 0, 0] : typeof c === 'number' ? [c, c, c] : c);

export interface PreparedSun {
  /** unit direction toward the sun, pixel axes */
  dx: number;
  dy: number;
  irradiance: RGB;
  radius: number;
}

export interface PreparedShape {
  /** 0: rect (a, b, c, d) = (x0, y0, x1, y1); 1: circle (a, b, c) = (x, y, r) */
  kind: 0 | 1;
  a: number;
  b: number;
  c: number;
  d: number;
  radiance: RGB;
}

/** Light from outside, tabulated for a size N. */
export interface PreparedOutside {
  N: number;
  chords: readonly [number, number];
  /** rgb per sampled direction: SKY_SAMPLES directions at angles 2π k / SKY_SAMPLES from +x toward +y */
  sky: Float64Array;
  /** rgb per (side 2 · orientation + side, rise): the light from the sky and suns over the top ray's lines, unblocked */
  cones: Float64Array;
  suns: PreparedSun[];
  shapes: PreparedShape[];
}

const GL_SKY = gaussLegendre(SKY_ORDER);
const GL_HAT = gaussLegendre(HAT_NODES);
const GL_SUN = gaussLegendre(SUN_NODES);

/** the hat of a top ray of rise R: its slope interval, split at the peak, inside one orientation's |s| ≤ 1 */
export function hatPieces(N: number, R: number): [number, number][] {
  const lo = Math.max(-1, (R - 1) / N), hi = Math.min(1, (R + 1) / N), mid = R / N;
  const pieces: [number, number][] = [];
  if (mid > lo) pieces.push([lo, mid]);
  if (hi > mid) pieces.push([mid, hi]);
  return pieces;
}

const hat = (N: number, R: number, s: number) => Math.max(0, 1 - Math.abs(N * s - R));
const chordOf = (chords: readonly [number, number], s: number) => chords[0] + (chords[1] - chords[0]) * Math.abs(s);

/** the direction (pixel axes) of looking out of side `side` of orientation `o` along slope s */
export function outward(o: number, side: number, s: number): [number, number] {
  const sign = side ? 1 : -1, du = sign, dv = sign * s;
  return o === 0 ? [du, dv] : [dv, du];
}

/** the tabulated sky looking along (dx, dy) */
export function skyAt(table: Float64Array, dx: number, dy: number, out: number[] = [0, 0, 0]): number[] {
  const M = table.length / 3;
  let x = (Math.atan2(dy, dx) / (2 * Math.PI)) * M;
  if (x < 0) x += M;
  const i = Math.min(Math.floor(x), M - 1), f = x - i, j = (i + 1) % M;
  for (let ch = 0; ch < 3; ch++) out[ch] = table[3 * i + ch] * (1 - f) + table[3 * j + ch] * f;
  return out;
}

/** a sun's direction in orientation o's frame, looking out of `side`: its angle from the side's axis */
const sunAngle = (o: number, side: number, sun: PreparedSun) => {
  const sign = side ? 1 : -1;
  const du = o === 0 ? sun.dx : sun.dy, dv = o === 0 ? sun.dy : sun.dx;
  return Math.atan2(sign * dv, sign * du);
};

/**
 * The lines of a top ray (orientation o, side, rise R) that look at a sun, as (slope, weight) with the sun's
 * irradiance folded into the weight's rgb: the sun's light over the ray's lines is the sum of the weights.
 */
export function sunNodes(N: number, chords: readonly [number, number], o: number, side: number, R: number, sun: PreparedSun): { s: number; w: RGB }[] {
  const nodes: { s: number; w: RGB }[] = [];
  const theta = sunAngle(o, side, sun), E = sun.irradiance;
  if (sun.radius <= 0) {
    const lo = Math.atan(Math.max(-1, (R - 1) / N)), hi = Math.atan(Math.min(1, (R + 1) / N));
    if (theta < lo || theta > hi) return nodes;
    const s = Math.tan(theta);
    // on the diagonal the sun is in both orientations: half in each
    const k = (hat(N, R, s) / chordOf(chords, s)) * (Math.abs(s) >= 1 - 1e-12 ? 0.5 : 1);
    if (k > 0) nodes.push({ s, w: [E[0] * k, E[1] * k, E[2] * k] });
    return nodes;
  }
  for (const [a, b] of hatPieces(N, R)) {
    const lo = Math.max(Math.atan(a), theta - sun.radius), hi = Math.min(Math.atan(b), theta + sun.radius);
    if (hi <= lo) continue;
    for (let i = 0; i < SUN_NODES; i++) {
      const t = lo + (hi - lo) * GL_SUN.nodes[i], s = Math.tan(t);
      const k = (GL_SUN.weights[i] * (hi - lo) * hat(N, R, s)) / chordOf(chords, s) / (2 * sun.radius);
      nodes.push({ s, w: [E[0] * k, E[1] * k, E[2] * k] });
    }
  }
  return nodes;
}

/** Tabulate the light from outside for size N. `ambient` adds a uniform sky. */
export function prepareOutside(N: number, outside: Outside = {}, ambient: RGB | number = 0, chords: readonly [number, number] = DEFAULT_CHORDS): PreparedOutside {
  const amb = rgb(ambient);
  const sky = new Float64Array(3 * SKY_SAMPLES);
  const given = outside.sky;
  for (let k = 0; k < SKY_SAMPLES; k++) {
    const phi = (2 * Math.PI * k) / SKY_SAMPLES;
    const c = typeof given === 'function' ? given(Math.cos(phi), Math.sin(phi)) : rgb(given);
    for (let ch = 0; ch < 3; ch++) sky[3 * k + ch] = c[ch] + amb[ch];
  }
  const suns: PreparedSun[] = (outside.suns ?? []).map((s) => {
    const len = Math.hypot(s.direction[0], s.direction[1]);
    if (!(len > 0)) throw new RangeError('rhrc-ts: a sun needs a direction');
    return { dx: s.direction[0] / len, dy: s.direction[1] / len, irradiance: rgb(s.irradiance), radius: Math.max(0, s.radius ?? 0) };
  });
  const shapes: PreparedShape[] = (outside.shapes ?? []).map((s) =>
    s.kind === 'rect'
      ? { kind: 0, a: Math.min(s.x0, s.x1), b: Math.min(s.y0, s.y1), c: Math.max(s.x0, s.x1), d: Math.max(s.y0, s.y1), radiance: rgb(s.radiance) }
      : { kind: 1, a: s.x, b: s.y, c: Math.abs(s.r), d: 0, radiance: rgb(s.radiance) },
  );

  // the sky over each top ray's hat, by the cone table's quadrature (so a uniform sky gives exactly cone × radiance)
  const cones = new Float64Array(3 * 4 * (2 * N + 1));
  const c = [0, 0, 0];
  for (let o = 0; o < 2; o++)
    for (let side = 0; side < 2; side++)
      for (let R = -N; R <= N; R++) {
        const at = 3 * ((2 * o + side) * (2 * N + 1) + R + N);
        for (const [a, b] of hatPieces(N, R)) {
          const sum = [0, 0, 0];
          for (let i = 0; i < SKY_ORDER; i++) {
            const s = a + (b - a) * GL_SKY.nodes[i];
            const k = (GL_SKY.weights[i] * hat(N, R, s)) / ((1 + s * s) * chordOf(chords, s));
            const [dx, dy] = outward(o, side, s);
            skyAt(sky, dx, dy, c);
            for (let ch = 0; ch < 3; ch++) sum[ch] += k * c[ch];
          }
          for (let ch = 0; ch < 3; ch++) cones[at + ch] += sum[ch] * (b - a);
        }
        for (const sun of suns) for (const n of sunNodes(N, chords, o, side, R, sun)) for (let ch = 0; ch < 3; ch++) cones[at + ch] += n.w[ch];
      }
  return { N, chords, sky, cones, suns, shapes };
}

/** a shape's bounding box (u0, v0, u1, v1) in orientation o's frame */
function frameBounds(shape: PreparedShape, o: number): [number, number, number, number] {
  const [x0, y0, x1, y1] = shape.kind === 0 ? [shape.a, shape.b, shape.c, shape.d] : [shape.a - shape.c, shape.b - shape.c, shape.a + shape.c, shape.b + shape.c];
  return o === 0 ? [x0, y0, x1, y1] : [y0, x0, y1, x1];
}

/**
 * Where the line through the pivot (up, pv) with outward direction (sign, sign · s) meets a shape, as the interval of
 * its parameter t (points pivot + t · direction), or null. Coordinates are in orientation o's frame.
 */
function meet(shape: PreparedShape, o: number, up: number, pv: number, sign: number, s: number): [number, number] | null {
  if (shape.kind === 0) {
    const u0 = o === 0 ? shape.a : shape.b, v0 = o === 0 ? shape.b : shape.a;
    const u1 = o === 0 ? shape.c : shape.d, v1 = o === 0 ? shape.d : shape.c;
    let a = sign * (u0 - up), b = sign * (u1 - up);
    if (a > b) [a, b] = [b, a];
    if (s === 0) {
      if (pv < v0 || pv > v1) return null;
    } else {
      let c = (v0 - pv) / (sign * s), d = (v1 - pv) / (sign * s);
      if (c > d) [c, d] = [d, c];
      a = Math.max(a, c);
      b = Math.min(b, d);
    }
    return a <= b ? [a, b] : null;
  }
  // by the centre's distance from the line, which stays accurate in f32 far from the shape
  const wu = (o === 0 ? shape.a : shape.b) - up, wv = (o === 0 ? shape.b : shape.a) - pv, r = shape.c;
  const A = 1 + s * s, e = wv - s * wu, gap = r * r - (e * e) / A;
  if (gap < 0) return null;
  const half = Math.sqrt(gap / A), centre = (sign * (wu + s * wv)) / A;
  return [centre - half, centre + half];
}

/**
 * The shape seen first looking out from the domain along a line (index into shapes, or −1): the line through the
 * pivot (up, pv) of orientation o, looking out along (sign, sign · s). Points on it are pivot + t (sign, sign · s);
 * the domain spans t ∈ [−N, 0] in u. Light enters where the line crosses into the domain (t_e, the crossing's end
 * nearest the outside), so the shape seen is the one meeting the line beyond t_e, nearest to it. A line that misses
 * the domain counts from the ray's far end, t_e = −N.
 */
export function shapeSeen(p: PreparedOutside, o: number, up: number, pv: number, sign: number, s: number, among?: number[]): number {
  const N = p.N;
  let te = -N;
  if (s === 0) {
    if (pv >= 0 && pv <= N) te = 0;
  } else {
    const a = -pv / (sign * s), b = (N - pv) / (sign * s);
    const lo = Math.max(-N, Math.min(a, b)), hi = Math.min(0, Math.max(a, b));
    if (hi >= lo) te = hi;
  }
  let best = -1, bestKey = Infinity;
  const count = among ? among.length : p.shapes.length;
  for (let j = 0; j < count; j++) {
    const i = among ? among[j] : j;
    const m = meet(p.shapes[i], o, up, pv, sign, s);
    if (!m || m[1] <= te) continue;
    const key = Math.max(m[0], te);
    if (key < bestKey) ((bestKey = key), (best = i));
  }
  return best;
}

/**
 * The light from outside arriving at one end of a top ray, over its lines: the top ray's adjoint. Orientation o; side
 * 0 is the back end (pivot (0, pivot)), side 1 the front end (pivot (N, pivot)); rise R. With shapes, the ray's hat is
 * sampled at HAT_NODES lines per side; a line that meets a shape sees the shape instead of the sky, and a sun's lines
 * that meet one are blocked.
 */
export function entering(p: PreparedOutside, o: number, side: number, pivot: number, R: number, out: number[] = [0, 0, 0]): number[] {
  const N = p.N, at = 3 * ((2 * o + side) * (2 * N + 1) + R + N);
  for (let ch = 0; ch < 3; ch++) out[ch] = p.cones[at + ch];
  if (p.shapes.length === 0) return out;
  const sign = side ? 1 : -1, up = side ? N : 0, c = [0, 0, 0];
  // the shapes the ray's lines may meet (a conservative cull, as on the GPU: it changes no result)
  const lo = Math.max(-1, (R - 1) / N), hi = Math.min(1, (R + 1) / N);
  const among: number[] = [];
  p.shapes.forEach((shape, i) => {
    const [u0, v0, u1, v1] = frameBounds(shape, o);
    if ((side === 0 && u0 >= N) || (side === 1 && u1 <= 0)) return;
    const d0 = u0 - up, d1 = u1 - up;
    const lowest = pivot + Math.min(lo * d0, hi * d0, lo * d1, hi * d1), highest = pivot + Math.max(lo * d0, hi * d0, lo * d1, hi * d1);
    if (lowest <= v1 && highest >= v0) among.push(i);
  });
  if (among.length === 0) return out;
  for (const [a, b] of hatPieces(N, R))
    for (let i = 0; i < HAT_NODES; i++) {
      const s = a + (b - a) * GL_HAT.nodes[i];
      const seen = shapeSeen(p, o, up, pivot, sign, s, among);
      if (seen < 0) continue;
      const k = (GL_HAT.weights[i] * (b - a) * hat(N, R, s)) / ((1 + s * s) * chordOf(p.chords, s));
      const [dx, dy] = outward(o, side, s);
      skyAt(p.sky, dx, dy, c);
      const rad = p.shapes[seen].radiance;
      for (let ch = 0; ch < 3; ch++) out[ch] += k * (rad[ch] - c[ch]);
    }
  for (const sun of p.suns)
    for (const n of sunNodes(N, p.chords, o, side, R, sun))
      if (shapeSeen(p, o, up, pivot, sign, n.s, among) >= 0) for (let ch = 0; ch < 3; ch++) out[ch] -= n.w[ch];
  return out;
}

/** The light from outside along a ray leaving the point (x, y) in direction (dx, dy), pixel axes: the nearest shape
 * met beyond the domain, else the sky (suns are not included: they are delta functions; see referenceCPU). */
export function lightAlong(p: PreparedOutside, sky: SkyFunction | null, x: number, y: number, dx: number, dy: number, out: number[] = [0, 0, 0]): number[] {
  // the exit from the domain along the ray, then shapes beyond it
  let texit = Infinity;
  if (dx > 0) texit = Math.min(texit, (p.N - x) / dx);
  else if (dx < 0) texit = Math.min(texit, -x / dx);
  if (dy > 0) texit = Math.min(texit, (p.N - y) / dy);
  else if (dy < 0) texit = Math.min(texit, -y / dy);
  let best = -1, bestKey = Infinity;
  for (let i = 0; i < p.shapes.length; i++) {
    const m = meetRay(p.shapes[i], x, y, dx, dy);
    if (!m || m[1] <= texit) continue;
    const key = Math.max(m[0], texit);
    if (key < bestKey) ((bestKey = key), (best = i));
  }
  if (best >= 0) {
    const r = p.shapes[best].radiance;
    out[0] = r[0];
    out[1] = r[1];
    out[2] = r[2];
    return out;
  }
  if (sky) {
    const c = sky(dx, dy);
    out[0] = c[0];
    out[1] = c[1];
    out[2] = c[2];
    return out;
  }
  return skyAt(p.sky, dx, dy, out);
}

/** whether a ray from (x, y) along (dx, dy) meets a shape beyond the domain */
export function blockedAlong(p: PreparedOutside, x: number, y: number, dx: number, dy: number): boolean {
  let texit = Infinity;
  if (dx > 0) texit = Math.min(texit, (p.N - x) / dx);
  else if (dx < 0) texit = Math.min(texit, -x / dx);
  if (dy > 0) texit = Math.min(texit, (p.N - y) / dy);
  else if (dy < 0) texit = Math.min(texit, -y / dy);
  for (const shape of p.shapes) {
    const m = meetRay(shape, x, y, dx, dy);
    if (m && m[1] > texit) return true;
  }
  return false;
}

/** where the line (x, y) + t (dx, dy) meets a shape, in pixel axes */
function meetRay(shape: PreparedShape, x: number, y: number, dx: number, dy: number): [number, number] | null {
  if (shape.kind === 0) {
    let a = -Infinity, b = Infinity;
    for (const [p, d, lo, hi] of [
      [x, dx, shape.a, shape.c],
      [y, dy, shape.b, shape.d],
    ]) {
      if (d === 0) {
        if (p < lo || p > hi) return null;
        continue;
      }
      let c = (lo - p) / d, e = (hi - p) / d;
      if (c > e) [c, e] = [e, c];
      a = Math.max(a, c);
      b = Math.min(b, e);
    }
    return a <= b ? [a, b] : null;
  }
  const px = x - shape.a, py = y - shape.b;
  const A = dx * dx + dy * dy, B = px * dx + py * dy, C = px * px + py * py - shape.c * shape.c;
  const disc = B * B - A * C;
  if (disc < 0) return null;
  const q = Math.sqrt(disc);
  return [(-B - q) / A, (-B + q) / A];
}

/** vec4f per entry for the GPU: the cones (4 · (2N + 1)), the sky (SKY_SAMPLES), shapes (2 each), suns (2 each) */
export function packOutside(p: PreparedOutside): { data: Float32Array; shapesAt: number; sunsAt: number } {
  const N = p.N, cones = 4 * (2 * N + 1), shapesAt = cones + SKY_SAMPLES, sunsAt = shapesAt + 2 * p.shapes.length;
  const data = new Float32Array(4 * (sunsAt + 2 * p.suns.length));
  for (let i = 0; i < cones; i++) data.set(p.cones.subarray(3 * i, 3 * i + 3), 4 * i);
  for (let i = 0; i < SKY_SAMPLES; i++) data.set(p.sky.subarray(3 * i, 3 * i + 3), 4 * (cones + i));
  p.shapes.forEach((s, i) => {
    data.set([s.a, s.b, s.c, s.d, ...s.radiance, s.kind], 4 * (shapesAt + 2 * i));
  });
  p.suns.forEach((s, i) => {
    data.set([s.dx, s.dy, s.radius, 0, ...s.irradiance, 0], 4 * (sunsAt + 2 * i));
  });
  return { data, shapesAt, sunsAt };
}
