// A brute-force reference for measuring the scheme's error: at every pixel, the mean over the cell (Gauss–Legendre
// points) and over directions (a uniform angular quadrature, rotated per point) of the radiance arriving along exact
// rays. Rays walk the grid cell by cell with the exact chord through each, starting with the receiver's own cell from
// the receiver to its edge. A ray that leaves the domain sees the nearest shape beyond the edge, else the sky; suns are
// traced on their own, as delta functions (or a few directions across a disc). Slow: meant for small scenes in tests
// and offline comparisons.

import type { RGB } from './scene.ts';
import { assertSize, gaussLegendre } from './tables.ts';
import { extinction } from './optics.ts';
import { blockedAlong, lightAlong, prepareOutside, type Outside } from './outside.ts';

export interface ReferenceOptions {
  /** uniform radiance entering from outside. Default 0. */
  ambient?: RGB | number;
  /** light from outside: sky, suns and shapes, as in SolveOptions. A sky function is evaluated exactly. */
  outside?: Outside;
  /** directions per receiver point. Default 2048. */
  angles?: number;
  /** Gauss–Legendre points per axis of the cell. Default 3. */
  points?: number;
  /** output the mean radiance (fluence / 2π) rather than fluence. Default true. */
  normalize?: boolean;
  /** only these pixel indices (y · N + x); the others are NaN. Default all. */
  pixels?: Iterable<number>;
}

/** rgba per pixel, row-major. Opaque pixels hold their own radiance. */
export function referenceCPU(scene: ArrayLike<number>, N: number, options: ReferenceOptions = {}): Float32Array {
  assertSize(N);
  const ambient: RGB = typeof options.ambient === 'number' ? [options.ambient, options.ambient, options.ambient] : (options.ambient ?? [0, 0, 0]);
  const outside = prepareOutside(N, options.outside ?? {}, ambient);
  const given = options.outside?.sky;
  const skyFn =
    typeof given === 'function'
      ? (dx: number, dy: number): RGB => {
          const c = given(dx, dy);
          return [c[0] + ambient[0], c[1] + ambient[1], c[2] + ambient[2]];
        }
      : null;
  const seen = [0, 0, 0];
  const angles = options.angles ?? 2048;
  const { nodes, weights } = gaussLegendre(options.points ?? 3);
  const scale = (options.normalize ?? true) ? 1 : 2 * Math.PI;
  const sigma = new Float64Array(N * N);
  for (let i = 0; i < N * N; i++) sigma[i] = extinction(scene[4 * i + 3]);
  const out = new Float32Array(4 * N * N).fill(NaN);
  const pixels = options.pixels ?? Array.from({ length: N * N }, (_, i) => i);
  const L = [0, 0, 0];

  // radiance arriving at (ox, oy) inside cell (px, py) from direction (dx, dy), added into L; `sun` traces toward a sun
  // of that irradiance instead, which only shapes and opaque pixels block
  const trace = (px: number, py: number, ox: number, oy: number, dx: number, dy: number, weight: number, sun?: RGB) => {
    let cx = px, cy = py;
    const sx = dx > 0 ? 1 : -1, sy = dy > 0 ? 1 : -1;
    const ax = Math.abs(dx), ay = Math.abs(dy);
    const tdx = ax > 1e-15 ? 1 / ax : Infinity, tdy = ay > 1e-15 ? 1 / ay : Infinity;
    let tmx = ax > 1e-15 ? (dx > 0 ? cx + 1 - ox : ox - cx) / ax : Infinity;
    let tmy = ay > 1e-15 ? (dy > 0 ? cy + 1 - oy : oy - cy) / ay : Infinity;
    let t = 0, through = weight;
    for (;;) {
      if (cx < 0 || cy < 0 || cx >= N || cy >= N) {
        if (sun) {
          if (!blockedAlong(outside, ox, oy, dx, dy)) for (let ch = 0; ch < 3; ch++) L[ch] += through * sun[ch];
        } else {
          lightAlong(outside, skyFn, ox, oy, dx, dy, seen);
          for (let ch = 0; ch < 3; ch++) L[ch] += through * seen[ch];
        }
        return;
      }
      const exit = Math.min(tmx, tmy), j = cy * N + cx, s = sigma[j];
      if (s === Infinity) {
        if (!sun) for (let ch = 0; ch < 3; ch++) L[ch] += through * scene[4 * j + ch];
        return;
      }
      if (s > 0) {
        const T = Math.exp(-s * (exit - t));
        if (!sun) for (let ch = 0; ch < 3; ch++) L[ch] += through * scene[4 * j + ch] * (1 - T);
        through *= T;
        if (through < 1e-14 * weight) return;
      }
      t = exit;
      if (tmx < tmy) ((cx += sx), (tmx += tdx));
      else ((cy += sy), (tmy += tdy));
    }
  };

  const golden = 0.6180339887498949;
  for (const p of pixels) {
    const px = p % N, py = (p / N) | 0;
    if (sigma[p] === Infinity) {
      for (let ch = 0; ch < 3; ch++) out[4 * p + ch] = scene[4 * p + ch] * scale;
      out[4 * p + 3] = 1;
      continue;
    }
    L[0] = L[1] = L[2] = 0;
    let point = 0;
    for (let i = 0; i < nodes.length; i++)
      for (let j = 0; j < nodes.length; j++, point++) {
        const w = (weights[i] * weights[j]) / angles, shift = (point * golden) % 1;
        for (let k = 0; k < angles; k++) {
          const theta = ((k + shift) * 2 * Math.PI) / angles;
          trace(px, py, px + nodes[i], py + nodes[j], Math.cos(theta), Math.sin(theta), w);
        }
        // suns: a point sun is one direction; a disc, directions spread evenly across it
        for (const sun of outside.suns) {
          const n = sun.radius > 0 ? 32 : 1, base = Math.atan2(sun.dy, sun.dx);
          const k = 1 / (n * 2 * Math.PI), e: RGB = [sun.irradiance[0] * k, sun.irradiance[1] * k, sun.irradiance[2] * k];
          for (let k = 0; k < n; k++) {
            const theta = base + (n > 1 ? sun.radius * (((k + 0.5) / n) * 2 - 1) : 0);
            trace(px, py, px + nodes[i], py + nodes[j], Math.cos(theta), Math.sin(theta), weights[i] * weights[j], e);
          }
        }
      }
    for (let ch = 0; ch < 3; ch++) out[4 * p + ch] = L[ch] * scale;
    out[4 * p + 3] = 1;
  }
  return out;
}
