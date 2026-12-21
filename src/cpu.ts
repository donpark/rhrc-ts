// The reference implementation of Reciprocal HRC: the same discretisation as the GPU solver, in double precision and
// plain loops. It is the specification the WGSL is tested against, a fallback where WebGPU is missing, and (with
// `energy`) evaluates the energy E whose gradient the merge down computes, so the adjoint can be checked by finite
// differences. See docs/algorithm.md.

import { halfOptics } from './optics.ts';
import { entering, prepareOutside, type Outside, type PreparedOutside } from './outside.ts';
import type { RGB } from './scene.ts';
import { assertSize, bendWeight, coneAt, coneTable, DEFAULT_CHORDS, MAX_BEND, rayCount, rayIndex, rowCount, rowOfSlot, touches } from './tables.ts';

export interface SolveOptions {
  /** average three bent paths at even slopes: removes the spokes of plain HRC at ½, ¼, ⅛ but blurs a little more
   * (higher mean error). Default false. */
  tent?: boolean;
  /** uniform radiance entering the domain from outside: a uniform sky, added to `outside.sky`. Default 0. */
  ambient?: RGB | number;
  /** light from outside the domain: a sky that varies with direction, suns, and shapes at any distance */
  outside?: Outside;
  /** leaf chord lengths for slope classes 0 and ±1. Default DEFAULT_CHORDS. */
  chords?: readonly [number, number];
  /** output the mean radiance over directions (fluence / 2π) rather than fluence. Default true. */
  normalize?: boolean;
}

export interface CPUResult {
  /** rgba per pixel, row-major: the mean radiance (or fluence) at each pixel; opaque pixels hold their own radiance */
  output: Float32Array;
  /** unnormalised fluence, rgb per pixel, row-major, in double precision */
  fluence: Float64Array;
  /** the scheme's energy per channel, when asked for */
  energy?: [number, number, number];
}

/** Solve a scene (rgba per pixel, row-major) of size N on the CPU. */
export function solveCPU(scene: ArrayLike<number>, N: number, options: SolveOptions = {}, extra: { energy?: boolean } = {}): CPUResult {
  assertSize(N);
  if (scene.length < 4 * N * N) throw new RangeError(`rhrc-ts: scene must hold ${4 * N * N} floats`);
  const tent = options.tent ?? false;
  const chords = options.chords ?? DEFAULT_CHORDS;
  const outside = prepareOutside(N, options.outside, options.ambient, chords);
  const normalize = options.normalize ?? true;
  const cones = coneTable(N, tent, chords);
  const fluence = new Float64Array(3 * N * N);
  const energy: [number, number, number] | undefined = extra.energy ? [0, 0, 0] : undefined;
  for (let orientation = 0; orientation < 2; orientation++)
    solveOrientation({ scene, N, tent, chords, outside, cones, orientation, fluence, energy });
  const output = new Float32Array(4 * N * N);
  const scale = normalize ? 1 / (2 * Math.PI) : 1;
  for (let i = 0; i < N * N; i++) {
    output[4 * i] = fluence[3 * i] * scale;
    output[4 * i + 1] = fluence[3 * i + 1] * scale;
    output[4 * i + 2] = fluence[3 * i + 2] * scale;
    output[4 * i + 3] = 1;
  }
  return { output, fluence, energy };
}

interface Job {
  scene: ArrayLike<number>;
  N: number;
  tent: boolean;
  chords: readonly [number, number];
  outside: PreparedOutside;
  cones: Float64Array;
  orientation: number;
  fluence: Float64Array;
  energy?: [number, number, number];
}

/** A ray of the hierarchy: light leaving its forward end F, its back end B, and its transmittance T. */
interface Level {
  F: Float64Array;
  B: Float64Array;
  T: Float64Array;
}

function solveOrientation({ scene, N, tent, chords, outside, cones, orientation, fluence, energy }: Job) {
  // world pixel of (column, row): orientation 0 runs along x, orientation 1 along y
  const world = orientation === 0 ? (c: number, r: number) => r * N + c : (c: number, r: number) => c * N + r;
  const inside = (r: number) => r >= 0 && r < N;

  // half-pixels per slope class k, laid out [column][row]; rows outside the domain are empty space
  const halfRad = [new Float64Array(3 * N * N), new Float64Array(3 * N * N)];
  const halfT = [new Float64Array(N * N), new Float64Array(N * N)];
  const halfSelf = [new Float64Array(N * N), new Float64Array(N * N)]; // σ (ℓ − D): self energy is S² times this
  for (let k = 0; k < 2; k++)
    for (let c = 0; c < N; c++)
      for (let r = 0; r < N; r++) {
        const w = world(c, r), j = c * N + r;
        const o = halfOptics(scene[4 * w + 3], chords[k] / 2);
        for (let ch = 0; ch < 3; ch++) halfRad[k][3 * j + ch] = scene[4 * w + ch] * o.emit;
        halfT[k][j] = o.T;
        halfSelf[k][j] = o.opaque ? 0 : o.sigma * o.own;
      }
  const radOf = (k: number, c: number, r: number, ch: number) => (inside(r) ? halfRad[k][3 * (c * N + r) + ch] : 0);
  const tOf = (k: number, c: number, r: number) => (inside(r) ? halfT[k][c * N + r] : 1);

  const levels = new Map<number, Level>();
  /** writes ray (length, block, rise, row) into out as [F0 F1 F2 B0 B1 B2 T]; a ray outside the domain's rows is empty */
  const readRay = (length: number, block: number, rise: number, row: number, out: Float64Array) => {
    if (!touches(N, rise, row)) {
      out.fill(0, 0, 6);
      out[6] = 1;
      return;
    }
    if (length === 1) {
      const k = Math.abs(rise), q = row + rise;
      const pT = tOf(k, block, row), qT = tOf(k, block, q);
      for (let ch = 0; ch < 3; ch++) {
        const p = radOf(k, block, row, ch), qr = radOf(k, block, q, ch);
        out[ch] = qr + qT * p;
        out[3 + ch] = p + pT * qr;
      }
      out[6] = pT * qT;
      return;
    }
    const L = levels.get(length)!, i = rayIndex(N, length, block, rise, row);
    for (let ch = 0; ch < 3; ch++) {
      out[ch] = L.F[3 * i + ch];
      out[3 + ch] = L.B[3 * i + ch];
    }
    out[6] = L.T[i];
  };

  // the top rays' adjoints: the light from outside arriving at their front (g) and back (h) ends
  const topCount = rayCount(N, N);
  const topG = new Float64Array(3 * topCount), topH = new Float64Array(3 * topCount);
  {
    const c = [0, 0, 0];
    for (let R = -N; R <= N; R++)
      for (let slot = 0; slot < rowCount(N, N); slot++) {
        const row = rowOfSlot(N, N, R, slot);
        if (!touches(N, R, row)) continue;
        const i = rayIndex(N, N, 0, R, row);
        entering(outside, orientation, 1, row + R + 0.5, R, c);
        topG.set(c, 3 * i);
        entering(outside, orientation, 0, row + 0.5, R, c);
        topH.set(c, 3 * i);
      }
  }

  const X = new Float64Array(7), Y = new Float64Array(7);

  // energy of the leaves: the two halves' coupling and each half's coupling with itself
  if (energy) {
    for (let c = 0; c < N; c++)
      for (let a = -1; a <= 1; a++) {
        const k = Math.abs(a), cone = coneAt(cones, 1, a);
        for (let row = -1; row <= N; row++) {
          if (!touches(N, a, row)) continue;
          const q = row + a;
          for (let ch = 0; ch < 3; ch++) {
            let e = radOf(k, c, row, ch) * radOf(k, c, q, ch);
            for (const r of [row, q]) if (inside(r)) e += scene[4 * world(c, r) + ch] ** 2 * halfSelf[k][c * N + r];
            energy[ch] += cone * e;
          }
        }
      }
  }

  // merge up: a ray of each level from two halves of the level below; the top level (N) only for the energy
  const top = energy ? N : N / 2;
  for (let length = 2; length <= top; length *= 2) {
    const half = length / 2, count = rayCount(N, length);
    const L: Level = { F: new Float64Array(3 * count), B: new Float64Array(3 * count), T: new Float64Array(count) };
    for (let block = 0; block < N / length; block++)
      for (let rise = -length; rise <= length; rise++) {
        const cone = energy ? coneAt(cones, length, rise) : 0;
        for (let slot = 0; slot < rowCount(N, length); slot++) {
          const row = rowOfSlot(N, length, rise, slot);
          if (!touches(N, rise, row)) continue;
          const i = rayIndex(N, length, block, rise, row);
          for (let bend = -MAX_BEND; bend <= MAX_BEND; bend++) {
            const w = bendWeight(length, rise, bend, tent);
            if (w === 0) continue;
            const a = (rise - bend) / 2;
            readRay(half, 2 * block, a, row, X);
            readRay(half, 2 * block + 1, rise - a, row + a, Y);
            for (let ch = 0; ch < 3; ch++) {
              L.F[3 * i + ch] += w * (Y[ch] + Y[6] * X[ch]);
              L.B[3 * i + ch] += w * (X[3 + ch] + X[6] * Y[3 + ch]);
              if (energy) energy[ch] += cone * w * X[ch] * Y[3 + ch];
            }
            L.T[i] += w * X[6] * Y[6];
          }
          if (energy && length === N)
            for (let ch = 0; ch < 3; ch++) energy[ch] += topG[3 * i + ch] * L.F[3 * i + ch] + topH[3 * i + ch] * L.B[3 * i + ch];
        }
      }
    levels.set(length, L);
  }

  // merge down: the transpose of the merge up. (g, h) = (∂E/∂F, ∂E/∂B) of every ray, from its parents' and siblings'.
  const adjoints = new Map<number, { g: Float64Array; h: Float64Array }>([[N, { g: topG, h: topH }]]);
  for (let length = N / 2; length >= 1; length /= 2) {
    const P = 2 * length, count = rayCount(N, length);
    const g = new Float64Array(3 * count), h = new Float64Array(3 * count);
    const parent = adjoints.get(P)!;
    for (let block = 0; block < N / length; block++)
      for (let a = -length; a <= length; a++)
        for (let slot = 0; slot < rowCount(N, length); slot++) {
          const row = rowOfSlot(N, length, a, slot);
          if (!touches(N, a, row)) continue;
          const i = rayIndex(N, length, block, a, row);
          for (let bend = -MAX_BEND; bend <= MAX_BEND; bend++) {
            const R = 2 * a + bend, w = bendWeight(P, R, bend, tent);
            if (w === 0) continue;
            const cone = coneAt(cones, P, R);
            if ((block & 1) === 0) {
              // first half: the second half starts where this one ends
              readRay(length, block + 1, R - a, row + a, Y);
              const m = 3 * rayIndex(N, P, block >> 1, R, row);
              for (let ch = 0; ch < 3; ch++) {
                g[3 * i + ch] += w * (cone * Y[3 + ch] + Y[6] * parent.g[m + ch]);
                h[3 * i + ch] += w * parent.h[m + ch];
              }
            } else {
              // second half: the parent starts where the first half does
              const start = row - (R - a);
              readRay(length, block - 1, R - a, start, X);
              const m = 3 * rayIndex(N, P, block >> 1, R, start);
              for (let ch = 0; ch < 3; ch++) {
                g[3 * i + ch] += w * parent.g[m + ch];
                h[3 * i + ch] += w * (cone * X[ch] + X[6] * parent.h[m + ch]);
              }
            }
          }
        }
    adjoints.set(length, { g, h });
    adjoints.delete(P);
    levels.delete(length);
  }

  // pixels: the fluence is ∂E/∂η. A pixel is the first half of the leaves starting at it and the second half of the
  // leaves ending at it, in each of the three slopes.
  const leaf = adjoints.get(1)!;
  for (let c = 0; c < N; c++)
    for (let r = 0; r < N; r++) {
      const w = world(c, r);
      if (scene[4 * w + 3] >= 1) {
        for (let ch = 0; ch < 3; ch++) fluence[3 * w + ch] += Math.PI * scene[4 * w + ch];
        continue;
      }
      const optics = [halfOptics(scene[4 * w + 3], chords[0] / 2), halfOptics(scene[4 * w + 3], chords[1] / 2)];
      for (let a = -1; a <= 1; a++) {
        const k = Math.abs(a), cone = coneAt(cones, 1, a), { D, own } = optics[k];
        const m = rayIndex(N, 1, c, a, r), next = r + a;
        const start = r - a, n = rayIndex(N, 1, c, a, start);
        for (let ch = 0; ch < 3; ch++) {
          const asFirst = cone * radOf(k, c, next, ch) + tOf(k, c, next) * leaf.g[3 * m + ch] + leaf.h[3 * m + ch];
          const asSecond = leaf.g[3 * n + ch] + cone * radOf(k, c, start, ch) + tOf(k, c, start) * leaf.h[3 * n + ch];
          fluence[3 * w + ch] += (asFirst + asSecond) * D + 4 * cone * own * scene[4 * w + ch];
        }
      }
    }
}
