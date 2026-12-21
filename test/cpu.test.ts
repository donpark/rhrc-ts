import { describe, expect, it } from 'vitest';
import { solveCPU } from '../src/cpu.ts';
import { referenceCPU } from '../src/reference.ts';
import { materials, Scene } from '../src/scene.ts';
import { extinction } from '../src/optics.ts';
import type { Outside, Shape } from '../src/outside.ts';

function random(seed: number) {
  return () => (seed = (seed * 16807) % 2147483647) / 2147483647;
}

/** a medium everywhere, with walls; as f64 so the checks below are not limited by f32 input */
function cluttered(N: number, seed: number): Float64Array {
  const rnd = random(seed), data = new Float64Array(4 * N * N);
  for (let i = 0; i < N * N; i++) {
    if (rnd() < 0.15) data[4 * i + 3] = 1;
    else {
      data[4 * i + 3] = 0.02 + 0.5 * rnd();
      data[4 * i] = rnd();
      data[4 * i + 1] = 0.5 * rnd();
      data[4 * i + 2] = 0;
    }
  }
  return data;
}

const media = (data: ArrayLike<number>, N: number) => Array.from({ length: N * N }, (_, i) => i).filter((i) => data[4 * i + 3] < 1);

/** mean |a − b| / mean |b| over the pixels that are not opaque */
function relativeError(a: ArrayLike<number>, b: ArrayLike<number>, scene: ArrayLike<number>, N: number) {
  let error = 0, total = 0;
  for (let i = 0; i < N * N; i++) {
    if (scene[4 * i + 3] >= 1) continue;
    for (let ch = 0; ch < 3; ch++) {
      error += Math.abs(a[4 * i + ch] - b[4 * i + ch]);
      total += Math.abs(b[4 * i + ch]);
    }
  }
  return error / total;
}

/** light from every kind of outside source, for the checks that must hold whatever comes in */
const everything = (N: number): Outside => ({
  sky: (dx, dy) => [0.2 + 0.2 * dx, 0.3 * Math.max(0, -dy), 0.1],
  suns: [
    { direction: [0.4, -1], irradiance: [1, 0.8, 0.5] },
    { direction: [-1, 0.3], irradiance: 0.5, radius: 0.2 },
  ],
  shapes: [
    { kind: 'rect', x0: -6, y0: 3, x1: -2, y1: 7, radiance: [2, 1, 0] },
    { kind: 'circle', x: N + 9, y: N / 2, r: 3, radiance: [0, 1, 2] },
    { kind: 'rect', x0: N / 2, y0: -9, x1: N / 2 + 4, y1: -3 },
    { kind: 'rect', x0: 2, y0: N + 2, x1: 9, y1: N + 30, radiance: 0.5 },
  ],
});

describe('solveCPU', () => {
  for (const tent of [false, true])
    it(`reproduces a uniform ambient exactly (tent ${tent})`, () => {
      for (const N of [4, 8, 32]) {
        const { output } = solveCPU(new Scene(N).data, N, { tent, ambient: [1, 0.5, 0.25] });
        for (let i = 0; i < N * N; i++) {
          expect(output[4 * i]).toBeCloseTo(1, 6);
          expect(output[4 * i + 1]).toBeCloseTo(0.5, 6);
          expect(output[4 * i + 2]).toBeCloseTo(0.25, 6);
        }
      }
    });

  it('takes a uniform sky as an ambient', () => {
    const N = 8, a = solveCPU(new Scene(N).data, N, { ambient: [1, 0.5, 0.25] }).output;
    const b = solveCPU(new Scene(N).data, N, { outside: { sky: [1, 0.5, 0.25] } }).output;
    for (let i = 0; i < 4 * N * N; i++) expect(b[i]).toBeCloseTo(a[i], 12);
  });

  for (const tent of [false, true])
    it(`spreads a point sun evenly over empty space (tent ${tent})`, () => {
      // fluence is the sun's irradiance everywhere, also on the diagonal, where it is shared by both orientations
      for (const direction of [[0.37, -1], [1, 1], [-1, 0]] as const) {
        const N = 16, { fluence } = solveCPU(new Scene(N).data, N, { tent, normalize: false, outside: { suns: [{ direction, irradiance: [1, 2, 3] }] } });
        for (let i = 0; i < N * N; i++) for (let ch = 0; ch < 3; ch++) expect(fluence[3 * i + ch]).toBeCloseTo(ch + 1, 10);
      }
    });

  it('reproduces a uniform ambient through an absorbing medium only where it is lit', () => {
    // a medium that glows with exactly the ambient radiance is in equilibrium with it
    const N = 16, scene = new Scene(N).fill(materials.medium(0.3, 0.7));
    const { output } = solveCPU(scene.data, N, { ambient: 0.7 });
    for (let i = 0; i < N * N; i++) expect(output[4 * i]).toBeCloseTo(0.7, 5);
  });

  for (const tent of [false, true])
    it(`is reciprocal: light from p to q equals light from q to p (tent ${tent})`, () => {
      const N = 16, base = cluttered(N, 7), rnd = random(3), cells = media(base, N);
      const unit = (p: number) => {
        const d = base.slice();
        for (let i = 0; i < N * N; i++) if (d[4 * i + 3] < 1) d[4 * i] = 0;
        d[4 * p] = 1 / extinction(d[4 * p + 3]); // unit emission density η = σ S at p only
        return d;
      };
      for (let t = 0; t < 5; t++) {
        const p = cells[Math.floor(rnd() * cells.length)], q = cells[Math.floor(rnd() * cells.length)];
        const pq = solveCPU(unit(p), N, { tent, normalize: false }).fluence[3 * q];
        const qp = solveCPU(unit(q), N, { tent, normalize: false }).fluence[3 * p];
        expect(Math.abs(pq - qp)).toBeLessThanOrEqual(1e-12 * Math.max(Math.abs(pq), 1e-30));
      }
    });

  for (const tent of [false, true])
    it(`computes the exact gradient of its energy (tent ${tent})`, () => {
      const N = 16, data = cluttered(N, 11), rnd = random(5), cells = media(data, N);
      data[4 * (3 * N + 4)] = 2;
      data[4 * (3 * N + 4) + 3] = 1; // an opaque light
      const options = { tent, normalize: false, ambient: [0.3, 0.2, 0.1] as const, outside: everything(N) };
      const { fluence } = solveCPU(data, N, options);
      for (let t = 0; t < 4; t++) {
        const p = cells[Math.floor(rnd() * cells.length)], d = 1e-3;
        const energy = (delta: number) => {
          const x = data.slice();
          x[4 * p] += delta;
          return solveCPU(x, N, options, { energy: true }).energy![0];
        };
        // E is quadratic in the emission, so the central difference is exact up to rounding
        const gradient = (energy(d) - energy(-d)) / (2 * d * extinction(data[4 * p + 3]));
        expect(Math.abs(gradient - fluence[3 * p]) / Math.abs(fluence[3 * p])).toBeLessThan(1e-7);
      }
    });

  it('is linear in the emission', () => {
    const N = 16, data = cluttered(N, 13);
    const a = solveCPU(data, N).output;
    const doubled = data.slice();
    for (let i = 0; i < N * N; i++) for (let ch = 0; ch < 3; ch++) doubled[4 * i + ch] *= 2;
    const b = solveCPU(doubled, N).output;
    for (let i = 0; i < 4 * N * N; i++) if (i % 4 !== 3) expect(b[i]).toBeCloseTo(2 * a[i], 5);
  });

  for (const tent of [false, true])
    it(`commutes with the symmetries of the square, light from outside included (tent ${tent})`, () => {
      const N = 16, data = cluttered(N, 17);
      data[4 * (2 * N + 5)] = 3;
      data[4 * (2 * N + 5) + 3] = 1;
      // each symmetry on pixels, on points of the plane, and on directions
      const transforms: [string, (x: number, y: number) => [number, number], (x: number, y: number) => [number, number], (dx: number, dy: number) => [number, number], (dx: number, dy: number) => [number, number]][] = [
        ['rotate', (x, y) => [N - 1 - y, x], (x, y) => [N - y, x], (dx, dy) => [-dy, dx], (dx, dy) => [dy, -dx]],
        ['mirror', (x, y) => [N - 1 - x, y], (x, y) => [N - x, y], (dx, dy) => [-dx, dy], (dx, dy) => [-dx, dy]],
        ['transpose', (x, y) => [y, x], (x, y) => [y, x], (dx, dy) => [dy, dx], (dx, dy) => [dy, dx]],
      ];
      const outside = everything(N);
      const base = solveCPU(data, N, { tent, outside }).output;
      for (const [, f, point, dir, inverse] of transforms) {
        const moved = new Float64Array(data.length);
        for (let y = 0; y < N; y++)
          for (let x = 0; x < N; x++) {
            const [u, v] = f(x, y);
            for (let ch = 0; ch < 4; ch++) moved[4 * (v * N + u) + ch] = data[4 * (y * N + x) + ch];
          }
        const sky = outside.sky as (dx: number, dy: number) => readonly [number, number, number];
        const shapes = outside.shapes!.map((s): Shape => {
          if (s.kind === 'circle') {
            const [x, y] = point(s.x, s.y);
            return { ...s, x, y };
          }
          const [x0, y0] = point(s.x0, s.y0), [x1, y1] = point(s.x1, s.y1);
          return { ...s, x0, y0, x1, y1 };
        });
        const movedOutside: Outside = {
          sky: (dx, dy) => sky(...inverse(dx, dy)),
          suns: outside.suns!.map((s) => ({ ...s, direction: dir(...s.direction) })),
          shapes,
        };
        const out = solveCPU(moved, N, { tent, outside: movedOutside }).output;
        for (let y = 0; y < N; y++)
          for (let x = 0; x < N; x++) {
            const [u, v] = f(x, y);
            for (let ch = 0; ch < 3; ch++) expect(out[4 * (v * N + u) + ch]).toBeCloseTo(base[4 * (y * N + x) + ch], 6);
          }
      }
    });

  it('shows opaque pixels with their own radiance', () => {
    const N = 8, scene = new Scene(N).set(2, 3, materials.light([1, 2, 3]));
    const { output } = solveCPU(scene.data, N);
    expect([...output.subarray(4 * (3 * N + 2), 4 * (3 * N + 2) + 3)]).toEqual([1, 2, 3]);
  });

  for (const tent of [false, true])
    it(`stays close to a brute-force reference (tent ${tent})`, () => {
      const N = 32;
      const scene = new Scene(N)
        .rect(6, 9, 2, 2, materials.light(1))
        .rect(6, 22, 2, 2, materials.light([1, 0.5, 0.2]))
        .rect(16, 17, 1, 12, materials.wall())
        .rect(22, 2, 6, 8, materials.medium(0.1, [0.2, 0.4, 1]));
      const ref = referenceCPU(scene.data, N, { angles: 1024, points: 3 });
      const { output } = solveCPU(scene.data, N, { tent });
      expect(relativeError(output, ref, scene.data, N)).toBeLessThan(0.05);
    });

  describe('light from outside, against a brute-force reference', () => {
    const N = 32;
    const cases: [string, Scene, Outside][] = [
      ['a sky that varies with direction', new Scene(N).rect(10, 10, 12, 2, materials.wall()), { sky: (dx, dy) => [Math.max(0, -dy), 0.3, Math.max(0, dx)] }],
      ['a point sun', new Scene(N).rect(10, 10, 12, 2, materials.wall()), { suns: [{ direction: [0.3, -1], irradiance: 1 }] }],
      ['a disc sun through fog', new Scene(N).rect(4, 12, 24, 8, materials.medium(0.15)), { suns: [{ direction: [-1, -0.6], irradiance: [1, 0.7, 0.4], radius: 0.1 }] }],
      ['a light beside the domain', new Scene(N).rect(14, 8, 2, 16, materials.wall()), { shapes: [{ kind: 'rect', x0: -8, y0: 12, x1: -4, y1: 20, radiance: 1 }] }],
      [
        'a far light behind a far wall',
        new Scene(N).rect(20, 4, 2, 10, materials.wall()),
        { shapes: [{ kind: 'circle', x: 80, y: -40, r: 6, radiance: 3 }, { kind: 'rect', x0: 40, y0: -30, x1: 44, y1: 10 }] },
      ],
      [
        'shapes above the domain and a sky',
        new Scene(N).rect(8, 20, 16, 2, materials.medium(0.3, [0.5, 0.2, 0.1])),
        { sky: 0.2, shapes: [{ kind: 'rect', x0: 10, y0: -6, x1: 14, y1: -2, radiance: [2, 1, 0] }, { kind: 'rect', x0: 18, y0: -20, x1: 30, y1: -16 }] },
      ],
    ];
    for (const [name, scene, outside] of cases)
      it(name, () => {
        const ref = referenceCPU(scene.data, N, { outside, angles: 1024 });
        const { output } = solveCPU(scene.data, N, { outside });
        expect(relativeError(output, ref, scene.data, N)).toBeLessThan(0.04);
      });
  });
});
