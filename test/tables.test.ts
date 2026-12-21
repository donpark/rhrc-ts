import { describe, expect, it } from 'vitest';
import { bendWeight, coneAt, coneTable, DEFAULT_CHORDS, topCones } from '../src/tables.ts';

describe('bendWeight', () => {
  for (const tent of [false, true])
    it(`weights of every rise sum to 1 and keep both halves in range (tent ${tent})`, () => {
      for (let L = 2; L <= 64; L *= 2)
        for (let rise = -L; rise <= L; rise++) {
          let sum = 0, mean = 0;
          for (let bend = -2; bend <= 2; bend++) {
            const w = bendWeight(L, rise, bend, tent);
            if (w === 0) continue;
            const a = (rise - bend) / 2;
            expect(Number.isInteger(a)).toBe(true);
            expect(Math.abs(a)).toBeLessThanOrEqual(L / 2);
            expect(Math.abs(rise - a)).toBeLessThanOrEqual(L / 2);
            sum += w;
            mean += w * bend;
          }
          expect(sum).toBeCloseTo(1, 15);
          expect(mean).toBeCloseTo(0, 15); // bends are symmetric: the mean path is straight
        }
    });

  it('tent spreads even rises as much as odd ones', () => {
    const L = 32;
    for (let rise = 2; rise <= L - 2; rise++) {
      let variance = 0;
      for (let bend = -2; bend <= 2; bend++) variance += bendWeight(L, rise, bend, true) * (bend / 2) ** 2;
      expect(variance).toBeCloseTo(0.25, 15);
    }
  });
});

describe('cones', () => {
  it('top cones integrate the line density', () => {
    const N = 64, [c0, c1] = DEFAULT_CHORDS;
    let exact = 0;
    const n = 200000;
    for (let i = 0; i < n; i++) {
      const s = -1 + (2 * (i + 0.5)) / n;
      exact += 2 / n / ((1 + s * s) * (c0 + (c1 - c0) * Math.abs(s)));
    }
    const total = topCones(N).reduce((a, b) => a + b, 0);
    expect(total).toBeCloseTo(exact, 8);
  });

  for (const tent of [false, true])
    it(`every level carries the same total measure and the same mean chord (tent ${tent})`, () => {
      const N = 64, table = coneTable(N, tent), [c0, c1] = DEFAULT_CHORDS;
      const sumAt = (L: number, f: (rise: number) => number) => {
        let s = 0;
        for (let r = -L; r <= L; r++) s += coneAt(table, L, r) * f(r / L);
        return s;
      };
      const total = sumAt(N, () => 1), slope = sumAt(N, Math.abs);
      for (let L = 1; L < N; L *= 2) {
        expect(sumAt(L, () => 1)).toBeCloseTo(total, 12);
        expect(sumAt(L, Math.abs)).toBeCloseTo(slope, 12);
      }
      // measure × chord over all lines of one orientation is exactly a quarter turn: ∫ ds / (1 + s²) over [−1, 1]
      expect(sumAt(1, (s) => c0 + (c1 - c0) * Math.abs(s))).toBeCloseTo(Math.PI / 2, 10);
    });

  it('is symmetric in the rise', () => {
    const N = 32, table = coneTable(N, true);
    for (let L = 1; L <= N; L *= 2) for (let r = 1; r <= L; r++) expect(coneAt(table, L, r)).toBeCloseTo(coneAt(table, L, -r), 14);
  });
});
