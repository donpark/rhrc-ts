import { describe, expect, it } from 'vitest';
import { materials, Scene } from '../src/scene.ts';
import { halfOptics, opacityPerPixel } from '../src/optics.ts';

describe('Scene', () => {
  it('lays pixels out row-major, y down', () => {
    const s = new Scene(8).set(3, 5, materials.light([1, 2, 3]));
    expect([...s.data.subarray(4 * (5 * 8 + 3), 4 * (5 * 8 + 3) + 4)]).toEqual([1, 2, 3, 1]);
  });

  it('covers the pixels whose centres a rectangle holds, and never drops a thin one', () => {
    const s = new Scene(8).rect(1, 1, 2, 3, materials.wall());
    const covered = (x: number, y: number) => s.data[4 * (y * 8 + x) + 3] === 1;
    expect(covered(1, 1) && covered(2, 3) && !covered(3, 1) && !covered(1, 4)).toBe(true);
    const thin = new Scene(8).rect(4.2, 0, 0.1, 8, materials.wall());
    let count = 0;
    for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) count += thin.data[4 * (y * 8 + x) + 3];
    expect(count).toBe(8);
  });

  it('tracks the changed region', () => {
    const s = new Scene(16);
    s.takeDirty();
    expect(s.takeDirty()).toBeNull();
    s.circle(8, 8, 2, materials.light(1)).set(1, 14, materials.wall());
    expect(s.takeDirty()).toEqual({ x0: 1, y0: 6, x1: 10, y1: 15 });
  });
});

describe('optics', () => {
  it('a half-pixel emits S (1 − T) and its derivative tends to its chord in thin media', () => {
    const o = halfOptics(0.2, 0.5), T = 0.8 ** 0.5;
    expect(o.T).toBeCloseTo(T, 14);
    expect(o.emit).toBeCloseTo(1 - T, 14);
    expect(o.D).toBeCloseTo((1 - T) / -Math.log(0.8), 14);
    const thin = halfOptics(1e-12, 0.5);
    expect(thin.D).toBeCloseTo(0.5, 10);
    expect(thin.own).toBeCloseTo(0, 10);
  });

  it('rescales opacity across lengths', () => {
    const per = opacityPerPixel(0.5, 4);
    expect(1 - (1 - per) ** 4).toBeCloseTo(0.5, 14);
  });
});
