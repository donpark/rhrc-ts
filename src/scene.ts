// A CPU-side scene: N × N pixels, row-major (index y · N + x, y down, like ImageData), four floats each:
// source radiance r, g, b and opacity α per pixel length. α ≥ 1 is opaque (a light, or a wall when its radiance is 0);
// 0 < α < 1 is a medium (fog, smoke, glass-like absorbers) that glows with its radiance; α = 0 is empty space.

import { assertSize } from './tables.ts';

export type RGB = readonly [number, number, number];

export interface Material {
  /** source radiance: what an opaque pixel shows, and what a thick enough medium glows with */
  radiance: RGB;
  /** opacity per pixel length, 0 … 1 */
  opacity: number;
}

const rgb = (c: RGB | number, k = 1): RGB => (typeof c === 'number' ? [c * k, c * k, c * k] : [c[0] * k, c[1] * k, c[2] * k]);

export const materials = {
  empty: { radiance: [0, 0, 0], opacity: 0 } as Material,
  /** an opaque emitter */
  light: (color: RGB | number = 1, intensity = 1): Material => ({ radiance: rgb(color, intensity), opacity: 1 }),
  /** an opaque surface; dark unless given a radiance */
  wall: (color: RGB | number = 0): Material => ({ radiance: rgb(color), opacity: 1 }),
  /** a participating medium of the given opacity per pixel, glowing with `color` (0 for a pure absorber) */
  medium: (opacity: number, color: RGB | number = 0): Material => ({ radiance: rgb(color), opacity: Math.min(Math.max(opacity, 0), 0.999999) }),
};

export interface Rect {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export class Scene {
  readonly size: number;
  /** rgba per pixel, row-major */
  readonly data: Float32Array;
  #dirty: Rect | null = null;

  constructor(size: number, data?: Float32Array) {
    assertSize(size);
    this.size = size;
    if (data && data.length !== 4 * size * size) throw new RangeError(`rhrc-ts: scene data must hold ${4 * size * size} floats`);
    this.data = data ?? new Float32Array(4 * size * size);
    this.#markAll();
  }

  #markAll() {
    this.#dirty = { x0: 0, y0: 0, x1: this.size, y1: this.size };
  }

  #mark(x: number, y: number) {
    const d = this.#dirty;
    if (!d) this.#dirty = { x0: x, y0: y, x1: x + 1, y1: y + 1 };
    else {
      if (x < d.x0) d.x0 = x;
      if (y < d.y0) d.y0 = y;
      if (x + 1 > d.x1) d.x1 = x + 1;
      if (y + 1 > d.y1) d.y1 = y + 1;
    }
  }

  /** The pixels changed since the last call (or null), for partial uploads. */
  takeDirty(): Rect | null {
    const d = this.#dirty;
    this.#dirty = null;
    return d;
  }

  /** Mark the whole scene changed (after writing `data` directly). */
  invalidate(): void {
    this.#markAll();
  }

  set(x: number, y: number, m: Material): this {
    if (x < 0 || y < 0 || x >= this.size || y >= this.size) return this;
    const i = 4 * (y * this.size + x);
    this.data[i] = m.radiance[0];
    this.data[i + 1] = m.radiance[1];
    this.data[i + 2] = m.radiance[2];
    this.data[i + 3] = m.opacity;
    this.#mark(x, y);
    return this;
  }

  get(x: number, y: number): Material {
    const i = 4 * (y * this.size + x);
    const d = this.data;
    return { radiance: [d[i], d[i + 1], d[i + 2]], opacity: d[i + 3] };
  }

  fill(m: Material): this {
    for (let y = 0; y < this.size; y++) for (let x = 0; x < this.size; x++) this.set(x, y, m);
    return this;
  }

  clear(): this {
    this.data.fill(0);
    this.#markAll();
    return this;
  }

  /** Pixels whose centres lie in [x, x + w) × [y, y + h) (pixel units); a rectangle thinner than a pixel keeps one. */
  rect(x: number, y: number, w: number, h: number, m: Material): this {
    let [x0, x1, y0, y1] = [x, x + w, y, y + h];
    if (x1 - x0 < 1) [x0, x1] = [(x0 + x1) / 2 - 0.5, (x0 + x1) / 2 + 0.5];
    if (y1 - y0 < 1) [y0, y1] = [(y0 + y1) / 2 - 0.5, (y0 + y1) / 2 + 0.5];
    const gx0 = Math.max(0, Math.ceil(x0 - 0.5)), gx1 = Math.min(this.size, Math.ceil(x1 - 0.5));
    const gy0 = Math.max(0, Math.ceil(y0 - 0.5)), gy1 = Math.min(this.size, Math.ceil(y1 - 0.5));
    for (let gy = gy0; gy < gy1; gy++) for (let gx = gx0; gx < gx1; gx++) this.set(gx, gy, m);
    return this;
  }

  /** Pixels whose centres lie within `r` of (cx, cy); at least the pixel containing the centre. */
  circle(cx: number, cy: number, r: number, m: Material): this {
    const gx0 = Math.max(0, Math.floor(cx - r)), gx1 = Math.min(this.size - 1, Math.ceil(cx + r));
    const gy0 = Math.max(0, Math.floor(cy - r)), gy1 = Math.min(this.size - 1, Math.ceil(cy + r));
    for (let gy = gy0; gy <= gy1; gy++)
      for (let gx = gx0; gx <= gx1; gx++) if ((gx + 0.5 - cx) ** 2 + (gy + 0.5 - cy) ** 2 <= r * r) this.set(gx, gy, m);
    this.set(Math.floor(cx), Math.floor(cy), m);
    return this;
  }

  /** A capsule of the given width from (x0, y0) to (x1, y1). */
  line(x0: number, y0: number, x1: number, y1: number, width: number, m: Material): this {
    const r = Math.max(width / 2, 0.5);
    const dx = x1 - x0, dy = y1 - y0, len2 = dx * dx + dy * dy;
    const gx0 = Math.max(0, Math.floor(Math.min(x0, x1) - r)), gx1 = Math.min(this.size - 1, Math.ceil(Math.max(x0, x1) + r));
    const gy0 = Math.max(0, Math.floor(Math.min(y0, y1) - r)), gy1 = Math.min(this.size - 1, Math.ceil(Math.max(y0, y1) + r));
    for (let gy = gy0; gy <= gy1; gy++)
      for (let gx = gx0; gx <= gx1; gx++) {
        const px = gx + 0.5, py = gy + 0.5;
        const t = len2 > 0 ? Math.min(1, Math.max(0, ((px - x0) * dx + (py - y0) * dy) / len2)) : 0;
        if ((px - x0 - t * dx) ** 2 + (py - y0 - t * dy) ** 2 <= r * r) this.set(gx, gy, m);
      }
    this.set(Math.floor(x0), Math.floor(y0), m);
    return this;
  }
}
