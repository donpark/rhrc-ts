// Geometry shared by the CPU and GPU solvers: the hierarchy's indexing, the bend weights of the merge, and the cone
// table (how much line measure each ray of each level carries). See docs/algorithm.md for the derivation.

/** Chord lengths of a leaf ray (one column) in the two slope classes: rise 0 and rise ±1. Each half-pixel of a leaf
 * carries half of it. The chord of a line of slope s is modelled as C0 + (C1 - C0)|s|, which is what the hierarchy's
 * mixture of leaf classes produces; the cone table weights lines by its inverse so that line measure × chord is exactly
 * dθ. The defaults are the values tuned in Orion Reed's R-HRC playground. */
export const DEFAULT_CHORDS: readonly [number, number] = [0.96043387, 1.3582586];

/** The largest bend a merge uses (tent paths bend by ±2). */
export const MAX_BEND = 2;

export function isPowerOfTwo(n: number): boolean {
  return Number.isInteger(n) && n > 0 && (n & (n - 1)) === 0;
}

export function assertSize(N: number): void {
  if (!isPowerOfTwo(N) || N < 4) throw new RangeError(`rhrc-ts: size must be a power of two ≥ 4, got ${N}`);
}

/**
 * Start-row slots per ray family (level, block, rise). Outside the domain is open: a ray of level L is kept when it
 * touches the domain's rows, which allows N + |rise| ≤ N + L start rows per rise: rows −rise … N − 1 for rise ≥ 0 and
 * 0 … N − 1 − rise below. Rows map to slots modulo N + L, which is one-to-one on those ranges.
 */
export const rowCount = (N: number, length: number) => N + length;

/** Rays at level `length`: (N / length) blocks × (2 length + 1) rises × (N + length) start-row slots. */
export const rayCount = (N: number, length: number) => (N / length) * (2 * length + 1) * rowCount(N, length);

/** The slot of a start row. */
export const slotOf = (N: number, length: number, row: number) => {
  const m = N + length;
  return ((row % m) + m) % m;
};

/** The start row of a slot (the inverse of slotOf on the rows a rise keeps). */
export const rowOfSlot = (N: number, length: number, rise: number, slot: number) => (rise >= 0 && slot >= N ? slot - N - length : slot);

/** Whether a ray from `row` to `row + rise` touches the domain's rows 0 … N − 1. Every path of the ray stays between
 * its end rows, so a ray that does not touch them is empty space: no light, transmittance 1. */
export const touches = (N: number, rise: number, row: number) => Math.min(row, row + rise) <= N - 1 && Math.max(row, row + rise) >= 0;

/** Index of the ray (block, rise, start row) of a level. Slots are fastest so neighbouring threads touch neighbouring
 * memory. */
export const rayIndex = (N: number, length: number, block: number, rise: number, row: number) =>
  (block * (2 * length + 1) + rise + length) * rowCount(N, length) + slotOf(N, length, row);

/** Offset of a level's cones in the concatenated table (levels 1, 2, 4, …, each 2L + 1 long). */
export const coneOffset = (length: number) => 2 * (length - 1) + Math.log2(length);

/**
 * Weight of one path in the merge that builds a ray of `length` columns and `rise` rows from two halves whose rises
 * differ by `bend` (first half rises (rise − bend) / 2, second (rise + bend) / 2). The weights of a rise sum to 1.
 *  - even rise: the straight path (bend 0);
 *  - odd rise: the two paths bent by ±1, ½ each;
 *  - tent, even rise with 2 ≤ |rise| ≤ length − 2: ¾ straight and ⅛ for each path bent by ±2, so even rises spread
 *    across rows as much as odd ones (variance ¼ row²) and the error stops following the binary digits of the slope.
 */
export function bendWeight(length: number, rise: number, bend: number, tent: boolean): number {
  const r = Math.abs(rise);
  if (r > length || ((rise - bend) & 1) !== 0) return 0;
  const b = Math.abs(bend);
  const tented = tent && r >= 2 && r <= length - 2;
  if (b === 0) return tented ? 0.75 : 1;
  if (b === 1) return 0.5;
  if (b === 2 && tented) return 0.125;
  return 0;
}

/** Gauss–Legendre nodes and weights on [0, 1]. */
export function gaussLegendre(n: number): { nodes: number[]; weights: number[] } {
  const nodes: number[] = [];
  const weights: number[] = [];
  for (let i = 0; i < n; i++) {
    let x = Math.cos((Math.PI * (i + 0.75)) / (n + 0.5));
    let derivative = 1;
    for (let iter = 0; iter < 100; iter++) {
      let p0 = 1;
      let p1 = x;
      for (let j = 2; j <= n; j++) [p0, p1] = [p1, ((2 * j - 1) * x * p1 - (j - 1) * p0) / j];
      derivative = (n * (x * p1 - p0)) / (x * x - 1);
      const step = p1 / derivative;
      x -= step;
      if (Math.abs(step) < 1e-16) break;
    }
    nodes.push((1 - x) / 2);
    weights.push(1 / ((1 - x * x) * derivative * derivative));
  }
  return { nodes, weights };
}

/**
 * Line measure of each top-level ray (length N) per start row: the lines of slope s = tan θ, θ ∈ [−π/4, π/4], are
 * shared between the two nearest rises by a hat function, and weighted dθ / chord(s). One orientation covers a quarter
 * turn of line directions; the two orientations together cover every undirected line once.
 */
export function topCones(N: number, chords: readonly [number, number] = DEFAULT_CHORDS, order = 16): Float64Array {
  const [c0, c1] = chords;
  const { nodes, weights } = gaussLegendre(order);
  const density = (s: number) => 1 / ((1 + s * s) * (c0 + (c1 - c0) * Math.abs(s)));
  const integrate = (a: number, b: number, rise: number) => {
    let sum = 0;
    for (let i = 0; i < order; i++) {
      const s = a + (b - a) * nodes[i];
      sum += weights[i] * Math.max(0, 1 - Math.abs(N * s - rise)) * density(s);
    }
    return sum * (b - a);
  };
  const cones = new Float64Array(2 * N + 1);
  for (let rise = -N; rise <= N; rise++) {
    const mid = rise / N;
    // the hat is smooth on each side of its peak, and |s| bends only at s = 0, a peak
    const lo = Math.max(-1, (rise - 1) / N);
    const hi = Math.min(1, (rise + 1) / N);
    cones[rise + N] = (mid > lo ? integrate(lo, mid, rise) : 0) + (hi > mid ? integrate(mid, hi, rise) : 0);
  }
  return cones;
}

/**
 * The cone table: for every level L = 1, 2, 4, …, N and rise, the total line measure a ray of that level carries,
 * pushed down from the top by the bend weights. Every ray of a level with a given rise carries the same measure
 * (every start row has its parents, and first and second halves split alike), so the table is per (level, rise).
 */
export function coneTable(N: number, tent: boolean, chords: readonly [number, number] = DEFAULT_CHORDS): Float64Array {
  assertSize(N);
  const levels = new Map<number, Float64Array>([[N, topCones(N, chords)]]);
  for (let length = N; length > 1; length /= 2) {
    const parent = levels.get(length)!;
    const half = length / 2;
    const child = new Float64Array(2 * half + 1);
    for (let a = -half; a <= half; a++) {
      let sum = 0;
      for (let bend = -MAX_BEND; bend <= MAX_BEND; bend++) {
        const rise = 2 * a + bend;
        if (Math.abs(rise) <= length) sum += bendWeight(length, rise, bend, tent) * parent[rise + length];
      }
      child[a + half] = sum;
    }
    levels.set(half, child);
  }
  const table = new Float64Array(coneOffset(N) + 2 * N + 1);
  for (let length = 1; length <= N; length *= 2) table.set(levels.get(length)!, coneOffset(length));
  return table;
}

/** The cone of (level, rise) in a table from coneTable. */
export const coneAt = (table: Float64Array | Float32Array, length: number, rise: number) =>
  table[coneOffset(length) + rise + length];
