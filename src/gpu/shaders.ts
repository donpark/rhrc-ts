// WGSL for the GPU solver, generated per configuration (size, tent, precision and chords are compile-time constants).
//
// Passes per orientation (at small sizes one dispatch runs both, by workgroup z; see bothOrientations in solver.ts):
//   halves  the scene's half-pixels in the orientation's frame, two slope classes, laid out [class][column][row]
//   up L    rays of length L = 2 … N/2 from halves of length L/2 (leaf rays are rebuilt from the halves on the fly)
//   down L  adjoints (∂E/∂F, ∂E/∂B) of rays of length L = N/2 … 2, from their parents' adjoints and siblings; the
//           first (L = N/2) computes its parents', the top rays', from the light arriving from outside (outside.ts)
//   gather  the leaf adjoints (fused: never stored) and each pixel's fluence ∂E/∂η; orientation 1 adds orientation 0's.
//           Each leaf is built once; what it hands its end pixel crosses to that thread through workgroup memory.
//
// Buffers (`keep`: what the merge down needs of a ray, `spare`: the rest, needed only by the next merge up):
//   ray (F, B, T): first halves (even blocks) keep (F, T) and spare B; second halves keep (B, T) and spare F.
// Outside the domain is open space: a level keeps the rays that touch the domain's rows, N + L start rows per rise in
// slots modulo N + L, and a ray that misses them is empty (no light, transmittance 1).
// Storage is array<u32> in both precisions so layouts and bindings are the same; f16 packs pairs with pack2x16float.
// In f16, half-pixels store optical depth τ rather than T (thin media keep their precision), and adjoints of level L
// are stored ×(2L + 1), the reciprocal of the order of their cones, to stay clear of f16 subnormals.

import { HAT_NODES, SKY_SAMPLES, SUN_NODES } from '../outside.ts';
import { gaussLegendre } from '../tables.ts';

export type Precision = 'f16' | 'f32';

export interface ShaderConfig {
  N: number;
  tent: boolean;
  precision: Precision;
  chords: readonly [number, number];
  /** both orientations in one dispatch (workgroup z): per-orientation buffers hold orientation 1 in their upper half */
  split?: boolean;
}

export const WORKGROUP = 256;
/** rows per gather tile (the rest of the 256 threads are columns) */
export const gatherRows = (N: number) => Math.min(64, N);

/** bytes per stored element */
export const strides = (precision: Precision) =>
  precision === 'f16' ? { half: 8, keep: 8, spare: 8, adjoint: 12 } : { half: 16, keep: 16, spare: 12, adjoint: 24 };

const f32 = (x: number) => {
  const s = Math.fround(x).toPrecision(9);
  return s.includes('.') || s.includes('e') ? s : `${s}.0`;
};

function header({ N, tent, chords, split }: ShaderConfig) {
  return /* wgsl */ `
const N: i32 = ${N};
const SPLIT: bool = ${!!split};
const TENT: bool = ${tent};
const HALF_CHORD0: f32 = ${f32(chords[0] / 2)};
const HALF_CHORD1: f32 = ${f32(chords[1] / 2)};
const F16_MAX: f32 = 65504.0;
const PI: f32 = 3.14159265358979;

struct Params { level: i32, count: u32, orient: i32, top: i32 }
struct Settings { outScale: f32, shapes: u32, suns: u32, shapesAt: u32, sunsAt: u32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<uniform> settings: Settings;
// this invocation's orientation: the dispatch's, or its workgroup z when one dispatch runs both (SPLIT)
var<private> orient: i32;

struct Ray { F: vec3f, B: vec3f, T: f32 }
struct Adj { g: vec3f, h: vec3f }
struct Half { rad: vec3f, T: f32 }


fn flatIndex(wid: vec3u, lid: u32, groups: vec3u) -> u32 { return (wid.y * groups.x + wid.x) * ${WORKGROUP}u + lid; }
// a / m and a % m for 0 ≤ a, 0 < m: by a float reciprocal and one correction (exact below 2^24, which covers every
// index up to N = 2048), avoiding integer division by a divisor only known at run time
fn divmod(a: i32, m: i32) -> vec2i {
  if (a >= 16777216) { return vec2i(a / m, a % m); }
  var q = i32(f32(a) / f32(m));
  var r = a - q * m;
  if (r < 0) { q -= 1; r += m; }
  if (r >= m) { q += 1; r -= m; }
  return vec2i(q, r);
}
// start-row slots of level L: N + L, rows modulo N + L (rows of rays that touch the domain lie in −L … N + L − 1)
fn slotOf(L: i32, row: i32) -> i32 { return select(row, row + N + L, row < 0); }
fn rowOfSlot(L: i32, rise: i32, slot: i32) -> i32 { return select(slot, slot - N - L, rise >= 0 && slot >= N); }
// whether a ray from row to row + rise touches the domain's rows (if not, it is empty space)
fn touches(rise: i32, row: i32) -> bool { return min(row, row + rise) <= N - 1 && max(row, row + rise) >= 0; }
fn rayIndex(L: i32, block: i32, rise: i32, row: i32) -> i32 { return (block * (2 * L + 1) + rise + L) * (N + L) + slotOf(L, row); }
const EMPTY = Ray(vec3f(0.0), vec3f(0.0), 1.0);
// world pixel (x, y) of (column, row): orientation 0 runs along x, orientation 1 along y
fn pixelOf(c: i32, r: i32) -> vec2i { return select(vec2i(r, c), vec2i(c, r), orient == 0); }

fn bendWeight(L: i32, rise: i32, bend: i32) -> f32 {
  let r = abs(rise);
  if (r > L || ((rise - bend) & 1) != 0) { return 0.0; }
  let b = abs(bend);
  let tented = TENT && r >= 2 && r <= L - 2;
  if (b == 0) { return select(1.0, 0.75, tented); }
  if (b == 1) { return 0.5; }
  if (b == 2 && tented) { return 0.125; }
  return 0.0;
}

// x then y along the forward direction
fn join(x: Ray, y: Ray) -> Ray { return Ray(y.F + y.T * x.F, x.B + x.T * y.B, x.T * y.T); }

fn extinction(alpha: f32) -> f32 {
  if (alpha < 0.01) { return alpha * (1.0 + alpha * (0.5 + alpha * (1.0 / 3.0 + alpha * 0.25))); }
  return -log(1.0 - alpha);
}
// (1 − e^−x) / x
fn phi1(x: f32) -> f32 {
  if (x < 0.01) { return 1.0 - x * (0.5 - x * (1.0 / 6.0 - x / 24.0)); }
  return (1.0 - exp(-x)) / x;
}
// 1 − (1 − e^−x) / x
fn psi(x: f32) -> f32 {
  if (x < 0.01) { return x * (0.5 - x * (1.0 / 6.0 - x / 24.0)); }
  return 1.0 - phi1(x);
}
`;
}

// ---- storage codecs: functions bound to a named array<u32> ----

function codecs(precision: Precision, use: Record<string, 'half' | 'keep' | 'spare' | 'adjoint'>, write: Set<string>) {
  const out: string[] = [];
  if (precision === 'f16')
    out.push(/* wgsl */ `
fn pk(v: vec2f) -> u32 { return pack2x16float(clamp(v, vec2f(-F16_MAX), vec2f(F16_MAX))); }
fn up2(w: u32) -> vec2f { return unpack2x16float(w); }`);
  else
    out.push(/* wgsl */ `
fn bf(w: u32) -> f32 { return bitcast<f32>(w); }
fn bu(v: f32) -> u32 { return bitcast<u32>(v); }`);
  const start = out.length;
  for (const [name, kind] of Object.entries(use)) {
    const w = write.has(name);
    out.push(`fn base_${name}() -> i32 { return select(0, orient * i32(arrayLength(&${name}) / 2u), SPLIT); }`);
    if (precision === 'f16') {
      if (kind === 'half') {
        out.push(`fn load_${name}(i: i32) -> Half { let a = up2(${name}[2 * i]); let b = up2(${name}[2 * i + 1]); return Half(vec3f(a, b.x), exp(-b.y)); }`);
        if (w) out.push(`fn store_${name}(i: i32, rad: vec3f, T: f32, tau: f32) { ${name}[2 * i] = pk(rad.xy); ${name}[2 * i + 1] = pk(vec2f(rad.z, min(tau, F16_MAX))); }`);
      } else if (kind === 'keep') {
        out.push(`fn load_${name}(i: i32) -> vec4f { return vec4f(up2(${name}[2 * i]), up2(${name}[2 * i + 1])); }`);
        if (w) out.push(`fn store_${name}(i: i32, v: vec3f, T: f32) { ${name}[2 * i] = pk(v.xy); ${name}[2 * i + 1] = pk(vec2f(v.z, T)); }`);
      } else if (kind === 'spare') {
        out.push(`fn load_${name}(i: i32) -> vec3f { return vec3f(up2(${name}[2 * i]), up2(${name}[2 * i + 1]).x); }`);
        if (w) out.push(`fn store_${name}(i: i32, v: vec3f) { ${name}[2 * i] = pk(v.xy); ${name}[2 * i + 1] = pk(vec2f(v.z, 0.0)); }`);
      } else {
        out.push(`fn load_${name}(i: i32, L: i32) -> Adj {
  let a = up2(${name}[3 * i]); let b = up2(${name}[3 * i + 1]); let c = up2(${name}[3 * i + 2]);
  let s = 1.0 / f32(2 * L + 1);
  return Adj(vec3f(a, b.x) * s, vec3f(b.y, c) * s);
}`);
        if (w)
          out.push(`fn store_${name}(i: i32, L: i32, v: Adj) {
  let s = f32(2 * L + 1); let g = v.g * s; let h = v.h * s;
  ${name}[3 * i] = pk(g.xy); ${name}[3 * i + 1] = pk(vec2f(g.z, h.x)); ${name}[3 * i + 2] = pk(h.yz);
}`);
      }
    } else {
      if (kind === 'half') {
        out.push(`fn load_${name}(i: i32) -> Half { let j = 4 * i; return Half(vec3f(bf(${name}[j]), bf(${name}[j + 1]), bf(${name}[j + 2])), bf(${name}[j + 3])); }`);
        if (w) out.push(`fn store_${name}(i: i32, rad: vec3f, T: f32, tau: f32) { let j = 4 * i; ${name}[j] = bu(rad.x); ${name}[j + 1] = bu(rad.y); ${name}[j + 2] = bu(rad.z); ${name}[j + 3] = bu(T); }`);
      } else if (kind === 'keep') {
        out.push(`fn load_${name}(i: i32) -> vec4f { let j = 4 * i; return vec4f(bf(${name}[j]), bf(${name}[j + 1]), bf(${name}[j + 2]), bf(${name}[j + 3])); }`);
        if (w) out.push(`fn store_${name}(i: i32, v: vec3f, T: f32) { let j = 4 * i; ${name}[j] = bu(v.x); ${name}[j + 1] = bu(v.y); ${name}[j + 2] = bu(v.z); ${name}[j + 3] = bu(T); }`);
      } else if (kind === 'spare') {
        out.push(`fn load_${name}(i: i32) -> vec3f { let j = 3 * i; return vec3f(bf(${name}[j]), bf(${name}[j + 1]), bf(${name}[j + 2])); }`);
        if (w) out.push(`fn store_${name}(i: i32, v: vec3f) { let j = 3 * i; ${name}[j] = bu(v.x); ${name}[j + 1] = bu(v.y); ${name}[j + 2] = bu(v.z); }`);
      } else {
        out.push(`fn load_${name}(i: i32, L: i32) -> Adj {
  let j = 6 * i;
  return Adj(vec3f(bf(${name}[j]), bf(${name}[j + 1]), bf(${name}[j + 2])), vec3f(bf(${name}[j + 3]), bf(${name}[j + 4]), bf(${name}[j + 5])));
}`);
        if (w)
          out.push(`fn store_${name}(i: i32, L: i32, v: Adj) {
  let j = 6 * i;
  ${name}[j] = bu(v.g.x); ${name}[j + 1] = bu(v.g.y); ${name}[j + 2] = bu(v.g.z);
  ${name}[j + 3] = bu(v.h.x); ${name}[j + 4] = bu(v.h.y); ${name}[j + 5] = bu(v.h.z);
}`);
      }
    }
  }
  // every access goes through the orientation's half of the buffer
  for (let k = start; k < out.length; k++)
    for (const name of Object.keys(use))
      if (out[k].startsWith(`fn load_${name}(`) || out[k].startsWith(`fn store_${name}(`))
        out[k] = out[k].replace('{', `{ let o = base_${name}();`).replaceAll(`${name}[`, `${name}[o + `);
  return out.join('\n');
}

// half-pixels and leaf rays, read from `halves`; rows outside the domain are empty space
const leaves = /* wgsl */ `
fn halfAt(c: i32, k: i32, r: i32) -> Half {
  if (r < 0 || r >= N) { return Half(vec3f(0.0), 1.0); }
  return load_halves((k * N + c) * N + r);
}
fn leafRay(c: i32, rise: i32, row: i32) -> Ray {
  let k = abs(rise);
  let p = halfAt(c, k, row);
  let q = halfAt(c, k, row + rise);
  return join(Ray(p.rad, p.rad, p.T), Ray(q.rad, q.rad, q.T));
}`;

const coneFn = /* wgsl */ `
fn cone(L: i32, rise: i32) -> f32 { return cones[2 * L - 2 + i32(countTrailingZeros(u32(L))) + rise + L]; }`;

export function halvesShader(cfg: ShaderConfig) {
  return /* wgsl */ `${header(cfg)}
@group(0) @binding(2) var scene: texture_2d<f32>;
@group(0) @binding(3) var<storage, read_write> halvesOut: array<u32>;
${codecs(cfg.precision, { halvesOut: 'half' }, new Set(['halvesOut']))}

@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32, @builtin(num_workgroups) groups: vec3u) {
  orient = params.orient + i32(wid.z);
  let i = flatIndex(wid, lid, groups);
  if (i >= params.count) { return; }
  let ii = i32(i);
  let r = ii % N;
  let c = (ii / N) % N;
  let k = ii / (N * N);
  let m = textureLoad(scene, pixelOf(c, r), 0);
  if (m.a >= 1.0) {
    store_halvesOut(ii, m.rgb, 0.0, F16_MAX);
    return;
  }
  let x = extinction(max(m.a, 0.0)) * select(HALF_CHORD1, HALF_CHORD0, k == 0);
  store_halvesOut(ii, m.rgb * (x * phi1(x)), exp(-x), x);
}`;
}

export function upShader(cfg: ShaderConfig) {
  return /* wgsl */ `${header(cfg)}
@group(0) @binding(2) var<storage, read> halves: array<u32>;
@group(0) @binding(3) var<storage, read> keepIn: array<u32>;
@group(0) @binding(4) var<storage, read> spareIn: array<u32>;
@group(0) @binding(5) var<storage, read_write> keepOut: array<u32>;
@group(0) @binding(6) var<storage, read_write> spareOut: array<u32>;
${codecs(cfg.precision, { halves: 'half', keepIn: 'keep', spareIn: 'spare', keepOut: 'keep', spareOut: 'spare' }, new Set(['keepOut', 'spareOut']))}
${leaves}

fn child(L: i32, block: i32, rise: i32, row: i32) -> Ray {
  if (!touches(rise, row)) { return EMPTY; }
  if (L == 1) { return leafRay(block, rise, row); }
  let i = rayIndex(L, block, rise, row);
  let k = load_keepIn(i);
  let s = load_spareIn(i);
  if ((block & 1) == 0) { return Ray(k.xyz, s, k.w); }
  return Ray(s, k.xyz, k.w);
}

@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32, @builtin(num_workgroups) groups: vec3u) {
  orient = params.orient + i32(wid.z);
  let i = flatIndex(wid, lid, groups);
  if (i >= params.count) { return; }
  let ii = i32(i);
  let L = params.level;
  let H = L / 2;
  let byRow = divmod(ii, N + L);
  let byRise = divmod(byRow.x, 2 * L + 1);
  let slot = byRow.y;
  let rise = byRise.y - L;
  let block = byRise.x;
  let row = rowOfSlot(L, rise, slot);
  if (!touches(rise, row)) { return; }   // never read
  var F = vec3f(0.0);
  var B = vec3f(0.0);
  var T = 0.0;
  for (var bend = -2; bend <= 2; bend++) {
    let w = bendWeight(L, rise, bend);
    if (w == 0.0) { continue; }
    let a = (rise - bend) / 2;
    let r = join(child(H, 2 * block, a, row), child(H, 2 * block + 1, rise - a, row + a));
    F += w * r.F;
    B += w * r.B;
    T += w * r.T;
  }
  let first = (block & 1) == 0;
  store_keepOut(ii, select(B, F, first), T);
  if (params.top == 0) { store_spareOut(ii, select(F, B, first)); }
}`;
}

const GL_HAT = gaussLegendre(HAT_NODES);
const GL_SUN = gaussLegendre(SUN_NODES);
const list = (xs: number[]) => xs.map(f32).join(', ');

// The light from outside arriving at the ends of the top rays (see outside.ts, which this mirrors): `outside` holds
// vec4f entries: per side and rise, the sky and suns over the ray's lines; the sky by direction; shapes; suns.
// Without shapes it is a lookup.
function outsideCode(N: number, shapes: boolean) {
  if (!shapes)
    return /* wgsl */ `
fn entering(side: i32, pivot: f32, R: i32) -> vec3f { return outside[(2 * orient + side) * ${2 * N + 1} + R + N].rgb; }`;
  return /* wgsl */ `
const CONES_PER_SIDE: i32 = ${2 * N + 1};
const SKY_AT: i32 = ${4 * (2 * N + 1)};
const SKY_SAMPLES: i32 = ${SKY_SAMPLES};
const HAT_NODES: i32 = ${HAT_NODES};
const HAT_X = array<f32, ${HAT_NODES}>(${list(GL_HAT.nodes)});
const HAT_W = array<f32, ${HAT_NODES}>(${list(GL_HAT.weights)});
const SUN_NODES: i32 = ${SUN_NODES};
const SUN_X = array<f32, ${SUN_NODES}>(${list(GL_SUN.nodes)});
const SUN_W = array<f32, ${SUN_NODES}>(${list(GL_SUN.weights)});
const NONE: f32 = 3.0e38;

fn chordOf(s: f32) -> f32 { return 2.0 * (HALF_CHORD0 + (HALF_CHORD1 - HALF_CHORD0) * abs(s)); }
fn hatAt(R: i32, s: f32) -> f32 { return max(0.0, 1.0 - abs(f32(N) * s - f32(R))); }

fn skyAt(d: vec2f) -> vec3f {
  var x = atan2(d.y, d.x) * (f32(SKY_SAMPLES) / (2.0 * PI));
  if (x < 0.0) { x += f32(SKY_SAMPLES); }
  let i = min(i32(floor(x)), SKY_SAMPLES - 1);
  return mix(outside[SKY_AT + i].rgb, outside[SKY_AT + (i + 1) % SKY_SAMPLES].rgb, x - f32(i));
}
// looking out of a side of the orientation along slope s, in pixel axes
fn outward(side: i32, s: f32) -> vec2f {
  let sg = select(-1.0, 1.0, side == 1);
  return select(vec2f(sg * s, sg), vec2f(sg, sg * s), orient == 0);
}
fn isCircle(i: u32) -> bool { return outside[settings.shapesAt + 2u * i + 1u].w > 0.5; }
// shape i in the orientation's frame (u, v): a rect (u0, v0, u1, v1) or a circle (u, v, r, 0)
fn shapeFrame(i: u32) -> vec4f {
  let a = outside[settings.shapesAt + 2u * i];
  if (orient == 0) { return a; }
  return select(a.yxwz, vec4f(a.y, a.x, a.z, a.w), isCircle(i));
}
// the parameters t where pivot + t (sg, sg s) is inside a shape: (first, last), first > last if it misses
fn meet(box: vec4f, circle: bool, up: f32, pv: f32, sg: f32, s: f32) -> vec2f {
  if (!circle) {
    var a = sg * (box.x - up);
    var b = sg * (box.z - up);
    if (a > b) { let t = a; a = b; b = t; }
    if (s == 0.0) {
      if (pv < box.y || pv > box.w) { return vec2f(1.0, -1.0); }
    } else {
      var c = (box.y - pv) / (sg * s);
      var d = (box.w - pv) / (sg * s);
      if (c > d) { let t = c; c = d; d = t; }
      a = max(a, c);
      b = min(b, d);
    }
    return vec2f(a, b);
  }
  // by the centre's distance from the line, which stays accurate far from the shape
  let wu = box.x - up;
  let wv = box.y - pv;
  let A = 1.0 + s * s;
  let e = wv - s * wu;
  let gap = box.z * box.z - e * e / A;
  if (gap < 0.0) { return vec2f(1.0, -1.0); }
  let half = sqrt(gap / A);
  let centre = sg * (wu + s * wv) / A;
  return vec2f(centre - half, centre + half);
}
// where light comes into the domain along the line: the end of its crossing nearest the outside (−N if it misses)
fn entryOf(pv: f32, sg: f32, s: f32) -> f32 {
  let n = f32(N);
  if (s == 0.0) { return select(-n, 0.0, pv >= 0.0 && pv <= n); }
  let a = -pv / (sg * s);
  let b = (n - pv) / (sg * s);
  let lo = max(-n, min(a, b));
  let hi = min(0.0, max(a, b));
  return select(-n, hi, hi >= lo);
}
// the shapes this workgroup's lines may meet, culled once per workgroup (see main): index | sides << 30
const LISTED: u32 = ${WORKGROUP}u;
var<workgroup> listed: array<u32, LISTED>;
var<workgroup> listedBox: array<vec4f, LISTED>;   // the listed shapes in the orientation's frame (shapeFrame)
var<workgroup> listedCount: atomic<u32>;
var<private> shapeCount: u32;   // entries to walk: the list, or every shape when it overflowed
var<private> overflowed: bool;
// the shape at entry j of the walk if it may meet lines out of this side, else −1
fn shapeOf(j: u32, side: i32) -> i32 {
  if (overflowed) { return i32(j); }
  let p = listed[j];
  return select(-1, i32(p & 0x1fffffffu), ((p >> 30u) & (1u << u32(side))) != 0u);
}
// entry j's shape in the frame, from workgroup memory unless the list overflowed
fn entryBox(j: u32) -> vec4f {
  if (overflowed) { return shapeFrame(j); }
  return listedBox[j];
}
fn entryCircle(j: u32) -> bool {
  if (overflowed) { return isCircle(j); }
  return (listed[j] & 0x20000000u) != 0u;
}
fn entryBounds(j: u32) -> vec4f {
  let box = entryBox(j);
  return select(box, vec4f(box.xy - box.z, box.xy + box.z), entryCircle(j));
}
// the nearest shape met looking out along a line through (up, pv), among the listed ones this ray's lines may meet:
// the first 32 by the bits of mask, later ones (when more) tested again
fn nearest(side: i32, mask: u32, more: bool, up: f32, pv: f32, lo: f32, hi: f32, sg: f32, s: f32) -> i32 {
  let te = entryOf(pv, sg, s);
  var best = -1;
  var bestKey = NONE;
  let count = select(min(shapeCount, 32u), shapeCount, more);
  for (var j = 0u; j < count; j++) {
    var i: i32;
    if (j < 32u) {
      if (((mask >> j) & 1u) == 0u) { continue; }
      i = shapeOf(j, side);
    } else {
      i = shapeOf(j, side);
      if (i < 0 || !mayMeetFrom(side, entryBounds(j), up, pv, pv, lo, hi)) { continue; }
    }
    let m = meet(entryBox(j), entryCircle(j), up, pv, sg, s);
    if (m.x <= m.y && m.y > te) {
      let key = max(m.x, te);
      if (key < bestKey) { bestKey = key; best = i; }
    }
  }
  return best;
}
// whether a shape's box (u0, v0, u1, v1) may meet a line through (up, v) with v in [p0, p1] and slope in [lo, hi]: at
// u = up + d those lines cover [p0 + min(lo d, hi d), p1 + max(lo d, hi d)], concave and convex in d, so their extremes
// over the box's width are at its edges
fn mayMeet(bb: vec4f, up: f32, p0: f32, p1: f32, lo: f32, hi: f32) -> bool {
  let d0 = bb.x - up;
  let d1 = bb.z - up;
  let lowest = p0 + min(min(lo * d0, hi * d0), min(lo * d1, hi * d1));
  let highest = p1 + max(max(lo * d0, hi * d0), max(lo * d1, hi * d1));
  return lowest <= bb.w && highest >= bb.y;
}
// the same, for lines looked along out of one side: a shape wholly beyond the far edge is never seen from this side
fn mayMeetFrom(side: i32, bb: vec4f, up: f32, p0: f32, p1: f32, lo: f32, hi: f32) -> bool {
  if (side == 0 && bb.x >= f32(N)) { return false; }
  if (side == 1 && bb.z <= 0.0) { return false; }
  return mayMeet(bb, up, p0, p1, lo, hi);
}
fn boxOf(i: u32) -> vec4f {
  let box = shapeFrame(i);
  return select(box, vec4f(box.xy - box.z, box.xy + box.z), isCircle(i));
}

// the light from outside arriving at one end of a top ray over its lines (side 0: the back end, pivot (0, pivot);
// side 1: the front end, pivot (N, pivot)), cone-weighted: the top ray's adjoint
fn entering(side: i32, pivot: f32, R: i32) -> vec3f {
  var out = outside[(2 * orient + side) * CONES_PER_SIDE + R + N].rgb;
  let sg = select(-1.0, 1.0, side == 1);
  let up = select(0.0, f32(N), side == 1);
  let n = f32(N);
  let lo = max(-1.0, f32(R - 1) / n);
  let hi = min(1.0, f32(R + 1) / n);
  let mid = f32(R) / n;
  // the listed shapes this ray's lines may meet; most rays meet none and stop here
  var mask = 0u;
  var more = false;
  for (var j = 0u; j < shapeCount; j++) {
    if (shapeOf(j, side) < 0 || !mayMeetFrom(side, entryBounds(j), up, pivot, pivot, lo, hi)) { continue; }
    if (j < 32u) { mask |= 1u << j; } else { more = true; }
  }
  if (mask == 0u && !more) { return out; }
  for (var k = 0; k < 2 * HAT_NODES; k++) {
    let second = k >= HAT_NODES;
    let a = select(lo, mid, second);
    let b = select(mid, hi, second);
    if (b <= a) { continue; }
    let s = a + (b - a) * HAT_X[k % HAT_NODES];
    let seen = nearest(side, mask, more, up, pivot, lo, hi, sg, s);
    if (seen < 0) { continue; }
    let w = HAT_W[k % HAT_NODES] * (b - a) * hatAt(R, s) / ((1.0 + s * s) * chordOf(s));
    out += w * (outside[settings.shapesAt + 2u * u32(seen) + 1u].rgb - skyAt(outward(side, s)));
  }
  // suns, where a shape blocks them
  for (var j = 0u; j < settings.suns; j++) {
    let d = outside[settings.sunsAt + 2u * j];
    let E = outside[settings.sunsAt + 2u * j + 1u].rgb;
    let du = select(d.y, d.x, orient == 0);
    let dv = select(d.x, d.y, orient == 0);
    let theta = atan2(sg * dv, sg * du);
    let r = d.z;
    if (r <= 0.0) {
      if (theta < atan(lo) || theta > atan(hi)) { continue; }
      let s = tan(theta);
      let w = hatAt(R, s) / chordOf(s) * select(1.0, 0.5, abs(s) >= 1.0 - 1e-6);
      if (w > 0.0 && nearest(side, mask, more, up, pivot, lo, hi, sg, s) >= 0) { out -= w * E; }
      continue;
    }
    for (var piece = 0; piece < 2; piece++) {
      let a = select(lo, mid, piece == 1);
      let b = select(mid, hi, piece == 1);
      if (b <= a) { continue; }
      let t0 = max(atan(a), theta - r);
      let t1 = min(atan(b), theta + r);
      if (t1 <= t0) { continue; }
      for (var k = 0; k < SUN_NODES; k++) {
        let t = t0 + (t1 - t0) * SUN_X[k];
        let s = tan(t);
        if (nearest(side, mask, more, up, pivot, lo, hi, sg, s) >= 0) { out -= (SUN_W[k] * (t1 - t0) * hatAt(R, s) / (chordOf(s) * 2.0 * r)) * E; }
      }
    }
  }
  return out;
}`;
}

// A workgroup that asks for the light from outside first lists, with all its threads, the shapes that its lines may
// meet from each side: lines through back pivots b.x … b.y looking out of side 0, through front pivots e.x … e.y out of
// side 1, slopes lo … hi. The bounds follow from the workgroup's index range, the same for every thread; when the range
// is not one (block, rise) (small N), every shape is walked instead. Workgroup memory starts zeroed, so the count needs
// no reset; the barrier is reached by every thread, valid or not.
const listCode = /* wgsl */ `
fn listShapes(together: bool, b: vec2f, e: vec2f, lo: f32, hi: f32, lid: u32) {
  if (together && settings.shapes > 0u) {
    for (var k = lid; k < settings.shapes; k += ${WORKGROUP}u) {
      let bb = boxOf(k);
      let sides = select(0u, 1u, mayMeetFrom(0, bb, 0.0, b.x, b.y, lo, hi)) | select(0u, 2u, mayMeetFrom(1, bb, f32(N), e.x, e.y, lo, hi));
      if (sides != 0u) {
        let at = atomicAdd(&listedCount, 1u);
        if (at < LISTED) {
          listed[at] = k | (sides << 30u) | select(0u, 0x20000000u, isCircle(k));
          listedBox[at] = shapeFrame(k);
        }
      }
    }
  }
  workgroupBarrier();
  let n = atomicLoad(&listedCount);
  overflowed = !together || n > LISTED;
  shapeCount = select(n, settings.shapes, overflowed);
}
// the start rows of slots f … l (f ≤ l) of rise a at level L: slots below N are rows, slots from N on (a ≥ 0) rows − N − L
fn slotRows(L: i32, a: i32, f: i32, l: i32) -> vec2i {
  if (a < 0 || l < N) { return vec2i(f, l); }
  if (f >= N) { return vec2i(f - N - L, l - N - L); }
  return vec2i(-L, N - 1);
}`;

// the first merge down, fused: each workgroup's children of one (block, rise a) reach parents of rises 2a − 2 … 2a + 2
const cullCode = /* wgsl */ `
fn cull(first: i32, lid: u32) {
  let L = params.level;
  let last = min(first + ${WORKGROUP - 1}, i32(params.count) - 1);
  let f = divmod(first, N + L);
  let l = divmod(last, N + L);
  let together = f.x == l.x && f.y <= l.y;
  let byRise = divmod(f.x, 2 * L + 1);
  let a = byRise.y - L;
  let firstHalf = (byRise.x & 1) == 0;
  let r = slotRows(L, a, f.y, l.y);
  let Rlo = max(2 * a - 2, -N);
  let Rhi = min(2 * a + 2, N);
  let back = select(vec2i(r.x - (Rhi - a), r.y - (Rlo - a)), r, firstHalf);
  let front = select(r + a, vec2i(r.x + Rlo, r.y + Rhi), firstHalf);
  listShapes(together, vec2f(back) + 0.5, vec2f(front) + 0.5, max(-1.0, f32(Rlo - 1) / f32(N)), min(1.0, f32(Rhi + 1) / f32(N)), lid);
}`;

/**
 * The top rays' adjoints, when there are shapes outside: the light from outside arriving at each top ray's two ends,
 * computed once per ray and stored as level N (laid out like any level: one block, 2N + 1 rises, 2N slots). The first
 * merge down then reads them like any other level's. Without shapes it is not run: the fused first merge down looks
 * the light up in a table instead.
 */
export function topShader(cfg: ShaderConfig) {
  return /* wgsl */ `${header(cfg)}
@group(0) @binding(5) var<storage, read> outside: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> adjOut: array<u32>;
${codecs(cfg.precision, { adjOut: 'adjoint' }, new Set(['adjOut']))}
${outsideCode(cfg.N, true)}
${listCode}
@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32, @builtin(num_workgroups) groups: vec3u) {
  orient = params.orient + i32(wid.z);
  let i = flatIndex(wid, lid, groups);
  let ii = i32(min(i, params.count - 1u));
  let bySlot = divmod(ii, 2 * N);
  let a = bySlot.x - N;
  let row = rowOfSlot(N, a, bySlot.y);
  let valid = i < params.count && touches(a, row);
  // the workgroup's rays: one rise when 2N is a multiple of the workgroup
  let first = i32(i - lid);
  let f = divmod(first, 2 * N);
  let l = divmod(min(first + ${WORKGROUP - 1}, i32(params.count) - 1), 2 * N);
  let ra = f.x - N;
  let r = slotRows(N, ra, f.y, l.y);
  listShapes(f.x == l.x && f.y <= l.y, vec2f(r) + 0.5, vec2f(r + ra) + 0.5, max(-1.0, f32(ra - 1) / f32(N)), min(1.0, f32(ra + 1) / f32(N)), lid);
  if (!valid) { return; }
  store_adjOut(ii, N, Adj(entering(1, f32(row + a) + 0.5, a), entering(0, f32(row) + 0.5, a)));
}`;
}

/** The merge down at one level. `top`: the first one (L = N/2), whose parents are the top rays: their adjoints are the
 * light from outside, computed here from `outside` instead of read; `shapes`: the variant for when there are shapes. */
export function downShader(cfg: ShaderConfig, top = false, shapes = false) {
  return /* wgsl */ `${header(cfg)}
@group(0) @binding(3) var<storage, read> cones: array<f32>;
@group(0) @binding(4) var<storage, read> keep: array<u32>;
${top ? '@group(0) @binding(5) var<storage, read> outside: array<vec4f>;' : '@group(0) @binding(5) var<storage, read> adjIn: array<u32>;'}
@group(0) @binding(6) var<storage, read_write> adjOut: array<u32>;
${codecs(cfg.precision, top ? { keep: 'keep', adjOut: 'adjoint' } : { keep: 'keep', adjIn: 'adjoint', adjOut: 'adjoint' }, new Set(['adjOut']))}
${coneFn}
${top ? outsideCode(cfg.N, shapes) : ''}

fn parent(P: i32, block: i32, rise: i32, row: i32) -> Adj {
${top ? '  return Adj(entering(1, f32(row + rise) + 0.5, rise), entering(0, f32(row) + 0.5, rise));' : '  return load_adjIn(rayIndex(P, block, rise, row), P);'}
}
// what the merge down needs of a sibling: (F, T) of a first half, (B, T) of a second; empty space off the domain
fn sibling(L: i32, block: i32, rise: i32, row: i32) -> vec4f {
  if (!touches(rise, row)) { return vec4f(0.0, 0.0, 0.0, 1.0); }
  return load_keep(rayIndex(L, block, rise, row));
}

${top && shapes ? listCode + cullCode : ''}
@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32, @builtin(num_workgroups) groups: vec3u) {
  orient = params.orient + i32(wid.z);
  let i = flatIndex(wid, lid, groups);
  let L = params.level;
  let P = 2 * L;
  let ii = i32(min(i, params.count - 1u));
  let byRow = divmod(ii, N + L);
  let byRise = divmod(byRow.x, 2 * L + 1);
  let a = byRise.y - L;
  let block = byRise.x;
  let row = rowOfSlot(L, a, byRow.y);
  let valid = i < params.count && touches(a, row);   // others are never read
${top && shapes ? '  cull(i32(i - lid), lid);\n' : ''}  if (!valid) { return; }
  var g = vec3f(0.0);
  var h = vec3f(0.0);
  if ((block & 1) == 0) {
    for (var bend = -2; bend <= 2; bend++) {
      let R = 2 * a + bend;
      let w = bendWeight(P, R, bend);
      if (w == 0.0) { continue; }
      let second = sibling(L, block + 1, R - a, row + a);   // (B, T)
      let m = parent(P, block / 2, R, row);
      g += w * (cone(P, R) * second.xyz + second.w * m.g);
      h += w * m.h;
    }
  } else {
    for (var bend = -2; bend <= 2; bend++) {
      let R = 2 * a + bend;
      let w = bendWeight(P, R, bend);
      if (w == 0.0) { continue; }
      let start = row - (R - a);
      let first = sibling(L, block - 1, R - a, start);   // (F, T)
      let m = parent(P, block / 2, R, start);
      g += w * m.g;
      h += w * (cone(P, R) * first.xyz + first.w * m.h);
    }
  }
  store_adjOut(ii, L, Adj(g, h));
}`;
}

export function gatherShader(cfg: ShaderConfig) {
  const rows = gatherRows(cfg.N), cols = WORKGROUP / rows;
  return /* wgsl */ `${header(cfg)}
@group(0) @binding(2) var<storage, read> halves: array<u32>;
@group(0) @binding(3) var<storage, read> cones: array<f32>;
@group(0) @binding(4) var<storage, read> adjIn: array<u32>;
@group(0) @binding(5) var scene: texture_2d<f32>;
@group(0) @binding(6) var<storage, read_write> fluence: array<vec4f>;
@group(0) @binding(7) var outTex: texture_storage_2d<rgba16float, write>;
${codecs(cfg.precision, { halves: 'half', adjIn: 'adjoint' }, new Set())}
${leaves}
${coneFn}
// the adjoint of leaf ray (c, a, row), from the level-2 adjoints: the merge down's last step, never stored
fn leafAdjoint(c: i32, a: i32, row: i32) -> Adj {
  var g = vec3f(0.0);
  var h = vec3f(0.0);
  let block = c / 2;
  if ((c & 1) == 0) {
    for (var bend = -1; bend <= 1; bend++) {
      let R = 2 * a + bend;
      let w = bendWeight(2, R, bend);
      if (w == 0.0) { continue; }
      let second = leafRay(c + 1, R - a, row + a);
      let m = load_adjIn(rayIndex(2, block, R, row), 2);
      g += w * (cone(2, R) * second.B + second.T * m.g);
      h += w * m.h;
    }
  } else {
    for (var bend = -1; bend <= 1; bend++) {
      let R = 2 * a + bend;
      let w = bendWeight(2, R, bend);
      if (w == 0.0) { continue; }
      let start = row - (R - a);
      let first = leafRay(c - 1, R - a, start);
      let m = load_adjIn(rayIndex(2, block, R, start), 2);
      g += w * m.g;
      h += w * (cone(2, R) * first.F + first.T * m.h);
    }
  }
  return Adj(g, h);
}

// one thread per pixel, tiles of GATHER_ROWS rows × columns: each thread builds the three leaves starting at its pixel
// once; the light a leaf hands to the pixel where it ends is passed to that neighbour through workgroup memory
const TILE_R: i32 = ${rows};
const TILE_C: i32 = ${cols};
var<workgroup> fromBelow: array<vec3f, ${rows * cols}>;   // by receiving pixel: from the rise +1 leaf starting a row before
var<workgroup> fromAbove: array<vec3f, ${rows * cols}>;   // by receiving pixel: from the rise −1 leaf starting a row after

// ∂E/∂(radiance) of the leaf's first half (the pixel it starts at) and second half (the pixel it ends at)
struct Leaf { first: vec3f, second: vec3f }
fn leaf(c: i32, a: i32, row: i32) -> Leaf {
  let m = leafAdjoint(c, a, row);
  let k = abs(a);
  let cn = cone(1, a);
  let p = halfAt(c, k, row);
  let q = halfAt(c, k, row + a);
  return Leaf(cn * q.rad + q.T * m.g + m.h, m.g + cn * p.rad + p.T * m.h);
}

@compute @workgroup_size(${rows}, ${cols})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  orient = params.orient + i32(wid.z);
  let lr = i32(lid.x);
  let lc = i32(lid.y);
  let r = i32(wid.x) * TILE_R + lr;
  let c = i32(wid.y) * TILE_C + lc;
  let valid = c < N;   // N is a multiple of TILE_R, so r < N
  let slot = lc * TILE_R + lr;
  var rising = Leaf(vec3f(0.0), vec3f(0.0));
  var level = rising;
  var falling = rising;
  if (valid) {
    rising = leaf(c, 1, r);
    level = leaf(c, 0, r);
    falling = leaf(c, -1, r);
    if (lr + 1 < TILE_R) { fromBelow[slot + 1] = rising.second; }
    if (lr > 0) { fromAbove[slot - 1] = falling.second; }
    // the tile's halo: leaves that start just outside it and end inside
    if (lr == 0) { fromBelow[slot] = leaf(c, 1, r - 1).second; }
    if (lr == TILE_R - 1) { fromAbove[slot] = leaf(c, -1, r + 1).second; }
  }
  workgroupBarrier();
  if (!valid) { return; }
  let p = pixelOf(c, r);
  let wi = p.y * N + p.x;
  let m = textureLoad(scene, p, 0);
  var phi = vec3f(0.0);
  if (m.a >= 1.0) {
    phi = PI * m.rgb;   // an opaque pixel shows its own radiance: π per orientation makes 2π S
  } else {
    let sigma = extinction(max(m.a, 0.0));
    let x0 = sigma * HALF_CHORD0;
    let x1 = sigma * HALF_CHORD1;
    let D0 = HALF_CHORD0 * phi1(x0);
    let D1 = HALF_CHORD1 * phi1(x1);
    let own = 4.0 * (cone(1, 0) * HALF_CHORD0 * psi(x0) + (cone(1, -1) + cone(1, 1)) * HALF_CHORD1 * psi(x1));
    phi = (level.first + level.second) * D0
        + (rising.first + falling.first + fromBelow[slot] + fromAbove[slot]) * D1
        + own * m.rgb;
  }
  if (orient == 0) {
    fluence[wi] = vec4f(phi, 0.0);
  } else {
    let total = (fluence[wi].xyz + phi) * settings.outScale;
    fluence[wi] = vec4f(total, 1.0);
    textureStore(outTex, p, vec4f(total, 1.0));
  }
}`;
}
