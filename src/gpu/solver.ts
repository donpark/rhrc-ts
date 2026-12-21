// The WebGPU solver. Build one per (device, size, options); each solve() runs the whole cascade in one compute pass:
// 4 · log2(N) dispatches, or 2 · log2(N) + 1 at small sizes where each runs both orientations (two more, or one, with
// shapes outside); constant cost for a given size whatever the scene holds.

import { packOutside, prepareOutside, type Outside } from '../outside.ts';
import type { RGB, Rect, Scene } from '../scene.ts';
import { assertSize, coneTable, DEFAULT_CHORDS, rayCount } from '../tables.ts';
import { downShader, gatherRows, gatherShader, halvesShader, strides, topShader, upShader, WORKGROUP, type Precision, type ShaderConfig } from './shaders.ts';

export interface RHRCOptions {
  /** scene size N in pixels per side: a power of two ≥ 4 */
  size: number;
  /** average three bent paths at even slopes (removes the spokes of plain HRC, blurs a little more). Default false. */
  tent?: boolean;
  /** storage precision of the cascade. 'f16' halves memory and bandwidth; 'f32' matches the CPU solver to ~1e-6.
   * Default 'f16'. */
  precision?: Precision;
  /** uniform radiance entering the domain from outside: a uniform sky, added to `outside.sky`. Default 0. */
  ambient?: RGB | number;
  /** light from outside the domain: a sky that varies with direction, suns, and shapes at any distance */
  outside?: Outside;
  /** write mean radiance over directions (fluence / 2π) rather than fluence. Default true. */
  normalize?: boolean;
  /** leaf chord lengths for slope classes 0 and ±1. Default DEFAULT_CHORDS. */
  chords?: readonly [number, number];
  /** @internal for tests: compute the light from shapes outside in the first merge down, as when the device cannot hold
   * the top rays' buffer, instead of in a pass of its own */
  fuseOutside?: boolean;
  /** @internal for tests: whether each dispatch runs both orientations (default: at small sizes, see bothOrientations) */
  fuseOrientations?: boolean;
  /** a texture to read the scene from instead of the solver's own (size × size, a float format) */
  sceneTexture?: GPUTexture;
  label?: string;
}

/**
 * How the first merge down gets the light from outside: 'table', looked up (no shapes outside); 'stored', computed per
 * top ray by a pass of its own into a buffer held while there are shapes; 'fused', computed in the merge down itself, for
 * each parent of each ray (several times per top ray, without the buffer: when the device cannot hold it).
 */
type Mode = 'table' | 'stored' | 'fused';

interface Dispatch {
  label: string;
  pipeline: GPUComputePipeline;
  bindGroup: () => GPUBindGroup;
  groups: [number, number, number];
  /** the modes it runs in; all when absent */
  modes?: Mode[];
}

type Kind = 'halves' | 'up' | 'down' | 'downTop' | 'downShapes' | 'top' | 'gather';

const PARAM_STRIDE = 256;
const MAX_GROUPS_X = 65535;

/**
 * Whether each dispatch runs both orientations. It halves the dispatches, at twice the cascade's memory: worth it where
 * dispatches, not memory traffic, bound the solve. On an Apple M4 Pro, 1.1–1.6× faster up to 128² and at 256² in f16;
 * slower from 256² in f32 and 512² in f16, where the two orientations' working sets compete for cache.
 */
export function bothOrientations(size: number, precision: Precision): boolean {
  return size <= 128 || (size <= 256 && precision === 'f16');
}

function bufferSizes(size: number, precision: Precision, split = bothOrientations(size, precision)) {
  assertSize(size);
  const s = strides(precision), k = split ? 2 : 1;
  const sizes = [k * 2 * size * size * s.half, size * size * 16, ...scratchSizes(size, precision).map((b) => k * b)];
  for (let L = 2; L <= size / 2; L *= 2) sizes.push(k * rayCount(size, L) * s.keep);
  return sizes;
}

/**
 * The device limits a solver of this size needs: pass them to `adapter.requestDevice({ requiredLimits })`. `shapes`:
 * also fit the buffer that makes shapes outside faster (at 2048² it exceeds the default limits; without it, shapes still
 * work, computed in the first merge down).
 */
export function requiredLimits(size: number, precision: Precision = 'f16', shapes = false): { maxStorageBufferBindingSize: number; maxBufferSize: number } {
  const largest = Math.max(...bufferSizes(size, precision), shapes ? topBytes(size, precision) : 0);
  return { maxStorageBufferBindingSize: largest, maxBufferSize: largest };
}

/** Bytes of the buffer a solver holds while there are shapes outside: the top rays' adjoints (of both orientations when
 * one dispatch runs both). */
function topBytes(size: number, precision: Precision, split = bothOrientations(size, precision)) {
  return (split ? 2 : 1) * rayCount(size, size) * strides(precision).adjoint;
}

/**
 * Bytes of GPU memory a solver of this size holds (buffers and textures). `shapes`: while there are shapes outside, it
 * also holds the top rays' adjoints (12 · 4N² bytes in f16), if the device allows a buffer that large.
 */
export function memoryUsage(size: number, precision: Precision = 'f16', shapes = false): number {
  return bufferSizes(size, precision).reduce((a, b) => a + b, 0) + size * size * (16 + 8) + (shapes ? topBytes(size, precision) : 0);
}

function scratchSizes(N: number, precision: Precision): [number, number] {
  const s = strides(precision), sizes: [number, number] = [16, 16];
  for (let L = 2; L <= N / 2; L *= 2) {
    const k = Math.log2(L) % 2;
    sizes[k] = Math.max(sizes[k], rayCount(N, L) * s.adjoint);
    if (L < N / 2) sizes[k] = Math.max(sizes[k], rayCount(N, L) * s.spare);
  }
  return sizes;
}

/** set by RHRC.create while it constructs, so the constructor leaves compilation to it */
let compilingAsync = false;

const toRGB = (c: RGB | number | undefined): RGB => (c === undefined ? [0, 0, 0] : typeof c === 'number' ? [c, c, c] : c);

export class RHRC {
  readonly device: GPUDevice;
  readonly size: number;
  readonly tent: boolean;
  readonly precision: Precision;
  readonly normalize: boolean;
  /** rgba16float, size × size: the solution (mean radiance by default). TEXTURE_BINDING | STORAGE_BINDING | COPY_SRC. */
  readonly output: GPUTexture;
  /** the solution as vec4f per pixel, row-major (y · size + x). STORAGE | COPY_SRC. */
  readonly outputBuffer: GPUBuffer;
  #baseBytes = 0;
  /** bytes held by the solver's buffers and textures, now (the buffers for light from outside grow and shrink with it) */
  get byteSize(): number {
    return this.#baseBytes + this.#outsideBuffer.size + (this.#topBuffer?.size ?? 0);
  }
  #ownScene: GPUTexture;
  #scene: GPUTexture;
  #sceneView: GPUTextureView;
  #outputView: GPUTextureView;
  #settings: GPUBuffer;
  #ambient: RGB;
  #outside: Outside;
  #outsideBuffer!: GPUBuffer;
  /** the top rays' adjoints, while there are shapes outside (mode 'stored') */
  #topBuffer: GPUBuffer | null = null;
  #fuseOutside: boolean;
  #split: boolean;
  #chords: readonly [number, number];
  #shapes = 0;
  #suns = 0;
  #shapesAt = 0;
  #sunsAt = 0;
  #resources: (GPUBuffer | GPUTexture)[] = [];
  #program: Dispatch[] = [];
  #bindGroups: GPUBindGroup[] = [];
  #makeBindGroups: (() => GPUBindGroup)[] = [];
  #destroyed = false;
  #lastScene: Scene | null = null;

  /** Create a solver, compiling its pipelines without blocking. Prefer this to the constructor. */
  static async create(device: GPUDevice, options: RHRCOptions): Promise<RHRC> {
    compilingAsync = true;
    let solver: RHRC;
    try {
      solver = new RHRC(device, options);
    } finally {
      compilingAsync = false;
    }
    await solver.#compile(true);
    return solver;
  }

  static requiredLimits = requiredLimits;
  static memoryUsage = memoryUsage;

  /** Synchronous construction: pipelines compile before it returns (RHRC.create compiles without blocking). */
  constructor(device: GPUDevice, options: RHRCOptions) {
    const deferCompile = compilingAsync;
    const N = options.size;
    assertSize(N);
    this.device = device;
    this.size = N;
    this.tent = options.tent ?? false;
    this.precision = options.precision ?? 'f16';
    this.normalize = options.normalize ?? true;
    this.#ambient = toRGB(options.ambient);
    this.#outside = options.outside ?? {};
    this.#chords = options.chords ?? DEFAULT_CHORDS;
    const label = options.label ?? 'rhrc-ts';

    const split = (this.#split = options.fuseOrientations ?? bothOrientations(N, this.precision));
    const largest = Math.max(...bufferSizes(N, this.precision, split));
    const needs = { maxStorageBufferBindingSize: largest, maxBufferSize: largest };
    const limits = device.limits;
    if (needs.maxStorageBufferBindingSize > limits.maxStorageBufferBindingSize || needs.maxBufferSize > limits.maxBufferSize)
      throw new RangeError(
        `rhrc-ts: size ${N} (${this.precision}) needs buffers of ${needs.maxBufferSize} bytes; the device allows ` +
          `${Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize)}. Request RHRC.requiredLimits(${N}) ` +
          `in requestDevice({ requiredLimits }), use precision 'f16', or a smaller size.`,
      );

    const storage = GPUBufferUsage.STORAGE;
    let bytes = N * N * (16 + 8); // the scene and output textures
    const buffer = (name: string, size: number, usage: number = storage) => {
      const b = device.createBuffer({ label: `${label} ${name}`, size: Math.max(16, Math.ceil(size / 4) * 4), usage });
      this.#resources.push(b);
      bytes += b.size;
      return b;
    };
    const s = strides(this.precision);
    const pad = (size: number) => Math.max(16, Math.ceil(size / 4) * 4);
    /** a buffer per orientation: with `split`, both orientations' halves, orientation 1 in the upper half */
    const each = (name: string, size: number) => buffer(name, split ? 2 * pad(size) : size);

    this.#ownScene = device.createTexture({
      label: `${label} scene`,
      size: [N, N],
      format: 'rgba32float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC,
    });
    this.#resources.push(this.#ownScene);
    this.#scene = options.sceneTexture ?? this.#ownScene;
    this.#checkScene(this.#scene);
    this.#sceneView = this.#scene.createView();
    this.output = device.createTexture({
      label: `${label} output`,
      size: [N, N],
      format: 'rgba16float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC,
    });
    this.#resources.push(this.output);
    this.#outputView = this.output.createView();
    this.outputBuffer = buffer('output', N * N * 16, storage | GPUBufferUsage.COPY_SRC);

    const cones = new Float32Array(coneTable(N, this.tent, options.chords ?? DEFAULT_CHORDS));
    const conesBuffer = buffer('cones', cones.byteLength, storage | GPUBufferUsage.COPY_DST);
    device.queue.writeBuffer(conesBuffer, 0, cones);
    const halves = each('halves', 2 * N * N * s.half);
    const keep = new Map<number, GPUBuffer>();
    for (let L = 2; L <= N / 2; L *= 2) keep.set(L, each(`keep ${L}`, rayCount(N, L) * s.keep));
    const scratch = scratchSizes(N, this.precision).map((size, k) => each(`scratch ${k}`, size));
    const scratchOf = (L: number) => scratch[Math.log2(L) % 2];
    const unreadable = buffer('unused (read)', 16);
    const unwritable = buffer('unused (write)', 16);
    this.#settings = buffer('settings', 32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    this.#label = label;
    this.#fuseOutside = options.fuseOutside ?? false;
    this.#writeOutside(false);

    // ---- layouts ----
    const uniform = { buffer: { type: 'uniform' as const } };
    const read = { buffer: { type: 'read-only-storage' as const } };
    const write = { buffer: { type: 'storage' as const } };
    const texture = { texture: { sampleType: 'unfilterable-float' as const } };
    const layout = (name: string, kinds: Record<number, Omit<GPUBindGroupLayoutEntry, 'binding' | 'visibility'>>) =>
      device.createBindGroupLayout({
        label: `${label} ${name}`,
        entries: Object.entries(kinds).map(([binding, kind]) => ({ binding: Number(binding), visibility: GPUShaderStage.COMPUTE, ...kind })),
      });
    const layouts = {
      halves: layout('halves', { 0: uniform, 1: uniform, 2: texture, 3: write }),
      up: layout('up', { 0: uniform, 1: uniform, 2: read, 3: read, 4: read, 5: write, 6: write }),
      down: layout('down', { 0: uniform, 1: uniform, 3: read, 4: read, 5: read, 6: write }),
      top: layout('top', { 0: uniform, 1: uniform, 5: read, 6: write }),
      gather: layout('gather', {
        0: uniform,
        1: uniform,
        2: read,
        3: read,
        4: read,
        5: texture,
        6: write,
        7: { storageTexture: { access: 'write-only', format: 'rgba16float' } },
      }),
    };
    const config: ShaderConfig = { N, tent: this.tent, precision: this.precision, chords: this.#chords, split };
    const sources = {
      halves: halvesShader(config),
      up: upShader(config),
      down: downShader(config),
      downTop: downShader(config, true),
      downShapes: downShader(config, true, true),
      top: topShader(config),
      gather: gatherShader(config),
    };
    this.#sources = sources;
    this.#layouts = { ...layouts, downTop: layouts.down, downShapes: layouts.down };

    // ---- the program ----
    const levels = Math.log2(N);
    const dispatchCount = 2 * (5 + 2 * (levels - 1));
    const params = buffer('params', dispatchCount * PARAM_STRIDE, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    const paramData = new Int32Array((dispatchCount * PARAM_STRIDE) / 4);
    // z: the orientations a dispatch runs (both when split; the gathers always one)
    const linear = (count: number): [number, number, number] => {
      const groups = Math.ceil(count / WORKGROUP), x = Math.min(groups, MAX_GROUPS_X);
      return [x, Math.ceil(groups / x), split ? 2 : 1];
    };
    const add = (
      name: string,
      kind: Kind,
      values: [level: number, count: number, orient: number, top: number],
      groups: [number, number, number],
      entries: Record<number, GPUBindingResource | (() => GPUBindingResource)>,
      modes?: Mode[],
    ) => {
      const slot = this.#program.length;
      paramData.set(values, (slot * PARAM_STRIDE) / 4);
      const make = () =>
        device.createBindGroup({
          label: `${label} ${name}`,
          layout: this.#layouts[kind],
          entries: [
            { binding: 0, resource: { buffer: params, offset: slot * PARAM_STRIDE, size: 16 } },
            { binding: 1, resource: { buffer: this.#settings } },
            ...Object.entries(entries).map(([binding, r]) => ({ binding: Number(binding), resource: typeof r === 'function' ? r() : r })),
          ],
        });
      this.#makeBindGroups.push(make);
      const index = this.#makeBindGroups.length - 1;
      this.#program.push({ label: name, pipeline: null as unknown as GPUComputePipeline, bindGroup: () => this.#bindGroups[index], groups, modes });
      this.#kinds.push(kind);
    };
    const sceneView = () => this.#sceneView;
    const gather = (orient: number) => {
      const rows = gatherRows(N);
      add(`gather [${orient}]`, 'gather', [1, N * N, orient, 0], [N / rows, Math.ceil(N / (WORKGROUP / rows)), 1], {
        2: { buffer: halves },
        3: { buffer: conesBuffer },
        4: { buffer: scratchOf(2) },
        5: sceneView,
        6: { buffer: this.outputBuffer },
        7: this.#outputView,
      });
    };
    for (let orient = 0; orient < (split ? 1 : 2); orient++) {
      const o = split ? '[0+1]' : `[${orient}]`;
      add(`halves ${o}`, 'halves', [0, 2 * N * N, orient, 0], linear(2 * N * N), { 2: sceneView, 3: { buffer: halves } });
      for (let L = 2; L <= N / 2; L *= 2) {
        const top = L === N / 2 ? 1 : 0;
        add(`up ${L} ${o}`, 'up', [L, rayCount(N, L), orient, top], linear(rayCount(N, L)), {
          2: { buffer: halves },
          3: { buffer: L === 2 ? unreadable : keep.get(L / 2)! },
          4: { buffer: L === 2 ? unreadable : scratchOf(L / 2) },
          5: { buffer: keep.get(L)! },
          6: { buffer: top ? unwritable : scratchOf(L) },
        });
      }
      // the top rays' adjoints, when there are shapes outside and the buffer for them
      const topBuffer = () => ({ buffer: this.#topBuffer ?? unwritable });
      add(`top ${o}`, 'top', [N, rayCount(N, N), orient, 1], linear(rayCount(N, N)), { 5: () => ({ buffer: this.#outsideBuffer }), 6: topBuffer }, ['stored']);
      for (let L = N / 2; L >= 2; L /= 2) {
        const top = L === N / 2 ? 1 : 0;
        const values: [number, number, number, number] = [L, rayCount(N, L), orient, top];
        const entries = (adjIn: () => GPUBindingResource) => ({ 3: { buffer: conesBuffer }, 4: { buffer: keep.get(L)! }, 5: adjIn, 6: { buffer: scratchOf(L) } });
        if (!top) add(`down ${L} ${o}`, 'down', values, linear(rayCount(N, L)), entries(() => ({ buffer: scratchOf(2 * L) })));
        else {
          const outside = () => ({ buffer: this.#outsideBuffer });
          add(`down ${L} ${o}`, 'downTop', values, linear(rayCount(N, L)), entries(outside), ['table']);
          add(`down ${L} ${o}`, 'down', values, linear(rayCount(N, L)), entries(topBuffer), ['stored']);
          add(`down ${L} ${o}`, 'downShapes', values, linear(rayCount(N, L)), entries(outside), ['fused']);
        }
      }
      if (!split) gather(orient);
    }
    // orientation 1's gather adds to orientation 0's: one after the other, also when split
    if (split) (gather(0), gather(1));
    device.queue.writeBuffer(params, 0, paramData);
    this.#bindGroups = this.#makeBindGroups.map((make) => make());
    this.#baseBytes = bytes;
    if (!deferCompile) void this.#compile(false);
  }

  #sources!: Record<Kind, string>;
  #layouts!: Record<Kind, GPUBindGroupLayout>;
  #label = 'rhrc-ts';
  #kinds: Kind[] = [];
  #ready = false;

  async #compile(async: boolean) {
    const device = this.device;
    const pipelines = {} as Record<Kind, GPUComputePipeline>;
    const make = (kind: Kind): GPUComputePipelineDescriptor => ({
      label: `${this.#label} ${kind}`,
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.#layouts[kind]] }),
      compute: { module: device.createShaderModule({ label: `${this.#label} ${kind}`, code: this.#sources[kind] }), entryPoint: 'main' },
    });
    const kinds = Object.keys(this.#sources) as Kind[];
    if (async) {
      const made = await Promise.all(kinds.map((k) => device.createComputePipelineAsync(make(k))));
      kinds.forEach((k, i) => (pipelines[k] = made[i]));
    } else for (const k of kinds) pipelines[k] = device.createComputePipeline(make(k));
    this.#program.forEach((d, i) => (d.pipeline = pipelines[this.#kinds[i]]));
    this.#ready = true;
  }

  #checkScene(texture: GPUTexture) {
    if (texture.width !== this.size || texture.height !== this.size)
      throw new RangeError(`rhrc-ts: the scene texture must be ${this.size}×${this.size}, got ${texture.width}×${texture.height}`);
    if (!(texture.usage & GPUTextureUsage.TEXTURE_BINDING)) throw new TypeError('rhrc-ts: the scene texture needs TEXTURE_BINDING usage');
  }

  #writeSettings() {
    const data = new ArrayBuffer(32), f = new Float32Array(data), u = new Uint32Array(data);
    f[0] = this.normalize ? 1 / (2 * Math.PI) : 1;
    u[1] = this.#shapes;
    u[2] = this.#suns;
    u[3] = this.#shapesAt;
    u[4] = this.#sunsAt;
    this.device.queue.writeBuffer(this.#settings, 0, data);
  }

  /** tabulate the light from outside and upload it, growing its buffer (and remaking bind groups) when needed */
  #writeOutside(rebind: boolean) {
    const prepared = prepareOutside(this.size, this.#outside, this.#ambient, this.#chords);
    const { data, shapesAt, sunsAt } = packOutside(prepared);
    if (!this.#outsideBuffer || this.#outsideBuffer.size < data.byteLength) {
      const old = this.#outsideBuffer;
      const size = old ? Math.max(data.byteLength, 2 * old.size) : data.byteLength + 64 * 32;
      this.#outsideBuffer = this.device.createBuffer({ label: `${this.#label} outside`, size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      if (old) {
        this.#resources = this.#resources.filter((r) => r !== old);
        old.destroy();
      }
      this.#resources.push(this.#outsideBuffer);
      if (rebind) this.#bindGroups = this.#makeBindGroups.map((make) => make());
    }
    this.device.queue.writeBuffer(this.#outsideBuffer, 0, data);
    // the top rays' buffer: held while there are shapes, if the device allows it
    const bytes = topBytes(this.size, this.precision, this.#split), limits = this.device.limits;
    const want = prepared.shapes.length > 0 && !this.#fuseOutside && bytes <= Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize);
    if (want !== !!this.#topBuffer) {
      if (this.#topBuffer) {
        this.#resources = this.#resources.filter((r) => r !== this.#topBuffer);
        this.#topBuffer.destroy();
        this.#topBuffer = null;
      } else {
        this.#topBuffer = this.device.createBuffer({ label: `${this.#label} top`, size: bytes, usage: GPUBufferUsage.STORAGE });
        this.#resources.push(this.#topBuffer);
      }
      if (rebind) this.#bindGroups = this.#makeBindGroups.map((make) => make());
    }
    this.#shapes = prepared.shapes.length;
    this.#suns = prepared.suns.length;
    this.#shapesAt = shapesAt;
    this.#sunsAt = sunsAt;
    this.#writeSettings();
  }

  /** the texture the scene is read from: rgba = (source radiance rgb, opacity per pixel), row 0 at the top */
  get sceneTexture(): GPUTexture {
    return this.#scene;
  }

  get #mode(): Mode {
    return this.#shapes === 0 ? 'table' : this.#topBuffer ? 'stored' : 'fused';
  }

  /** number of compute dispatches per solve (two more while there are shapes outside) */
  get dispatches(): number {
    const mode = this.#mode;
    return this.#program.filter((d) => !d.modes || d.modes.includes(mode)).length;
  }

  get ambient(): RGB {
    return this.#ambient;
  }

  /** Set the uniform radiance entering from outside the domain (a uniform sky, added to the outside's sky). */
  setAmbient(ambient: RGB | number): void {
    this.#ambient = toRGB(ambient);
    this.#writeOutside(true);
  }

  get outside(): Outside {
    return this.#outside;
  }

  /**
   * Set the light from outside the domain: sky, suns and shapes. Cheap enough to call every frame (moving shapes,
   * panning the domain over a world): it tabulates the sky over the top rays on the CPU, O(N), and uploads a few KiB.
   */
  setOutside(outside: Outside): void {
    this.#outside = outside;
    this.#writeOutside(true);
  }

  /**
   * Upload a scene: a Scene, or rgba floats row-major. With no `region`, a Float32Array uploads whole, and a Scene
   * uploads whole the first time this solver sees it and afterwards only what changed since (Scene.takeDirty; one
   * solver per Scene, or pass regions yourself). With a `region`, only that rectangle; `null` uploads nothing.
   */
  setScene(scene: Scene | Float32Array, region?: Rect | null): void {
    const N = this.size;
    const data = scene instanceof Float32Array ? scene : scene.data;
    if (data.length !== 4 * N * N) throw new RangeError(`rhrc-ts: scene data must hold ${4 * N * N} floats`);
    if (this.#scene !== this.#ownScene) throw new Error('rhrc-ts: the solver reads an external scene texture; write to it instead');
    const whole: Rect = { x0: 0, y0: 0, x1: N, y1: N };
    let r: Rect | null;
    if (region !== undefined) r = region;
    else if (scene instanceof Float32Array) r = whole;
    else if (scene !== this.#lastScene) (scene.takeDirty(), (r = whole));
    else r = scene.takeDirty();
    this.#lastScene = scene instanceof Float32Array ? null : scene;
    if (!r) return;
    const x0 = Math.max(0, r.x0), y0 = Math.max(0, r.y0), x1 = Math.min(N, r.x1), y1 = Math.min(N, r.y1);
    if (x1 <= x0 || y1 <= y0) return;
    this.device.queue.writeTexture(
      { texture: this.#ownScene, origin: [x0, y0] },
      data as Float32Array<ArrayBuffer>,
      { offset: (y0 * N + x0) * 16, bytesPerRow: N * 16, rowsPerImage: N },
      [x1 - x0, y1 - y0],
    );
  }

  /** Read the scene from another texture (size × size, a float format with TEXTURE_BINDING), or the solver's own. */
  useSceneTexture(texture: GPUTexture | null): void {
    const t = texture ?? this.#ownScene;
    this.#checkScene(t);
    this.#scene = t;
    this.#sceneView = t.createView();
    this.#lastScene = null;
    this.#bindGroups = this.#makeBindGroups.map((make) => make());
  }

  /**
   * Record a solve. Given a command encoder, it begins (and ends) its own compute pass; given a compute pass, it records
   * into it. `onDispatch` is called before each dispatch with its label (for profilers); `filter` records only the
   * dispatches it accepts (for profiling single passes: the output is then meaningless).
   */
  encode(
    target: GPUCommandEncoder | GPUComputePassEncoder,
    options: { timestampWrites?: GPUComputePassTimestampWrites; onDispatch?: (label: string) => void; filter?: (label: string) => boolean } = {},
  ): void {
    if (this.#destroyed) throw new Error('rhrc-ts: solver destroyed');
    if (!this.#ready) throw new Error('rhrc-ts: pipelines are still compiling; create solvers with `await RHRC.create(...)`');
    const own = 'beginComputePass' in target;
    const pass = own ? target.beginComputePass({ label: `${this.#label} solve`, timestampWrites: options.timestampWrites }) : target;
    const mode = this.#mode;
    for (const d of this.#program) {
      if (d.modes && !d.modes.includes(mode)) continue;
      if (options.filter && !options.filter(d.label)) continue;
      options.onDispatch?.(d.label);
      pass.setPipeline(d.pipeline);
      pass.setBindGroup(0, d.bindGroup());
      pass.dispatchWorkgroups(d.groups[0], d.groups[1], d.groups[2]);
    }
    if (own) pass.end();
  }

  /** Encode and submit a solve. */
  solve(): void {
    const encoder = this.device.createCommandEncoder({ label: `${this.#label} solve` });
    this.encode(encoder);
    this.device.queue.submit([encoder.finish()]);
  }

  /** Read the output back: rgba floats per pixel, row-major. */
  async read(): Promise<Float32Array> {
    const size = this.size * this.size * 16;
    const staging = this.device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(this.outputBuffer, 0, staging, 0, size);
    this.device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(staging.getMappedRange().slice(0));
    staging.unmap();
    staging.destroy();
    return out;
  }

  destroy(): void {
    this.#destroyed = true;
    for (const r of this.#resources) r.destroy();
  }
}
