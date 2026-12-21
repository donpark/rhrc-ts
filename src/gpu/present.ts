// A small helper to show a solver's output on a canvas: exposure, a tone map, sRGB encoding and dither.

export type ToneMap = 'aces' | 'reinhard' | 'clamp';

export interface PresentOptions {
  /** linear multiplier before the tone map. Default 1. */
  exposure?: number;
  /** Default 'aces'. */
  toneMap?: ToneMap;
  /** sample the output with nearest (crisp pixels) or linear filtering. Default 'nearest'. */
  filter?: GPUFilterMode;
}

const TONE: Record<ToneMap, number> = { aces: 0, reinhard: 1, clamp: 2 };

const shader = (encode: boolean) => /* wgsl */ `
struct View { exposure: f32, tone: u32, width: f32, height: f32 }
@group(0) @binding(0) var image: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;
@group(0) @binding(2) var<uniform> view: View;

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}

fn aces(x: vec3f) -> vec3f { return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3f(0.0), vec3f(1.0)); }
fn srgb(c: vec3f) -> vec3f { return select(1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055, 12.92 * c, c <= vec3f(0.0031308)); }

@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let uv = pos.xy / vec2f(view.width, view.height);
  var c = max(textureSampleLevel(image, smp, uv, 0.0).rgb * view.exposure, vec3f(0.0));
  if (view.tone == 0u) { c = aces(c); } else if (view.tone == 1u) { c = c / (1.0 + c); } else { c = min(c, vec3f(1.0)); }
  ${encode ? 'c = srgb(c);' : ''}
  // triangular dither against banding in dark gradients
  let n = fract(sin(dot(pos.xy, vec2f(12.9898, 78.233))) * 43758.5453) + fract(sin(dot(pos.xy, vec2f(39.346, 11.135))) * 24634.6345) - 1.0;
  return vec4f(c + n / 255.0, 1.0);
}`;

export class Presenter {
  readonly device: GPUDevice;
  readonly context: GPUCanvasContext;
  readonly format: GPUTextureFormat;
  #pipeline: GPURenderPipeline;
  #uniform: GPUBuffer;
  #samplers = new Map<GPUFilterMode, GPUSampler>();
  #groups = new WeakMap<GPUTexture, Map<GPUFilterMode, GPUBindGroup>>();

  /** `context` must already be configured with `device` and `format`. */
  constructor(device: GPUDevice, context: GPUCanvasContext, format: GPUTextureFormat) {
    this.device = device;
    this.context = context;
    this.format = format;
    const module = device.createShaderModule({ label: 'rhrc-ts present', code: shader(!format.endsWith('-srgb')) });
    this.#pipeline = device.createRenderPipeline({
      label: 'rhrc-ts present',
      layout: 'auto',
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [{ format }] },
      primitive: { topology: 'triangle-list' },
    });
    this.#uniform = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  }

  #bindGroup(texture: GPUTexture, filter: GPUFilterMode) {
    let byFilter = this.#groups.get(texture);
    if (!byFilter) this.#groups.set(texture, (byFilter = new Map()));
    let group = byFilter.get(filter);
    if (!group) {
      let sampler = this.#samplers.get(filter);
      if (!sampler) this.#samplers.set(filter, (sampler = this.device.createSampler({ magFilter: filter, minFilter: filter })));
      group = this.device.createBindGroup({
        layout: this.#pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: texture.createView() },
          { binding: 1, resource: sampler },
          { binding: 2, resource: { buffer: this.#uniform } },
        ],
      });
      byFilter.set(filter, group);
    }
    return group;
  }

  /** Draw `texture` (e.g. a solver's output) over the whole canvas. Records into `encoder` if given, else submits. */
  draw(texture: GPUTexture, options: PresentOptions = {}, encoder?: GPUCommandEncoder): void {
    const target = this.context.getCurrentTexture();
    const data = new ArrayBuffer(16);
    new Float32Array(data, 0, 1)[0] = options.exposure ?? 1;
    new Uint32Array(data, 4, 1)[0] = TONE[options.toneMap ?? 'aces'];
    new Float32Array(data, 8, 2).set([target.width, target.height]);
    this.device.queue.writeBuffer(this.#uniform, 0, data);
    const own = !encoder;
    const enc = encoder ?? this.device.createCommandEncoder({ label: 'rhrc-ts present' });
    const pass = enc.beginRenderPass({ colorAttachments: [{ view: target.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }] });
    pass.setPipeline(this.#pipeline);
    pass.setBindGroup(0, this.#bindGroup(texture, options.filter ?? 'nearest'));
    pass.draw(3);
    pass.end();
    if (own) this.device.queue.submit([enc.finish()]);
  }

  destroy(): void {
    this.#uniform.destroy();
  }
}
