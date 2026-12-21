# rhrc-ts

**Reciprocal Holographic Radiance Cascades** for TypeScript: noiseless 2D global illumination on WebGPU, plus a
double-precision CPU solver that serves as its reference.

**[Try the playground](https://donpark.github.io/rhrc-ts/)** (needs a browser with WebGPU).

R-HRC computes the light arriving at every pixel of a 2D scene from every emitter. Light passes around walls and
through absorbing or glowing media, with hard and soft shadows and no noise. Nothing needs to accumulate over frames.
Light can also come from outside the scene: a sky, suns, and lamps and walls at any distance. Each solve costs the same
for a given size, whatever the scene holds: about 3 ms at 512² and 14 ms at 1024² on an Apple M4 Pro. The result is
exactly *reciprocal*: the light p sends to q equals the light q sends to p.

The method is Orion Reed's [reciprocal HRC](https://orionreed.github.io/radiance/reciprocal-hrc/), from his
[radiance cascades experiments](https://github.com/OrionReed/radiance). It builds on Holographic Radiance Cascades by
Freeman, Sannikov & Margel ([arXiv:2505.02041](https://arxiv.org/abs/2505.02041)). This library is an independent
implementation, written from the math in [docs/algorithm.md](docs/algorithm.md).

```
npm install rhrc-ts
```

## Quick start

```ts
import { RHRC, Scene, materials, Presenter } from 'rhrc-ts';

const adapter = await navigator.gpu.requestAdapter();
const device = await adapter!.requestDevice({ requiredLimits: RHRC.requiredLimits(512) });

const solver = await RHRC.create(device, { size: 512 });

const scene = new Scene(512)
  .circle(256, 256, 8, materials.light([1, 0.8, 0.6], 4))    // an opaque emitter
  .rect(320, 100, 6, 300, materials.wall())                  // an occluder
  .rect(100, 0, 80, 512, materials.medium(0.02));            // fog: opacity per pixel

solver.setScene(scene);   // uploads only what changed since the last call
solver.solve();           // one compute pass

// show it
const context = canvas.getContext('webgpu')!;
const format = navigator.gpu.getPreferredCanvasFormat();
context.configure({ device, format });
new Presenter(device, context, format).draw(solver.output, { exposure: 1.5 });
```

`solver.output` is an `rgba16float` texture you can sample in your own shaders. `solver.outputBuffer` holds the same
values as `vec4f` per pixel, and `await solver.read()` returns them as a `Float32Array`.

## Scenes

A scene is N × N pixels, N a power of two ≥ 4, stored row-major (`y · N + x`, y down, like `ImageData`). Each pixel is
four floats:

| r, g, b | a |
|---|---|
| source radiance S | opacity α per pixel length |

- **α ≥ 1 is opaque.** It shows S and blocks light: a light when S > 0, a wall when S = 0.
- **0 < α < 1 is a medium.** It absorbs (extinction σ = −ln(1 − α) per pixel) and glows with S: a thick medium
  shines with radiance S. Use S = 0 for pure fog.
- **α = 0 is empty space.**

There are three ways to provide one:

- Fill the `Scene` builder: `set`, `rect`, `circle`, `line` (a capsule), `fill`, `clear`, with `materials.light`,
  `materials.wall`, `materials.medium`, `materials.empty`.
- Pass a `Float32Array` to `setScene`.
- **Render the scene on the GPU**: draw into `solver.sceneTexture` (`rgba32float`, usable as a render attachment or
  storage texture), or point the solver at your own texture with `solver.useSceneTexture(texture)`, which takes any
  float format such as `rgba16float`.

`opacityPerPixel(opacity, length)` converts a medium's opacity over `length` pixels to per-pixel opacity, which keeps
fog looking the same when you change resolution.

The output is the **mean radiance** at each pixel by default: fluence / 2π, the light arriving from all directions,
averaged. Pass `normalize: false` for fluence. A uniform ambient of radiance A gives exactly A in empty space, and
opaque pixels output their own S.

## Light from outside

The scene is a window onto open space: light leaves through its edges, and light from outside comes in through them.
Describe what is outside with `outside` (at creation, or `setOutside` at any time):

```ts
solver.setOutside({
  // the sky: a colour, or a function of the direction looked in (dx, dy), pixel axes, y down
  sky: (dx, dy) => [0.1, 0.15, 0.3 - 0.2 * dy],
  // suns: far away, small. `direction` points toward the sun; `radius` (radians) softens its shadows
  suns: [{ direction: [0.4, -1], irradiance: [2, 1.8, 1.5], radius: 0.02 }],
  // opaque shapes at any distance, in the scene's pixel coordinates: lamps (radiance > 0) and walls (default 0)
  shapes: [
    { kind: 'circle', x: 600, y: 200, r: 12, radiance: [8, 5, 3] },   // a lamp off the right edge
    { kind: 'rect', x0: -300, y0: 100, x1: -280, y1: 400 },           // a wall to the left, shading the sky
  ],
});
```

- **Sky and suns** are integrated exactly over each top ray's directions. A uniform sky A gives exactly A in empty
  space; a sun gives its irradiance exactly, at any angle. They cost nothing measurable.
- **Shapes** block the sky and suns behind them and show their own radiance. They may straddle the scene's edge: the
  part inside is ignored, so draw it into the scene as well. That is how to **pan over a world larger than the
  scene**: draw what is in view, pass everything as shapes, and the light stays continuous as things leave and enter
  the view (the demo's *World* scene does this).
- Shapes cost in proportion to how many each edge sees (see Performance). While there are any, the solver holds a
  buffer of 12 · 4N² bytes (f16) and runs one more dispatch per orientation.

`setOutside` is cheap enough to call every frame: it tabulates the sky on the CPU in O(N) and uploads a few KiB.

## API

### `RHRC` (WebGPU)

| | |
|---|---|
| `await RHRC.create(device, options)` | build a solver, compiling pipelines without blocking (`new RHRC(...)` compiles synchronously) |
| `RHRC.requiredLimits(size, precision?, shapes?)` | `{ maxStorageBufferBindingSize, maxBufferSize }` to pass to `requestDevice({ requiredLimits })`. `shapes: true` also fits the buffer that speeds up shapes outside (needed above the defaults only at 2048²; without it they are computed more slowly) |
| `RHRC.memoryUsage(size, precision?, shapes?)` | bytes of GPU memory a solver holds (`shapes`: while there are shapes outside) |
| `setScene(scene \| Float32Array, region?)` | upload a scene. A `Scene` uploads whole the first time the solver sees it, then only its changes; a `Float32Array` uploads whole; `region` limits the upload to a rectangle |
| `useSceneTexture(texture \| null)` | read the scene from your own `size × size` float texture (`null`: back to the solver's) |
| `setOutside(outside)`, `outside` | the light from outside: `{ sky?, suns?, shapes? }` (see above) |
| `setAmbient(rgb \| number)` | a uniform sky, added to `outside.sky` |
| `encode(encoder \| pass, { timestampWrites?, onDispatch?, filter? })` | record a solve into your command encoder (its own compute pass) or into your compute pass |
| `solve()` | encode and submit |
| `read()` | `Promise<Float32Array>`: rgba per pixel |
| `output`, `outputBuffer`, `sceneTexture` | the GPU resources |
| `byteSize`, `dispatches` | the solver's memory and dispatches per solve, now |
| `destroy()` | free everything |

Options:

| option | default | |
|---|---|---|
| `size` | (required) | N, a power of two ≥ 4 |
| `precision` | `'f16'` | `'f16'` packs the cascade into half floats: half the memory and bandwidth, ~3e-4 relative to f32. `'f32'` matches the CPU solver to ~1e-7. |
| `tent` | `false` | averages three bent paths at even slopes. This removes plain HRC's faint spokes at slopes ½, ¼, ⅛, but blurs a little more (20–50 % higher mean error in our tests). |
| `ambient` | `0` | uniform sky radiance (rgb or number), added to `outside.sky` |
| `outside` | `{}` | sky, suns and shapes outside the scene |
| `normalize` | `true` | output mean radiance (fluence / 2π) rather than fluence |
| `chords` | `DEFAULT_CHORDS` | leaf chord lengths per slope class (advanced) |
| `sceneTexture` | (the solver's own) | read the scene from this texture |

### CPU

- `solveCPU(data, N, options?)` runs the same scheme in double precision, `outside` included: `{ output, fluence }`.
  It is useful in Node, in tests, for offline renders, or without WebGPU. It is fine up to ~256².
- `referenceCPU(data, N, { angles, points, ambient, outside, pixels })` is a brute-force reference: exact rays through
  the grid and out to the nearest shape or the sky, averaged over directions and over each pixel's area, with suns
  traced on their own. Use it to measure error on small scenes.

### Display

`new Presenter(device, context, format).draw(texture, { exposure, toneMap: 'aces' | 'reinhard' | 'clamp', filter })`
draws a solver's output to a canvas with sRGB encoding and dither.

## Performance

Apple M4 Pro, best of 3 × 50 back-to-back solves (`npm run bench:gpu`):

| N | f16 | f16 + tent | f32 | memory (f16 / f32) |
|---:|---:|---:|---:|---:|
| 256 | 1.1 ms | 1.3 ms | 1.3 ms | 30 / 30 MiB |
| 512 | 3.0 ms | 3.6 ms | 4.9 ms | 69 / 127 MiB |
| 1024 | 13.7 ms | 14.8 ms | 25.2 ms | 290 / 540 MiB |
| 2048 | 61.8 ms | 64.4 ms | 114 ms | 1.2 / 2.2 GiB |

Light from outside, f16, ms per solve (shapes scattered around the scene at 0.8–1.4 N from its centre):

| N | none | sky + 2 suns | 8 shapes | 32 shapes | 128 shapes |
|---:|---:|---:|---:|---:|---:|
| 512 | 3.4 | 3.5 | 4.2 | 6.1 | 14.9 |
| 1024 | 14.3 | 14.3 | 16.5 | 20.9 | 41.8 |
| 2048 | 61.0 | 62.4 | 72.4 | 84.6 | 137 |

In Chrome, whose WebGPU has less overhead per dispatch than Deno's, small sizes are faster (f16, wall clock over
back-to-back solves): 0.11 ms at 64², 0.17 ms at 128², 0.57 ms at 256², 2.3 ms at 512², 13.3 ms at 1024², 61 ms at
2048².

The solve is close to this GPU's memory bandwidth: at 1024² it takes about as long as copying its 290 MiB 3.6 times.
At small sizes the fixed cost of each dispatch dominates instead, so up to 128² (256² in f16) each dispatch runs both
orientations: half the dispatches, twice the memory, 1.1–1.6× faster in Chrome. See
[docs/algorithm.md](docs/algorithm.md#what-did-not-pay-off) for the fusions that did not help.

Memory grows as N² log N; the levels of the cascade dominate it. Up to 1024² everything fits WebGPU's default limits
(128 MiB per binding). At 2048² the largest buffer is 144 MiB in f16; request `RHRC.requiredLimits(N, precision)`
when creating the device (with `shapes: true` for the faster shapes).

## Accuracy

Mean error against the brute-force reference, relative L1 over non-opaque pixels:

| scene | 32² | 64² | 64² + tent |
|---|---:|---:|---:|
| small light | 2.5 % | 2.1 % | 2.5 % |
| two lights and a wall | 1.9 % | 2.2 % | 3.0 % |
| light through fog | 2.2 % | 1.8 % | 2.2 % |
| glowing medium | 1.1 % | 0.5 % | 0.7 % |

With light from outside (32², tent off / on): a sky that varies with direction 0.2 / 0.2 %, a point sun 1.6 / 2.1 %,
a disc sun 0.8 / 1.2 %, a lamp beside the scene 1.7 / 1.7 %, a far lamp behind a blocker 2.6 / 2.9 %.

## Limitations

- **Direct light only.** Light goes from emitters, through media, to receivers; walls do not reflect it and media do
  not scatter it. You can approximate bounces by feeding back `albedo × output` as emission over a few solves.
- **Square, power-of-two domains.**
- **Outside, only opaque shapes.** Media (fog, glass) outside the scene are not modelled: draw them into the scene.
  A shape's radiance is the same in every direction and from every side.
- **Opaque pixels output their own radiance**, not the light falling on their surface.
- **f16 range.** In f16, radiance is clamped to ±65504, and values below ~1e-4 lose precision. Scale your units to
  suit, or use f32.

## Development

```
npm test            # CPU solver: reciprocity, exact gradient, symmetries, vs brute force (vitest)
npm run test:gpu    # WebGPU solver vs CPU solver, headless (needs Deno, which ships WebGPU)
npm run bench:gpu   # timings (Deno)
npm run dev         # the playground (demo/), http://localhost:5173
npm run build       # dist/ (ESM + .d.ts)
```

## Credits

- Orion Reed: reciprocal HRC, the energy formulation, its transpose merge down, the tent, the tuned leaf chords, and
  lighting the canvas from analytic shapes beyond it.
- Rouli Freeman, Alexander Sannikov, Adrian Margel: Holographic Radiance Cascades.
- Alexander Sannikov: Radiance Cascades.

MIT licensed.
