// GPU solver vs the CPU solver, headless (Deno ships WebGPU): deno run --allow-read test/gpu.deno.ts
import { RHRC, solveCPU, Scene, materials, type Outside, type Precision } from '../src/index.ts';

const adapter = await navigator.gpu.requestAdapter();
if (!adapter) throw new Error('no WebGPU adapter');
const device = await adapter.requestDevice({
  requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize },
});
let gpuError: string | null = null;
device.addEventListener('uncapturederror', (e) => (gpuError = (e as GPUUncapturedErrorEvent).error.message));

function random(seed: number) {
  return () => (seed = (seed * 16807) % 2147483647) / 2147483647;
}
function testScene(N: number, seed: number): Scene {
  const rnd = random(seed), s = new Scene(N);
  s.rect(N * 0.1, N * 0.2, N * 0.25, N * 0.6, materials.medium(0.04, [0.1, 0.3, 0.6]));
  s.rect(N * 0.6, N * 0.1, Math.max(1, N / 32), N * 0.5, materials.wall());
  s.circle(N * 0.3, N * 0.5, Math.max(1, N / 20), materials.light([4, 2, 1]));
  s.rect(N * 0.75, N * 0.75, Math.max(1, N / 16), Math.max(1, N / 16), materials.light([0.5, 1, 3]));
  for (let k = 0; k < N; k++) {
    const x = Math.floor(rnd() * N), y = Math.floor(rnd() * N), u = rnd();
    s.set(x, y, u < 0.4 ? materials.wall() : u < 0.8 ? materials.medium(0.3 * rnd(), rnd()) : materials.light(rnd() * 3));
  }
  return s;
}

/** light from every kind of outside source: a sky by direction, a point and a disc sun, shapes near and far */
const outsideFor = (N: number): Outside => ({
  sky: (dx, dy) => [0.1 + 0.1 * dx, 0.2 * Math.max(0, -dy), 0.05],
  suns: [
    { direction: [0.35, -1], irradiance: [1.2, 1, 0.7] },
    { direction: [-1, 0.25], irradiance: [0.3, 0.4, 0.6], radius: 0.15 },
  ],
  shapes: [
    { kind: 'rect', x0: -N * 0.3, y0: N * 0.2, x1: -N * 0.2, y1: N * 0.35, radiance: [3, 1.5, 0.5] },
    { kind: 'circle', x: N * 1.6, y: N * 0.7, r: N * 0.08, radiance: [0.5, 1, 3] },
    { kind: 'rect', x0: N * 0.45, y0: -N * 0.4, x1: N * 0.55, y1: -N * 0.05 },
    { kind: 'rect', x0: N * 0.1, y0: N * 1.1, x1: N * 0.4, y1: N * 1.3, radiance: 0.4 },
    { kind: 'circle', x: -N * 3, y: -N * 2, r: N * 0.2, radiance: [2, 2, 2] },
  ],
});

let failures = 0;
async function check(N: number, tent: boolean, precision: Precision, ambient: [number, number, number], outside?: Outside) {
  const scene = testScene(N, N * 7 + (tent ? 1 : 0));
  const cpu = solveCPU(scene.data, N, { tent, ambient, outside }).output;
  const solver = await RHRC.create(device, { size: N, tent, precision, ambient, outside });
  solver.setScene(scene);
  solver.solve();
  const gpu = await solver.read();
  solver.destroy();
  let err = 0, total = 0, worst = 0;
  for (let i = 0; i < N * N; i++) {
    if (scene.data[4 * i + 3] >= 1) continue;
    for (let ch = 0; ch < 3; ch++) {
      const e = Math.abs(gpu[4 * i + ch] - cpu[4 * i + ch]);
      err += e;
      total += Math.abs(cpu[4 * i + ch]);
      worst = Math.max(worst, e / (Math.abs(cpu[4 * i + ch]) + 1e-3));
    }
  }
  const rel = err / total;
  const limit = precision === 'f32' ? 1e-5 : 3e-3;
  const ok = rel < limit && Number.isFinite(rel) && !gpuError;
  if (!ok) failures++;
  const light = outside ? 'outside' : `ambient=${ambient.join(',')}`;
  console.log(`${ok ? 'ok  ' : 'FAIL'} N=${String(N).padStart(4)} tent=${String(tent).padEnd(5)} ${precision} ${light.padEnd(19)} rel L1 ${rel.toExponential(2)}  worst ${worst.toExponential(2)}${gpuError ? '  GPU error: ' + gpuError : ''}`);
  gpuError = null;
}

for (const N of [4, 8, 32, 64, 128])
  for (const tent of [false, true])
    for (const precision of ['f32', 'f16'] as const) await check(N, tent, precision, N === 32 ? [0.2, 0.3, 0.5] : [0, 0, 0]);
for (const N of [8, 32, 128])
  for (const precision of ['f32', 'f16'] as const) await check(N, N === 32, precision, [0, 0, 0], outsideFor(N));

// from N = 512 (2N a multiple of the workgroup) each workgroup culls the shapes into a list: check it, with workgroups
// listing more than 32, both in the top rays' own pass and fused into the first merge down (the fallback without its
// buffer); the checks above, at N ≤ 128, walk every shape
{
  const N = 512, scene = testScene(N, 21);
  const column = Array.from({ length: 80 }, (_, k) => ({ kind: 'circle' as const, x: -N * 0.15, y: 6.4 * k + 3, r: 2, radiance: [k % 2, 0.5, 1] as const }));
  for (const [label, outside] of [['outside', outsideFor(N)], ['80 shapes in a column', { sky: 0.1, shapes: column }]] as [string, Outside][]) {
    const cpu = solveCPU(scene.data, N, { outside }).output;
    for (const fuseOutside of [false, true]) {
      const solver = await RHRC.create(device, { size: N, precision: 'f32', outside, fuseOutside });
      solver.setScene(scene);
      solver.solve();
      const gpu = await solver.read();
      solver.destroy();
      let e = 0, t = 0;
      for (let i = 0; i < 4 * N * N; i++) if (i % 4 !== 3) ((e += Math.abs(gpu[i] - cpu[i])), (t += Math.abs(cpu[i])));
      const ok = e / t < 1e-5 && !gpuError;
      if (!ok) failures++;
      console.log(`${ok ? 'ok  ' : 'FAIL'} N= 512 f32 ${label} (${fuseOutside ? 'fused into the merge down' : 'top rays\' own pass'}): rel L1 ${(e / t).toExponential(2)}${gpuError ? '  GPU error: ' + gpuError : ''}`);
      gpuError = null;
    }
  }
}

// small sizes run both orientations in each dispatch (bothOrientations): the same results as one at a time
{
  let worst = 0;
  for (const [N, precision] of [[32, 'f32'], [128, 'f16'], [256, 'f32'], [256, 'f16'], [512, 'f16']] as const) {
    const scene = testScene(N, 5), outside = outsideFor(N), results: Float32Array[] = [];
    for (const fuseOrientations of [false, true]) {
      const solver = await RHRC.create(device, { size: N, precision, tent: N === 128, outside, fuseOrientations });
      solver.setScene(scene);
      solver.solve();
      results.push(await solver.read());
      solver.destroy();
    }
    let scale = 0;
    for (let i = 0; i < results[0].length; i++) ((scale = Math.max(scale, Math.abs(results[0][i]))), (worst = Math.max(worst, Math.abs(results[0][i] - results[1][i]))));
    worst /= scale;
  }
  const ok = worst <= 1e-6 && !gpuError;
  if (!ok) failures++;
  console.log(`${ok ? 'ok  ' : 'FAIL'} both orientations per dispatch vs one at a time: worst ${worst.toExponential(2)} of the largest value${gpuError ? '  GPU error: ' + gpuError : ''}`);
  gpuError = null;
}

// light from outside changed between solves: setOutside, setAmbient, and more shapes than the buffer first held
{
  const N = 64, scene = testScene(N, 3);
  const solver = await RHRC.create(device, { size: N, precision: 'f32' });
  solver.setScene(scene);
  const many: Outside = { ...outsideFor(N), shapes: Array.from({ length: 150 }, (_, k) => ({ kind: 'circle' as const, x: N * 1.5 + 4 * Math.cos(k), y: 4 * k - N, r: 1.5, radiance: k % 3 })) };
  let worst = 0;
  const base = { bytes: solver.byteSize, dispatches: solver.dispatches };
  const sizes: string[] = [];
  for (const [outside, ambient] of [[outsideFor(N), 0], [many, 0.3], [{}, 0.5]] as [Outside, number][]) {
    solver.setOutside(outside);
    solver.setAmbient(ambient);
    // shapes add the top rays' pass (one per orientation) and its buffer, and give them back when gone
    const shapes = (outside.shapes?.length ?? 0) > 0;
    const top = RHRC.memoryUsage(N, 'f32', true) - RHRC.memoryUsage(N, 'f32');
    // (one top pass for both orientations when a dispatch runs both: 2 · log2 N + 1 dispatches instead of 4 · log2 N)
    const topPasses = base.dispatches === 4 * Math.log2(N) ? 2 : 1;
    if (solver.dispatches !== base.dispatches + (shapes ? topPasses : 0) || (solver.byteSize - base.bytes >= top) !== shapes) sizes.push(`${solver.dispatches} dispatches, ${solver.byteSize} bytes`);
    solver.solve();
    const gpu = await solver.read();
    const cpu = solveCPU(scene.data, N, { outside, ambient }).output;
    let e = 0, t = 0;
    for (let i = 0; i < 4 * N * N; i++) if (i % 4 !== 3) ((e += Math.abs(gpu[i] - cpu[i])), (t += Math.abs(cpu[i])));
    worst = Math.max(worst, e / t);
  }
  solver.destroy();
  const ok = worst < 1e-5 && !gpuError && sizes.length === 0;
  if (!ok) failures++;
  console.log(`${ok ? 'ok  ' : 'FAIL'} setOutside / setAmbient between solves, 150 shapes: rel L1 ${worst.toExponential(2)}${sizes.length ? '  unexpected ' + sizes.join('; ') : ''}${gpuError ? '  GPU error: ' + gpuError : ''}`);
  gpuError = null;
}

// a scene changed in place, with a partial upload, and an external scene texture
{
  const N = 64, scene = testScene(N, 99);
  const solver = await RHRC.create(device, { size: N, precision: 'f32' });
  solver.setScene(scene);
  scene.rect(10, 10, 4, 4, materials.light([0, 5, 0]));
  solver.setScene(scene); // only the changed rectangle
  solver.solve();
  const partial = await solver.read();
  const cpu = solveCPU(scene.data, N).output;
  let diff = 0;
  for (let i = 0; i < 4 * N * N; i++) diff = Math.max(diff, Math.abs(partial[i] - cpu[i]));
  const external = device.createTexture({ size: [N, N], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  const half = new Uint16Array(4 * N * N);
  const toHalf = (v: number) => { const f = new Float32Array([v]), u = new Uint32Array(f.buffer)[0]; const e = ((u >> 23) & 255) - 127 + 15; return e <= 0 ? 0 : e >= 31 ? 0x7c00 : ((u >> 16) & 0x8000) | (e << 10) | ((u >> 13) & 1023); };
  for (let i = 0; i < 4 * N * N; i++) half[i] = toHalf(scene.data[i]);
  device.queue.writeTexture({ texture: external }, half, { bytesPerRow: N * 8 }, [N, N]);
  solver.useSceneTexture(external);
  solver.solve();
  const viaTexture = await solver.read();
  let diff2 = 0, scale = 0;
  for (let i = 0; i < 4 * N * N; i++) ((diff2 += Math.abs(viaTexture[i] - cpu[i])), (scale += Math.abs(cpu[i])));
  solver.destroy();
  const ok = diff < 1e-4 && diff2 / scale < 2e-3 && !gpuError;
  if (!ok) failures++;
  console.log(`${ok ? 'ok  ' : 'FAIL'} partial upload max diff ${diff.toExponential(2)}, external rgba16float texture rel L1 ${(diff2 / scale).toExponential(2)}`);
}

// one Scene handed to a second solver uploads whole, though the first already took its changes
{
  const N = 32, scene = testScene(N, 5);
  const first = await RHRC.create(device, { size: N, precision: 'f32' });
  first.setScene(scene);
  const second = await RHRC.create(device, { size: N, precision: 'f32', tent: true });
  second.setScene(scene);
  second.solve();
  const out = await second.read();
  const cpu = solveCPU(scene.data, N, { tent: true }).output;
  let diff = 0;
  for (let i = 0; i < 4 * N * N; i++) diff = Math.max(diff, Math.abs(out[i] - cpu[i]));
  first.destroy();
  second.destroy();
  const ok = diff < 1e-4 && !gpuError;
  if (!ok) failures++;
  console.log(`${ok ? 'ok  ' : 'FAIL'} a Scene shared between solvers uploads whole to the second (max diff ${diff.toExponential(2)})`);
}

console.log(failures ? `${failures} FAILED` : 'all GPU checks passed');
device.destroy();
if (failures) Deno.exit(1);
