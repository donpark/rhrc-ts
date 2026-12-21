// GPU timings per solve: deno run --allow-read test/bench.deno.ts [sizes…]
import { RHRC, Scene, materials, type Outside, type Precision } from '../src/index.ts';

const adapter = await navigator.gpu.requestAdapter();
if (!adapter) throw new Error('no WebGPU adapter');
const timestamps = adapter.features.has('timestamp-query');
const device = await adapter.requestDevice({
  requiredFeatures: timestamps ? ['timestamp-query'] : [],
  requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize },
});
console.log(`${adapter.info.description || adapter.info.vendor} · GPU timestamps ${timestamps ? 'available' : 'unavailable'} (wall clock if they read zero)`);

async function time(solver: RHRC, solves = 50): Promise<number> {
  for (let i = 0; i < 3; i++) (solver.solve(), await device.queue.onSubmittedWorkDone());
  if (timestamps) {
    const set = device.createQuerySet({ type: 'timestamp', count: 2 });
    const resolve = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    const read = device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    let best = Infinity;
    for (let k = 0; k < solves; k++) {
      const encoder = device.createCommandEncoder();
      solver.encode(encoder, { timestampWrites: { querySet: set, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } });
      encoder.resolveQuerySet(set, 0, 2, resolve, 0);
      encoder.copyBufferToBuffer(resolve, 0, read, 0, 16);
      device.queue.submit([encoder.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const [a, b] = new BigUint64Array(read.getMappedRange());
      read.unmap();
      best = Math.min(best, Number(b - a) / 1e6);
    }
    if (best > 0) return best;
  }
  // wall clock over back-to-back solves, best of three (also when the timestamps read zero, as on some backends)
  let best = Infinity;
  for (let rep = 0; rep < 3; rep++) {
    const start = performance.now();
    const encoder = device.createCommandEncoder();
    for (let k = 0; k < solves; k++) solver.encode(encoder);
    device.queue.submit([encoder.finish()]);
    await device.queue.onSubmittedWorkDone();
    best = Math.min(best, (performance.now() - start) / solves);
  }
  return best;
}

const sizes = Deno.args.length ? Deno.args.map(Number) : [256, 512, 1024, 2048];
for (const N of sizes)
  for (const precision of ['f16', 'f32'] as Precision[])
    for (const tent of [false, true]) {
      const limits = RHRC.requiredLimits(N, precision);
      if (limits.maxBufferSize > device.limits.maxBufferSize) {
        console.log(`N=${N} ${precision}: needs ${limits.maxBufferSize} B buffers, skipped`);
        continue;
      }
      const scene = new Scene(N).rect(N * 0.2, N * 0.4, N / 16, N / 16, materials.light(1)).rect(N * 0.5, N * 0.2, N / 64, N * 0.6, materials.wall()).rect(N * 0.6, 0, N * 0.2, N, materials.medium(0.02, 0.1));
      const solver = await RHRC.create(device, { size: N, precision, tent });
      solver.setScene(scene);
      const ms = await time(solver);
      console.log(`N=${String(N).padStart(4)} ${precision} tent=${String(tent).padEnd(5)} ${ms.toFixed(2).padStart(7)} ms/solve  ${(solver.byteSize / 2 ** 20).toFixed(0).padStart(5)} MiB  ${solver.dispatches} dispatches`);
      solver.destroy();
    }

// the cost of light from outside: sky and suns are a table lookup; shapes are tested per top ray
for (const N of sizes) {
  if (RHRC.requiredLimits(N, 'f16').maxBufferSize > device.limits.maxBufferSize) continue;
  const scene = new Scene(N).rect(N * 0.5, N * 0.2, N / 64, N * 0.6, materials.wall());
  const solver = await RHRC.create(device, { size: N });
  solver.setScene(scene);
  const shapes = (count: number): Outside['shapes'] =>
    Array.from({ length: count }, (_, k) => {
      const angle = (2 * Math.PI * k) / count, d = N * (0.8 + 0.6 * ((k * 7) % 5) / 5);
      return { kind: k % 2 ? 'circle' : 'rect', x: N / 2 + d * Math.cos(angle), y: N / 2 + d * Math.sin(angle), r: N / 40, x0: N / 2 + d * Math.cos(angle), y0: N / 2 + d * Math.sin(angle), x1: N / 2 + d * Math.cos(angle) + N / 20, y1: N / 2 + d * Math.sin(angle) + N / 30, radiance: k % 3 } as never;
    });
  const row: string[] = [];
  for (const [label, outside] of [
    ['none', {}],
    ['sky + 2 suns', { sky: (dx: number, dy: number) => [0.2, 0.3, 0.5 + 0.3 * dy], suns: [{ direction: [0.3, -1], irradiance: 2 }, { direction: [-1, -0.2], irradiance: 1, radius: 0.05 }] }],
    ['8 shapes', { sky: 0.2, shapes: shapes(8) }],
    ['32 shapes', { sky: 0.2, shapes: shapes(32) }],
    ['32 shapes + 2 suns', { sky: 0.2, shapes: shapes(32), suns: [{ direction: [0.3, -1], irradiance: 2 }, { direction: [-1, -0.2], irradiance: 1, radius: 0.05 }] }],
    ['128 shapes', { sky: 0.2, shapes: shapes(128) }],
  ] as [string, Outside][]) {
    solver.setOutside(outside);
    row.push(`${label} ${(await time(solver, 20)).toFixed(2)}`);
  }
  console.log(`N=${String(N).padStart(4)} f16 outside (ms/solve): ${row.join(' · ')}`);
  solver.destroy();
}
device.destroy();
