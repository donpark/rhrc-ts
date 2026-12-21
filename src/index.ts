export { solveCPU, type SolveOptions, type CPUResult } from './cpu.ts';
export { referenceCPU, type ReferenceOptions } from './reference.ts';
export { Scene, materials, type Material, type RGB, type Rect } from './scene.ts';
export { halfOptics, extinction, opacityPerPixel, type HalfOptics } from './optics.ts';
export { prepareOutside, entering, type Outside, type Sun, type Shape, type SkyFunction, type PreparedOutside } from './outside.ts';
export {
  DEFAULT_CHORDS,
  bendWeight,
  coneTable,
  coneAt,
  topCones,
  rayCount,
  rayIndex,
  rowCount,
  slotOf,
  rowOfSlot,
  touches,
  isPowerOfTwo,
} from './tables.ts';
export { RHRC, requiredLimits, memoryUsage, type RHRCOptions } from './gpu/solver.ts';
export { type Precision } from './gpu/shaders.ts';
export { Presenter, type PresentOptions, type ToneMap } from './gpu/present.ts';
