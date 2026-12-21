// Optics of one half-pixel: the piece of a leaf ray inside one pixel, a chord of length ℓ = chord / 2.
//
// A pixel holds a source radiance S (rgb) and an opacity α per pixel length. α ≥ 1 is opaque: it shows S and stops
// light. Below 1 it is a medium of extinction σ = −ln(1 − α) per pixel length and emission density η = σ S, so a chord
// of length ℓ transmits T = e^(−σℓ) and emits S (1 − T) in each direction.

export interface HalfOptics {
  opaque: boolean;
  /** transmittance across the half */
  T: number;
  /** radiance leaving the half per unit S: 1 − T (1 when opaque) */
  emit: number;
  /** ∂(radiance leaving)/∂η = (1 − T) / σ, which tends to ℓ as σ → 0 (0 when opaque) */
  D: number;
  /** ℓ − D: the half's self-coupling, ∫∫_{s<t} e^(−σ(t−s)) = (ℓ − D) / σ, times σ (0 when opaque) */
  own: number;
  /** extinction σ per pixel length (Infinity when opaque) */
  sigma: number;
}

export function isOpaque(opacity: number): boolean {
  return opacity >= 1;
}

/** σ = −ln(1 − α), the extinction per pixel length of a pixel of opacity α. */
export function extinction(opacity: number): number {
  return opacity >= 1 ? Infinity : -Math.log1p(-Math.max(0, opacity));
}

/** (1 − e^(−x)) / x, stable near 0. */
export function phi1(x: number): number {
  return x < 1e-9 ? 1 - x / 2 : -Math.expm1(-x) / x;
}

/** 1 − (1 − e^(−x)) / x, stable near 0. */
export function psi(x: number): number {
  if (x < 1e-3) return x * (1 / 2 - x * (1 / 6 - x * (1 / 24 - x / 120)));
  return (x + Math.expm1(-x)) / x;
}

export function halfOptics(opacity: number, length: number): HalfOptics {
  if (isOpaque(opacity)) return { opaque: true, T: 0, emit: 1, D: 0, own: 0, sigma: Infinity };
  const sigma = extinction(opacity);
  const x = sigma * length;
  const p = phi1(x);
  return { opaque: false, T: Math.exp(-x), emit: x * p, D: length * p, own: length * psi(x), sigma };
}

/** Opacity per pixel of a medium whose opacity is `opacity` over a length of `length` pixels (or the reverse with a
 * fractional length): 1 − (1 − α)^(1/length). Use it to keep a medium's look when the resolution changes. */
export function opacityPerPixel(opacity: number, length: number): number {
  if (opacity >= 1) return 1;
  return -Math.expm1(Math.log1p(-opacity) / length);
}
