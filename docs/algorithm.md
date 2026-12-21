# Reciprocal HRC: the algorithm as implemented

This note derives what `rhrc-ts` computes and why the GPU passes look the way they do. The method is Orion Reed's
*reciprocal HRC* (R-HRC) from his [radiance cascades experiments](https://orionreed.github.io/radiance/reciprocal-hrc/).
It builds on *Holographic Radiance Cascades* (HRC; Freeman, Sannikov & Margel,
[arXiv:2505.02041](https://arxiv.org/abs/2505.02041)). The code here is an independent implementation written from the
math below. `src/cpu.ts` is the readable specification; `src/gpu/shaders.ts` is the same computation laid out for a GPU.

## 1. Scene and output

An N × N grid, N a power of two. Each pixel holds a source radiance **S** (rgb) and an opacity **α** per pixel length:

| α | meaning | per pixel |
|---|---|---|
| α ≥ 1 | opaque: a light (S > 0) or a wall (S = 0) | shows S, stops light |
| 0 < α < 1 | a medium of extinction σ = −ln(1 − α) | emission density η = σS, transmits e^(−σℓ) over a length ℓ |
| α = 0 | empty space | nothing |

The output is the **mean fluence over each pixel**, φ = ∫ L dθ averaged over the pixel's area: the light arriving from
every direction. By default it is divided by 2π (the mean radiance), so a uniform sky of radiance A gives A
everywhere. Opaque pixels output their own radiance. R-HRC carries light from emitters through media and around
occluders. It computes **direct** light only: nothing reflects or scatters.

Outside the grid is open space. Light can come in through its edges from a sky, from suns and from opaque shapes at
any distance (§6).

## 2. Fluence as the gradient of an energy

Take one line through the scene and a pair of points s, t on it. The light passing between them is
η(s) · T(s, t) · η(t), where T(s, t) is the transmittance between them. Summing over every unordered pair on every line,
with lines weighted by their measure w (Crofton: dp dθ), gives an energy

  E = Σ_lines w ∫∫_{s<t} η(s) T(s,t) η(t) ds dt.

Differentiate with respect to the emission of one pixel p:

  ∂E/∂η_p = Σ_lines w ∫_{chord of p} (L→ + L←) ds,

which is the light arriving along each line, from both sides, integrated over the line's chord through p. Integrating
over all lines through p with Crofton measure gives exactly ∫_p ∫_θ L dθ dx, the pixel's total fluence. So

  **fluence = ∂E/∂η.**

E is a symmetric quadratic form ηᵀKη, so φ = Kη with K symmetric. That symmetry is the reciprocity: the light that
p's emission delivers to q equals the light q's delivers to p. The test suite checks this to 1e-12.

The scheme approximates E with a hierarchy of rays and then computes its gradient exactly, by running the hierarchy
backwards (reverse-mode differentiation).

## 3. Rays and the join

Work in one orientation, where lines run mostly along the columns (|slope| ≤ 1). The other orientation is the
transpose; the two together cover every line direction once. A **ray** spans a block of columns and holds three values:

- **F**: light leaving its forward end (emitted inside it and transmitted to that end)
- **B**: light leaving its back end
- **T**: transmittance from end to end

Joining x then y along the forward direction gives

  F = y.F + y.T · x.F    B = x.B + x.T · y.B    T = x.T · y.T,

and the join adds the energy of the pairs that straddle the joint, **x.F · y.B**: light the first half sends into the
second.

## 4. The hierarchy (merge up)

A ray of level L spans L columns: block b covers columns [bL, (b+1)L), it starts at row y and ends at row y + rise,
with rise ∈ [−L, L]. Rows run on past the domain's edges: outside is empty space (no light, transmittance 1). Every path
of a ray stays between its end rows (the bends below are symmetric and never overshoot), so a ray that misses rows
0 … N − 1 is empty and is never stored. A level keeps, per rise, the N + |rise| start rows whose rays touch the domain:
−rise … N − 1 for rise ≥ 0, 0 … N − 1 − rise below. Rows are stored in slots modulo N + L, one-to-one on those ranges.

- **Leaves (L = 1)** cross one column in two half-pixels: rows y and y + rise. Each half carries a chord ℓ = C_k / 2,
  where C_0 is the chord of rise 0 and C_1 that of rise ±1. A half emits S(1 − T) both ways and transmits
  T = e^(−σℓ). Leaves are rebuilt from the half-pixels whenever they are needed, never stored.
- **Level 2L from level L.** A ray of rise R joins a first half of rise a = (R − bend)/2 and a second half of rise
  R − a, averaged over bends with weights w(L, R, bend). An even R takes the straight path (bend 0, weight 1). An odd R
  can't split evenly, so it averages the two paths bent by ±1, ½ each.
- **Tent** (optional): an even R with 2 ≤ |R| ≤ L − 2 takes ¾ of the straight path and ⅛ of each path bent by ±2.
  Plain HRC spreads odd slopes across rows but not even ones, so its error follows the binary digits of the slope and
  draws spokes at slopes ½, ¼, ⅛. The tent gives even slopes the same spread, variance ¼ row². It removes the spokes
  but blurs slightly more: in our measurements its mean error is 20–50 % higher. Off by default.

Because the bends are symmetric, a merged ray's mean path is straight, and its rise distributes over the leaves
exactly as the line's slope would.

## 5. Line measure (the cone table)

Each top ray (level N) represents the lines of slope s = tanθ near R/N, shared between neighbouring rises by a hat
function. It is weighted, per start row, by

  cone(N, R) = ∫ hat(N s − R) dθ / chord(s),  chord(s) = C_0 + (C_1 − C_0)|s|.

The 1/chord(s) term stands in for cos θ, the spacing between lines one row apart. It is chosen so that
measure × chord is exactly dθ: the chord a ray "sees" at the leaves, averaged over its leaf classes, is chord(s).
That is what makes a uniform sky come out exactly uniform. The integral is evaluated by Gauss–Legendre quadrature.

Pushing the weights down the hierarchy gives the measure each ray of each level carries:

  cone(L/2, a) = Σ_bend w(L, 2a + bend, bend) · cone(L, 2a + bend).

It is the same for every block and row, because every ray that touches the domain has all its parents, and first and
second halves split alike. The energy of the whole hierarchy is the sum of every join, weighted by its parent's cone:

  E = Σ_levels Σ_rays cone(P, R) Σ_bend w · x.F · y.B  +  (leaf and self terms)  +  Σ_top rays (G · F + H · B),

where G and H are the light from outside arriving at a top ray's front and back ends (§6). They do not depend on the
emission, so they add light without touching reciprocity.

The default chords (0.96043387, 1.3582586) are the values tuned in the playground.

## 6. The merge down: the transpose

The merge down propagates **g = ∂E/∂F** and **h = ∂E/∂B** from parents to children. For a first half x with sibling y
and parent m:

  g_x += w (cone · y.B + y.T · g_m)    h_x += w · h_m

For a second half y with sibling x:

  g_y += w · g_m    h_y += w (cone · x.F + x.T · h_m)

At the top, g = G and h = H: the light from outside arriving at the ray's two ends. Each ray receives the light
arriving at its two ends and hands it to its halves, so both directions along a line come out of one pass.

### Light from outside

A top ray (start row y, rise R) is a family of lines. Pivot them at its back end (0, y + ½) for the light arriving
there, and at its front end (N, y + R + ½) for the light arriving there, with slopes s near R/N weighted as the cone
weights them: hat(N s − R) · ds / ((1 + s²) chord(s)). Then

  H(y, R) = ∫ hat · L_back(s) ds / ((1 + s²) chord(s)),   G likewise looking forward,

where L is the radiance arriving along each line where it crosses into the domain, from outside. For a top ray that
starts above or below the domain (y < 0 or y + R ≥ N), its lines cross into the domain through the top or bottom edge,
so light through every edge is counted. `src/outside.ts` computes it from three sources:

- **Sky**: far away, so L depends only on direction. It is tabulated at 1024 directions and integrated over each
  rise's hat once, by the cone table's quadrature. A uniform sky A therefore gives exactly cone(N, R) · A, and the
  solution exactly A everywhere.
- **Suns**: far away and small. A point sun is a delta in direction: it adds E · hat(N s☉ − R) / chord(s☉) to the
  rises around its slope (half to each orientation on the diagonal). In empty space that gives fluence E exactly at
  every pixel, because the paths of a rise R have mean chord chord(R/N) and the hat interpolates it linearly. A disc
  is integrated over its angle.
- **Shapes**: opaque rectangles and circles at finite distance, glowing or dark. They make L depend on the line, not
  only its direction. Each top ray tests 8 lines (4 Gauss–Legendre nodes on each side of its hat). A line that meets a
  shape beyond the point where it enters the domain sees the nearest such shape instead of the sky, and a sun's lines
  that meet one are blocked. On the GPU the top level's workgroups first cull the shapes their lines can reach.

These are linear in L, so any mix adds up. Without shapes, G and H are a table lookup, done where they are used in
the first merge down, and never stored. With shapes, a pass of its own computes them once per top ray (§9).

## 7. Gathering a pixel

Each pixel is the first half of the three leaves that start at it (rises −1, 0, 1) and the second half of the three
that end at it. With m the adjoint of the leaf, D = ∂(half radiance)/∂η = (1 − T)/σ, and k = cone(1, a):

  ∂E/∂(first half) = k · q.rad + q.T · g_m + h_m      (q: the leaf's other half)
  ∂E/∂(second half) = g_m + k · p.rad + p.T · h_m     (p: the leaf's other half)

The fluence is Σ (∂E/∂half) · D over the six appearances, plus the pairs inside each half-pixel:
4 · Σ_a k_a · S · ℓ(1 − (1 − e^(−σℓ))/(σℓ)). The two orientations add.

## 8. Checks

`test/cpu.test.ts` verifies these on the CPU solver:

- a uniform ambient comes out exactly uniform, in empty space and in a medium glowing at equilibrium; a point sun in
  empty space gives its irradiance exactly, in any direction including the diagonal;
- reciprocity, p → q = q → p, to 1e-12;
- the merge down equals finite differences of the energy E, to 1e-7: the gradient is exact (with light from outside);
- the output commutes with the rotations and mirrors of the square, light from outside turned with it;
- the output is linear in the emission;
- against a brute-force reference (exact rays, angular quadrature), the mean error is under 5 %. It is typically 1–3 %
  at 32²–64². The reference follows rays out of the domain to the nearest shape or the sky, and traces suns on their
  own. With light from outside (a directional sky, point and disc suns, shapes beside, above and far from the
  domain), the error is 0.2–3 %.

`test/gpu.deno.ts` checks the WebGPU solver against the CPU solver: ~1e-7 relative in f32, ~3e-4 in f16.

## 9. GPU layout

Each orientation runs these passes, 4 · log2 N dispatches in all (one more per orientation with shapes outside).
Without shapes, the cost depends only on N. At small sizes (up to 128², and 256² in f16) one dispatch runs both
orientations, by workgroup z, each in its own half of every buffer: 2 · log2 N + 1 dispatches (the two gathers stay
apart, since orientation 1's adds to orientation 0's), twice the memory.

1. **halves**: the half-pixels of both slope classes, laid out [class][column][row] in the orientation's frame, so
   the transposed orientation reads contiguous memory.
2. **up L**, L = 2 … N/2: each ray from up to three joins.
3. **top** (only with shapes outside): G and H for each top ray, stored like a level N of adjoints (12 · 4N² bytes
   in f16, held while there are shapes). Each workgroup of 256 rays shares one rise and a run of start rows, so it
   bounds its lines once, lists the shapes they may reach (with their geometry) in workgroup memory, and each ray
   tests only those. Computing them here rather than in the merge down, where each top ray is a parent several times
   over, halves the cost of shapes.
4. **down L**, L = N/2 … 2: each adjoint from up to three parents. At L = N/2 the parents are the top rays: without
   shapes their adjoints are looked up in a table; with shapes they are read from the top pass. If the device cannot
   hold its buffer, the merge down computes them itself, with the same culling.
5. **gather**: the leaf adjoints are computed here rather than stored. They would be the largest buffer
   (3N² × 12 bytes: over the default 128 MiB binding limit at N = 2048). Tiles of 64 rows × 4 columns: each thread
   builds the three leaves that start at its pixel once, and hands each one's second-half term to the neighbouring
   pixel through workgroup memory.

Memory:

- **keep L**: for each level, what the merge down needs of each ray: (F, T) for first halves, (B, T) for second halves.
- **spare / adjoint scratch**: the other half of each ray (needed only by the next merge up) and the adjoints (needed
  only by the next merge down) are never live at once. They share two ping-pong buffers, by level parity.
- Rows are the fastest index everywhere, so a warp's neighbouring threads touch neighbouring memory.
- A level's row count N + L is only known at run time, so thread indices are split with a float reciprocal and one
  correction, and row slots with a comparison: integer division by a run-time divisor cost 15 % of the solve.

In **f16** (the default), values are packed with `pack2x16float`:

- Half-pixels store optical depth τ instead of T, so thin media keep their precision; T near 1 would lose it in f16.
- Adjoints of level L are stored × (2L + 1), the reciprocal of their cones' scale, to stay clear of f16 subnormals.
- Values are clamped to the f16 range, so an over-bright light cannot turn into inf · 0 = NaN.

**f32** doubles the memory and matches the CPU solver to rounding. Total memory is about 290 N² bytes in f16
(290 MiB at 1024², 1.2 GiB at 2048²).

### What did not pay off

Measured on an Apple M4 Pro, f16, in Chrome and in Deno:

- **The bandwidth floor.** At 1024² a solve (13.4 ms) costs as much as copying its 290 MiB 3.6 times: the merge up
  writes every level, the merge down reads them back and writes adjoints. Every level costs about the same
  (≈ 0.63 ms for both orientations), the bottom ones included.
- **Both orientations per dispatch** at 512² and above: 0–13 % slower, presumably because the two working sets
  compete for cache, and twice the memory. Below, it wins (see above), because there a dispatch's fixed cost (≈ 35 µs
  in Deno) is most of its time.
- **Keeping the bottom level in workgroup memory**, so that level 2 is never stored. Within WebGPU's default 16 KiB of
  workgroup memory only level 2 fits. Up 4 can build its level-2 children from the half-pixels in workgroup memory
  (tiles of one level-4 block × 28 start rows): 1–4 % faster overall in Chrome, even in Deno, and not kept for that.
  (Keep its children in separate arrays: an array of structs with vec3 members made the pass 18× slower in Deno's
  shader compiler.) The gather can compute the level-2 adjoints of its tile from level 4's, but with no room to cache
  level-2 rays it rebuilds each sibling up to three times: 40 % slower than the merge down and gather it replaces.
