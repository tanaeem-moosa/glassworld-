# Design Lessons (Carried Forward from v1)

Hard-won engineering invariants from the previous 2D heightmap project (`sandart`):

1. **Single-source-of-truth geometry:** Container vessels and interior terrains must be defined once (as shared 3D SDF parameters/functions) for both physics collision and Three.js rendering. Never maintain two independent copies of vessel dimensions.
2. **Index-free material IDs:** All materials are keyed by stable string IDs from a single registry (`src/sim/materials.ts`). UI `<select>` options are populated from that registry, never hand-duplicated in HTML.
3. **Never stack stabilizers on a broken formulation:** If a simulation oscillates, leaks, or explodes, check units, CFL (`dt`, `dx`, wave speed), and stress/plasticity math first — don't pile damping/EMA hacks on top.
4. **Fixed GPU budgets for continuous flows:** Waterfalls and emitters use fixed-size GPU particle pools with recycling/respawning, never per-frame CPU buffer reallocations.
5. **Zero-copy GPU pipeline:** Compute shaders write directly to the `GPUBuffer` backing Three.js `StorageInstancedBufferAttribute`s on the shared `GPUDevice`. Never read particle arrays back to the CPU per frame.
