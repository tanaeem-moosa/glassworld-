# GlassWorld — Vision & Roadmap

> **Read this first** (alongside `DESIGN_LESSONS.md`) when starting work in this repo.

## Creative Vision

**GlassWorld** is a full-3D WebGPU sandbox of **miniature living worlds inside physical glass vessels**, evolving beyond the 2D heightmap constraints of the earlier `sandart` project.

The goal is to dream big visually and physically — not cellular automata, not a flat 2D heightmap, but rich, tactile, illuminated 3D miniature worlds you can orbit, tilt, flip, and interact with:

1. **Hourglasses Containing 3D Terrains**
   - Sculpted 3D landscapes (terraces, canyons, ridges, basins) nestled *inside* the upper and lower chambers of a physical glass hourglass.
   - Flipping the hourglass in 3D pours sand and water through the neck onto the miniature terrain below, burying valleys, carving channels, and forming stratified piles.
2. **Terrains with Rolling 3D Marbles**
   - Physical 3D steel and glass marbles rolling across sandy 3D terrains and through shallow water — carving realistic 3D grooves, kicking up splashes, tumbling down slopes, and optionally tracing kinetic patterns (an homage to Sisyphus kinetic sand tables).
3. **Cascading 3D Waterfalls**
   - Continuous closed-loop waterfalls pouring over tiered cliff ledges into sandy basins — wetting dry sand on impact, darkening and clumping the shore, forming pools, and recycling cleanly on a fixed GPU particle budget.

## Visual & Technical Pillars

- **Tech Stack:** TypeScript + Three.js (`WebGPURenderer` + TSL) + custom WGSL compute shaders + Vite.
  - WebGPU compute handles all physics (`MLS-MPM` + coupled rigid marbles + SDF collisions).
  - Zero-copy rendering: compute shaders write directly into the `GPUBuffer` backing Three.js `StorageInstancedBufferAttribute`s on the shared `GPUDevice`.
  - Web-first (GitHub Pages auto-deploy to `https://tanaeem-moosa.github.io/glassworld-/`). No native desktop crate; no `distrobox`/Rust linker loop required.
- **Unified Physics:** 3D MLS-MPM (Drucker-Prager granular plasticity + weakly compressible fluid + wetness coupling) + rigid-body marble coupling on the MPM grid.
- **Single-Source-of-Truth 3D SDFs:** Outer glass vessels and interior 3D terrains share one SDF definition for both physics collision and Three.js mesh rendering.
- **High-Craft 3D Visuals:**
  - *Water:* Screen-space fluid rendering (depth-aware bilateral smoothing, Beer-Lambert depth absorption, Fresnel reflections, refraction, and white spray/foam on fast droplets).
  - *Sand:* Micro-grain normal shading with sparkling glints, ambient occlusion, soft shadows, and wet-sand darkening + glossy sheen when saturated.
  - *Glass & Lighting:* Physical transmissive glass vessels (`MeshPhysicalMaterial`), studio environment reflections, dramatic lighting, optional RGB LED ring accent mode, and an optional cross-section cutaway plane to inspect layered sand strata.

## Milestone Plan

- **Slice 1 (Shipped — baseline):**
  - Vite + TypeScript + Three.js `WebGPURenderer` scaffold + GitHub Pages deploy workflow.
  - 4-pass 3D MLS-MPM WGSL compute engine (`48³` fixed-point atomic grid, sand + water + wet sand).
  - Shared-SDF physical Glass Terrarium & 3D Glass Hourglass, 3D gravity tilt/flip, orbit camera.
- **Slice 2 (Next — Visual Leap):**
  - Verify & tune Slice 1 physics feel on the live WebGPU deployment (angle of repose, splashiness, hourglass neck flow, stability).
  - Upgrade particle rendering to **screen-space refractive fluid** for water + **sparkling lit granular shading** with shadows/AO for sand.
  - Add smooth physical vessel rotation/flipping animation and optional cutaway slice plane.
- **Slice 3 (Flagship 3D Worlds):**
  - **Terrain Hourglass:** Composable interior 3D terrain SDFs inside hourglass chambers (both physics + Marching Cubes / procedural Three.js PBR terrain mesh).
  - **Waterfall Canyon:** Closed-loop GPU particle emitters + drains pouring over tiered rock ledges into sandy pools.
  - **Kinetic Marble Terrain:** Coupled 3D rigid-body marbles rolling over sandy/wet terrains, carving grooves and splashing water.
- **Slice 4 (Material Magic & Polish):**
  - Live wetness advection/coupling (water soaking into dry sand turns it dark and cohesive on contact).
  - Interactive 3D pour/sculpt brush, curated scene presets, and adaptive GPU quality tiers.
