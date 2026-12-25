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

- **Slice 1 (Shipped):**
  - Vite + TypeScript + Three.js `WebGPURenderer` scaffold + GitHub Pages deploy workflow.
  - 4-pass 3D MLS-MPM WGSL compute engine (`48³` fixed-point atomic grid, sand + water + wet sand).
  - Shared-SDF physical Glass Terrarium & 3D Glass Hourglass, 3D gravity tilt/flip, orbit camera.
- **Slice 2 (Shipped):**
  - **Screen-space refractive water (SSFR):** depth-aware bilateral smoothing, Beer-Lambert absorption, Fresnel reflections, refraction, and white spray/foam (with a droplet fallback mode).
  - **Sparkling wet-aware sand:** micro-grain normal shading with glints, soft shadows, and wet-sand darkening + glossy sheen.
  - Smooth physical vessel rotation/flip animation, optional cross-section cutaway slice plane, and RGB LED accent ring.
- **Slice 3 (Shipped):**
  - **Terrain Hourglass:** Composable interior 3D terrain SDFs inside both hourglass chambers, rendered with matching procedural Three.js terrain geometry.
  - **Waterfall Canyon:** Closed-loop GPU particle emitters and drains pouring over tiered rock ledges into a sandy plunge basin.
  - **Kinetic Marble Dunes:** Coupled 3D rigid-body steel & glass marbles rolling over sandy/wet terrains, carving grooves, splashing water, and supporting an optional Sisyphus kinetic drive.
- **Slice 4 (Shipped):**
  - Live wetness advection/coupling (water soaking into dry sand darkens and clumps it on contact).
  - Interactive 3D brushes (orbit, sculpt, pour water, pour sand, wet spray), curated world presets, and configurable GPU quality tiers.
