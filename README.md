# GlassWorld

A 3D WebGPU sandbox of miniature living worlds inside physical glass vessels — hourglasses containing sculpted terrains, cascading waterfalls, and rolling marbles carving through sand and splashing into water.

> **Start here:** Read [`VISION.md`](VISION.md) for the full creative goals and milestone plan, and [`DESIGN_LESSONS.md`](DESIGN_LESSONS.md) for the core engineering invariants.

**Live demo (GitHub Pages):** https://tanaeem-moosa.github.io/glassworld-/  
*(Requires a WebGPU-enabled browser such as Chrome, Edge, or modern Safari/Firefox.)*

## Architecture

- **Rendering:** TypeScript + Three.js (`WebGPURenderer`, `MeshPhysicalNodeMaterial`, `RoomEnvironment`)
- **Physics:** Custom WGSL compute shaders implementing **3D MLS-MPM** (Material Point Method) directly on the shared `GPUDevice`, writing particle positions and material state zero-copy into Three.js `StorageInstancedBufferAttribute` buffers.
- **Unified Geometry:** Vessels and interior terrains are defined as 3D Signed Distance Fields (SDFs) shared between physics collision and Three.js mesh rendering.

## Local Development

```bash
npm install
npm run dev
```

## Build & Typecheck

```bash
npm run build
```

## Roadmap

All four planned slices are now shipped:

- **Slice 1 (Shipped):** 3D MLS-MPM sand & water compute engine, physical glass terrarium & hourglass vessels, interactive 3D gravity tilt/flip, orbit camera.
- **Slice 2 (Shipped):** Screen-space refractive water (SSFR depth-aware bilateral smoothing, Beer-Lambert absorption, Fresnel, foam), sparkling wet-aware granular sand shading, soft shadows, smooth physical vessel flip/tilt, cutaway slice plane, RGB LED accent ring.
- **Slice 3 (Shipped):** Terrain Hourglass (sculpted interior 3D terrace SDFs in both chambers), Waterfall Canyon (closed-loop GPU emitters and drains over tiered rock ledges), coupled 3D rolling steel & glass marbles with optional Sisyphus kinetic drive.
- **Slice 4 (Shipped):** Live wetness coupling (water soaking into dry sand turns it dark and cohesive), interactive 3D brushes (orbit, sculpt, pour water, pour sand, wet spray), curated world presets, and GPU quality tiers.
