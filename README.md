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

- **Slice 1 (current):** 3D MLS-MPM sand & water compute engine, physical glass terrarium & hourglass vessels, interactive 3D gravity tilt/flip, orbit camera.
- **Slice 2:** Screen-space refractive water (depth absorption, Fresnel, foam), sparkling granular shading, shadows, cutaway view.
- **Slice 3:** Hourglass with interior 3D terrains, continuous closed-loop waterfalls, coupled 3D rolling marbles.
- **Slice 4:** Live wetness coupling (water soaking into dry sand), presets, performance tiers.
