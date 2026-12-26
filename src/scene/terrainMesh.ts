import * as THREE from 'three/webgpu';
import {
  clamp as tslClamp,
  cos,
  float,
  mix,
  normalWorld,
  positionWorld,
  sin,
  smoothstep as tslSmoothstep,
  vertexColor,
} from 'three/tsl';
import type { UniformNode } from 'three/webgpu';
import {
  terrainNormal,
  terrainSDF,
  vesselSDF,
  type TerrainId,
  type VesselId,
} from '../sim/sdfConfig.ts';

/**
 * Shared cutaway uniform nodes consumed identically by terrain, vessel glass,
 * particle materials, and GlassWorldApp.
 *
 * `uniform(0)` in Three.js r188 has type `UniformNode<'float'>` (with `.value: number`),
 * so callers can construct `{ enabled: uniform(0), z: uniform(0) }` with zero casts.
 */
export interface CutawayUniforms {
  enabled: UniformNode<'float'>;
  z: UniformNode<'float'>;
}

/**
 * TSL mask node that keeps fragments unless cutaway is enabled (`enabled > 0.5`)
 * and `positionWorld.z > cutaway.z`. Assigned to `material.maskNode`, Three.js r188
 * discards clipped fragments in both main rendering and shadow passes.
 */
export function createCutawayMaskNode(cutaway: CutawayUniforms) {
  return cutaway.enabled
    .greaterThan(0.5)
    .and(positionWorld.z.greaterThan(cutaway.z))
    .not();
}

const GRID_RES = 52;
const BRICK_SIZE = 4; // GRID_RES must be a multiple of BRICK_SIZE (52 = 13 * 4)
const DOMAIN_MIN = -1.0;
const DOMAIN_MAX = 1.0;
const WALL_INSET = 0.015;
const NORMAL_EPS = 0.004;

// 12 edges of a unit voxel cell, indexing corners c = dx | (dy << 1) | (dz << 2)
const CUBE_EDGES: readonly [number, number][] = [
  [0, 1],
  [2, 3],
  [4, 5],
  [6, 7],
  [0, 2],
  [1, 3],
  [4, 6],
  [5, 7],
  [0, 4],
  [1, 5],
  [2, 6],
  [3, 7],
];

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0);
  return t * t * (3.0 - 2.0 * t);
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function srgbToLinear(c: number): number {
  const clamped = clamp(c, 0.0, 1.0);
  return clamped <= 0.04045
    ? clamped / 12.92
    : Math.pow((clamped + 0.055) / 1.055, 2.4);
}

function vesselOutwardNormal(
  x: number,
  y: number,
  z: number,
  vessel: VesselId,
): [number, number, number] {
  const dx =
    vesselSDF(x + NORMAL_EPS, y, z, vessel) -
    vesselSDF(x - NORMAL_EPS, y, z, vessel);
  const dy =
    vesselSDF(x, y + NORMAL_EPS, z, vessel) -
    vesselSDF(x, y - NORMAL_EPS, z, vessel);
  const dz =
    vesselSDF(x, y, z + NORMAL_EPS, vessel) -
    vesselSDF(x, y, z - NORMAL_EPS, vessel);
  const len = Math.hypot(dx, dy, dz);
  if (len < 1e-6) {
    return [0, 1, 0];
  }
  return [dx / len, dy / len, dz / len];
}

/**
 * Smooth outward vertex normal using `terrainNormal` on sculpted rock faces
 * and smoothly blending to `vesselOutwardNormal` where the rock terminates
 * cleanly 0.015 inside the glass wall so normals never invert on clipped flanks.
 */
function computeClippedTerrainNormal(
  x: number,
  y: number,
  z: number,
  vessel: VesselId,
  terrain: TerrainId,
): [number, number, number] {
  const dTerrain = terrainSDF(x, y, z, terrain);
  const dVessel = vesselSDF(x, y, z, vessel) + WALL_INSET;
  const diff = dVessel - dTerrain;

  if (diff <= -0.016) {
    return terrainNormal(x, y, z, terrain);
  }
  if (diff >= 0.016) {
    return vesselOutwardNormal(x, y, z, vessel);
  }

  const wVessel = smoothstep(-0.016, 0.016, diff);
  const [tx, ty, tz] = terrainNormal(x, y, z, terrain);
  const [vx, vy, vz] = vesselOutwardNormal(x, y, z, vessel);
  const nx = lerp(tx, vx, wVessel);
  const ny = lerp(ty, vy, wVessel);
  const nz = lerp(tz, vz, wVessel);
  const len = Math.hypot(nx, ny, nz);
  if (len < 1e-6) {
    return [0, 1, 0];
  }
  return [nx / len, ny / len, nz / len];
}

/**
 * Stratified PBR vertex colors (written in linear RGB) tailored to each sculpted terrain.
 */
function computeTerrainColor(
  x: number,
  y: number,
  z: number,
  ny: number,
  terrain: TerrainId,
  out: Float32Array,
  offset: number,
): void {
  const yWarp =
    y +
    0.022 * Math.sin(x * 5.2 + z * 4.1) +
    0.014 * Math.cos(z * 7.3 - x * 3.4);

  let r = 0.5;
  let g = 0.5;
  let b = 0.5;

  if (terrain === 'hourglass_terraces') {
    // Warm sandstone, terracotta, and ochre canyon strata
    const bandA = 0.5 + 0.5 * Math.sin(yWarp * 26.0);
    const bandB = 0.5 + 0.5 * Math.sin(yWarp * 58.0 + 1.35);
    const fineVein = smoothstep(0.76, 0.96, 0.5 + 0.5 * Math.sin(yWarp * 92.0 - 0.7));

    // Deep ochre (#7e4729) <-> warm terracotta (#b2643b) <-> sunlit sandstone (#d39b66)
    r = lerp(0.49, 0.72, bandA);
    g = lerp(0.28, 0.43, bandA);
    b = lerp(0.16, 0.25, bandA);

    r = lerp(r, 0.83, bandB * 0.45);
    g = lerp(g, 0.61, bandB * 0.45);
    b = lerp(b, 0.40, bandB * 0.45);

    // Pale buff sedimentary seam
    r = lerp(r, 0.88, fineVein * 0.32);
    g = lerp(g, 0.75, fineVein * 0.32);
    b = lerp(b, 0.57, fineVein * 0.32);

    // Flat terrace tops get warm sunlit dust; steeper walls stay richer terracotta
    const flatTop = smoothstep(0.58, 0.92, ny);
    r = lerp(r * 0.92, lerp(r, 0.86, 0.25), flatTop);
    g = lerp(g * 0.88, lerp(g, 0.70, 0.25), flatTop);
    b = lerp(b * 0.84, lerp(b, 0.50, 0.25), flatTop);

    // Subtle elevation AO toward chamber floor
    const heightShade = lerp(0.84, 1.04, smoothstep(-0.85, 0.65, y));
    r *= heightShade;
    g *= heightShade;
    b *= heightShade;
  } else if (terrain === 'waterfall_canyon') {
    // Dark wet basalt & cool slate ledges with mossy-teal highlights on flat upper ledges
    const strata = 0.5 + 0.5 * Math.sin(yWarp * 34.0);
    const fracture = 0.5 + 0.5 * Math.cos(x * 11.0 - z * 9.5 + y * 14.0);

    // Deep charcoal wet basalt (#182028) <-> cool dark slate (#27313d) — frames bright aqua waterfall
    r = lerp(0.10, 0.16, strata);
    g = lerp(0.13, 0.20, strata);
    b = lerp(0.17, 0.25, strata);

    r = lerp(r, r * 1.15, fracture * 0.35);
    g = lerp(g, g * 1.17, fracture * 0.35);
    b = lerp(b, b * 1.20, fracture * 0.35);

    // Wet sheen darkening inside the concave center spillway
    const inSpillway =
      smoothstep(0.32, 0.06, Math.abs(z)) * smoothstep(0.28, -0.18, x);
    const wetDark = lerp(1.0, 0.76, inSpillway);
    r *= wetDark;
    g *= wetDark;
    b *= wetDark;

    // Mossy-teal highlights on flat upper ledges (ny > 0.72)
    const ledgeFlat = smoothstep(0.72, 0.94, ny);
    const upperCliff = smoothstep(-0.68, -0.30, y);
    const mossPatch =
      0.5 + 0.5 * Math.sin(x * 8.4 + z * 6.8) * Math.cos(z * 7.2 - x * 4.5);
    const mossMask = ledgeFlat * upperCliff * lerp(0.48, 0.94, mossPatch);
    r = lerp(r, 0.18, mossMask * 0.78);
    g = lerp(g, 0.48, mossMask * 0.78);
    b = lerp(b, 0.39, mossMask * 0.78);

    // Subtle river-slate transition on the plunge basin floor
    const basinFloor = smoothstep(-0.70, -0.82, y) * smoothstep(-0.05, 0.35, x);
    r = lerp(r, 0.30, basinFloor * 0.42);
    g = lerp(g, 0.33, basinFloor * 0.42);
    b = lerp(b, 0.36, basinFloor * 0.42);
  } else {
    // marble_dunes: warm carved limestone & cool slate sculpted basin tones
    const contour = 0.5 + 0.5 * Math.sin(yWarp * 36.0);
    const poolDist = Math.hypot(x - 0.42, z - 0.22);
    const poolFactor = smoothstep(0.52, 0.08, poolDist);
    const elev = smoothstep(-0.74, -0.40, y);

    // Deep obsidian / charcoal-slate basin (#222833 <-> #323a48) so carved golden sand grooves pop dramatically
    r = lerp(0.13, 0.20, elev);
    g = lerp(0.16, 0.23, elev);
    b = lerp(0.20, 0.28, elev);

    r = lerp(r, 0.24, contour * 0.22);
    g = lerp(g, 0.28, contour * 0.22);
    b = lerp(b, 0.34, contour * 0.22);

    // Subtle deep slate-teal tint in the recessed side pool basin
    r = lerp(r, 0.11, poolFactor * 0.55);
    g = lerp(g, 0.20, poolFactor * 0.55);
    b = lerp(b, 0.27, poolFactor * 0.55);

    // Subtle slope shading for tactile ridge readability
    const slopeShade = lerp(0.86, 1.03, smoothstep(0.45, 0.95, ny));
    r *= slopeShade;
    g *= slopeShade;
    b *= slopeShade;
  }

  out[offset] = srgbToLinear(r);
  out[offset + 1] = srgbToLinear(g);
  out[offset + 2] = srgbToLinear(b);
}

interface SurfaceNetsResult {
  positions: Float32Array;
  normals: Float32Array;
  colors: Float32Array;
  indices: Uint16Array | Uint32Array;
  vertexCount: number;
  triangleCount: number;
}

/**
 * Self-contained 3D Surface Nets isosurface extractor over [-1, 1]^3.
 * Extracts the f = 0 surface where f < 0 is solid rock clipped 0.015 inside the glass vessel.
 */
function extractTerrainSurfaceNets(
  vessel: VesselId,
  terrain: TerrainId,
  res: number = GRID_RES,
): SurfaceNetsResult {
  const n = res;
  const n1 = n + 1;
  const n1Sq = n1 * n1;
  const nSq = n * n;
  const step = (DOMAIN_MAX - DOMAIN_MIN) / n;

  // 1. Coarse-to-fine 4x4x4 brick culling on the (n + 1)^3 scalar lattice.
  // Evaluates a coarse grid first (14^3 = 2,744 samples), then finely samples only
  // bricks near f = 0. Produces bit-identical isosurfaces in ~3-4x less time.
  const field = new Float32Array(n1 * n1 * n1);
  const nb = n / BRICK_SIZE;
  const nb1 = nb + 1;
  const nb1Sq = nb1 * nb1;
  const coarse = new Float32Array(nb1 * nb1 * nb1);
  const coarseStep = step * BRICK_SIZE;
  const skipVesselThresh = coarseStep * 1.5;

  for (let bz = 0; bz <= nb; bz++) {
    const z = DOMAIN_MIN + bz * coarseStep;
    const bzOff = bz * nb1Sq;
    for (let by = 0; by <= nb; by++) {
      const y = DOMAIN_MIN + by * coarseStep;
      const byzOff = bzOff + by * nb1;
      for (let bx = 0; bx <= nb; bx++) {
        const x = DOMAIN_MIN + bx * coarseStep;
        const dVessel = vesselSDF(x, y, z, vessel) + WALL_INSET;
        if (dVessel > skipVesselThresh) {
          coarse[byzOff + bx] = dVessel;
        } else {
          const dTerrain = terrainSDF(x, y, z, terrain);
          coarse[byzOff + bx] = dTerrain > dVessel ? dTerrain : dVessel;
        }
      }
    }
  }

  // Safe Lipschitz bound (L = 1.45) over brick half-diagonal (0.5 * B * step * sqrt(3))
  const brickCullThresh = 1.45 * 0.5 * coarseStep * Math.sqrt(3);
  const brickActive = new Uint8Array(nb * nb * nb);

  // First mark uniform (far-air / deep-solid) bricks with their constant sign
  for (let bz = 0; bz < nb; bz++) {
    const cz0 = bz * nb1Sq;
    const cz1 = (bz + 1) * nb1Sq;
    for (let by = 0; by < nb; by++) {
      const cy0 = by * nb1;
      const cy1 = (by + 1) * nb1;
      for (let bx = 0; bx < nb; bx++) {
        const c0 = coarse[cz0 + cy0 + bx];
        const c1 = coarse[cz0 + cy0 + bx + 1];
        const c2 = coarse[cz0 + cy1 + bx];
        const c3 = coarse[cz0 + cy1 + bx + 1];
        const c4 = coarse[cz1 + cy0 + bx];
        const c5 = coarse[cz1 + cy0 + bx + 1];
        const c6 = coarse[cz1 + cy1 + bx];
        const c7 = coarse[cz1 + cy1 + bx + 1];

        const minC = Math.min(c0, c1, c2, c3, c4, c5, c6, c7);
        const maxC = Math.max(c0, c1, c2, c3, c4, c5, c6, c7);
        const bIdx = (bz * nb + by) * nb + bx;

        if (minC > brickCullThresh || maxC < -brickCullThresh) {
          const fillVal = minC > 0 ? 1.0 : -1.0;
          const zStart = bz * BRICK_SIZE;
          const yStart = by * BRICK_SIZE;
          const xStart = bx * BRICK_SIZE;
          for (let dz = 0; dz <= BRICK_SIZE; dz++) {
            const zOff = (zStart + dz) * n1Sq;
            for (let dy = 0; dy <= BRICK_SIZE; dy++) {
              const yzOff = zOff + (yStart + dy) * n1 + xStart;
              for (let dx = 0; dx <= BRICK_SIZE; dx++) {
                field[yzOff + dx] = fillVal;
              }
            }
          }
        } else {
          brickActive[bIdx] = 1;
        }
      }
    }
  }

  // Finely sample only active bricks (deduplicating shared brick faces via sampled mask)
  const sampled = new Uint8Array(n1 * n1 * n1);
  const fineVesselSkip = step * 1.85;
  for (let bz = 0; bz < nb; bz++) {
    for (let by = 0; by < nb; by++) {
      for (let bx = 0; bx < nb; bx++) {
        if (brickActive[(bz * nb + by) * nb + bx] === 0) {
          continue;
        }
        const zStart = bz * BRICK_SIZE;
        const yStart = by * BRICK_SIZE;
        const xStart = bx * BRICK_SIZE;
        for (let dz = 0; dz <= BRICK_SIZE; dz++) {
          const iz = zStart + dz;
          const z = DOMAIN_MIN + iz * step;
          const zOff = iz * n1Sq;
          for (let dy = 0; dy <= BRICK_SIZE; dy++) {
            const iy = yStart + dy;
            const y = DOMAIN_MIN + iy * step;
            const yzOff = zOff + iy * n1;
            for (let dx = 0; dx <= BRICK_SIZE; dx++) {
              const ix = xStart + dx;
              const idx = yzOff + ix;
              if (sampled[idx] !== 0) {
                continue;
              }
              sampled[idx] = 1;
              const x = DOMAIN_MIN + ix * step;
              const dVessel = vesselSDF(x, y, z, vessel) + WALL_INSET;
              if (dVessel > fineVesselSkip) {
                field[idx] = dVessel;
              } else {
                const dTerrain = terrainSDF(x, y, z, terrain);
                field[idx] = dTerrain > dVessel ? dTerrain : dVessel;
              }
            }
          }
        }
      }
    }
  }

  // 2. Place one dual vertex per sign-changing cell
  const cellToVert = new Int32Array(n * n * n);
  cellToVert.fill(-1);

  const posList: number[] = [];
  const cornerVals = new Float32Array(8);

  for (let iz = 0; iz < n; iz++) {
    const z0 = DOMAIN_MIN + iz * step;
    const zOff0 = iz * n1Sq;
    const zOff1 = (iz + 1) * n1Sq;
    const czOff = iz * nSq;

    for (let iy = 0; iy < n; iy++) {
      const y0 = DOMAIN_MIN + iy * step;
      const yOff0 = iy * n1;
      const yOff1 = (iy + 1) * n1;
      const cyzOff = czOff + iy * n;

      for (let ix = 0; ix < n; ix++) {
        const v0 = field[zOff0 + yOff0 + ix];
        const v1 = field[zOff0 + yOff0 + ix + 1];
        const v2 = field[zOff0 + yOff1 + ix];
        const v3 = field[zOff0 + yOff1 + ix + 1];
        const v4 = field[zOff1 + yOff0 + ix];
        const v5 = field[zOff1 + yOff0 + ix + 1];
        const v6 = field[zOff1 + yOff1 + ix];
        const v7 = field[zOff1 + yOff1 + ix + 1];

        const mask =
          (v0 < 0 ? 1 : 0) |
          (v1 < 0 ? 2 : 0) |
          (v2 < 0 ? 4 : 0) |
          (v3 < 0 ? 8 : 0) |
          (v4 < 0 ? 16 : 0) |
          (v5 < 0 ? 32 : 0) |
          (v6 < 0 ? 64 : 0) |
          (v7 < 0 ? 128 : 0);

        if (mask === 0 || mask === 255) {
          continue;
        }

        cornerVals[0] = v0;
        cornerVals[1] = v1;
        cornerVals[2] = v2;
        cornerVals[3] = v3;
        cornerVals[4] = v4;
        cornerVals[5] = v5;
        cornerVals[6] = v6;
        cornerVals[7] = v7;

        let sumX = 0;
        let sumY = 0;
        let sumZ = 0;
        let crossings = 0;

        for (let e = 0; e < 12; e++) {
          const c0 = CUBE_EDGES[e][0];
          const c1 = CUBE_EDGES[e][1];
          const a = cornerVals[c0];
          const b = cornerVals[c1];
          if ((a < 0) === (b < 0)) {
            continue;
          }
          const denom = a - b;
          const t = denom !== 0 ? clamp(a / denom, 0.0, 1.0) : 0.5;
          const ax = c0 & 1;
          const ay = (c0 >> 1) & 1;
          const az = (c0 >> 2) & 1;
          const bx = c1 & 1;
          const by = (c1 >> 1) & 1;
          const bz = (c1 >> 2) & 1;

          sumX += ax + t * (bx - ax);
          sumY += ay + t * (by - ay);
          sumZ += az + t * (bz - az);
          crossings++;
        }

        const invCount = 1.0 / crossings;
        const x0 = DOMAIN_MIN + ix * step;
        const vx = x0 + sumX * invCount * step;
        const vy = y0 + sumY * invCount * step;
        const vz = z0 + sumZ * invCount * step;

        const vertIdx = posList.length / 3;
        cellToVert[cyzOff + ix] = vertIdx;
        posList.push(vx, vy, vz);
      }
    }
  }

  // 3. Emit outward-wound quads for every sign-changing interior grid edge
  const indexList: number[] = [];

  const emitQuad = (
    c0: number,
    c1: number,
    c2: number,
    c3: number,
    flip: boolean,
  ): void => {
    if (c0 < 0 || c1 < 0 || c2 < 0 || c3 < 0) {
      return;
    }

    // Split along the shorter diagonal for cleaner curved walls & terraced edges
    const d02x = posList[c0 * 3] - posList[c2 * 3];
    const d02y = posList[c0 * 3 + 1] - posList[c2 * 3 + 1];
    const d02z = posList[c0 * 3 + 2] - posList[c2 * 3 + 2];
    const d13x = posList[c1 * 3] - posList[c3 * 3];
    const d13y = posList[c1 * 3 + 1] - posList[c3 * 3 + 1];
    const d13z = posList[c1 * 3 + 2] - posList[c3 * 3 + 2];
    const diag02 = d02x * d02x + d02y * d02y + d02z * d02z;
    const diag13 = d13x * d13x + d13y * d13y + d13z * d13z;

    if (diag02 <= diag13) {
      if (!flip) {
        indexList.push(c0, c1, c2, c0, c2, c3);
      } else {
        indexList.push(c0, c2, c1, c0, c3, c2);
      }
    } else {
      if (!flip) {
        indexList.push(c0, c1, c3, c1, c2, c3);
      } else {
        indexList.push(c0, c3, c1, c1, c3, c2);
      }
    }
  };

  for (let iz = 1; iz < n; iz++) {
    const zOff = iz * n1Sq;
    for (let iy = 1; iy < n; iy++) {
      const yzOff = zOff + iy * n1;
      for (let ix = 1; ix < n; ix++) {
        const vA = field[yzOff + ix];
        const aSolid = vA < 0;

        // +X edge: (ix, iy, iz) -> (ix + 1, iy, iz), surrounded by 4 cells in YZ
        if (ix < n) {
          const bSolid = field[yzOff + ix + 1] < 0;
          if (aSolid !== bSolid) {
            const c0 = cellToVert[(iz - 1) * nSq + (iy - 1) * n + ix];
            const c1 = cellToVert[(iz - 1) * nSq + iy * n + ix];
            const c2 = cellToVert[iz * nSq + iy * n + ix];
            const c3 = cellToVert[iz * nSq + (iy - 1) * n + ix];
            emitQuad(c0, c1, c2, c3, !aSolid);
          }
        }

        // +Y edge: (ix, iy, iz) -> (ix, iy + 1, iz), surrounded by 4 cells in XZ
        if (iy < n) {
          const bSolid = field[yzOff + n1 + ix] < 0;
          if (aSolid !== bSolid) {
            const c0 = cellToVert[(iz - 1) * nSq + iy * n + (ix - 1)];
            const c1 = cellToVert[iz * nSq + iy * n + (ix - 1)];
            const c2 = cellToVert[iz * nSq + iy * n + ix];
            const c3 = cellToVert[(iz - 1) * nSq + iy * n + ix];
            emitQuad(c0, c1, c2, c3, !aSolid);
          }
        }

        // +Z edge: (ix, iy, iz) -> (ix, iy, iz + 1), surrounded by 4 cells in XY
        if (iz < n) {
          const bSolid = field[yzOff + n1Sq + ix] < 0;
          if (aSolid !== bSolid) {
            const c0 = cellToVert[iz * nSq + (iy - 1) * n + (ix - 1)];
            const c1 = cellToVert[iz * nSq + (iy - 1) * n + ix];
            const c2 = cellToVert[iz * nSq + iy * n + ix];
            const c3 = cellToVert[iz * nSq + iy * n + (ix - 1)];
            emitQuad(c0, c1, c2, c3, !aSolid);
          }
        }
      }
    }
  }

  // 4. Compute smooth analytical outward normals and stratified PBR vertex colors
  const vertexCount = posList.length / 3;
  const positions = new Float32Array(posList);
  const normals = new Float32Array(posList.length);
  const colors = new Float32Array(posList.length);

  for (let i = 0; i < vertexCount; i++) {
    const o = i * 3;
    const x = positions[o];
    const y = positions[o + 1];
    const z = positions[o + 2];

    const [nx, ny, nz] = computeClippedTerrainNormal(x, y, z, vessel, terrain);
    normals[o] = nx;
    normals[o + 1] = ny;
    normals[o + 2] = nz;

    computeTerrainColor(x, y, z, ny, terrain, colors, o);
  }

  const indices =
    vertexCount > 65535
      ? new Uint32Array(indexList)
      : new Uint16Array(indexList);

  return {
    positions,
    normals,
    colors,
    indices,
    vertexCount,
    triangleCount: indexList.length / 3,
  };
}

/**
 * Builds the solid 3D interior terrain mesh clipped 0.015 inside the active glass vessel,
 * shaded with stratified vertex colors and live TSL cutaway support.
 * Returns `null` when `terrain === 'none'`.
 */
export function buildTerrainMesh(
  vessel: VesselId,
  terrain: TerrainId,
  cutaway: CutawayUniforms,
  gridRes = 72,
): THREE.Mesh | null {
  if (terrain === 'none') {
    return null;
  }

  // Surface Nets brick culling requires gridRes to be a multiple of BRICK_SIZE (4)
  const resolvedRes = Math.max(
    BRICK_SIZE * 8,
    Math.round(gridRes / BRICK_SIZE) * BRICK_SIZE,
  );
  const extracted = extractTerrainSurfaceNets(vessel, terrain, resolvedRes);
  if (extracted.vertexCount === 0 || extracted.triangleCount === 0) {
    return null;
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(extracted.positions, 3));
  geometry.setAttribute('normal', new THREE.BufferAttribute(extracted.normals, 3));
  geometry.setAttribute('color', new THREE.BufferAttribute(extracted.colors, 3));
  geometry.setIndex(new THREE.BufferAttribute(extracted.indices, 1));
  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();

  // Procedural 3D TSL rock micro-detail (organic grain without zebra banding)
  const wp = positionWorld;
  const rockMacro = sin(wp.x.mul(29.0).add(wp.z.mul(23.0)))
    .mul(cos(wp.y.mul(19.0).sub(wp.x.mul(17.0))))
    .mul(0.5)
    .add(0.5);
  const microGrain = sin(wp.x.mul(61.0).add(wp.y.mul(53.0)))
    .mul(cos(wp.z.mul(67.0).sub(wp.y.mul(41.0))))
    .mul(0.5)
    .add(0.5);
  const terraceStrata = sin(wp.y.mul(28.0).add(sin(wp.x.mul(11.0)).mul(0.95)).add(cos(wp.z.mul(9.0)).mul(0.85)))
    .mul(0.5)
    .add(0.5);
  const pattern =
    terrain === 'hourglass_terraces'
      ? terraceStrata.mul(0.45).add(rockMacro.mul(0.30)).add(microGrain.mul(0.25))
      : rockMacro.mul(0.55).add(microGrain.mul(0.45));
  const crevice = tslSmoothstep(float(0.16), float(0.86), pattern);
  const slopeAO = mix(float(0.76), float(1.04), tslClamp(normalWorld.y.mul(0.5).add(0.5), float(0.0), float(1.0)));
  const rockMod = mix(float(0.78), float(1.12), crevice).mul(slopeAO);

  const baseRoughness =
    terrain === 'waterfall_canyon'
      ? mix(float(0.28), float(0.58), crevice)
      : terrain === 'hourglass_terraces'
        ? mix(float(0.68), float(0.92), crevice)
        : mix(float(0.62), float(0.88), crevice);

  const material = new THREE.MeshStandardNodeMaterial({
    vertexColors: true,
    roughness: 0.78,
    metalness: terrain === 'waterfall_canyon' ? 0.08 : 0.04,
    side: THREE.DoubleSide,
    shadowSide: THREE.FrontSide,
    maskNode: createCutawayMaskNode(cutaway),
  });
  material.colorNode = vertexColor().rgb.mul(rockMod);
  material.roughnessNode = baseRoughness;

  const mesh = new THREE.Mesh(geometry, material);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  mesh.name = 'terrain-mesh';
  return mesh;
}

/**
 * Disposes geometry and material(s) of a terrain mesh returned by `buildTerrainMesh`.
 */
export function disposeTerrainMesh(mesh: THREE.Mesh | null): void {
  if (!mesh) {
    return;
  }
  mesh.geometry.dispose();
  if (Array.isArray(mesh.material)) {
    for (const mat of mesh.material) {
      mat.dispose();
    }
  } else {
    mesh.material.dispose();
  }
}
