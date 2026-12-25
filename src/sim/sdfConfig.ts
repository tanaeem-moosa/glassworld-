/**
 * Single source of truth for 3D vessels, interior terrains, waterfall config,
 * and marble spawns in world space [-1, 1]^3.
 *
 * SIGN CONVENTIONS (must match src/sim/mlsMpmShaders.wgsl line-for-line):
 * - vesselSDF(x, y, z, vessel):
 *     NEGATIVE = inside vessel interior
 *     POSITIVE = outside glass wall
 * - terrainSDF(x, y, z, terrain):
 *     POSITIVE = open air / navigable fluid space
 *     NEGATIVE = inside solid rock terrain
 * - worldObstacleSDF(x, y, z, vessel, terrain):
 *     = Math.max(vesselSDF(x, y, z, vessel), -terrainSDF(x, y, z, terrain))
 *     NEGATIVE = navigable fluid/particle space
 *     POSITIVE = inside ANY solid boundary (vessel wall OR rock terrain)
 *
 * NORMAL CONVENTIONS:
 * - worldObstacleNormal: gradient of worldObstacleSDF (points from navigable space INTO obstacle).
 * - terrainNormal: gradient of terrainSDF (points OUTWARD from solid terrain into open air).
 */

export type VesselId = 'terrarium' | 'hourglass';

export interface VesselInfo {
  id: VesselId;
  label: string;
}

export const VESSELS: readonly VesselInfo[] = [
  { id: 'terrarium', label: 'Glass Terrarium' },
  { id: 'hourglass', label: '3D Glass Hourglass' },
] as const;

export function isVesselId(value: string): value is VesselId {
  return VESSELS.some((v) => v.id === value);
}

/**
 * Shared vessel dimensions in world space [-1, 1]^3.
 * Used identically by WGSL compute uniforms, Three.js glass meshes, and JS SDF queries.
 */
export const VESSEL_DIMENSIONS = {
  boxHalfExtent: 0.86,
  hgHalfHeight: 0.88,
  hgNeckRadius: 0.145,
  hgBulbRadius: 0.72,
} as const;

export type TerrainId = 'none' | 'hourglass_terraces' | 'waterfall_canyon' | 'marble_dunes';

export interface TerrainInfo {
  id: TerrainId;
  label: string;
  description: string;
}

export const TERRAINS: readonly TerrainInfo[] = [
  {
    id: 'none',
    label: 'Open Vessel',
    description: 'No interior rock terrain — open sand and water sandbox',
  },
  {
    id: 'hourglass_terraces',
    label: 'Hourglass Terraces',
    description: 'Stepped amphitheater terraces and canyon flutes in both hourglass chambers',
  },
  {
    id: 'waterfall_canyon',
    label: 'Waterfall Canyon',
    description: 'Three tiered cliff ledges with a concave spillway emptying into a plunge basin',
  },
  {
    id: 'marble_dunes',
    label: 'Marble Dunes',
    description: 'Undulating 3D dune bowl and curved ridge track descending into a side pool',
  },
] as const;

export function isTerrainId(value: string): value is TerrainId {
  return TERRAINS.some((t) => t.id === value);
}

export const TERRAIN_TO_U32: Record<TerrainId, number> = {
  none: 0,
  hourglass_terraces: 1,
  waterfall_canyon: 2,
  marble_dunes: 3,
};

/**
 * Closed-loop waterfall emitter and basin drain parameters in world space
 * (velocity is in MPM grid units/s for GRID_RES = 48).
 */
export const WATERFALL_CONFIG = {
  emitterPos: [-0.52, 0.62, 0.0] as const,
  emitterRadius: 0.085,
  emitterVel: [6.8, -1.2, 0.0] as const,
  drainPos: [0.58, -0.78, 0.0] as const,
  drainRadius: 0.28,
  drainMaxY: -0.66,
} as const;

export const MAX_MARBLES = 6;

export interface MarbleSpawn {
  pos: [number, number, number];
  radius: number;
  /** 0 = brushed steel, 1 = refractive glass */
  matType: 0 | 1;
}

/**
 * Initial 3D marble spawns positioned cleanly in open air above `marble_dunes` slopes
 * so they immediately roll, carve sand grooves, and splash into the side pool.
 * Every spawn satisfies worldObstacleSDF(x, y, z, 'terrarium', 'marble_dunes') < -(radius + 0.04).
 */
export const MARBLE_SPAWNS: readonly MarbleSpawn[] = [
  { pos: [-0.50, 0.08, -0.38], radius: 0.115, matType: 0 },
  { pos: [-0.42, 0.04, 0.34], radius: 0.105, matType: 1 },
  { pos: [0.06, -0.02, -0.44], radius: 0.095, matType: 0 },
  { pos: [0.34, -0.06, 0.24], radius: 0.110, matType: 1 },
] as const;

// ---------------------------------------------------------------------------
// Elementary WGSL-compatible math helpers
// ---------------------------------------------------------------------------

function clamp(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0);
  return t * t * (3.0 - 2.0 * t);
}

/** Polynomial smooth minimum (identical to WGSL implementation). */
function smin(a: number, b: number, k: number): number {
  const h = Math.max(k - Math.abs(a - b), 0.0) / k;
  return Math.min(a, b) - h * h * k * 0.25;
}

/** Polynomial smooth maximum (dual of smin). */
function smax(a: number, b: number, k: number): number {
  return -smin(-a, -b, k);
}

/** Axis-aligned box SDF: negative inside box, positive outside. */
function sdBox(px: number, py: number, pz: number, bx: number, by: number, bz: number): number {
  const qx = Math.abs(px) - bx;
  const qy = Math.abs(py) - by;
  const qz = Math.abs(pz) - bz;
  const ox = Math.max(qx, 0.0);
  const oy = Math.max(qy, 0.0);
  const oz = Math.max(qz, 0.0);
  return Math.hypot(ox, oy, oz) + Math.min(Math.max(qx, qy, qz), 0.0);
}

// ---------------------------------------------------------------------------
// Analytical Vessel SDFs (mirror identically in src/sim/mlsMpmShaders.wgsl)
// ---------------------------------------------------------------------------

/**
 * Exact JS mirror of hourglassRadius(y) in src/sim/mlsMpmShaders.wgsl.
 */
export function hourglassRadius(y: number): number {
  const h = VESSEL_DIMENSIONS.hgHalfHeight;
  const t = clamp(Math.abs(y) / h, 0.0, 1.0);
  const waist = Math.pow(t, 1.55);
  const capTaper = 1.0 - 0.16 * Math.pow(Math.max(0.0, (t - 0.72) / 0.28), 2.0);
  return (
    (VESSEL_DIMENSIONS.hgNeckRadius +
      (VESSEL_DIMENSIONS.hgBulbRadius - VESSEL_DIMENSIONS.hgNeckRadius) * waist) *
    capTaper
  );
}

/**
 * Signed distance to the outer vessel boundary in world space.
 * NEGATIVE = inside vessel, POSITIVE = outside glass wall.
 */
export function vesselSDF(x: number, y: number, z: number, vessel: VesselId): number {
  if (vessel === 'terrarium') {
    const b = VESSEL_DIMENSIONS.boxHalfExtent;
    return sdBox(x, y, z, b, b, b);
  }
  const r = Math.hypot(x, z);
  const maxR = hourglassRadius(y);
  const dRadial = r - maxR;
  const dCap = Math.abs(y) - VESSEL_DIMENSIONS.hgHalfHeight;
  return Math.max(dRadial, dCap);
}

// ---------------------------------------------------------------------------
// Analytical Interior Terrain SDFs (mirror identically in mlsMpmShaders.wgsl)
// POSITIVE = open air / fluid space, NEGATIVE = inside solid rock terrain.
// ---------------------------------------------------------------------------

function terrainHourglassTerraces(x: number, y: number, z: number): number {
  const r = Math.hypot(x, z);
  const invR = 1.0 / (r + 0.001);
  const cx = x * invR;
  const cz = z * invR;

  // Exact branch-free 3-fold angular ridge functions: cos(3*theta) and sin(3*theta)
  const ridgeLower = cx * (cx * cx - 3.0 * cz * cz);
  const ridgeUpper = cz * (3.0 * cx * cx - cz * cz);

  // Lower chamber (y < -0.24): stepped amphitheater terraces + 3 shallow canyon flutes
  // Center catch basin sits at y = -0.82; 3 terraces step up to y = -0.54 along the outer bulb.
  const lowerStep1 = 0.09 * smoothstep(0.14, 0.22, r);
  const lowerStep2 = 0.095 * smoothstep(0.25, 0.33, r);
  const lowerStep3 = 0.095 * smoothstep(0.36, 0.44, r);
  const lowerCanyon = 0.036 * ridgeLower * smoothstep(0.14, 0.34, r);
  const hLower = -0.82 + lowerStep1 + lowerStep2 + lowerStep3 + lowerCanyon;
  const dLower = (y - hLower) * 0.78;

  // Upper chamber (y > 0.26): bold 3-step terraced canyon amphitheater lining the upper funnel,
  // carved cleanly away in the center (r < 0.195) and near the neck (|y| <= 0.24)
  // so sand/water flows freely through the neck, while leaving y in [0.56, 0.86] wide open.
  const upperStep1 = 0.085 * smoothstep(0.21, 0.27, r);
  const upperStep2 = 0.085 * smoothstep(0.29, 0.35, r);
  const upperCanyon = 0.028 * ridgeUpper * smoothstep(0.18, 0.34, r);
  const hUpper = 0.38 + upperStep1 + upperStep2 + upperCanyon;

  const dUpperTop = (y - hUpper) * 0.80;
  const dUpperBottom = 0.26 - y; // > 0 (open air) for y < 0.26
  const dUpperHole = 0.19 - r; // > 0 (open air) for r < 0.19
  const dUpper = smax(smax(dUpperTop, dUpperBottom, 0.026), dUpperHole, 0.028);

  // Union of upper and lower solid rock bodies (min in positive-outside SDF)
  return Math.min(dLower, dUpper);
}

function terrainWaterfallCanyon(x: number, y: number, z: number): number {
  const zAbs = Math.abs(z);

  // Concave center spillway channel framed by rising canyon walls on the cliff side (x < 0.32)
  const canyonWalls = 0.19 * smoothstep(0.16, 0.72, zAbs) * smoothstep(0.32, -0.22, x);
  // Subtle forward slope on ledges + organic rock stratification
  const ledgeSlope = -0.055 * (x + 0.40) * smoothstep(0.22, -0.15, x);
  const rockRipple = 0.018 * Math.sin(x * 7.2 + z * 2.8) * Math.cos(z * 5.4 - x * 2.2);
  const yCliff = y - canyonWalls - ledgeSlope - rockRipple;

  // 3 tiered cliff ledges descending from x = -0.86 toward the plunge basin on x > 0.05:
  // Tier 1 (top ledge): y ~ 0.36, x <= -0.34
  const dTier1 = sdBox(x + 0.77, yCliff + 0.32, z, 0.43, 0.68, 1.0);
  // Tier 2 (middle ledge): y ~ 0.02, x <= -0.10
  const dTier2 = sdBox(x + 0.65, yCliff + 0.49, z, 0.55, 0.51, 1.0);
  // Tier 3 (lower cascade lip): y ~ -0.32, x <= +0.10
  const dTier3 = sdBox(x + 0.55, yCliff + 0.66, z, 0.65, 0.34, 1.0);

  // Sandy plunge basin floor on x > 0.05 (y ~ -0.82, gently dished to -0.845 around drainPos)
  const drainDist = Math.hypot(x - 0.58, z);
  const basinRim = 0.035 * smoothstep(0.46, 0.85, zAbs);
  const basinDish = -0.025 * smoothstep(0.42, 0.0, drainDist);
  const hFloor = -0.82 + basinRim + basinDish + 0.008 * Math.sin(x * 5.0) * Math.cos(z * 5.0);
  const dFloor = y - hFloor;

  const dLedges = smin(smin(dTier1, dTier2, 0.045), dTier3, 0.045);
  return smin(dLedges, dFloor, 0.055) * 0.84;
}

function terrainMarbleDunes(x: number, y: number, z: number): number {
  const r2 = Math.min(x * x + z * z, 1.25);

  // Gentle 3D bowl rising toward perimeter
  const bowl = -0.64 + 0.13 * r2;
  // Diagonal elevation tilt from upper-left launch ridge toward lower-right pool
  const tilt = -0.065 * x - 0.035 * z;
  // Sweeping S-curved ridge / kinetic dune track
  const duneRidge = 0.068 * Math.sin(x * 2.5 - 0.55 * Math.sin(z * 2.3)) * Math.cos(z * 1.85 + 0.3);
  // Shallow side pool depression centered near (0.42, 0.22)
  const poolDist = Math.hypot(x - 0.42, z - 0.22);
  const sidePool = -0.105 * smoothstep(0.48, 0.0, poolDist);

  const h = clamp(bowl + tilt + duneRidge + sidePool, -0.74, -0.36);
  return (y - h) * 0.85;
}

/**
 * Signed distance to the interior 3D rock terrain in world space.
 * POSITIVE = open air / fluid space, NEGATIVE = inside solid terrain.
 */
export function terrainSDF(x: number, y: number, z: number, terrain: TerrainId): number {
  switch (terrain) {
    case 'none':
      return 10.0;
    case 'hourglass_terraces':
      return terrainHourglassTerraces(x, y, z);
    case 'waterfall_canyon':
      return terrainWaterfallCanyon(x, y, z);
    case 'marble_dunes':
      return terrainMarbleDunes(x, y, z);
  }
}

/**
 * Combined world obstacle SDF (vessel wall union solid terrain).
 * NEGATIVE = navigable fluid space, POSITIVE = inside ANY solid wall or terrain.
 */
export function worldObstacleSDF(
  x: number,
  y: number,
  z: number,
  vessel: VesselId,
  terrain: TerrainId,
): number {
  return Math.max(vesselSDF(x, y, z, vessel), -terrainSDF(x, y, z, terrain));
}

/**
 * Unit normal of worldObstacleSDF via central finite differences (eps = 0.004).
 * Points from navigable space INTO the solid obstacle; safe fallback [0, 1, 0].
 */
export function worldObstacleNormal(
  x: number,
  y: number,
  z: number,
  vessel: VesselId,
  terrain: TerrainId,
): [number, number, number] {
  const eps = 0.004;
  const dx =
    worldObstacleSDF(x + eps, y, z, vessel, terrain) -
    worldObstacleSDF(x - eps, y, z, vessel, terrain);
  const dy =
    worldObstacleSDF(x, y + eps, z, vessel, terrain) -
    worldObstacleSDF(x, y - eps, z, vessel, terrain);
  const dz =
    worldObstacleSDF(x, y, z + eps, vessel, terrain) -
    worldObstacleSDF(x, y, z - eps, vessel, terrain);
  const len = Math.hypot(dx, dy, dz);
  if (len < 1e-6) {
    return [0, 1, 0];
  }
  return [dx / len, dy / len, dz / len];
}

/**
 * Outward unit surface normal of terrainSDF via central finite differences (eps = 0.004).
 * Points from solid terrain OUTWARD into open air; safe fallback [0, 1, 0].
 */
export function terrainNormal(
  x: number,
  y: number,
  z: number,
  terrain: TerrainId,
): [number, number, number] {
  const eps = 0.004;
  const dx = terrainSDF(x + eps, y, z, terrain) - terrainSDF(x - eps, y, z, terrain);
  const dy = terrainSDF(x, y + eps, z, terrain) - terrainSDF(x, y - eps, z, terrain);
  const dz = terrainSDF(x, y, z + eps, terrain) - terrainSDF(x, y, z - eps, terrain);
  const len = Math.hypot(dx, dy, dz);
  if (len < 1e-6) {
    return [0, 1, 0];
  }
  return [dx / len, dy / len, dz / len];
}
