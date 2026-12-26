export type MaterialPresetId =
  | 'sand_and_water'
  | 'layered_strata'
  | 'desert_sand'
  | 'kinetic_sand'
  | 'ocean_water'
  | 'wet_clay'
  | 'waterfall_mix';

export interface MaterialPreset {
  id: MaterialPresetId;
  label: string;
  description: string;
}

/**
 * Single source of truth for material presets (index-free string IDs).
 * UI <select> options are populated directly from this array.
 */
export const MATERIAL_PRESETS: readonly MaterialPreset[] = [
  {
    id: 'sand_and_water',
    label: 'Sand + Water',
    description: 'Layered golden sand with crystal-blue water pouring over it',
  },
  {
    id: 'layered_strata',
    label: 'Layered Desert Strata',
    description: 'Multi-band mineral sand strata for watching 3D mixing and avalanches',
  },
  {
    id: 'desert_sand',
    label: 'Dry Golden Sand',
    description: 'Cohesionless granular sand with natural ~32° angle of repose',
  },
  {
    id: 'kinetic_sand',
    label: 'Kinetic Sculpting Sand',
    description: 'Cohesive fine sand that holds crisp carved marble grooves and Sisyphus spiral ridges',
  },
  {
    id: 'ocean_water',
    label: 'Clear Water',
    description: 'Weakly compressible 3D fluid with waves and splashes',
  },
  {
    id: 'wet_clay',
    label: 'Wet Cohesive Sand',
    description: 'Damp sand with cohesion that clumps and breaks in chunks',
  },
  {
    id: 'waterfall_mix',
    label: 'Waterfall Canyon Mix',
    description: 'Continuous clear cascade water soaking into golden plunge-basin sand',
  },
] as const;

export function isMaterialPresetId(value: string): value is MaterialPresetId {
  return MATERIAL_PRESETS.some((preset) => preset.id === value);
}

// ---------------------------------------------------------------------------
// 3D Interaction Tools (index-free string IDs)
// ---------------------------------------------------------------------------

export type InteractionToolId = 'orbit' | 'sculpt' | 'pour_water' | 'pour_sand' | 'wet_spray';

export interface InteractionToolInfo {
  id: InteractionToolId;
  label: string;
  description: string;
}

export const INTERACTION_TOOLS: readonly InteractionToolInfo[] = [
  {
    id: 'orbit',
    label: 'Orbit Camera',
    description: 'Drag to orbit the glass vessel; hold Shift to temporarily sculpt',
  },
  {
    id: 'sculpt',
    label: 'Sculpt & Stir',
    description: 'Push, carve, and swirl sand and water directly in 3D',
  },
  {
    id: 'pour_water',
    label: 'Pour Water',
    description: 'Redirect recycled fluid droplets into a targeted stream at the cursor',
  },
  {
    id: 'pour_sand',
    label: 'Pour Sand',
    description: 'Redirect sand grains into a steady stream onto dunes and terraces',
  },
  {
    id: 'wet_spray',
    label: 'Wet Mist Spray',
    description: 'Dampen dry sand on contact so it darkens and becomes cohesive',
  },
] as const;

export function isInteractionToolId(value: string): value is InteractionToolId {
  return INTERACTION_TOOLS.some((tool) => tool.id === value);
}

// ---------------------------------------------------------------------------
// Fluid Rendering & Adaptive GPU Quality Tiers
// ---------------------------------------------------------------------------

export type FluidRenderMode = 'ssfr' | 'droplets';

export type QualityTierId = 'low' | 'balanced' | 'high' | 'ultra';

export interface QualityTierInfo {
  id: QualityTierId;
  label: string;
  /** Physics MPM particle count. */
  particleCount: number;
  /** 3D MPM simulation grid resolution (48 or 64). */
  gridRes: number;
  /** Displayed fine micro-grains per sand particle (decoupled display resolution). */
  visualSubGrains: number;
  /** Surface Nets interior terrain mesh resolution (multiple of 4). */
  terrainMeshRes: number;
  /** SSFR fluid buffer scale relative to canvas size (0.7..1.0). */
  ssfrScale: number;
  blurTaps: number;
  defaultFluidMode: FluidRenderMode;
  shadowMapSize: number;
}

export const QUALITY_TIERS: readonly QualityTierInfo[] = [
  {
    id: 'low',
    label: 'Low (25k→50k · 48³)',
    particleCount: 25000,
    gridRes: 48,
    visualSubGrains: 2,
    terrainMeshRes: 52,
    ssfrScale: 0.7,
    blurTaps: 4,
    defaultFluidMode: 'droplets',
    shadowMapSize: 512,
  },
  {
    id: 'balanced',
    label: 'Balanced (50k→150k · 64³)',
    particleCount: 50000,
    gridRes: 64,
    visualSubGrains: 3,
    terrainMeshRes: 72,
    ssfrScale: 0.85,
    blurTaps: 7,
    defaultFluidMode: 'ssfr',
    shadowMapSize: 1024,
  },
  {
    id: 'high',
    label: 'High (80k→240k · 64³)',
    particleCount: 80000,
    gridRes: 64,
    visualSubGrains: 3,
    terrainMeshRes: 76,
    ssfrScale: 1.0,
    blurTaps: 10,
    defaultFluidMode: 'ssfr',
    shadowMapSize: 2048,
  },
  {
    id: 'ultra',
    label: 'Ultra (120k→480k · 64³)',
    particleCount: 120000,
    gridRes: 64,
    visualSubGrains: 4,
    terrainMeshRes: 80,
    ssfrScale: 1.0,
    blurTaps: 14,
    defaultFluidMode: 'ssfr',
    shadowMapSize: 2048,
  },
] as const;

export function isQualityTierId(value: string): value is QualityTierId {
  return QUALITY_TIERS.some((tier) => tier.id === value);
}

export function getQualityTier(id: QualityTierId): QualityTierInfo {
  const found = QUALITY_TIERS.find((tier) => tier.id === id);
  return found ?? QUALITY_TIERS[1];
}
