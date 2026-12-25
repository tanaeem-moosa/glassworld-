export type MaterialPresetId =
  | 'desert_sand'
  | 'ocean_water'
  | 'sand_and_water'
  | 'wet_clay'
  | 'layered_strata';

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
    id: 'ocean_water',
    label: 'Clear Water',
    description: 'Weakly compressible 3D fluid with waves and splashes',
  },
  {
    id: 'wet_clay',
    label: 'Wet Cohesive Sand',
    description: 'Damp sand with cohesion that clumps and breaks in chunks',
  },
] as const;

export function isMaterialPresetId(value: string): value is MaterialPresetId {
  return MATERIAL_PRESETS.some((preset) => preset.id === value);
}
