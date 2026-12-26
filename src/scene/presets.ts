import type { MaterialPresetId } from '../sim/materials.ts';
import type { TerrainId, VesselId } from '../sim/sdfConfig.ts';

export type WorldPresetId =
  | 'terrain_hourglass'
  | 'waterfall_canyon'
  | 'marble_dunes'
  | 'sand_and_water'
  | 'layered_strata';

export interface WorldPreset {
  id: WorldPresetId;
  label: string;
  description: string;
  vessel: VesselId;
  terrain: TerrainId;
  material: MaterialPresetId;
  waterfallEnabled: boolean;
  marblesEnabled: boolean;
  sisyphusEnabled: boolean;
  cutawayEnabled: boolean;
  ledAccent: boolean;
  cameraPos: [number, number, number];
  keyLightPos: [number, number, number];
}

/**
 * Curated miniature worlds (index-free string IDs).
 * 'terrain_hourglass' is first as the hero opening world.
 */
export const WORLD_PRESETS: readonly WorldPreset[] = [
  {
    id: 'terrain_hourglass',
    label: 'Terrain Hourglass',
    description:
      'Stepped canyon amphitheaters inside a 3D glass hourglass — flip to pour sand and water onto the landscape below',
    vessel: 'hourglass',
    terrain: 'hourglass_terraces',
    material: 'sand_and_water',
    waterfallEnabled: false,
    marblesEnabled: false,
    sisyphusEnabled: false,
    cutawayEnabled: false,
    ledAccent: false,
    cameraPos: [2.35, 0.95, 2.90],
    keyLightPos: [3.5, 5.0, 3.8],
  },
  {
    id: 'waterfall_canyon',
    label: 'Waterfall Canyon',
    description:
      'Closed-loop 3D waterfall cascading down three carved cliff ledges into a golden sandy plunge basin',
    vessel: 'terrarium',
    terrain: 'waterfall_canyon',
    material: 'waterfall_mix',
    waterfallEnabled: true,
    marblesEnabled: false,
    sisyphusEnabled: false,
    cutawayEnabled: false,
    ledAccent: false,
    cameraPos: [1.75, 1.18, 3.50],
    keyLightPos: [3.4, 5.2, 3.6],
  },
  {
    id: 'marble_dunes',
    label: 'Kinetic Marble Dunes',
    description:
      'Steel and glass 3D marbles plowing sweeping Sisyphus spiral grooves through cohesive kinetic sand under raking light',
    vessel: 'terrarium',
    terrain: 'marble_dunes',
    material: 'kinetic_sand',
    waterfallEnabled: false,
    marblesEnabled: true,
    sisyphusEnabled: true,
    cutawayEnabled: false,
    ledAccent: false,
    cameraPos: [2.15, 2.35, 2.55],
    keyLightPos: [-4.6, 1.45, -2.0],
  },
  {
    id: 'sand_and_water',
    label: 'Glass Terrarium',
    description:
      'Classic open glass terrarium with dry golden sand and refractive crystal water soaking into wet sand',
    vessel: 'terrarium',
    terrain: 'none',
    material: 'sand_and_water',
    waterfallEnabled: false,
    marblesEnabled: false,
    sisyphusEnabled: false,
    cutawayEnabled: false,
    ledAccent: false,
    cameraPos: [2.65, 1.60, 3.10],
    keyLightPos: [3.5, 5.2, 3.8],
  },
  {
    id: 'layered_strata',
    label: 'Layered Strata Cutaway',
    description:
      'Multi-band mineral sand strata with a live cross-section slice plane revealing 3D mixing and avalanches',
    vessel: 'terrarium',
    terrain: 'none',
    material: 'layered_strata',
    waterfallEnabled: false,
    marblesEnabled: false,
    sisyphusEnabled: false,
    cutawayEnabled: true,
    ledAccent: false,
    cameraPos: [2.50, 1.45, 3.15],
    keyLightPos: [4.2, 2.6, 3.0],
  },
] as const;

export function isWorldPresetId(value: string): value is WorldPresetId {
  return WORLD_PRESETS.some((preset) => preset.id === value);
}

export function getWorldPreset(id: WorldPresetId): WorldPreset {
  const found = WORLD_PRESETS.find((preset) => preset.id === id);
  return found ?? WORLD_PRESETS[0];
}
