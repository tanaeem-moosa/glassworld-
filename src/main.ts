import './style.css';
import { GlassWorldApp, type AppStateSnapshot } from './scene/GlassWorldApp.ts';
import { isWorldPresetId, WORLD_PRESETS } from './scene/presets.ts';
import {
  INTERACTION_TOOLS,
  isInteractionToolId,
  isMaterialPresetId,
  isQualityTierId,
  MATERIAL_PRESETS,
  QUALITY_TIERS,
  type FluidRenderMode,
  type InteractionToolId,
} from './sim/materials.ts';
import {
  isTerrainId,
  isVesselId,
  TERRAINS,
  VESSELS,
} from './sim/sdfConfig.ts';

function requireEl<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) {
    throw new Error(`Missing required HUD element #${id}`);
  }
  return el as T;
}

function populateSelect<T extends { id: string; label: string }>(
  el: HTMLSelectElement,
  items: readonly T[],
): void {
  el.innerHTML = '';
  for (const item of items) {
    const opt = document.createElement('option');
    opt.value = item.id;
    opt.textContent = item.label;
    el.appendChild(opt);
  }
}

function getBrushIndicatorText(tool: InteractionToolId): string {
  switch (tool) {
    case 'orbit':
      return 'Drag to orbit · Hold Shift or select Tool to sculpt/pour';
    case 'sculpt':
      return 'Sculpt & Stir — drag inside vessel to push, carve & swirl';
    case 'pour_water':
      return 'Pour Water — hold & drag inside vessel to stream fluid';
    case 'pour_sand':
      return 'Pour Sand — hold & drag inside vessel to pour grains';
    case 'wet_spray':
      return 'Wet Mist Spray — drag across dry sand to darken & clump';
  }
}

function isEditableTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName;
  return (
    tag === 'INPUT' ||
    tag === 'SELECT' ||
    tag === 'TEXTAREA' ||
    target.isContentEditable
  );
}

async function bootstrap(): Promise<void> {
  const viewport = requireEl<HTMLElement>('viewport');
  const hud = requireEl<HTMLElement>('hud');
  const statsEl = requireEl<HTMLElement>('stats');
  const btnToggleHud = requireEl<HTMLButtonElement>('btn-toggle-hud');

  // Registry-driven selects (populated dynamically from single-source-of-truth registries)
  const presetSelect = requireEl<HTMLSelectElement>('preset-select');
  const vesselSelect = requireEl<HTMLSelectElement>('vessel-select');
  const terrainSelect = requireEl<HTMLSelectElement>('terrain-select');
  const materialSelect = requireEl<HTMLSelectElement>('material-select');
  const qualitySelect = requireEl<HTMLSelectElement>('quality-select');
  const toolSelect = requireEl<HTMLSelectElement>('tool-select');

  // Fixed-option selects
  const countSelect = requireEl<HTMLSelectElement>('count-select');
  const fluidModeSelect = requireEl<HTMLSelectElement>('fluid-mode-select');

  // Ranges & value badges
  const tiltXInput = requireEl<HTMLInputElement>('tilt-x');
  const tiltZInput = requireEl<HTMLInputElement>('tilt-z');
  const tiltXVal = requireEl<HTMLElement>('tilt-x-val');
  const tiltZVal = requireEl<HTMLElement>('tilt-z-val');
  const cutawaySlider = requireEl<HTMLInputElement>('cutaway-slider');
  const cutawayVal = requireEl<HTMLElement>('cutaway-val');

  // Checkboxes
  const cutawayToggle = requireEl<HTMLInputElement>('cutaway-toggle');
  const ledToggle = requireEl<HTMLInputElement>('led-toggle');
  const waterfallToggle = requireEl<HTMLInputElement>('waterfall-toggle');
  const marblesToggle = requireEl<HTMLInputElement>('marbles-toggle');
  const sisyphusToggle = requireEl<HTMLInputElement>('sisyphus-toggle');

  // Action buttons
  const btnFlip = requireEl<HTMLButtonElement>('btn-flip');
  const btnPause = requireEl<HTMLButtonElement>('btn-pause');
  const btnReset = requireEl<HTMLButtonElement>('btn-reset');
  const btnDropMarble = requireEl<HTMLButtonElement>('btn-drop-marble');

  // Indicator, transition veil & error overlay
  const brushIndicator = requireEl<HTMLElement>('brush-indicator');
  const transitionVeil = document.getElementById('transition-veil');
  const errorOverlay = requireEl<HTMLElement>('error-overlay');
  const errorMessage = requireEl<HTMLElement>('error-message');

  let veilTimer: number | null = null;
  const flashTransitionVeil = (durationMs = 240): void => {
    if (!transitionVeil) return;
    transitionVeil.classList.add('active');
    if (veilTimer !== null) window.clearTimeout(veilTimer);
    veilTimer = window.setTimeout(() => {
      transitionVeil.classList.remove('active');
      veilTimer = null;
    }, durationMs);
  };

  // Populate all 6 registry-driven <select> elements
  populateSelect(presetSelect, WORLD_PRESETS);
  populateSelect(vesselSelect, VESSELS);
  populateSelect(terrainSelect, TERRAINS);
  populateSelect(materialSelect, MATERIAL_PRESETS);
  populateSelect(qualitySelect, QUALITY_TIERS);
  populateSelect(toolSelect, INTERACTION_TOOLS);

  // Start HUD collapsed on compact/mobile viewports so the 3D vessel stays unobstructed
  if (window.innerWidth <= 640) {
    hud.classList.add('collapsed');
    btnToggleHud.setAttribute('aria-expanded', 'false');
    btnToggleHud.setAttribute('aria-label', 'Expand controls');
  }

  // Collapsible HUD toggle works even if WebGPU init is still running
  btnToggleHud.addEventListener('click', () => {
    const collapsed = hud.classList.toggle('collapsed');
    btnToggleHud.setAttribute('aria-expanded', collapsed ? 'false' : 'true');
    btnToggleHud.setAttribute(
      'aria-label',
      collapsed ? 'Expand controls' : 'Collapse controls',
    );
  });

  const syncHudFromState = (state: AppStateSnapshot): void => {
    presetSelect.value = state.preset;
    vesselSelect.value = state.vessel;
    terrainSelect.value = state.terrain;
    materialSelect.value = state.material;
    qualitySelect.value = state.quality;
    countSelect.value = String(state.particleCount);
    toolSelect.value = state.tool;
    fluidModeSelect.value = state.fluidMode;

    tiltXInput.value = String(state.tiltXDeg);
    tiltZInput.value = String(state.tiltZDeg);
    tiltXVal.textContent = `${state.tiltXDeg}°`;
    tiltZVal.textContent = `${state.tiltZDeg}°`;

    cutawayToggle.checked = state.cutawayEnabled;
    cutawaySlider.value = state.cutawayZ.toFixed(2);
    cutawayVal.textContent = state.cutawayZ.toFixed(2);

    ledToggle.checked = state.ledAccent;
    waterfallToggle.checked = state.waterfallEnabled;
    marblesToggle.checked = state.marblesEnabled;
    sisyphusToggle.checked = state.sisyphusEnabled;

    btnPause.textContent = state.paused ? 'Resume' : 'Pause';
    brushIndicator.textContent = getBrushIndicatorText(state.tool);
  };

  try {
    const app = await GlassWorldApp.create(viewport, {
      onStats: ({ fps, particles, displayedSandGrains, gridRes, fluidMode }) => {
        const modeLabel = fluidMode === 'ssfr' ? 'SSFR' : 'Droplets';
        const simK = Math.round(particles / 1000);
        const dispK = Math.round(displayedSandGrains / 1000);
        statsEl.textContent = `${fps} fps · ${simK}k→${dispK}k · ${gridRes}³ · ${modeLabel}`;
      },
      onStateChange: (state) => {
        syncHudFromState(state);
      },
    });

    syncHudFromState(app.getState());

    // World section
    presetSelect.addEventListener('change', () => {
      if (isWorldPresetId(presetSelect.value)) {
        flashTransitionVeil(240);
        app.applyWorldPreset(presetSelect.value);
      }
    });

    vesselSelect.addEventListener('change', () => {
      if (isVesselId(vesselSelect.value)) {
        app.setVessel(vesselSelect.value);
      }
    });

    terrainSelect.addEventListener('change', () => {
      if (isTerrainId(terrainSelect.value)) {
        app.setTerrain(terrainSelect.value);
      }
    });

    materialSelect.addEventListener('change', () => {
      if (isMaterialPresetId(materialSelect.value)) {
        app.setMaterial(materialSelect.value);
      }
    });

    // Simulation section
    qualitySelect.addEventListener('change', () => {
      if (isQualityTierId(qualitySelect.value)) {
        app.setQualityTier(qualitySelect.value);
      }
    });

    countSelect.addEventListener('change', () => {
      const count = Number.parseInt(countSelect.value, 10);
      if (Number.isFinite(count) && count > 0) {
        app.setParticleCount(count);
      }
    });

    toolSelect.addEventListener('change', () => {
      if (isInteractionToolId(toolSelect.value)) {
        app.setInteractionTool(toolSelect.value);
        brushIndicator.textContent = getBrushIndicatorText(toolSelect.value);
      }
    });

    const syncTilt = (): void => {
      const degX = Number.parseFloat(tiltXInput.value);
      const degZ = Number.parseFloat(tiltZInput.value);
      tiltXVal.textContent = `${degX}°`;
      tiltZVal.textContent = `${degZ}°`;
      app.setVesselTilt((degX * Math.PI) / 180, (degZ * Math.PI) / 180);
    };
    tiltXInput.addEventListener('input', syncTilt);
    tiltZInput.addEventListener('input', syncTilt);

    btnFlip.addEventListener('click', () => {
      app.flipVessel();
    });

    const togglePause = (): void => {
      const nextPaused = !app.getState().paused;
      app.setPaused(nextPaused);
      btnPause.textContent = nextPaused ? 'Resume' : 'Pause';
    };
    btnPause.addEventListener('click', togglePause);

    btnReset.addEventListener('click', () => {
      app.reset();
    });

    // Visuals section
    fluidModeSelect.addEventListener('change', () => {
      const val = fluidModeSelect.value;
      if (val === 'ssfr' || val === 'droplets') {
        app.setFluidMode(val as FluidRenderMode);
      }
    });

    const syncCutaway = (): void => {
      const enabled = cutawayToggle.checked;
      const z = Number.parseFloat(cutawaySlider.value);
      cutawayVal.textContent = z.toFixed(2);
      app.setCutaway(enabled, z);
    };
    cutawayToggle.addEventListener('change', syncCutaway);
    cutawaySlider.addEventListener('input', syncCutaway);

    ledToggle.addEventListener('change', () => {
      app.setLedAccent(ledToggle.checked);
    });

    // Physics features section
    waterfallToggle.addEventListener('change', () => {
      app.setWaterfallEnabled(waterfallToggle.checked);
    });

    marblesToggle.addEventListener('change', () => {
      app.setMarblesEnabled(marblesToggle.checked);
    });

    sisyphusToggle.addEventListener('change', () => {
      app.setSisyphusEnabled(sisyphusToggle.checked);
    });

    btnDropMarble.addEventListener('click', () => {
      app.dropMarble();
    });

    // Keyboard shortcuts (ignored when focused inside inputs/selects)
    window.addEventListener('keydown', (event) => {
      if (event.metaKey || event.ctrlKey || event.altKey) return;
      if (isEditableTarget(event.target)) return;

      if (event.code === 'Space') {
        event.preventDefault();
        togglePause();
        return;
      }

      const key = event.key.toLowerCase();
      if (key === 'f') {
        app.flipVessel();
      } else if (key === 'r') {
        app.reset();
      } else if (key === 'm') {
        app.dropMarble();
      }
    });

    window.addEventListener('beforeunload', () => {
      app.dispose();
    });
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    errorMessage.textContent = msg;
    errorOverlay.classList.remove('hidden');
    statsEl.textContent = 'Unavailable';
  }
}

void bootstrap();
