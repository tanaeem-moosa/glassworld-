import './style.css';
import { GlassWorldApp } from './scene/GlassWorldApp.ts';
import { isMaterialPresetId, MATERIAL_PRESETS } from './sim/materials.ts';
import { isVesselId, VESSELS } from './scene/vessels.ts';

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

async function bootstrap(): Promise<void> {
  const viewport = document.getElementById('viewport') as HTMLElement;
  const statsEl = document.getElementById('stats') as HTMLElement;
  const vesselSelect = document.getElementById('vessel-select') as HTMLSelectElement;
  const materialSelect = document.getElementById('material-select') as HTMLSelectElement;
  const countSelect = document.getElementById('count-select') as HTMLSelectElement;
  const tiltXInput = document.getElementById('tilt-x') as HTMLInputElement;
  const tiltZInput = document.getElementById('tilt-z') as HTMLInputElement;
  const tiltXVal = document.getElementById('tilt-x-val') as HTMLElement;
  const tiltZVal = document.getElementById('tilt-z-val') as HTMLElement;
  const btnFlip = document.getElementById('btn-flip') as HTMLButtonElement;
  const btnPause = document.getElementById('btn-pause') as HTMLButtonElement;
  const btnReset = document.getElementById('btn-reset') as HTMLButtonElement;
  const errorOverlay = document.getElementById('error-overlay') as HTMLElement;
  const errorMessage = document.getElementById('error-message') as HTMLElement;

  populateSelect(vesselSelect, VESSELS);
  populateSelect(materialSelect, MATERIAL_PRESETS);

  try {
    const app = await GlassWorldApp.create(viewport, ({ fps, particles }) => {
      statsEl.textContent = `${fps} fps · ${(particles / 1000).toFixed(0)}k`;
    });

    let paused = false;

    vesselSelect.addEventListener('change', () => {
      if (isVesselId(vesselSelect.value)) {
        app.setVessel(vesselSelect.value);
      }
    });

    materialSelect.addEventListener('change', () => {
      if (isMaterialPresetId(materialSelect.value)) {
        app.setPreset(materialSelect.value);
      }
    });

    countSelect.addEventListener('change', () => {
      const count = Number.parseInt(countSelect.value, 10);
      if (Number.isFinite(count) && count > 0) {
        app.setParticleCount(count);
      }
    });

    const syncTilt = () => {
      const degX = Number.parseFloat(tiltXInput.value);
      const degZ = Number.parseFloat(tiltZInput.value);
      tiltXVal.textContent = `${degX}°`;
      tiltZVal.textContent = `${degZ}°`;
      app.setGravityTilt((degX * Math.PI) / 180, (degZ * Math.PI) / 180);
    };
    tiltXInput.addEventListener('input', syncTilt);
    tiltZInput.addEventListener('input', syncTilt);

    btnFlip.addEventListener('click', () => {
      app.flipGravity();
    });

    btnPause.addEventListener('click', () => {
      paused = !paused;
      app.setPaused(paused);
      btnPause.textContent = paused ? 'Resume' : 'Pause';
    });

    btnReset.addEventListener('click', () => {
      tiltXInput.value = '0';
      tiltZInput.value = '0';
      syncTilt();
      app.reset();
    });
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    errorMessage.textContent = msg;
    errorOverlay.classList.remove('hidden');
    statsEl.textContent = 'Unavailable';
  }
}

void bootstrap();
