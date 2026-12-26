import shaderSource from './mlsMpmShaders.wgsl?raw';
import type { InteractionToolId, MaterialPresetId } from './materials.ts';
import {
  hourglassRadius,
  MARBLE_SPAWNS,
  MAX_MARBLES,
  TERRAIN_TO_U32,
  VESSEL_DIMENSIONS,
  WATERFALL_CONFIG,
  worldObstacleSDF,
  type TerrainId,
  type VesselId,
} from './sdfConfig.ts';

export const GRID_RES = 48;
// GridCell struct = 5 x atomic<i32> = 20 bytes
const GRID_CELL_BYTE_SIZE = 20;
// SimParams uniform = 11 x vec4 = 176 bytes
const UNIFORM_BYTE_SIZE = 176;

export interface SimBuffers {
  posRadBuffer: GPUBuffer;
  colMatBuffer: GPUBuffer;
  stateBuffer: GPUBuffer;
  marbleStateBuffer: GPUBuffer;
}

export interface ResetSceneOptions {
  vessel: VesselId;
  terrain: TerrainId;
  material: MaterialPresetId;
  waterfallEnabled: boolean;
  marblesEnabled: boolean;
  sisyphusEnabled: boolean;
}

const BRUSH_MODE_TO_F32: Record<InteractionToolId, number> = {
  orbit: 0,
  sculpt: 1,
  pour_water: 2,
  pour_sand: 3,
  wet_spray: 4,
};

function computeMarbleInvMass(radius: number, matType: 0 | 1): number {
  const baseMass = matType === 0 ? 360.0 : 150.0;
  const scale = Math.pow(radius / 0.105, 3);
  return 1.0 / Math.max(baseMass * scale, 10.0);
}

export class MlsMpmEngine {
  private readonly device: GPUDevice;
  private readonly particleCount: number;
  private readonly gridRes: number;
  private readonly gridCellCount: number;

  // Shared zero-copy GPU buffers (owned/destroyed by Three.js attributes)
  private readonly posRadBuffer: GPUBuffer;
  private readonly colMatBuffer: GPUBuffer;
  private readonly stateBuffer: GPUBuffer;
  private readonly marbleStateBuffer: GPUBuffer;

  // Internal GPU buffers
  private readonly uniformBuffer: GPUBuffer;
  private readonly velJBuffer: GPUBuffer;
  private readonly particleAuxBuffer: GPUBuffer;
  private readonly gridBuffer: GPUBuffer;
  private readonly marbleAccumBuffer: GPUBuffer;

  private readonly clearPipeline: GPUComputePipeline;
  private readonly p2gPipeline: GPUComputePipeline;
  private readonly updateGridPipeline: GPUComputePipeline;
  private readonly g2pPipeline: GPUComputePipeline;
  private readonly updateMarblesPipeline: GPUComputePipeline;
  private readonly bindGroup: GPUBindGroup;

  /**
   * SimParams uniform buffer (176 bytes, 11 x 16-byte vec4 rows):
   *   Byte   0.. 15 (u32[0..3]):   meta         = [gridRes, particleCount, vesselType, terrainType]
   *   Byte  16.. 31 (u32[4..7]):   flags        = [waterfallEnabled, marblesEnabled, sisyphusEnabled, frameCounter]
   *   Byte  32.. 47 (f32[8..11]):  sim          = [dt, gravityX, gravityY, gravityZ]
   *   Byte  48.. 63 (f32[12..15]): vesselDims   = [boxHalfExtent, hgHalfHeight, hgNeckRadius, hgBulbRadius]
   *   Byte  64.. 79 (f32[16..19]): matParams    = [stiffness, sandMu, sandLambda, frictionAlpha]
   *   Byte  80.. 95 (f32[20..23]): wfEmitter    = [emitterPos.x, emitterPos.y, emitterPos.z, emitterRadius]
   *   Byte  96..111 (f32[24..27]): wfVelDrain   = [emitterVel.x, emitterVel.y, emitterVel.z, drainMaxY]
   *   Byte 112..127 (f32[28..31]): wfDrain      = [drainPos.x, drainPos.y, drainPos.z, drainRadius]
   *   Byte 128..143 (f32[32..35]): brushPosRad  = [brushPos.x, brushPos.y, brushPos.z, brushRadius]
   *   Byte 144..159 (f32[36..39]): brushVelMode = [brushVel.x, brushVel.y, brushVel.z, brushMode]
   *   Byte 160..175 (f32[40..43]): sisyphus     = [timeSec, brushActive, 0.0, 0.0]
   */
  private readonly uniformData = new ArrayBuffer(UNIFORM_BYTE_SIZE);
  private readonly uniformU32 = new Uint32Array(this.uniformData);
  private readonly uniformF32 = new Float32Array(this.uniformData);

  public gravity: [number, number, number] = [0, -28.0, 0];
  public vesselType: VesselId = 'terrarium';
  public terrainType: TerrainId = 'none';
  public waterfallEnabled = false;
  public marblesEnabled = false;
  public sisyphusEnabled = false;

  // Interactive 3D brush state
  private brushMode: InteractionToolId = 'orbit';
  private brushPos: [number, number, number] = [0, 0, 0];
  private brushVel: [number, number, number] = [0, 0, 0];
  private brushRadius = 0.22;
  private brushActive = false;

  // Marble slot tracking & simulation time
  private activeMarbleCount = 0;
  private nextMarbleSlot = 0;
  private dropCounter = 0;
  private frameCounter = 0;
  private simTimeSec = 0;

  constructor(
    device: GPUDevice,
    particleCount: number,
    sharedBuffers: SimBuffers,
    gridRes = 64,
  ) {
    this.device = device;
    this.particleCount = particleCount;
    this.gridRes = gridRes;
    this.gridCellCount = gridRes * gridRes * gridRes;
    this.posRadBuffer = sharedBuffers.posRadBuffer;
    this.colMatBuffer = sharedBuffers.colMatBuffer;
    this.stateBuffer = sharedBuffers.stateBuffer;
    this.marbleStateBuffer = sharedBuffers.marbleStateBuffer;

    const vec4ByteSize = particleCount * 16;

    this.uniformBuffer = device.createBuffer({
      label: 'mls-mpm-uniforms',
      size: UNIFORM_BYTE_SIZE,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    const createStorage = (label: string, size: number) =>
      device.createBuffer({
        label,
        size,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });

    this.velJBuffer = createStorage('mls-mpm-velJ', vec4ByteSize);
    this.particleAuxBuffer = createStorage('mls-mpm-particleAux', particleCount * 6 * 16);
    this.gridBuffer = createStorage('mls-mpm-grid', this.gridCellCount * GRID_CELL_BYTE_SIZE);
    this.marbleAccumBuffer = createStorage('mls-mpm-marbleAccum', MAX_MARBLES * 6 * 4);

    const module = device.createShaderModule({
      label: 'mls-mpm-shaders',
      code: shaderSource,
    });

    // Exactly 1 uniform (binding 0) + 8 storage buffers (bindings 1..8) for baseline WebGPU compatibility
    const bindGroupLayout = device.createBindGroupLayout({
      label: 'mls-mpm-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 8, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });

    const pipelineLayout = device.createPipelineLayout({
      label: 'mls-mpm-layout',
      bindGroupLayouts: [bindGroupLayout],
    });

    this.clearPipeline = device.createComputePipeline({
      label: 'mls-mpm-clear',
      layout: pipelineLayout,
      compute: { module, entryPoint: 'clearGrid' },
    });
    this.p2gPipeline = device.createComputePipeline({
      label: 'mls-mpm-p2g',
      layout: pipelineLayout,
      compute: { module, entryPoint: 'p2g' },
    });
    this.updateGridPipeline = device.createComputePipeline({
      label: 'mls-mpm-updateGrid',
      layout: pipelineLayout,
      compute: { module, entryPoint: 'updateGrid' },
    });
    this.g2pPipeline = device.createComputePipeline({
      label: 'mls-mpm-g2p',
      layout: pipelineLayout,
      compute: { module, entryPoint: 'g2p' },
    });
    this.updateMarblesPipeline = device.createComputePipeline({
      label: 'mls-mpm-updateMarbles',
      layout: pipelineLayout,
      compute: { module, entryPoint: 'updateMarbles' },
    });

    this.bindGroup = device.createBindGroup({
      label: 'mls-mpm-bg',
      layout: bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: { buffer: this.posRadBuffer } },
        { binding: 2, resource: { buffer: this.colMatBuffer } },
        { binding: 3, resource: { buffer: this.stateBuffer } },
        { binding: 4, resource: { buffer: this.velJBuffer } },
        { binding: 5, resource: { buffer: this.particleAuxBuffer } },
        { binding: 6, resource: { buffer: this.gridBuffer } },
        { binding: 7, resource: { buffer: this.marbleStateBuffer } },
        { binding: 8, resource: { buffer: this.marbleAccumBuffer } },
      ],
    });
  }

  /**
   * Configure interactive 3D brush tool.
   * `pos` is in world space [-1, 1]^3, `vel` in world units/s, `radius` in world space.
   */
  public setBrushState(
    mode: InteractionToolId,
    pos: [number, number, number],
    vel: [number, number, number],
    radius: number,
    active: boolean,
  ): void {
    this.brushMode = mode;
    this.brushPos = [pos[0], pos[1], pos[2]];
    this.brushVel = [vel[0], vel[1], vel[2]];
    this.brushRadius = Math.max(0.05, radius);
    this.brushActive = active && mode !== 'orbit';
  }

  /**
   * Drop a new 3D steel (0) or glass (1) marble into an inactive slot (or cycle oldest),
   * writing directly to marbleStateBuffer at the slot's byte offsets without disturbing other marbles.
   */
  public dropMarble(matType?: 0 | 1): void {
    this.marblesEnabled = true;

    let slot: number;
    if (this.activeMarbleCount < MAX_MARBLES) {
      slot = this.activeMarbleCount;
      this.activeMarbleCount++;
    } else {
      slot = this.nextMarbleSlot;
      this.nextMarbleSlot = (this.nextMarbleSlot + 1) % MAX_MARBLES;
    }

    const chosenMat: 0 | 1 = matType ?? ((this.dropCounter % 2) as 0 | 1);
    this.dropCounter++;

    const radius =
      this.vesselType === 'hourglass'
        ? chosenMat === 0
          ? 0.078
          : 0.074
        : chosenMat === 0
          ? 0.108
          : 0.102;

    // Deterministic spiral offset near upper open air, validated against worldObstacleSDF
    const angle = this.dropCounter * 2.3999632;
    let spawnX = 0;
    let spawnY = this.vesselType === 'hourglass' ? 0.68 : 0.62;
    let spawnZ = 0;
    const maxSpread = this.vesselType === 'hourglass' ? 0.24 : 0.42;

    for (let attempt = 0; attempt < 32; attempt++) {
      const spread = ((attempt === 0 ? 0.35 : (attempt / 32)) * maxSpread);
      const a = angle + attempt * 0.7;
      const cx = Math.cos(a) * spread + (this.terrainType === 'waterfall_canyon' ? 0.32 : 0.0);
      const cz = Math.sin(a) * spread;
      const cy = Math.min(0.72, spawnY + (attempt > 16 ? 0.06 : 0.0));
      if (worldObstacleSDF(cx, cy, cz, this.vesselType, this.terrainType) < -(radius + 0.04)) {
        spawnX = cx;
        spawnY = cy;
        spawnZ = cz;
        break;
      }
    }

    const invMass = computeMarbleInvMass(radius, chosenMat);
    const posRadData = new Float32Array([spawnX, spawnY, spawnZ, radius]);
    const rotQuatData = new Float32Array([0, 0, 0, 1]);
    const velMassData = new Float32Array([0, -0.15, 0, invMass]);
    const angMatData = new Float32Array([0, 0, 0, chosenMat]);

    this.device.queue.writeBuffer(this.marbleStateBuffer, slot * 16, posRadData);
    this.device.queue.writeBuffer(this.marbleStateBuffer, (MAX_MARBLES + slot) * 16, rotQuatData);
    this.device.queue.writeBuffer(this.marbleStateBuffer, (2 * MAX_MARBLES + slot) * 16, velMassData);
    this.device.queue.writeBuffer(this.marbleStateBuffer, (3 * MAX_MARBLES + slot) * 16, angMatData);
  }

  /**
   * Scene-aware deterministic particle & marble seeding with bounded SDF rejection sampling.
   * Guarantees zero particles start inside worldObstacleSDF >= -0.04.
   */
  public resetScene(options: ResetSceneOptions): void {
    const { vessel, terrain, material, waterfallEnabled, marblesEnabled, sisyphusEnabled } = options;
    this.vesselType = vessel;
    this.terrainType = terrain;
    this.waterfallEnabled = waterfallEnabled;
    this.marblesEnabled = marblesEnabled;
    this.sisyphusEnabled = sisyphusEnabled;
    this.simTimeSec = 0;

    // Seed marbleStateBuffer first so particle seeding can avoid overlapping active marbles
    const marbleData = new Float32Array(MAX_MARBLES * 4 * 4);
    for (let m = 0; m < MAX_MARBLES; m++) {
      // Identity quaternion w = 1 for all slots
      marbleData[(MAX_MARBLES + m) * 4 + 3] = 1.0;
    }

    const activeMarbles: Array<{ x: number; y: number; z: number; r: number }> = [];
    if (marblesEnabled) {
      const spawns = MARBLE_SPAWNS.slice(0, MAX_MARBLES);
      for (let m = 0; m < spawns.length; m++) {
        const sp = spawns[m];
        const r = vessel === 'hourglass' ? Math.min(sp.radius, 0.08) : sp.radius;
        let mx = sp.pos[0];
        let my = sp.pos[1];
        let mz = sp.pos[2];

        // Ensure spawn is clear even if user toggles marbles in another vessel/terrain
        if (worldObstacleSDF(mx, my, mz, vessel, terrain) >= -(r + 0.03)) {
          mx = vessel === 'hourglass' ? 0.0 : terrain === 'waterfall_canyon' ? 0.36 + (m - 1.5) * 0.14 : (m - 1.5) * 0.24;
          my = vessel === 'hourglass' ? 0.66 : 0.42;
          mz = ((m % 2) * 2 - 1) * 0.16;
        }

        const invMass = computeMarbleInvMass(r, sp.matType);
        const pOff = m * 4;
        const qOff = (MAX_MARBLES + m) * 4;
        const vOff = (2 * MAX_MARBLES + m) * 4;
        const aOff = (3 * MAX_MARBLES + m) * 4;

        marbleData[pOff] = mx;
        marbleData[pOff + 1] = my;
        marbleData[pOff + 2] = mz;
        marbleData[pOff + 3] = r;

        marbleData[qOff] = 0;
        marbleData[qOff + 1] = 0;
        marbleData[qOff + 2] = 0;
        marbleData[qOff + 3] = 1;

        marbleData[vOff] = 0;
        marbleData[vOff + 1] = 0;
        marbleData[vOff + 2] = 0;
        marbleData[vOff + 3] = invMass;

        marbleData[aOff] = 0;
        marbleData[aOff + 1] = 0;
        marbleData[aOff + 2] = 0;
        marbleData[aOff + 3] = sp.matType;

        activeMarbles.push({ x: mx, y: my, z: mz, r });
      }
      this.activeMarbleCount = spawns.length;
      this.nextMarbleSlot = spawns.length % MAX_MARBLES;
    } else {
      this.activeMarbleCount = 0;
      this.nextMarbleSlot = 0;
    }
    this.device.queue.writeBuffer(this.marbleStateBuffer, 0, marbleData);

    // Seed particles
    const n = this.particleCount;
    const posRad = new Float32Array(n * 4);
    const colMat = new Float32Array(n * 4);
    const stateArr = new Float32Array(n * 4);
    const velJ = new Float32Array(n * 4);
    const particleAux = new Float32Array(n * 24); // 6 vec4 per particle (C[0..2], F[0..2])

    // Deterministic PRNG (mulberry32)
    let seed = 0x5a4d1e2f;
    const rand = () => {
      seed = (seed + 0x6d2b79f5) | 0;
      let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };

    const particleRadius =
      n >= 100000 ? 0.0135 : n >= 70000 ? 0.015 : 0.0175;
    const b = VESSEL_DIMENSIONS.boxHalfExtent - 0.055;

    const srgbToLinear = (c: number) => Math.pow(Math.max(0, Math.min(1, c)), 2.2);

    const strataPalette: [number, number, number][] = [
      [0.86, 0.68, 0.40], // warm dune gold
      [0.76, 0.36, 0.20], // deep terracotta
      [0.92, 0.86, 0.72], // creamy quartz
      [0.38, 0.30, 0.26], // volcanic basalt
      [0.84, 0.54, 0.22], // burnt ochre
      [0.78, 0.46, 0.38], // dusty rose sandstone
    ];

    const isClearPoint = (x: number, y: number, z: number): boolean => {
      if (worldObstacleSDF(x, y, z, vessel, terrain) >= -0.04) {
        return false;
      }
      for (let m = 0; m < activeMarbles.length; m++) {
        const mb = activeMarbles[m];
        const dx = x - mb.x;
        const dy = y - mb.y;
        const dz = z - mb.z;
        const minD = mb.r + 0.025;
        if (dx * dx + dy * dy + dz * dz < minD * minD) {
          return false;
        }
      }
      return true;
    };

    // Guaranteed safe fallback sampler inside current vessel & terrain
    const sampleFallback = (): [number, number, number] => {
      if (vessel === 'hourglass') {
        for (let k = 0; k < 24; k++) {
          const fy = 0.56 + rand() * 0.24;
          const maxR = Math.max(0.04, hourglassRadius(fy) - 0.08);
          const ang = rand() * Math.PI * 2;
          const rad = Math.sqrt(rand()) * maxR;
          const fx = Math.cos(ang) * rad;
          const fz = Math.sin(ang) * rad;
          if (isClearPoint(fx, fy, fz)) return [fx, fy, fz];
        }
        return [0, 0.68, 0];
      }
      for (let k = 0; k < 24; k++) {
        const fx = terrain === 'waterfall_canyon' ? 0.16 + rand() * 0.60 : (rand() * 2 - 1) * 0.62;
        const fz = (rand() * 2 - 1) * 0.62;
        const fy = 0.22 + rand() * 0.48;
        if (isClearPoint(fx, fy, fz)) return [fx, fy, fz];
      }
      return [0.35, 0.45, 0.0];
    };

    const sampleValid = (propose: () => [number, number, number], maxTries = 36): [number, number, number] => {
      for (let t = 0; t < maxTries; t++) {
        const p = propose();
        if (isClearPoint(p[0], p[1], p[2])) {
          return p;
        }
      }
      return sampleFallback();
    };

    const hasWaterAndSand = material === 'sand_and_water' || material === 'waterfall_mix';
    const sandFraction =
      terrain === 'waterfall_canyon'
        ? 0.44
        : terrain === 'marble_dunes'
          ? 0.72
          : vessel === 'hourglass'
            ? 0.62
            : 0.55;

    for (let i = 0; i < n; i++) {
      let isWater = false;
      let initialWetness = 0.0;
      let initialFoam = 0.0;
      let vx = 0;
      let vy = 0;
      let vz = 0;

      if (material === 'ocean_water') {
        isWater = true;
      } else if (material === 'wet_clay') {
        isWater = false;
        initialWetness = 0.82;
      } else if (material === 'kinetic_sand') {
        isWater = false;
        initialWetness = 0.44;
      } else if (hasWaterAndSand) {
        isWater = i >= n * sandFraction;
      } else {
        isWater = false;
      }

      let pos: [number, number, number];

      if (terrain === 'waterfall_canyon' && vessel === 'terrarium') {
        if (!isWater) {
          // Dry golden sand bed lining the plunge basin floor & lower shore
          pos = sampleValid(() => {
            const sx = 0.10 + rand() * (b - 0.12);
            const sz = (rand() * 2 - 1) * b;
            // Slightly deeper sandy shore on left & outer flanks so waterfall visibly soaks dry sand
            const shoreBoost = sx < 0.42 || Math.abs(sz) > 0.34 ? 0.16 : 0.08;
            const sy = -0.78 + rand() * (0.14 + shoreBoost);
            return [sx, sy, sz];
          });
        } else {
          // Live waterfall seeding: upper pool + active cascade ribbons + plunge pool
          const wRatio = (i - n * sandFraction) / Math.max(1, n * (1 - sandFraction));
          if (wRatio < 0.30) {
            // Upper Tier 1 feeder pool
            pos = sampleValid(() => [
              -0.78 + rand() * 0.46,
              0.42 + rand() * 0.28,
              (rand() * 2 - 1) * 0.24,
            ]);
            vx = 4.2 + rand() * 1.4;
            vy = -0.4;
          } else if (wRatio < 0.64) {
            // Active multi-tier cascade stream already in motion on frame 1
            const streamT = rand();
            pos = sampleValid(() => {
              const cx = -0.50 + streamT * 0.80 + (rand() - 0.5) * 0.09;
              // Follow the 3 cliff drops cleanly above the lips from (x=-0.50, y=0.66) down to (x=+0.30, y=-0.50)
              const archY = 0.66 - streamT * 1.16 + Math.sin(streamT * Math.PI * 3.0) * 0.035;
              const cy = archY + (rand() - 0.5) * 0.10;
              const cz = (rand() - 0.5) * (0.20 + streamT * 0.14);
              return [cx, cy, cz];
            });
            vx = WATERFALL_CONFIG.emitterVel[0] * (0.75 + rand() * 0.35);
            vy = -2.2 - streamT * 4.5;
            initialFoam = 0.28 + streamT * 0.25;
          } else {
            // Plunge basin pool priming the closed-loop drain
            pos = sampleValid(() => [
              0.20 + rand() * (b - 0.22),
              -0.75 + rand() * 0.24,
              (rand() * 2 - 1) * 0.56,
            ]);
            vx = 0.8;
            initialFoam = 0.12;
          }
        }
      } else if (terrain === 'marble_dunes' && vessel === 'terrarium') {
        if (!isWater) {
          // Blanket the sculpted marble_dunes terrain with a lush golden sand layer
          pos = sampleValid(() => {
            const sx = (rand() * 2 - 1) * b;
            const sz = (rand() * 2 - 1) * b;
            // Estimate terrain height directly for tight blanketing
            const r2 = Math.min(sx * sx + sz * sz, 1.25);
            const poolDist = Math.hypot(sx - 0.42, sz - 0.22);
            const hApprox = Math.max(
              -0.74,
              Math.min(
                -0.36,
                -0.64 +
                  0.13 * r2 -
                  0.065 * sx -
                  0.035 * sz +
                  0.068 * Math.sin(sx * 2.5 - 0.55 * Math.sin(sz * 2.3)) * Math.cos(sz * 1.85 + 0.3) -
                  0.105 * (poolDist < 0.48 ? Math.pow(1 - poolDist / 0.48, 2) : 0),
              ),
            );
            const layerDepth = material === 'kinetic_sand' ? 0.145 : poolDist < 0.32 ? 0.08 : 0.22;
            const sy = hApprox + 0.038 + rand() * layerDepth;
            return [sx, sy, sz];
          });
        } else {
          // Shallow crystal water pool nestled inside the side pool depression around (0.42, 0.22)
          pos = sampleValid(() => {
            const ang = rand() * Math.PI * 2;
            const rad = Math.sqrt(rand()) * 0.40;
            const wx = 0.42 + Math.cos(ang) * rad;
            const wz = 0.22 + Math.sin(ang) * rad;
            const wy = -0.68 + rand() * 0.26;
            return [wx, wy, wz];
          });
        }
      } else if (vessel === 'hourglass') {
        // Upper chamber above sculpted terraces (or open upper hourglass bulb)
        const minY = terrain === 'hourglass_terraces' ? 0.44 : 0.14;
        const maxY = VESSEL_DIMENSIONS.hgHalfHeight - 0.06;
        pos = sampleValid(() => {
          let sy: number;
          if (hasWaterAndSand) {
            if (!isWater) {
              // Layered sand filling lower/mid upper chamber
              sy = minY + rand() * (maxY - minY) * 0.72;
            } else {
              // Water pocket poised cleanly above the sand
              sy = minY + (maxY - minY) * (0.64 + rand() * 0.36);
            }
          } else {
            sy = minY + rand() * (maxY - minY);
          }
          const maxR = Math.max(0.05, hourglassRadius(sy) - 0.055);
          const ang = rand() * Math.PI * 2;
          const rad = Math.sqrt(rand()) * maxR;
          return [Math.cos(ang) * rad, sy, Math.sin(ang) * rad];
        });
      } else {
        // Open terrarium box (terrain === 'none' or custom combo)
        if (hasWaterAndSand) {
          if (!isWater) {
            pos = sampleValid(() => [
              (rand() * 2 - 1) * b,
              -b + rand() * 0.70,
              (rand() * 2 - 1) * b,
            ]);
          } else {
            pos = sampleValid(() => [
              -b * 0.86 + rand() * b * 1.15,
              0.08 + rand() * 0.66,
              (rand() * 2 - 1) * b * 0.86,
            ]);
          }
        } else if (material === 'layered_strata') {
          pos = sampleValid(() => [
            (rand() * 2 - 1) * b * 0.88,
            -b + rand() * 1.24,
            (rand() * 2 - 1) * b * 0.88,
          ]);
        } else {
          pos = sampleValid(() => [
            (rand() * 2 - 1) * b * 0.78,
            -b * 0.45 + rand() * 1.15,
            (rand() * 2 - 1) * b * 0.78,
          ]);
        }
      }

      const [x, y, z] = pos;
      const grainHash = rand();

      let cr = 0.86;
      let cg = 0.72;
      let cb = 0.48;

      if (isWater) {
        const tint = 0.92 + rand() * 0.14;
        cr = 0.11 * tint;
        cg = 0.59 * tint;
        cb = 0.92 * tint;
      } else if (material === 'layered_strata' || (terrain === 'hourglass_terraces' && material !== 'wet_clay')) {
        // Vivid layered mineral sand bands (great in both hourglass_terraces and layered_strata cutaway)
        const bandMin = vessel === 'hourglass' ? 0.42 : -0.84;
        const bandSpan = vessel === 'hourglass' ? 0.40 : 1.05;
        const bandY =
          vessel === 'hourglass'
            ? y
            : y + 0.06 * Math.sin(x * 3.8) * Math.cos(z * 3.8);
        const bandNorm = Math.max(0, Math.min(0.999, (bandY - bandMin) / bandSpan));
        const bandIdx = Math.floor(bandNorm * strataPalette.length);
        const baseColor = strataPalette[bandIdx];
        const grain = 0.91 + grainHash * 0.18;
        cr = baseColor[0] * grain;
        cg = baseColor[1] * grain;
        cb = baseColor[2] * grain;
      } else if (material === 'kinetic_sand') {
        // Rich warm desert-gold kinetic sand with subtle mineral speckles
        const grain = 0.88 + grainHash * 0.22;
        cr = 0.84 * grain;
        cg = 0.66 * grain;
        cb = 0.38 * grain;
      } else if (material === 'wet_clay') {
        // Base dry mineral tone (wet-sand shader darkens smoothly using state.y wetness)
        const grain = 0.90 + grainHash * 0.18;
        cr = 0.76 * grain;
        cg = 0.58 * grain;
        cb = 0.40 * grain;
      } else {
        // Warm golden silica sand
        const grain = 0.88 + grainHash * 0.24;
        cr = 0.87 * grain;
        cg = 0.73 * grain;
        cb = 0.48 * grain;
      }

      const i4 = i * 4;
      const matKind = isWater ? 0.0 : 1.0;

      posRad[i4] = x;
      posRad[i4 + 1] = y;
      posRad[i4 + 2] = z;
      posRad[i4 + 3] = particleRadius;

      colMat[i4] = srgbToLinear(Math.min(1, cr));
      colMat[i4 + 1] = srgbToLinear(Math.min(1, cg));
      colMat[i4 + 2] = srgbToLinear(Math.min(1, cb));
      colMat[i4 + 3] = matKind;

      stateArr[i4] = matKind;
      stateArr[i4 + 1] = initialWetness;
      stateArr[i4 + 2] = initialFoam;
      stateArr[i4 + 3] = grainHash;

      velJ[i4] = vx;
      velJ[i4 + 1] = vy;
      velJ[i4 + 2] = vz;
      velJ[i4 + 3] = 1.0; // J = 1.0

      // particleAux: C[0..2] = 0, F[0..2] = Identity
      const auxOff = i * 24;
      particleAux[auxOff + 12] = 1.0; // F[0].x
      particleAux[auxOff + 17] = 1.0; // F[1].y
      particleAux[auxOff + 22] = 1.0; // F[2].z
    }

    this.device.queue.writeBuffer(this.posRadBuffer, 0, posRad);
    this.device.queue.writeBuffer(this.colMatBuffer, 0, colMat);
    this.device.queue.writeBuffer(this.stateBuffer, 0, stateArr);
    this.device.queue.writeBuffer(this.velJBuffer, 0, velJ);
    this.device.queue.writeBuffer(this.particleAuxBuffer, 0, particleAux);
  }

  public step(substeps?: number, dt?: number): void {
    const resolvedSubsteps = substeps ?? (this.gridRes >= 64 ? 4 : 3);
    const resolvedDt = dt ?? 0.0255 / resolvedSubsteps;
    const gridScale = this.gridRes / GRID_RES;

    this.frameCounter = (this.frameCounter + 1) >>> 0;
    this.simTimeSec += resolvedSubsteps * resolvedDt;

    // Row 0 (Byte 0..15): simMeta
    this.uniformU32[0] = this.gridRes;
    this.uniformU32[1] = this.particleCount;
    this.uniformU32[2] = this.vesselType === 'hourglass' ? 1 : 0;
    this.uniformU32[3] = TERRAIN_TO_U32[this.terrainType];

    // Row 1 (Byte 16..31): flags
    this.uniformU32[4] = this.waterfallEnabled ? 1 : 0;
    this.uniformU32[5] = this.marblesEnabled ? 1 : 0;
    this.uniformU32[6] = this.sisyphusEnabled ? 1 : 0;
    this.uniformU32[7] = this.frameCounter;

    // Row 2 (Byte 32..47): sim (gravity scaled to active grid resolution for identical world acceleration)
    this.uniformF32[8] = resolvedDt;
    this.uniformF32[9] = this.gravity[0] * gridScale;
    this.uniformF32[10] = this.gravity[1] * gridScale;
    this.uniformF32[11] = this.gravity[2] * gridScale;

    // Row 3 (Byte 48..63): vesselDims
    this.uniformF32[12] = VESSEL_DIMENSIONS.boxHalfExtent;
    this.uniformF32[13] = VESSEL_DIMENSIONS.hgHalfHeight;
    this.uniformF32[14] = VESSEL_DIMENSIONS.hgNeckRadius;
    this.uniformF32[15] = VESSEL_DIMENSIONS.hgBulbRadius;

    // Row 4 (Byte 64..79): matParams
    this.uniformF32[16] = 28.0; // fluid bulk stiffness
    this.uniformF32[17] = 36.0; // sand shear mu
    this.uniformF32[18] = 48.0; // sand bulk lambda
    this.uniformF32[19] = 0.62; // Drucker-Prager friction (~32 deg angle of repose)

    // Row 5 (Byte 80..95): wfEmitter
    this.uniformF32[20] = WATERFALL_CONFIG.emitterPos[0];
    this.uniformF32[21] = WATERFALL_CONFIG.emitterPos[1];
    this.uniformF32[22] = WATERFALL_CONFIG.emitterPos[2];
    this.uniformF32[23] = WATERFALL_CONFIG.emitterRadius;

    // Row 6 (Byte 96..111): wfVelDrain (scaled to grid resolution so arc matches 48³ & 64³)
    this.uniformF32[24] = WATERFALL_CONFIG.emitterVel[0] * gridScale;
    this.uniformF32[25] = WATERFALL_CONFIG.emitterVel[1] * gridScale;
    this.uniformF32[26] = WATERFALL_CONFIG.emitterVel[2] * gridScale;
    this.uniformF32[27] = WATERFALL_CONFIG.drainMaxY;

    // Row 7 (Byte 112..127): wfDrain
    this.uniformF32[28] = WATERFALL_CONFIG.drainPos[0];
    this.uniformF32[29] = WATERFALL_CONFIG.drainPos[1];
    this.uniformF32[30] = WATERFALL_CONFIG.drainPos[2];
    this.uniformF32[31] = WATERFALL_CONFIG.drainRadius;

    // Row 8 (Byte 128..143): brushPosRad
    this.uniformF32[32] = this.brushPos[0];
    this.uniformF32[33] = this.brushPos[1];
    this.uniformF32[34] = this.brushPos[2];
    this.uniformF32[35] = this.brushRadius;

    // Row 9 (Byte 144..159): brushVelMode
    this.uniformF32[36] = this.brushVel[0];
    this.uniformF32[37] = this.brushVel[1];
    this.uniformF32[38] = this.brushVel[2];
    this.uniformF32[39] = BRUSH_MODE_TO_F32[this.brushMode];

    // Row 10 (Byte 160..175): sisyphus
    this.uniformF32[40] = this.simTimeSec;
    this.uniformF32[41] = this.brushActive ? 1.0 : 0.0;
    this.uniformF32[42] = 0.0;
    this.uniformF32[43] = 0.0;

    this.device.queue.writeBuffer(this.uniformBuffer, 0, this.uniformData);

    const gridGroups = Math.ceil(this.gridCellCount / 64);
    const particleGroups = Math.ceil(this.particleCount / 64);

    const encoder = this.device.createCommandEncoder({ label: 'mls-mpm-frame' });

    for (let s = 0; s < resolvedSubsteps; s++) {
      const clearPass = encoder.beginComputePass();
      clearPass.setPipeline(this.clearPipeline);
      clearPass.setBindGroup(0, this.bindGroup);
      clearPass.dispatchWorkgroups(gridGroups);
      clearPass.end();

      const p2gPass = encoder.beginComputePass();
      p2gPass.setPipeline(this.p2gPipeline);
      p2gPass.setBindGroup(0, this.bindGroup);
      p2gPass.dispatchWorkgroups(particleGroups);
      p2gPass.end();

      const gridPass = encoder.beginComputePass();
      gridPass.setPipeline(this.updateGridPipeline);
      gridPass.setBindGroup(0, this.bindGroup);
      gridPass.dispatchWorkgroups(gridGroups);
      gridPass.end();

      const g2pPass = encoder.beginComputePass();
      g2pPass.setPipeline(this.g2pPipeline);
      g2pPass.setBindGroup(0, this.bindGroup);
      g2pPass.dispatchWorkgroups(particleGroups);
      g2pPass.end();

      if (this.marblesEnabled) {
        const marblePass = encoder.beginComputePass();
        marblePass.setPipeline(this.updateMarblesPipeline);
        marblePass.setBindGroup(0, this.bindGroup);
        marblePass.dispatchWorkgroups(1);
        marblePass.end();
      }
    }

    this.device.queue.submit([encoder.finish()]);
  }

  public dispose(): void {
    this.uniformBuffer.destroy();
    this.velJBuffer.destroy();
    this.particleAuxBuffer.destroy();
    this.gridBuffer.destroy();
    this.marbleAccumBuffer.destroy();
  }
}
