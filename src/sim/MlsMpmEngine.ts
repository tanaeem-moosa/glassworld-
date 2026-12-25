import shaderSource from './mlsMpmShaders.wgsl?raw';
import type { MaterialPresetId } from './materials.ts';
import { hourglassRadius, VESSEL_DIMENSIONS, type VesselId } from '../scene/vessels.ts';

export const GRID_RES = 48;
const GRID_CELL_COUNT = GRID_RES * GRID_RES * GRID_RES;

export interface SimBuffers {
  posRadBuffer: GPUBuffer;
  colMatBuffer: GPUBuffer;
}

export class MlsMpmEngine {
  private readonly device: GPUDevice;
  private readonly particleCount: number;
  private readonly uniformBuffer: GPUBuffer;
  private readonly velJBuffer: GPUBuffer;
  private readonly cRowBuffers: [GPUBuffer, GPUBuffer, GPUBuffer];
  private readonly fRowBuffers: [GPUBuffer, GPUBuffer, GPUBuffer];
  private readonly gridBuffer: GPUBuffer;
  private readonly posRadBuffer: GPUBuffer;
  private readonly colMatBuffer: GPUBuffer;

  private readonly clearPipeline: GPUComputePipeline;
  private readonly p2gPipeline: GPUComputePipeline;
  private readonly updateGridPipeline: GPUComputePipeline;
  private readonly g2pPipeline: GPUComputePipeline;
  private readonly bindGroup: GPUBindGroup;

  private readonly uniformData = new ArrayBuffer(64);
  private readonly uniformU32 = new Uint32Array(this.uniformData);
  private readonly uniformF32 = new Float32Array(this.uniformData);

  public gravity: [number, number, number] = [0, -28.0, 0];
  public vesselType: VesselId = 'terrarium';

  constructor(device: GPUDevice, particleCount: number, sharedBuffers: SimBuffers) {
    this.device = device;
    this.particleCount = particleCount;
    this.posRadBuffer = sharedBuffers.posRadBuffer;
    this.colMatBuffer = sharedBuffers.colMatBuffer;

    const vec4ByteSize = particleCount * 16;

    this.uniformBuffer = device.createBuffer({
      label: 'mls-mpm-uniforms',
      size: 64,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    const createStorage = (label: string, size: number) =>
      device.createBuffer({
        label,
        size,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });

    this.velJBuffer = createStorage('mls-mpm-velJ', vec4ByteSize);
    this.cRowBuffers = [
      createStorage('mls-mpm-c0', vec4ByteSize),
      createStorage('mls-mpm-c1', vec4ByteSize),
      createStorage('mls-mpm-c2', vec4ByteSize),
    ];
    this.fRowBuffers = [
      createStorage('mls-mpm-f0', vec4ByteSize),
      createStorage('mls-mpm-f1', vec4ByteSize),
      createStorage('mls-mpm-f2', vec4ByteSize),
    ];
    this.gridBuffer = createStorage('mls-mpm-grid', GRID_CELL_COUNT * 16);

    const module = device.createShaderModule({
      label: 'mls-mpm-shaders',
      code: shaderSource,
    });

    const bindGroupLayout = device.createBindGroupLayout({
      label: 'mls-mpm-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 8, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 9, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 10, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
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

    this.bindGroup = device.createBindGroup({
      label: 'mls-mpm-bg',
      layout: bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: { buffer: this.posRadBuffer } },
        { binding: 2, resource: { buffer: this.colMatBuffer } },
        { binding: 3, resource: { buffer: this.velJBuffer } },
        { binding: 4, resource: { buffer: this.cRowBuffers[0] } },
        { binding: 5, resource: { buffer: this.cRowBuffers[1] } },
        { binding: 6, resource: { buffer: this.cRowBuffers[2] } },
        { binding: 7, resource: { buffer: this.fRowBuffers[0] } },
        { binding: 8, resource: { buffer: this.fRowBuffers[1] } },
        { binding: 9, resource: { buffer: this.fRowBuffers[2] } },
        { binding: 10, resource: { buffer: this.gridBuffer } },
      ],
    });
  }

  public resetParticles(preset: MaterialPresetId, vessel: VesselId): void {
    this.vesselType = vessel;

    const n = this.particleCount;
    const posRad = new Float32Array(n * 4);
    const colMat = new Float32Array(n * 4);
    const velJ = new Float32Array(n * 4);
    const zeros = new Float32Array(n * 4);
    const f0 = new Float32Array(n * 4);
    const f1 = new Float32Array(n * 4);
    const f2 = new Float32Array(n * 4);

    // Deterministic PRNG (mulberry32)
    let seed = 0x5a4d1e2f;
    const rand = () => {
      seed = (seed + 0x6d2b79f5) | 0;
      let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };

    const particleRadius = n > 60000 ? 0.0155 : 0.019;

    const strataPalette: [number, number, number][] = [
      [0.86, 0.72, 0.48], // warm dune gold
      [0.76, 0.46, 0.30], // terracotta red
      [0.92, 0.85, 0.68], // pale quartz
      [0.54, 0.42, 0.36], // basalt brown
      [0.84, 0.60, 0.34], // ochre
    ];

    for (let i = 0; i < n; i++) {
      let x = 0;
      let y = 0;
      let z = 0;

      if (vessel === 'hourglass') {
        // Fill upper chamber of the hourglass
        const u = rand();
        y = 0.14 + u * (VESSEL_DIMENSIONS.hgHalfHeight - 0.24);
        const maxR = Math.max(0.04, hourglassRadius(y) - 0.045);
        const angle = rand() * Math.PI * 2;
        const r = Math.sqrt(rand()) * maxR;
        x = Math.cos(angle) * r;
        z = Math.sin(angle) * r;
      } else {
        // Terrarium box: spawn in two distinct regions for sand+water, or a sculpted block
        const b = VESSEL_DIMENSIONS.boxHalfExtent - 0.06;
        if (preset === 'sand_and_water') {
          if (i < n * 0.55) {
            // Sand bed on lower half
            x = (rand() * 2 - 1) * b;
            z = (rand() * 2 - 1) * b;
            y = -b + rand() * 0.72;
          } else {
            // Water block poised above one side to splash onto the sand
            x = -b * 0.85 + rand() * b * 1.1;
            z = (rand() * 2 - 1) * b * 0.85;
            y = 0.12 + rand() * 0.65;
          }
        } else {
          // Compact suspended block that collapses into a 3D mound / splash
          x = (rand() * 2 - 1) * b * 0.78;
          z = (rand() * 2 - 1) * b * 0.78;
          y = -b * 0.45 + rand() * 1.15;
        }
      }

      let matCode = 1.0; // dry sand
      let r = 0.84;
      let g = 0.70;
      let bl = 0.46;

      if (preset === 'ocean_water') {
        matCode = 0.0;
        const tint = 0.9 + rand() * 0.15;
        r = 0.10 * tint;
        g = 0.56 * tint;
        bl = 0.88 * tint;
      } else if (preset === 'wet_clay') {
        matCode = 0.5;
        const grain = 0.9 + rand() * 0.16;
        r = 0.46 * grain;
        g = 0.34 * grain;
        bl = 0.24 * grain;
      } else if (preset === 'sand_and_water') {
        if (i < n * 0.55) {
          matCode = 1.0;
          const grain = 0.9 + rand() * 0.2;
          r = 0.85 * grain;
          g = 0.71 * grain;
          bl = 0.47 * grain;
        } else {
          matCode = 0.0;
          const tint = 0.92 + rand() * 0.14;
          r = 0.12 * tint;
          g = 0.60 * tint;
          bl = 0.92 * tint;
        }
      } else if (preset === 'layered_strata') {
        matCode = 1.0;
        const bandNorm = (y + 0.85) / 1.7;
        const bandIdx = Math.max(0, Math.min(strataPalette.length - 1, Math.floor(bandNorm * strataPalette.length)));
        const baseColor = strataPalette[bandIdx];
        const grain = 0.92 + rand() * 0.16;
        r = baseColor[0] * grain;
        g = baseColor[1] * grain;
        bl = baseColor[2] * grain;
      } else {
        // desert_sand
        matCode = 1.0;
        const grain = 0.88 + rand() * 0.24;
        r = 0.86 * grain;
        g = 0.72 * grain;
        bl = 0.48 * grain;
      }

      const i4 = i * 4;
      posRad[i4] = x;
      posRad[i4 + 1] = y;
      posRad[i4 + 2] = z;
      posRad[i4 + 3] = particleRadius;

      colMat[i4] = Math.min(1, r);
      colMat[i4 + 1] = Math.min(1, g);
      colMat[i4 + 2] = Math.min(1, bl);
      colMat[i4 + 3] = matCode;

      velJ[i4] = 0;
      velJ[i4 + 1] = 0;
      velJ[i4 + 2] = 0;
      velJ[i4 + 3] = 1.0; // J = 1.0

      // Identity deformation gradient F = I
      f0[i4] = 1;
      f1[i4 + 1] = 1;
      f2[i4 + 2] = 1;
    }

    this.device.queue.writeBuffer(this.posRadBuffer, 0, posRad);
    this.device.queue.writeBuffer(this.colMatBuffer, 0, colMat);
    this.device.queue.writeBuffer(this.velJBuffer, 0, velJ);
    this.device.queue.writeBuffer(this.cRowBuffers[0], 0, zeros);
    this.device.queue.writeBuffer(this.cRowBuffers[1], 0, zeros);
    this.device.queue.writeBuffer(this.cRowBuffers[2], 0, zeros);
    this.device.queue.writeBuffer(this.fRowBuffers[0], 0, f0);
    this.device.queue.writeBuffer(this.fRowBuffers[1], 0, f1);
    this.device.queue.writeBuffer(this.fRowBuffers[2], 0, f2);
  }

  public step(substeps = 3, dt = 0.0085): void {
    this.uniformU32[0] = GRID_RES;
    this.uniformU32[1] = this.particleCount;
    this.uniformU32[2] = this.vesselType === 'hourglass' ? 1 : 0;
    this.uniformU32[3] = 0;

    this.uniformF32[4] = dt;
    this.uniformF32[5] = this.gravity[0];
    this.uniformF32[6] = this.gravity[1];
    this.uniformF32[7] = this.gravity[2];

    this.uniformF32[8] = VESSEL_DIMENSIONS.boxHalfExtent;
    this.uniformF32[9] = VESSEL_DIMENSIONS.hgHalfHeight;
    this.uniformF32[10] = VESSEL_DIMENSIONS.hgNeckRadius;
    this.uniformF32[11] = VESSEL_DIMENSIONS.hgBulbRadius;

    this.uniformF32[12] = 28.0; // fluid stiffness
    this.uniformF32[13] = 36.0; // sand shear mu
    this.uniformF32[14] = 48.0; // sand bulk lambda
    this.uniformF32[15] = 0.62; // Drucker-Prager friction (~32 deg angle of repose)

    this.device.queue.writeBuffer(this.uniformBuffer, 0, this.uniformData);

    const gridGroups = Math.ceil(GRID_CELL_COUNT / 64);
    const particleGroups = Math.ceil(this.particleCount / 64);

    const encoder = this.device.createCommandEncoder({ label: 'mls-mpm-frame' });

    for (let s = 0; s < substeps; s++) {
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
    }

    this.device.queue.submit([encoder.finish()]);
  }

  public dispose(): void {
    this.uniformBuffer.destroy();
    this.velJBuffer.destroy();
    this.cRowBuffers.forEach((b) => b.destroy());
    this.fRowBuffers.forEach((b) => b.destroy());
    this.gridBuffer.destroy();
  }
}
