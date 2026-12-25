import * as THREE from 'three/webgpu';
import { attribute, float, mix, positionLocal, step } from 'three/tsl';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { MlsMpmEngine } from '../sim/MlsMpmEngine.ts';
import type { MaterialPresetId } from '../sim/materials.ts';
import { buildVesselGroup, type VesselId } from './vessels.ts';

export interface HudStats {
  fps: number;
  particles: number;
}

interface InternalWebGPUBackend {
  createStorageAttribute(attr: THREE.BufferAttribute): void;
  get(attr: THREE.BufferAttribute): { buffer: GPUBuffer };
}

export class GlassWorldApp {
  private readonly container: HTMLElement;
  private readonly renderer: THREE.WebGPURenderer;
  private readonly scene: THREE.Scene;
  private readonly camera: THREE.PerspectiveCamera;
  private readonly controls: OrbitControls;
  private readonly device: GPUDevice;

  private engine: MlsMpmEngine | null = null;
  private particleMesh: THREE.InstancedMesh | null = null;
  private vesselGroup: THREE.Group | null = null;

  private currentPreset: MaterialPresetId = 'sand_and_water';
  private currentVessel: VesselId = 'terrarium';
  private currentParticleCount = 50000;
  private paused = false;
  private gravityFlipped = false;
  private gravityTiltX = 0;
  private gravityTiltZ = 0;

  private rafId = 0;
  private lastTime = performance.now();
  private frameCounter = 0;
  private fpsAccum = 0;
  private onStats?: (stats: HudStats) => void;

  private constructor(
    container: HTMLElement,
    device: GPUDevice,
    renderer: THREE.WebGPURenderer,
    onStats?: (stats: HudStats) => void,
  ) {
    this.container = container;
    this.device = device;
    this.renderer = renderer;
    this.onStats = onStats;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0b0e14);

    // Studio environment for realistic glass and wet-sand reflections
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    const envTexture = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    this.scene.environment = envTexture;
    pmrem.dispose();

    const width = container.clientWidth || window.innerWidth;
    const height = container.clientHeight || window.innerHeight;
    this.camera = new THREE.PerspectiveCamera(40, width / height, 0.1, 50);
    this.camera.position.set(2.45, 1.55, 2.85);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.06;
    this.controls.minDistance = 1.6;
    this.controls.maxDistance = 8.0;

    // Warm key light + cool rim light
    const keyLight = new THREE.DirectionalLight(0xfff5e4, 2.4);
    keyLight.position.set(3.5, 5.5, 4.0);
    this.scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x7ab8ff, 1.1);
    rimLight.position.set(-4.0, 2.0, -3.5);
    this.scene.add(rimLight);

    const fillLight = new THREE.HemisphereLight(0xcbe2ff, 0x1a1612, 0.65);
    this.scene.add(fillLight);

    window.addEventListener('resize', this.handleResize);
  }

  public static async create(
    container: HTMLElement,
    onStats?: (stats: HudStats) => void,
  ): Promise<GlassWorldApp> {
    if (!navigator.gpu) {
      throw new Error('WebGPU is not supported in this browser. Try Chrome, Edge, or a WebGPU-enabled browser.');
    }

    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      throw new Error('Failed to acquire a WebGPU adapter.');
    }
    const device = await adapter.requestDevice();

    const renderer = new THREE.WebGPURenderer({
      device,
      antialias: true,
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(container.clientWidth || window.innerWidth, container.clientHeight || window.innerHeight);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.08;
    container.appendChild(renderer.domElement);

    await renderer.init();

    const app = new GlassWorldApp(container, device, renderer, onStats);
    app.rebuildSimulation(app.currentParticleCount, app.currentPreset, app.currentVessel);
    app.start();
    return app;
  }

  public rebuildSimulation(
    particleCount: number,
    preset: MaterialPresetId,
    vessel: VesselId,
  ): void {
    this.currentParticleCount = particleCount;
    this.currentPreset = preset;
    this.currentVessel = vessel;

    // Clean up previous simulation & meshes
    if (this.engine) {
      this.engine.dispose();
      this.engine = null;
    }
    if (this.particleMesh) {
      this.scene.remove(this.particleMesh);
      this.particleMesh.geometry.dispose();
      (this.particleMesh.material as THREE.Material).dispose();
      this.particleMesh = null;
    }
    if (this.vesselGroup) {
      this.scene.remove(this.vesselGroup);
      this.vesselGroup = null;
    }

    // Build shared zero-copy GPU storage attributes
    const posRadAttr = new THREE.StorageInstancedBufferAttribute(
      new Float32Array(particleCount * 4),
      4,
    );
    const colMatAttr = new THREE.StorageInstancedBufferAttribute(
      new Float32Array(particleCount * 4),
      4,
    );

    const backend = this.renderer.backend as unknown as InternalWebGPUBackend;
    backend.createStorageAttribute(posRadAttr);
    backend.createStorageAttribute(colMatAttr);

    const posRadBuffer = backend.get(posRadAttr).buffer;
    const colMatBuffer = backend.get(colMatAttr).buffer;

    // Instanced low-poly sphere reading posRad & colMat directly on GPU via TSL
    const baseGeo = new THREE.IcosahedronGeometry(1.0, 1);
    baseGeo.setAttribute('aPosRad', posRadAttr);
    baseGeo.setAttribute('aColMat', colMatAttr);

    const posRadNode = attribute('aPosRad', 'vec4');
    const colMatNode = attribute('aColMat', 'vec4');
    const isSand = step(float(0.25), colMatNode.w); // 0 = water, 1 = sand

    const material = new THREE.MeshPhysicalNodeMaterial();
    material.positionNode = positionLocal.mul(posRadNode.w).add(posRadNode.xyz);
    material.colorNode = colMatNode.xyz;
    // Water is glossy (roughness 0.08), sand is matte/tactile (roughness 0.78)
    material.roughnessNode = mix(float(0.08), float(0.78), isSand);
    material.metalnessNode = mix(float(0.05), float(0.02), isSand);
    material.clearcoatNode = mix(float(0.9), float(0.0), isSand);

    const instanced = new THREE.InstancedMesh(baseGeo, material, particleCount);
    instanced.frustumCulled = false;
    this.particleMesh = instanced;
    this.scene.add(instanced);

    // Add physical 3D glass vessel
    this.vesselGroup = buildVesselGroup(vessel);
    this.scene.add(this.vesselGroup);

    // Initialize MLS-MPM compute engine
    this.engine = new MlsMpmEngine(this.device, particleCount, {
      posRadBuffer,
      colMatBuffer,
    });
    this.gravityFlipped = false;
    this.updateGravityVector();
    this.engine.resetParticles(preset, vessel);
  }

  public setPreset(preset: MaterialPresetId): void {
    this.currentPreset = preset;
    this.gravityFlipped = false;
    this.updateGravityVector();
    this.engine?.resetParticles(preset, this.currentVessel);
  }

  public setVessel(vessel: VesselId): void {
    if (vessel === this.currentVessel) return;
    this.rebuildSimulation(this.currentParticleCount, this.currentPreset, vessel);
  }

  public setParticleCount(count: number): void {
    if (count === this.currentParticleCount) return;
    this.rebuildSimulation(count, this.currentPreset, this.currentVessel);
  }

  public setPaused(paused: boolean): void {
    this.paused = paused;
  }

  public reset(): void {
    this.gravityFlipped = false;
    this.updateGravityVector();
    this.engine?.resetParticles(this.currentPreset, this.currentVessel);
  }

  public flipGravity(): void {
    this.gravityFlipped = !this.gravityFlipped;
    this.updateGravityVector();
  }

  public setGravityTilt(tiltX: number, tiltZ: number): void {
    this.gravityTiltX = tiltX;
    this.gravityTiltZ = tiltZ;
    this.updateGravityVector();
  }

  private updateGravityVector(): void {
    if (!this.engine) return;
    const gMag = 28.0;
    const sign = this.gravityFlipped ? 1 : -1;
    const gx = Math.sin(this.gravityTiltX) * gMag;
    const gz = Math.sin(this.gravityTiltZ) * gMag;
    const gy = sign * Math.cos(this.gravityTiltX) * Math.cos(this.gravityTiltZ) * gMag;
    this.engine.gravity = [gx, gy, gz];
  }

  private start(): void {
    const tick = (now: number) => {
      this.rafId = requestAnimationFrame(tick);

      const dtMs = now - this.lastTime;
      this.lastTime = now;
      this.frameCounter++;
      this.fpsAccum += dtMs;

      if (this.fpsAccum >= 500) {
        const fps = Math.round((this.frameCounter * 1000) / this.fpsAccum);
        this.onStats?.({ fps, particles: this.currentParticleCount });
        this.frameCounter = 0;
        this.fpsAccum = 0;
      }

      if (!this.paused && this.engine) {
        this.engine.step(3, 0.0085);
      }

      this.controls.update();
      this.renderer.render(this.scene, this.camera);
    };

    this.rafId = requestAnimationFrame(tick);
  }

  private readonly handleResize = (): void => {
    const width = this.container.clientWidth || window.innerWidth;
    const height = this.container.clientHeight || window.innerHeight;
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height);
  };

  public dispose(): void {
    cancelAnimationFrame(this.rafId);
    window.removeEventListener('resize', this.handleResize);
    this.engine?.dispose();
    this.controls.dispose();
    this.renderer.dispose();
  }
}
