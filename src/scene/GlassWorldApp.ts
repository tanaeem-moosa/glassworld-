import * as THREE from 'three/webgpu';
import { float, length, positionWorld, smoothstep } from 'three/tsl';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { MlsMpmEngine } from '../sim/MlsMpmEngine.ts';
import {
  getQualityTier,
  type FluidRenderMode,
  type InteractionToolId,
  type MaterialPresetId,
  type QualityTierId,
} from '../sim/materials.ts';
import {
  MAX_MARBLES,
  type TerrainId,
  type VesselId,
} from '../sim/sdfConfig.ts';
import {
  getWorldPreset,
  WORLD_PRESETS,
  type WorldPresetId,
} from './presets.ts';
import {
  createCutawayUniforms,
  createDropletWaterMaterial,
  createMarbleMaterial,
  createSandMaterial,
  type CutawayUniforms,
} from './particleMaterials.ts';
import { buildTerrainMesh, disposeTerrainMesh } from './terrainMesh.ts';
import { buildVesselGroup, type VesselHandle } from './vessels.ts';
import { WaterFluidPass } from './WaterFluidPass.ts';

export interface HudStats {
  fps: number;
  particles: number;
  displayedSandGrains: number;
  gridRes: number;
  fluidMode: FluidRenderMode;
}

export interface AppStateSnapshot {
  preset: WorldPresetId;
  vessel: VesselId;
  terrain: TerrainId;
  material: MaterialPresetId;
  quality: QualityTierId;
  particleCount: number;
  tool: InteractionToolId;
  fluidMode: FluidRenderMode;
  cutawayEnabled: boolean;
  cutawayZ: number;
  ledAccent: boolean;
  waterfallEnabled: boolean;
  marblesEnabled: boolean;
  sisyphusEnabled: boolean;
  paused: boolean;
  tiltXDeg: number;
  tiltZDeg: number;
}

export interface GlassWorldCallbacks {
  onStats?: (stats: HudStats) => void;
  onStateChange?: (state: AppStateSnapshot) => void;
}

interface InternalWebGPUBackend {
  createStorageAttribute(attr: THREE.BufferAttribute): void;
  destroyAttribute?(attr: THREE.BufferAttribute): void;
  get(attr: THREE.BufferAttribute): { buffer?: GPUBuffer };
}

const GRAVITY_MAGNITUDE = 28.0;
const FLIP_DURATION_SEC = 1.15;
const CAMERA_LERP_DURATION_SEC = 0.72;
const Z_AXIS = new THREE.Vector3(0, 0, 1);
const WORLD_ORIGIN = new THREE.Vector3(0, 0, 0);

const TOOL_BRUSH_RADIUS: Record<InteractionToolId, number> = {
  orbit: 0.22,
  sculpt: 0.24,
  pour_water: 0.15,
  pour_sand: 0.16,
  wet_spray: 0.26,
};

function easeInOutCubic(t: number): number {
  return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
}

function easeOutCubic(t: number): number {
  return 1 - Math.pow(1 - t, 3);
}

/**
 * Three.js InstancedMesh allocates an all-zero Float32Array for `instanceMatrix`.
 * NodeMaterial runs `instancedMesh(object)` (multiplying `positionLocal` & `normalLocal`
 * by `instanceMatrix`) BEFORE evaluating `material.positionNode`, so every instanced mesh
 * driven by `positionNode` MUST have identity instance matrices.
 */
function fillIdentityInstanceMatrices(mesh: THREE.InstancedMesh): void {
  const arr = mesh.instanceMatrix.array as Float32Array;
  const count = mesh.count;
  for (let i = 0; i < count; i++) {
    const o = i * 16;
    arr[o] = 1;
    arr[o + 5] = 1;
    arr[o + 10] = 1;
    arr[o + 15] = 1;
  }
  mesh.instanceMatrix.needsUpdate = true;
}

export class GlassWorldApp {
  private readonly container: HTMLElement;
  private readonly device: GPUDevice;
  private readonly renderer: THREE.WebGPURenderer;
  private readonly scene: THREE.Scene;
  private readonly sceneBackgroundColor = new THREE.Color(0x0b0e14);
  private readonly envTexture: THREE.Texture;
  private readonly camera: THREE.PerspectiveCamera;
  private readonly controls: OrbitControls;
  private readonly keyLight: THREE.DirectionalLight;

  private readonly worldRig: THREE.Group;
  private readonly cutaway: CutawayUniforms;

  // Shared GPU storage attributes & physics engine
  private engine: MlsMpmEngine | null = null;
  private posRadAttr: THREE.StorageInstancedBufferAttribute | null = null;
  private colMatAttr: THREE.StorageInstancedBufferAttribute | null = null;
  private stateAttr: THREE.StorageInstancedBufferAttribute | null = null;
  private marbleStateAttr: THREE.StorageBufferAttribute | null = null;

  // Scene meshes inside worldRig
  private sandGeo: THREE.OctahedronGeometry | null = null;
  private particleSphereGeo: THREE.IcosahedronGeometry | null = null;
  private sandMesh: THREE.InstancedMesh | null = null;
  private waterDropletMesh: THREE.InstancedMesh | null = null;
  private marbleMesh: THREE.InstancedMesh | null = null;
  private terrainMesh: THREE.Mesh | null = null;
  private vesselHandle: VesselHandle | null = null;
  private vesselGlassObjects: THREE.Object3D[] = [];
  private vesselOpaqueObjects: THREE.Object3D[] = [];
  private tabletopMesh: THREE.Mesh | null = null;

  // Screen-space refractive fluid pass
  private waterFluidPass: WaterFluidPass | null = null;

  // Authoritative application state
  private preset: WorldPresetId = WORLD_PRESETS[0].id;
  private vessel: VesselId = WORLD_PRESETS[0].vessel;
  private terrain: TerrainId = WORLD_PRESETS[0].terrain;
  private material: MaterialPresetId = WORLD_PRESETS[0].material;
  private quality: QualityTierId =
    typeof window !== 'undefined' && Math.min(window.innerWidth, window.innerHeight) <= 640
      ? 'low'
      : 'balanced';
  private particleCount = getQualityTier(this.quality).particleCount;
  private gridRes = getQualityTier(this.quality).gridRes;
  private visualSubGrains = getQualityTier(this.quality).visualSubGrains;
  private terrainMeshRes = getQualityTier(this.quality).terrainMeshRes;
  private tool: InteractionToolId = 'orbit';
  private fluidMode: FluidRenderMode = getQualityTier(this.quality).defaultFluidMode;
  private cutawayEnabled = WORLD_PRESETS[0].cutawayEnabled;
  private cutawayZ = 0.0;
  private ledAccent = WORLD_PRESETS[0].ledAccent;
  private waterfallEnabled = WORLD_PRESETS[0].waterfallEnabled;
  private marblesEnabled = WORLD_PRESETS[0].marblesEnabled;
  private sisyphusEnabled = WORLD_PRESETS[0].sisyphusEnabled;
  private paused = false;
  private hasSeededMarbles = WORLD_PRESETS[0].marblesEnabled;

  // Vessel physical tilt & 180° flip animation state
  private tiltXRad = 0;
  private tiltZRad = 0;
  private flipAngleCurrent = 0;
  private flipAngleStart = 0;
  private flipAngleTarget = 0;
  private flipAnimElapsed = 0;
  private flipAnimActive = false;

  // Smooth camera & key-light transition on world preset changes
  private cameraLerpActive = false;
  private cameraLerpElapsed = 0;
  private readonly cameraStartPos = new THREE.Vector3();
  private readonly cameraTargetPos = new THREE.Vector3();
  private readonly controlsStartTarget = new THREE.Vector3();
  private readonly keyLightStartPos = new THREE.Vector3();
  private readonly keyLightTargetPos = new THREE.Vector3();
  private keyLightLerpActive = false;

  // Interactive 3D brush state
  private brushPointerActive = false;
  private brushPointerId: number | null = null;
  private activeBrushTool: InteractionToolId = 'sculpt';
  private lastBrushTimeMs = 0;
  private readonly lastBrushLocalPos = new THREE.Vector3();
  private readonly currentBrushLocalPos = new THREE.Vector3();
  private readonly currentBrushLocalVel = new THREE.Vector3();
  private readonly raycaster = new THREE.Raycaster();
  private readonly pointerNdc = new THREE.Vector2();
  private readonly brushPlane = new THREE.Plane();
  private readonly brushPlaneNormal = new THREE.Vector3();
  private readonly brushWorldHit = new THREE.Vector3();

  // Reusable per-frame math scratch objects (zero per-frame allocations)
  private readonly tmpEuler = new THREE.Euler(0, 0, 0, 'XYZ');
  private readonly tmpTiltQuat = new THREE.Quaternion();
  private readonly tmpFlipQuat = new THREE.Quaternion();
  private readonly tmpTargetRigQuat = new THREE.Quaternion();
  private readonly tmpInvRigQuat = new THREE.Quaternion();
  private readonly tmpLocalGravity = new THREE.Vector3();

  // Timing & callbacks
  private rafId = 0;
  private disposed = false;
  private startTimeMs = performance.now();
  private lastFrameMs = performance.now();
  private fpsFrames = 0;
  private fpsAccumMs = 0;
  private readonly onStats?: (stats: HudStats) => void;
  private readonly onStateChange?: (state: AppStateSnapshot) => void;

  private constructor(
    container: HTMLElement,
    device: GPUDevice,
    renderer: THREE.WebGPURenderer,
    callbacks?: GlassWorldCallbacks,
  ) {
    this.container = container;
    this.device = device;
    this.renderer = renderer;
    this.onStats = callbacks?.onStats;
    this.onStateChange = callbacks?.onStateChange;

    this.scene = new THREE.Scene();
    this.scene.background = this.sceneBackgroundColor;

    // Studio environment map for glass, chrome steel marbles, and wet-sand reflections
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    const roomEnv = new RoomEnvironment();
    this.envTexture = pmrem.fromScene(roomEnv, 0.04).texture;
    this.scene.environment = this.envTexture;
    roomEnv.dispose();
    pmrem.dispose();

    const width = container.clientWidth || window.innerWidth;
    const height = container.clientHeight || window.innerHeight;
    const heroPreset = WORLD_PRESETS[0];

    this.camera = new THREE.PerspectiveCamera(40, width / height, 0.1, 50);
    this.camera.position.set(
      heroPreset.cameraPos[0],
      heroPreset.cameraPos[1],
      heroPreset.cameraPos[2],
    );

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.06;
    this.controls.minDistance = 1.5;
    this.controls.maxDistance = 8.0;
    this.controls.target.set(0, 0, 0);
    this.controls.addEventListener('start', this.handleControlsStart);

    // Studio lighting rig tailored per preset (defaults to hero preset keyLightPos)
    const initialTier = getQualityTier(this.quality);
    this.keyLight = new THREE.DirectionalLight(0xfff5e4, 2.4);
    this.keyLight.position.set(
      heroPreset.keyLightPos[0],
      heroPreset.keyLightPos[1],
      heroPreset.keyLightPos[2],
    );
    this.keyLightTargetPos.copy(this.keyLight.position);
    this.keyLight.castShadow = true;
    this.keyLight.shadow.camera.left = -1.6;
    this.keyLight.shadow.camera.right = 1.6;
    this.keyLight.shadow.camera.top = 1.6;
    this.keyLight.shadow.camera.bottom = -1.6;
    this.keyLight.shadow.camera.near = 1.0;
    this.keyLight.shadow.camera.far = 12.0;
    this.keyLight.shadow.bias = -0.0008;
    this.keyLight.shadow.normalBias = 0.02;
    this.keyLight.shadow.mapSize.set(initialTier.shadowMapSize, initialTier.shadowMapSize);
    this.scene.add(this.keyLight);

    const rimLight = new THREE.DirectionalLight(0x7ab8ff, 1.1);
    rimLight.position.set(-4.0, 2.0, -3.5);
    this.scene.add(rimLight);

    const fillLight = new THREE.HemisphereLight(0xcbe2ff, 0x1a1612, 0.65);
    this.scene.add(fillLight);

    // Subtle obsidian-slate studio tabletop with radial edge fade grounding the vessel & contact shadows
    const tableGeo = new THREE.CircleGeometry(7.0, 64);
    tableGeo.rotateX(-Math.PI / 2);
    const tableMat = new THREE.MeshStandardNodeMaterial({
      color: 0x10141c,
      roughness: 0.72,
      metalness: 0.18,
      transparent: true,
      depthWrite: true,
    });
    tableMat.opacityNode = float(1.0).sub(smoothstep(float(2.4), float(6.2), length(positionWorld.xz)));
    const tableMesh = new THREE.Mesh(tableGeo, tableMat);
    tableMesh.position.y = -0.955;
    tableMesh.receiveShadow = true;
    tableMesh.name = 'studio-tabletop';
    this.tabletopMesh = tableMesh;
    this.scene.add(tableMesh);

    this.worldRig = new THREE.Group();
    this.worldRig.name = 'world-rig';
    this.scene.add(this.worldRig);

    this.cutaway = createCutawayUniforms();
    this.cutaway.enabled.value = this.cutawayEnabled ? 1.0 : 0.0;
    this.cutaway.z.value = this.cutawayZ;

    // Input & resize listeners
    window.addEventListener('resize', this.handleResize);
    const canvas = this.renderer.domElement;
    canvas.addEventListener('pointerdown', this.handlePointerDown);
    canvas.addEventListener('pointermove', this.handlePointerMove);
    canvas.addEventListener('pointerup', this.handlePointerUp);
    canvas.addEventListener('pointerleave', this.handlePointerUp);
    canvas.addEventListener('pointercancel', this.handlePointerUp);
  }

  public static async create(
    container: HTMLElement,
    callbacks?: GlassWorldCallbacks,
  ): Promise<GlassWorldApp> {
    if (!navigator.gpu) {
      throw new Error(
        'WebGPU is not supported in this browser. Try Chrome, Edge, or a WebGPU-enabled browser.',
      );
    }

    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      throw new Error('Failed to acquire a WebGPU adapter.');
    }

    if (adapter.limits.maxStorageBuffersPerShaderStage < 8) {
      throw new Error(
        `WebGPU adapter only supports ${adapter.limits.maxStorageBuffersPerShaderStage} storage buffers per stage (8 required).`,
      );
    }

    // Request baseline device without unsupported custom limits (engine uses exactly 8 storage buffers)
    const device = await adapter.requestDevice();

    device.addEventListener('uncapturederror', (event) => {
      const gpuErr = (event as GPUUncapturedErrorEvent).error;
      console.error('[GlassWorld WebGPU uncapturederror]', gpuErr?.message ?? gpuErr);
    });
    void device.lost.then((info) => {
      console.error(`[GlassWorld WebGPU device lost] (${info.reason}): ${info.message}`);
    });

    const width = container.clientWidth || window.innerWidth;
    const height = container.clientHeight || window.innerHeight;

    const renderer = new THREE.WebGPURenderer({
      device,
      antialias: true,
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(width, height);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.08;
    renderer.shadowMap.enabled = true;
    container.appendChild(renderer.domElement);

    await renderer.init();

    const app = new GlassWorldApp(container, device, renderer, callbacks);
    app.rebuildVessel();
    app.rebuildTerrain();
    app.rebuildSimulationResources(app.particleCount);
    app.resetEngineScene();
    app.start();
    app.notifyStateChange();
    return app;
  }

  public getState(): AppStateSnapshot {
    return {
      preset: this.preset,
      vessel: this.vessel,
      terrain: this.terrain,
      material: this.material,
      quality: this.quality,
      particleCount: this.particleCount,
      tool: this.tool,
      fluidMode: this.fluidMode,
      cutawayEnabled: this.cutawayEnabled,
      cutawayZ: this.cutawayZ,
      ledAccent: this.ledAccent,
      waterfallEnabled: this.waterfallEnabled,
      marblesEnabled: this.marblesEnabled,
      sisyphusEnabled: this.sisyphusEnabled,
      paused: this.paused,
      tiltXDeg: Math.round(THREE.MathUtils.radToDeg(this.tiltXRad)),
      tiltZDeg: Math.round(THREE.MathUtils.radToDeg(this.tiltZRad)),
    };
  }

  public applyWorldPreset(id: WorldPresetId): void {
    const next = getWorldPreset(id);
    const vesselChanged = next.vessel !== this.vessel;
    const terrainChanged = next.terrain !== this.terrain || vesselChanged;

    this.preset = next.id;
    this.vessel = next.vessel;
    this.terrain = next.terrain;
    this.material = next.material;
    this.waterfallEnabled = next.waterfallEnabled;
    this.marblesEnabled = next.marblesEnabled;
    this.sisyphusEnabled = next.sisyphusEnabled;
    this.cutawayEnabled = next.cutawayEnabled;
    this.cutawayZ = 0.0;
    this.ledAccent = next.ledAccent;

    this.cutaway.enabled.value = this.cutawayEnabled ? 1.0 : 0.0;
    this.cutaway.z.value = this.cutawayZ;

    this.resetRigTransform();

    if (vesselChanged) {
      this.rebuildVessel();
    } else {
      this.vesselHandle?.setLedAccent(this.ledAccent);
    }

    if (terrainChanged) {
      this.rebuildTerrain();
    }

    if (this.marbleMesh) {
      this.marbleMesh.visible = this.marblesEnabled;
    }

    this.startCameraTransition(next.cameraPos, next.keyLightPos);
    this.resetEngineScene();
    this.notifyStateChange();
  }

  public setVessel(vessel: VesselId): void {
    if (vessel === this.vessel) return;
    this.vessel = vessel;
    this.resetRigTransform();
    this.rebuildVessel();
    this.rebuildTerrain();
    this.resetEngineScene();
    this.notifyStateChange();
  }

  public setTerrain(terrain: TerrainId): void {
    if (terrain === this.terrain) return;
    this.terrain = terrain;
    this.rebuildTerrain();
    this.resetEngineScene();
    this.notifyStateChange();
  }

  public setMaterial(material: MaterialPresetId): void {
    if (material === this.material) return;
    this.material = material;
    this.resetEngineScene();
    this.notifyStateChange();
  }

  public setParticleCount(count: number): void {
    if (!Number.isFinite(count) || count <= 0 || count === this.particleCount) return;
    this.particleCount = Math.round(count);
    this.rebuildSimulationResources(this.particleCount);
    this.resetEngineScene();
    this.notifyStateChange();
  }

  public setQualityTier(quality: QualityTierId): void {
    const tier = getQualityTier(quality);
    this.quality = tier.id;

    // Update directional shadow map resolution
    if (
      this.keyLight.shadow.mapSize.x !== tier.shadowMapSize ||
      this.keyLight.shadow.mapSize.y !== tier.shadowMapSize
    ) {
      this.keyLight.shadow.mapSize.set(tier.shadowMapSize, tier.shadowMapSize);
      this.keyLight.shadow.map?.dispose();
      this.keyLight.shadow.map = null;
    }

    // Update fluid mode and SSFR blur/scale quality
    this.fluidMode = tier.defaultFluidMode;
    this.waterFluidPass?.setQuality(tier.id);

    const simChanged =
      tier.particleCount !== this.particleCount ||
      tier.gridRes !== this.gridRes ||
      tier.visualSubGrains !== this.visualSubGrains;
    const terrainResChanged = tier.terrainMeshRes !== this.terrainMeshRes;

    this.gridRes = tier.gridRes;
    this.visualSubGrains = tier.visualSubGrains;
    this.terrainMeshRes = tier.terrainMeshRes;

    if (terrainResChanged) {
      this.rebuildTerrain();
    }

    if (simChanged) {
      this.particleCount = tier.particleCount;
      this.rebuildSimulationResources(this.particleCount);
      this.resetEngineScene();
    } else if (this.fluidMode === 'ssfr' && !this.waterFluidPass) {
      this.tryCreateWaterFluidPass();
    }

    if (this.waterDropletMesh) {
      this.waterDropletMesh.visible = this.fluidMode === 'droplets';
    }

    this.notifyStateChange();
  }

  public setFluidMode(mode: FluidRenderMode): void {
    if (mode === this.fluidMode) return;
    this.fluidMode = mode;

    if (mode === 'ssfr' && !this.waterFluidPass) {
      this.tryCreateWaterFluidPass();
    }

    if (this.waterDropletMesh) {
      this.waterDropletMesh.visible = this.fluidMode === 'droplets';
    }

    this.notifyStateChange();
  }

  public setCutaway(enabled: boolean, z: number): void {
    this.cutawayEnabled = enabled;
    this.cutawayZ = THREE.MathUtils.clamp(z, -0.85, 0.85);
    this.cutaway.enabled.value = this.cutawayEnabled ? 1.0 : 0.0;
    this.cutaway.z.value = this.cutawayZ;
  }

  public setLedAccent(enabled: boolean): void {
    this.ledAccent = enabled;
    this.vesselHandle?.setLedAccent(enabled);
  }

  public setWaterfallEnabled(enabled: boolean): void {
    this.waterfallEnabled = enabled;
    if (this.engine) {
      this.engine.waterfallEnabled = enabled;
    }
  }

  public setMarblesEnabled(enabled: boolean): void {
    this.marblesEnabled = enabled;
    if (this.marbleMesh) {
      this.marbleMesh.visible = enabled;
    }
    if (this.engine) {
      this.engine.marblesEnabled = enabled;
      // If enabling marbles on a scene that started without them, drop 2 immediately
      if (enabled && !this.hasSeededMarbles) {
        this.engine.dropMarble(0);
        this.engine.dropMarble(1);
        this.hasSeededMarbles = true;
      }
    }
  }

  public setSisyphusEnabled(enabled: boolean): void {
    this.sisyphusEnabled = enabled;
    if (this.engine) {
      this.engine.sisyphusEnabled = enabled;
    }
  }

  public dropMarble(matType?: 0 | 1): void {
    this.marblesEnabled = true;
    this.hasSeededMarbles = true;
    if (this.marbleMesh) {
      this.marbleMesh.visible = true;
    }
    this.engine?.dropMarble(matType);
    this.notifyStateChange();
  }

  public setInteractionTool(tool: InteractionToolId): void {
    this.tool = tool;
    if (tool === 'orbit' && this.brushPointerActive) {
      this.endBrushInteraction();
    }
  }

  public flipVessel(): void {
    this.flipAngleStart = this.flipAngleCurrent;
    this.flipAngleTarget += Math.PI;
    this.flipAnimElapsed = 0;
    this.flipAnimActive = true;
  }

  public setVesselTilt(tiltXRad: number, tiltZRad: number): void {
    this.tiltXRad = tiltXRad;
    this.tiltZRad = tiltZRad;
  }

  public setPaused(paused: boolean): void {
    this.paused = paused;
  }

  public reset(): void {
    this.endBrushInteraction();
    this.resetRigTransform();
    this.resetEngineScene();
    this.notifyStateChange();
  }

  public dispose(): void {
    if (this.disposed) return;
    this.disposed = true;

    cancelAnimationFrame(this.rafId);
    window.removeEventListener('resize', this.handleResize);
    this.controls.removeEventListener('start', this.handleControlsStart);

    const canvas = this.renderer.domElement;
    canvas.removeEventListener('pointerdown', this.handlePointerDown);
    canvas.removeEventListener('pointermove', this.handlePointerMove);
    canvas.removeEventListener('pointerup', this.handlePointerUp);
    canvas.removeEventListener('pointerleave', this.handlePointerUp);

    if (this.tabletopMesh) {
      this.scene.remove(this.tabletopMesh);
      this.tabletopMesh.geometry.dispose();
      (this.tabletopMesh.material as THREE.Material).dispose();
      this.tabletopMesh = null;
    }
    canvas.removeEventListener('pointercancel', this.handlePointerUp);

    this.disposeSimulationResources();

    if (this.terrainMesh) {
      this.worldRig.remove(this.terrainMesh);
      disposeTerrainMesh(this.terrainMesh);
      this.terrainMesh = null;
    }

    if (this.vesselHandle) {
      this.worldRig.remove(this.vesselHandle.group);
      this.vesselHandle.dispose();
      this.vesselHandle = null;
      this.vesselGlassObjects = [];
      this.vesselOpaqueObjects = [];
    }

    this.keyLight.shadow.map?.dispose();
    this.envTexture.dispose();
    this.controls.dispose();
    this.renderer.dispose();
    canvas.remove();
  }

  // ---------------------------------------------------------------------------
  // Internal Builders & Resource Lifecycle
  // ---------------------------------------------------------------------------

  private rebuildVessel(): void {
    if (this.vesselHandle) {
      this.worldRig.remove(this.vesselHandle.group);
      this.vesselHandle.dispose();
      this.vesselHandle = null;
    }

    this.vesselHandle = buildVesselGroup(this.vessel, this.cutaway);
    this.vesselHandle.setLedAccent(this.ledAccent);
    this.worldRig.add(this.vesselHandle.group);

    // Partition vessel children so opaque pedestals/caps/rods/LED ring render in bgTarget
    // (casting shadows & occluding water), while glass walls & rim lines render cleanly
    // on top of the SSFR composite, and vessel-led-light illuminates both passes.
    this.vesselGlassObjects = [];
    this.vesselOpaqueObjects = [];
    for (const child of this.vesselHandle.group.children) {
      if ((child as THREE.Light).isLight) {
        continue;
      }
      if (child.name === 'vessel-glass' || child.name === 'vessel-frame') {
        this.vesselGlassObjects.push(child);
      } else {
        this.vesselOpaqueObjects.push(child);
      }
    }
  }

  private rebuildTerrain(): void {
    if (this.terrainMesh) {
      this.worldRig.remove(this.terrainMesh);
      disposeTerrainMesh(this.terrainMesh);
      this.terrainMesh = null;
    }

    const mesh = buildTerrainMesh(this.vessel, this.terrain, this.cutaway, this.terrainMeshRes);
    if (mesh) {
      this.terrainMesh = mesh;
      this.worldRig.add(mesh);
    }
  }

  private disposeStorageAttribute(attr: THREE.BufferAttribute | null): void {
    if (!attr) return;
    const eventAttr = attr as unknown as {
      dispatchEvent?: (event: { type: string }) => void;
    };
    eventAttr.dispatchEvent?.({ type: 'dispose' });

    const backend = this.renderer.backend as unknown as InternalWebGPUBackend;
    const data = backend.get(attr);
    if (data?.buffer) {
      backend.destroyAttribute?.(attr);
    }
  }

  private disposeSimulationResources(): void {
    if (this.waterFluidPass) {
      this.waterFluidPass.dispose();
      this.waterFluidPass = null;
    }

    if (this.engine) {
      this.engine.dispose();
      this.engine = null;
    }

    if (this.sandMesh) {
      this.worldRig.remove(this.sandMesh);
      this.sandMesh.dispose();
      (this.sandMesh.material as THREE.Material).dispose();
      this.sandMesh = null;
    }

    if (this.waterDropletMesh) {
      this.worldRig.remove(this.waterDropletMesh);
      this.waterDropletMesh.dispose();
      (this.waterDropletMesh.material as THREE.Material).dispose();
      this.waterDropletMesh = null;
    }

    if (this.sandGeo) {
      this.sandGeo.dispose();
      this.sandGeo = null;
    }

    if (this.particleSphereGeo) {
      this.particleSphereGeo.dispose();
      this.particleSphereGeo = null;
    }

    if (this.marbleMesh) {
      this.worldRig.remove(this.marbleMesh);
      this.marbleMesh.dispose();
      this.marbleMesh.geometry.dispose();
      (this.marbleMesh.material as THREE.Material).dispose();
      this.marbleMesh = null;
    }

    this.disposeStorageAttribute(this.posRadAttr);
    this.disposeStorageAttribute(this.colMatAttr);
    this.disposeStorageAttribute(this.stateAttr);
    this.disposeStorageAttribute(this.marbleStateAttr);
    this.posRadAttr = null;
    this.colMatAttr = null;
    this.stateAttr = null;
    this.marbleStateAttr = null;
  }

  private rebuildSimulationResources(particleCount: number): void {
    this.disposeSimulationResources();

    // Create zero-copy shared GPU storage attributes
    const posRadAttr = new THREE.StorageInstancedBufferAttribute(
      new Float32Array(particleCount * 4),
      4,
    );
    const colMatAttr = new THREE.StorageInstancedBufferAttribute(
      new Float32Array(particleCount * 4),
      4,
    );
    const stateAttr = new THREE.StorageInstancedBufferAttribute(
      new Float32Array(particleCount * 4),
      4,
    );
    const marbleStateAttr = new THREE.StorageBufferAttribute(
      new Float32Array(MAX_MARBLES * 4 * 4),
      4,
    );

    const backend = this.renderer.backend as unknown as InternalWebGPUBackend;
    backend.createStorageAttribute(posRadAttr);
    backend.createStorageAttribute(colMatAttr);
    backend.createStorageAttribute(stateAttr);
    backend.createStorageAttribute(marbleStateAttr);

    const posRadBuffer = backend.get(posRadAttr).buffer;
    const colMatBuffer = backend.get(colMatAttr).buffer;
    const stateBuffer = backend.get(stateAttr).buffer;
    const marbleStateBuffer = backend.get(marbleStateAttr).buffer;

    if (!posRadBuffer || !colMatBuffer || !stateBuffer || !marbleStateBuffer) {
      throw new Error('Failed to allocate shared WebGPU storage buffers for simulation.');
    }

    this.posRadAttr = posRadAttr;
    this.colMatAttr = colMatAttr;
    this.stateAttr = stateAttr;
    this.marbleStateAttr = marbleStateAttr;

    // Decoupled fine display sand geometry (visualSubGrains micro-grains per physics particle)
    this.sandGeo = new THREE.OctahedronGeometry(1, 0);
    this.particleSphereGeo = new THREE.IcosahedronGeometry(1, 1);

    const displayedSandCount = particleCount * this.visualSubGrains;
    const sandMaterial = createSandMaterial(
      posRadAttr,
      colMatAttr,
      stateAttr,
      this.cutaway,
      this.visualSubGrains,
    );
    const sandMesh = new THREE.InstancedMesh(this.sandGeo, sandMaterial, displayedSandCount);
    fillIdentityInstanceMatrices(sandMesh);
    sandMesh.castShadow = true;
    sandMesh.receiveShadow = true;
    sandMesh.frustumCulled = false;
    sandMesh.name = 'sand-particles';
    this.sandMesh = sandMesh;
    this.worldRig.add(sandMesh);

    const dropletMaterial = createDropletWaterMaterial(
      posRadAttr,
      colMatAttr,
      stateAttr,
      this.cutaway,
    );
    const waterDropletMesh = new THREE.InstancedMesh(
      this.particleSphereGeo,
      dropletMaterial,
      particleCount,
    );
    fillIdentityInstanceMatrices(waterDropletMesh);
    waterDropletMesh.visible = this.fluidMode === 'droplets';
    waterDropletMesh.frustumCulled = false;
    waterDropletMesh.name = 'water-droplets';
    this.waterDropletMesh = waterDropletMesh;
    this.worldRig.add(waterDropletMesh);

    // Coupled 3D rigid-body marbles
    const marbleGeo = new THREE.SphereGeometry(1, 24, 18);
    const marbleMaterial = createMarbleMaterial(marbleStateAttr, this.cutaway);
    const marbleMesh = new THREE.InstancedMesh(marbleGeo, marbleMaterial, MAX_MARBLES);
    fillIdentityInstanceMatrices(marbleMesh);
    marbleMesh.castShadow = true;
    marbleMesh.receiveShadow = true;
    marbleMesh.frustumCulled = false;
    marbleMesh.visible = this.marblesEnabled;
    marbleMesh.name = 'marbles';
    this.marbleMesh = marbleMesh;
    this.worldRig.add(marbleMesh);

    // Initialize MLS-MPM GPU compute engine on shared buffers at active gridRes
    this.engine = new MlsMpmEngine(
      this.device,
      particleCount,
      {
        posRadBuffer,
        colMatBuffer,
        stateBuffer,
        marbleStateBuffer,
      },
      this.gridRes,
    );

    // Build SSFR pipeline if needed (with safe fallback to droplets)
    if (this.fluidMode === 'ssfr') {
      this.tryCreateWaterFluidPass();
    }
  }

  private tryCreateWaterFluidPass(): void {
    if (!this.posRadAttr || !this.stateAttr) return;
    if (this.waterFluidPass) {
      this.waterFluidPass.dispose();
      this.waterFluidPass = null;
    }

    const width = this.container.clientWidth || window.innerWidth;
    const height = this.container.clientHeight || window.innerHeight;
    try {
      this.waterFluidPass = new WaterFluidPass(
        this.renderer,
        width,
        height,
        this.particleCount,
        this.posRadAttr,
        this.stateAttr,
        this.cutaway,
        this.quality,
      );
    } catch (err) {
      console.warn('[GlassWorld] Failed to initialize SSFR WaterFluidPass; using droplets mode:', err);
      this.waterFluidPass = null;
      this.fluidMode = 'droplets';
      if (this.waterDropletMesh) {
        this.waterDropletMesh.visible = true;
      }
      this.notifyStateChange();
    }
  }

  private resetEngineScene(): void {
    if (!this.engine) return;
    this.updateLocalGravity();
    this.hasSeededMarbles = this.marblesEnabled;
    this.engine.resetScene({
      vessel: this.vessel,
      terrain: this.terrain,
      material: this.material,
      waterfallEnabled: this.waterfallEnabled,
      marblesEnabled: this.marblesEnabled,
      sisyphusEnabled: this.sisyphusEnabled,
    });
  }

  private resetRigTransform(): void {
    this.tiltXRad = 0;
    this.tiltZRad = 0;
    this.flipAngleCurrent = 0;
    this.flipAngleStart = 0;
    this.flipAngleTarget = 0;
    this.flipAnimElapsed = 0;
    this.flipAnimActive = false;
    this.worldRig.quaternion.identity();
    this.worldRig.updateMatrixWorld(true);
    this.updateLocalGravity();
  }

  private startCameraTransition(
    targetPos: readonly [number, number, number],
    targetKeyLightPos?: readonly [number, number, number],
  ): void {
    this.cameraStartPos.copy(this.camera.position);
    this.cameraTargetPos.set(targetPos[0], targetPos[1], targetPos[2]);
    this.controlsStartTarget.copy(this.controls.target);
    this.cameraLerpElapsed = 0;
    this.cameraLerpActive = true;

    if (targetKeyLightPos) {
      this.keyLightStartPos.copy(this.keyLight.position);
      this.keyLightTargetPos.set(
        targetKeyLightPos[0],
        targetKeyLightPos[1],
        targetKeyLightPos[2],
      );
      this.keyLightLerpActive = true;
    }
  }

  private notifyStateChange(): void {
    this.onStateChange?.(this.getState());
  }

  // ---------------------------------------------------------------------------
  // Frame Loop, Physics Rig Orientation & Rendering
  // ---------------------------------------------------------------------------

  private updateRigOrientation(dtSec: number): void {
    if (this.flipAnimActive) {
      this.flipAnimElapsed += dtSec;
      const rawT = Math.min(1.0, this.flipAnimElapsed / FLIP_DURATION_SEC);
      const eased = easeInOutCubic(rawT);
      this.flipAngleCurrent =
        this.flipAngleStart + (this.flipAngleTarget - this.flipAngleStart) * eased;
      if (rawT >= 1.0) {
        this.flipAngleCurrent = this.flipAngleTarget;
        this.flipAnimActive = false;
      }
    }

    this.tmpFlipQuat.setFromAxisAngle(Z_AXIS, this.flipAngleCurrent);
    this.tmpEuler.set(this.tiltXRad, 0, this.tiltZRad, 'XYZ');
    this.tmpTiltQuat.setFromEuler(this.tmpEuler);
    this.tmpTargetRigQuat.copy(this.tmpTiltQuat).multiply(this.tmpFlipQuat);

    const slerpAlpha = 1.0 - Math.exp(-14.0 * dtSec);
    this.worldRig.quaternion.slerp(this.tmpTargetRigQuat, slerpAlpha);
    this.worldRig.updateMatrixWorld(true);

    this.updateLocalGravity();
  }

  private updateLocalGravity(): void {
    if (!this.engine) return;
    this.tmpInvRigQuat.copy(this.worldRig.quaternion).invert();
    this.tmpLocalGravity.set(0, -GRAVITY_MAGNITUDE, 0).applyQuaternion(this.tmpInvRigQuat);
    this.engine.gravity = [
      this.tmpLocalGravity.x,
      this.tmpLocalGravity.y,
      this.tmpLocalGravity.z,
    ];
  }

  private updateCameraTransition(dtSec: number): void {
    if (!this.cameraLerpActive && !this.keyLightLerpActive) return;
    this.cameraLerpElapsed += dtSec;
    const t = Math.min(1.0, this.cameraLerpElapsed / CAMERA_LERP_DURATION_SEC);
    const eased = easeOutCubic(t);
    if (this.cameraLerpActive) {
      this.camera.position.lerpVectors(this.cameraStartPos, this.cameraTargetPos, eased);
      this.controls.target.lerpVectors(this.controlsStartTarget, WORLD_ORIGIN, eased);
    }
    if (this.keyLightLerpActive) {
      this.keyLight.position.lerpVectors(this.keyLightStartPos, this.keyLightTargetPos, eased);
    }
    if (t >= 1.0) {
      this.cameraLerpActive = false;
      this.keyLightLerpActive = false;
    }
  }

  private renderFrame(): void {
    if (this.fluidMode === 'ssfr' && this.waterFluidPass) {
      if (this.waterDropletMesh) {
        this.waterDropletMesh.visible = false;
      }

      const hiddenDuringOpaque: THREE.Object3D[] = [];
      if (this.waterDropletMesh) {
        hiddenDuringOpaque.push(this.waterDropletMesh);
      }
      for (let i = 0; i < this.vesselGlassObjects.length; i++) {
        hiddenDuringOpaque.push(this.vesselGlassObjects[i]);
      }

      try {
        this.waterFluidPass.render(this.scene, this.camera, this.worldRig, hiddenDuringOpaque);
        this.renderGlassOverlay();
        return;
      } catch (err) {
        console.warn('[GlassWorld] SSFR render failed, falling back to droplets mode:', err);
        this.waterFluidPass.dispose();
        this.waterFluidPass = null;
        this.fluidMode = 'droplets';
        if (this.waterDropletMesh) {
          this.waterDropletMesh.visible = true;
        }
        this.notifyStateChange();
      }
    }

    // Standard droplet rendering path
    if (this.waterDropletMesh) {
      this.waterDropletMesh.visible = true;
    }
    this.renderer.render(this.scene, this.camera);
  }

  /**
   * Renders transparent glass vessel walls & rim lines on top of the SSFR composite
   * without clearing color or depth, so glass depth-tests accurately against terrain,
   * sand, marbles, opaque vessel caps/pedestal, AND the SSFR water surface.
   */
  private renderGlassOverlay(): void {
    if (this.vesselGlassObjects.length === 0) return;

    const toHide: THREE.Object3D[] = [];
    if (this.sandMesh) toHide.push(this.sandMesh);
    if (this.waterDropletMesh) toHide.push(this.waterDropletMesh);
    if (this.marbleMesh) toHide.push(this.marbleMesh);
    if (this.terrainMesh) toHide.push(this.terrainMesh);
    for (let i = 0; i < this.vesselOpaqueObjects.length; i++) {
      toHide.push(this.vesselOpaqueObjects[i]);
    }

    const savedVis = new Array<boolean>(toHide.length);
    for (let i = 0; i < toHide.length; i++) {
      savedVis[i] = toHide[i].visible;
      toHide[i].visible = false;
    }

    const prevAutoClear = this.renderer.autoClear;
    const prevBackground = this.scene.background;

    try {
      // Nulling scene.background prevents WebGPURenderer's Background.update from setting
      // forceClear = true (which would wipe both color and depth even when autoClear is false).
      this.renderer.autoClear = false;
      this.scene.background = null;
      this.renderer.render(this.scene, this.camera);
    } finally {
      this.scene.background = prevBackground;
      this.renderer.autoClear = prevAutoClear;
      for (let i = 0; i < toHide.length; i++) {
        toHide[i].visible = savedVis[i];
      }
    }
  }

  private start(): void {
    this.startTimeMs = performance.now();
    this.lastFrameMs = this.startTimeMs;

    const tick = (now: number) => {
      if (this.disposed) return;
      this.rafId = requestAnimationFrame(tick);

      const dtMs = Math.min(50, Math.max(1, now - this.lastFrameMs));
      const dtSec = dtMs * 0.001;
      const elapsedSec = (now - this.startTimeMs) * 0.001;
      this.lastFrameMs = now;

      this.fpsFrames++;
      this.fpsAccumMs += dtMs;
      if (this.fpsAccumMs >= 500) {
        const fps = Math.round((this.fpsFrames * 1000) / this.fpsAccumMs);
        this.onStats?.({
          fps,
          particles: this.particleCount,
          displayedSandGrains: this.particleCount * this.visualSubGrains,
          gridRes: this.gridRes,
          fluidMode: this.fluidMode,
        });
        this.fpsFrames = 0;
        this.fpsAccumMs = 0;
      }

      // Decay pointer drag velocity smoothly when pointer is held still during active brush
      if (this.brushPointerActive && this.engine) {
        const idleMs = now - this.lastBrushTimeMs;
        if (idleMs > 32) {
          this.currentBrushLocalVel.multiplyScalar(0.65);
          this.engine.setBrushState(
            this.activeBrushTool,
            [
              this.currentBrushLocalPos.x,
              this.currentBrushLocalPos.y,
              this.currentBrushLocalPos.z,
            ],
            [
              this.currentBrushLocalVel.x,
              this.currentBrushLocalVel.y,
              this.currentBrushLocalVel.z,
            ],
            TOOL_BRUSH_RADIUS[this.activeBrushTool],
            true,
          );
        }
      }

      this.updateCameraTransition(dtSec);
      this.updateRigOrientation(dtSec);

      if (this.ledAccent) {
        this.vesselHandle?.updateLed(elapsedSec);
      }

      if (!this.paused && this.engine) {
        this.engine.step();
      }

      this.controls.update();
      this.renderFrame();
    };

    this.rafId = requestAnimationFrame(tick);
  }

  // ---------------------------------------------------------------------------
  // Interactive 3D Brush & Event Handlers
  // ---------------------------------------------------------------------------

  private projectPointerToLocalRig(event: PointerEvent, outLocal: THREE.Vector3): boolean {
    const rect = this.renderer.domElement.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return false;

    this.pointerNdc.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    this.pointerNdc.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;

    this.camera.getWorldDirection(this.brushPlaneNormal).negate();
    this.brushPlane.setFromNormalAndCoplanarPoint(this.brushPlaneNormal, WORLD_ORIGIN);
    this.raycaster.setFromCamera(this.pointerNdc, this.camera);

    if (!this.raycaster.ray.intersectPlane(this.brushPlane, this.brushWorldHit)) {
      return false;
    }

    this.worldRig.updateMatrixWorld(true);
    outLocal.copy(this.brushWorldHit);
    this.worldRig.worldToLocal(outLocal);

    outLocal.x = THREE.MathUtils.clamp(outLocal.x, -0.95, 0.95);
    outLocal.y = THREE.MathUtils.clamp(outLocal.y, -0.95, 0.95);
    outLocal.z = THREE.MathUtils.clamp(outLocal.z, -0.95, 0.95);
    return true;
  }

  private endBrushInteraction(): void {
    if (!this.brushPointerActive) return;

    if (this.brushPointerId !== null) {
      try {
        this.renderer.domElement.releasePointerCapture(this.brushPointerId);
      } catch {
        // Ignore if pointer capture was already released
      }
    }

    this.brushPointerActive = false;
    this.brushPointerId = null;
    this.currentBrushLocalVel.set(0, 0, 0);
    this.controls.enabled = true;

    this.engine?.setBrushState(
      this.tool,
      [0, 0, 0],
      [0, 0, 0],
      TOOL_BRUSH_RADIUS[this.tool],
      false,
    );
  }

  private readonly handleControlsStart = (): void => {
    this.cameraLerpActive = false;
  };

  private readonly handlePointerDown = (event: PointerEvent): void => {
    if (event.button !== 0 && event.pointerType === 'mouse') return;

    const chosenTool: InteractionToolId | null =
      this.tool !== 'orbit' ? this.tool : event.shiftKey ? 'sculpt' : null;
    if (!chosenTool) return;

    if (!this.projectPointerToLocalRig(event, this.currentBrushLocalPos)) {
      return;
    }

    this.cameraLerpActive = false;
    this.controls.enabled = false;
    this.brushPointerActive = true;
    this.brushPointerId = event.pointerId;
    this.activeBrushTool = chosenTool;
    this.lastBrushLocalPos.copy(this.currentBrushLocalPos);
    this.currentBrushLocalVel.set(0, 0, 0);
    this.lastBrushTimeMs = performance.now();

    try {
      this.renderer.domElement.setPointerCapture(event.pointerId);
    } catch {
      // Ignore pointer capture errors on unsupported synthetic events
    }

    this.engine?.setBrushState(
      chosenTool,
      [
        this.currentBrushLocalPos.x,
        this.currentBrushLocalPos.y,
        this.currentBrushLocalPos.z,
      ],
      [0, 0, 0],
      TOOL_BRUSH_RADIUS[chosenTool],
      true,
    );
  };

  private readonly handlePointerMove = (event: PointerEvent): void => {
    if (!this.brushPointerActive) return;
    if (this.brushPointerId !== null && event.pointerId !== this.brushPointerId) return;

    if (!this.projectPointerToLocalRig(event, this.currentBrushLocalPos)) {
      return;
    }

    const now = performance.now();
    const dtSec = Math.max(0.008, (now - this.lastBrushTimeMs) * 0.001);
    this.currentBrushLocalVel
      .subVectors(this.currentBrushLocalPos, this.lastBrushLocalPos)
      .divideScalar(dtSec);

    const speed = this.currentBrushLocalVel.length();
    if (speed > 14.0) {
      this.currentBrushLocalVel.multiplyScalar(14.0 / speed);
    }

    this.lastBrushLocalPos.copy(this.currentBrushLocalPos);
    this.lastBrushTimeMs = now;

    this.engine?.setBrushState(
      this.activeBrushTool,
      [
        this.currentBrushLocalPos.x,
        this.currentBrushLocalPos.y,
        this.currentBrushLocalPos.z,
      ],
      [
        this.currentBrushLocalVel.x,
        this.currentBrushLocalVel.y,
        this.currentBrushLocalVel.z,
      ],
      TOOL_BRUSH_RADIUS[this.activeBrushTool],
      true,
    );
  };

  private readonly handlePointerUp = (event: PointerEvent): void => {
    if (!this.brushPointerActive) return;
    if (this.brushPointerId !== null && event.pointerId !== this.brushPointerId) return;
    this.endBrushInteraction();
  };

  private readonly handleResize = (): void => {
    const width = this.container.clientWidth || window.innerWidth;
    const height = this.container.clientHeight || window.innerHeight;
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height);
    this.waterFluidPass?.resize(width, height);
  };
}
