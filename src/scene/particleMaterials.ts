import * as THREE from 'three/webgpu';
import type { UniformNode } from 'three/webgpu';
import {
  abs,
  cameraPosition,
  clamp,
  cos,
  cross,
  dot,
  float,
  instancedBufferAttribute,
  instanceIndex,
  max,
  mix,
  normalLocal,
  normalView,
  normalWorld,
  positionGeometry,
  positionLocal,
  positionViewDirection,
  positionWorld,
  pow,
  sin,
  smoothstep,
  step,
  storage,
  transformNormalToView,
  uint,
  uniform,
  vec3,
} from 'three/tsl';
import { MAX_MARBLES } from '../sim/sdfConfig.ts';

/**
 * Shared cutaway uniform nodes consumed identically by terrain, vessel glass,
 * particle materials, SSFR water pass, and GlassWorldApp.
 *
 * `uniform(0)` in Three.js r188 has type `UniformNode<'float'>` (with `.value: number`).
 */
export interface CutawayUniforms {
  enabled: UniformNode<'float'>;
  z: UniformNode<'float'>;
}

export function createCutawayUniforms(): CutawayUniforms {
  return {
    enabled: uniform(0),
    z: uniform(0),
  };
}

/**
 * Returns a boolean TSL mask node that keeps fragments unless cutaway is active
 * (`enabled > 0.5`) and `positionWorld.z > cutaway.z`.
 */
function buildCutawayMask(cutaway: CutawayUniforms) {
  return cutaway.enabled.greaterThan(0.5).and(positionWorld.z.greaterThan(cutaway.z)).not();
}

// Key light direction matching GlassWorldApp studio rig: normalize(3.5, 5.5, 4.0)
const KEY_LIGHT_DIR = vec3(0.45907, 0.72139, 0.52465);

/**
 * Tactile wet/dry granular sand material with:
 * - Zero-copy GPU attribute reading (`posRadAttr`, `colMatAttr`, `stateAttr`)
 * - Non-sand particle collapse (`state.x < 0.5` -> zero scale)
 * - Continuous live wetness darkening, roughness drop, and water-film clearcoat
 * - View-dependent sunlit silica micro-grain sparkle driven by `grainHash`
 * - Subtle height/cavity AO and grazing contrast
 * - World-space Z cutaway clipping
 */
export function createSandMaterial(
  posRadAttr: THREE.StorageInstancedBufferAttribute,
  colMatAttr: THREE.StorageInstancedBufferAttribute,
  stateAttr: THREE.StorageInstancedBufferAttribute,
  cutaway: CutawayUniforms,
  visualSubGrains = 1,
): THREE.MeshPhysicalNodeMaterial {
  const subCount = Math.max(1, Math.floor(visualSubGrains));
  const posRadBuf = storage(posRadAttr, 'vec4').toReadOnly();
  const colMatBuf = storage(colMatAttr, 'vec4').toReadOnly();
  const stateBuf = storage(stateAttr, 'vec4').toReadOnly();

  const pIdx = uint(instanceIndex).div(uint(subCount));
  const subIdx = float(uint(instanceIndex).mod(uint(subCount)));

  const posRad = posRadBuf.element(pIdx);
  const colMat = colMatBuf.element(pIdx);
  const state = stateBuf.element(pIdx);

  // state.x: 0.0 = water, 1.0 = sand
  const isSand = step(float(0.5), state.x);
  const wetness = clamp(state.y, float(0.0), float(1.0));
  // Kinetic sculpting sand sits at wetness ~0.44; keep it warm golden desert sand and darken above 0.48
  const wetVisual = smoothstep(float(0.48), float(0.95), wetness);
  const grainHash = clamp(state.w, float(0.0), float(1.0));

  const material = new THREE.MeshPhysicalNodeMaterial();

  // Decoupled ultra-fine visual sub-grains: well-distributed 3D spherical micro-cluster per particle
  const subAngle = grainHash.mul(6.2831853).add(subIdx.mul(2.3999632));
  const subElev = sin(subIdx.mul(4.13).add(grainHash.mul(23.7))).mul(0.68);
  const subScale = subCount > 1 ? float(0.33) : float(1.0);
  const subOffsetDist = subCount > 1 ? posRad.w.mul(0.72) : float(0.0);
  const subOffset = vec3(cos(subAngle), subElev, sin(subAngle)).mul(subOffsetDist);

  // Collapse water particles to zero scale so only sand grains rasterize
  const renderRadius = posRad.w.mul(subScale).mul(isSand);
  material.positionNode = positionLocal.mul(renderRadius).add(posRad.xyz).add(subOffset);

  // Deeper height/cavity AO so carved Sisyphus marble trenches pop dramatically under raking light
  const heightAO = mix(float(0.76), float(1.0), smoothstep(float(-0.85), float(0.65), posRad.y));
  const subTone = mix(float(0.92), float(1.08), sin(subIdx.mul(12.7).add(grainHash.mul(41.3))).mul(0.5).add(0.5));
  const grainTone = mix(float(0.93), float(1.07), grainHash).mul(subTone);

  // Grazing micro-contrast: dry sand catches slight dusty rim scatter; wet sand stays rich
  const ndotv = clamp(abs(dot(normalView, positionViewDirection)), float(0.0), float(1.0));
  const grazing = pow(float(1.0).sub(ndotv), float(2.2));
  const grazingContrast = mix(
    float(1.0).add(grazing.mul(0.09)),
    float(1.0).sub(grazing.mul(0.07)),
    wetVisual,
  );

  // Wet-sand darkening (water film suppresses diffuse backscatter)
  const wetDarken = mix(float(1.0), float(0.36), wetVisual);
  material.colorNode = colMat.xyz
    .mul(heightAO)
    .mul(grainTone)
    .mul(grazingContrast)
    .mul(wetDarken);

  // Wet-sand specular response: matte dry silica -> slick wet film with clearcoat
  material.roughnessNode = mix(float(0.88), float(0.16), wetVisual);
  material.metalnessNode = float(0.02);
  material.clearcoatNode = mix(float(0.0), float(0.85), wetVisual);
  material.clearcoatRoughnessNode = mix(float(0.45), float(0.12), wetVisual);

  // Sparkling silica micro-grain glints (crisp view-dependent sunlit quartz flecks on dry sand)
  const sparkleHash = grainHash.add(subIdx.mul(0.3183)).fract();
  const microFacet = vec3(
    sin(sparkleHash.mul(47.31).add(0.4)),
    cos(sparkleHash.mul(73.19).add(1.2)).mul(0.6).add(0.4),
    sin(sparkleHash.mul(29.87).add(2.3)),
  );
  const facetNormal = normalWorld.add(microFacet.mul(0.42)).normalize();
  const viewDirWorld = cameraPosition.sub(positionWorld).normalize();
  const halfVec = KEY_LIGHT_DIR.add(viewDirWorld).normalize();
  const glintAlign = max(dot(facetNormal, halfVec), float(0.0));
  const glintGate = step(float(0.58), sparkleHash);
  const dryBoost = mix(float(1.0), float(0.22), wetVisual);
  const sunFacing = smoothstep(float(0.0), float(0.35), dot(normalWorld, KEY_LIGHT_DIR));
  const sparkle = pow(glintAlign, float(92.0)).mul(glintGate).mul(dryBoost).mul(sunFacing).mul(0.52);

  material.emissiveNode = vec3(1.0, 0.94, 0.80).mul(sparkle);

  const cutawayMask = buildCutawayMask(cutaway);
  material.maskNode = cutawayMask;
  material.maskShadowNode = cutawayMask;

  return material;
}

/**
 * Fallback glossy droplet water material (used when fluid mode is `'droplets'` or on low tier).
 * Collapses sand particles (`state.x >= 0.5`) to zero scale and shades water with clearcoat,
 * crystal-blue color, aerated white foam from `state.z`, and cutaway clipping.
 */
export function createDropletWaterMaterial(
  posRadAttr: THREE.StorageInstancedBufferAttribute,
  colMatAttr: THREE.StorageInstancedBufferAttribute,
  stateAttr: THREE.StorageInstancedBufferAttribute,
  cutaway: CutawayUniforms,
): THREE.MeshPhysicalNodeMaterial {
  const posRad = instancedBufferAttribute<'vec4'>(posRadAttr, 'vec4');
  const colMat = instancedBufferAttribute<'vec4'>(colMatAttr, 'vec4');
  const state = instancedBufferAttribute<'vec4'>(stateAttr, 'vec4');

  const isWater = float(1.0).sub(step(float(0.5), state.x));
  const foam = clamp(state.z, float(0.0), float(1.0));

  const material = new THREE.MeshPhysicalNodeMaterial();

  const renderRadius = posRad.w.mul(0.72).mul(isWater);
  material.positionNode = positionLocal.mul(renderRadius).add(posRad.xyz);

  // Crystal-blue liquid blended smoothly toward aerated white spray foam at high splash speeds
  const crystalBase = mix(vec3(0.10, 0.56, 0.84), colMat.xyz, float(0.45));
  const foamTint = vec3(0.93, 0.97, 1.0);
  material.colorNode = mix(crystalBase, foamTint, foam.mul(0.82));

  material.roughnessNode = mix(float(0.06), float(0.38), foam);
  material.metalnessNode = float(0.04);
  material.clearcoatNode = mix(float(1.0), float(0.3), foam);
  material.clearcoatRoughnessNode = float(0.04);

  // Crisp Fresnel aqua-white rim gleam + soft foam scatter
  const ndotv = clamp(abs(dot(normalView, positionViewDirection)), float(0.0), float(1.0));
  const fresnel = pow(float(1.0).sub(ndotv), float(3.2));
  material.emissiveNode = vec3(0.18, 0.58, 0.85)
    .mul(fresnel)
    .mul(0.32)
    .add(vec3(0.22, 0.25, 0.28).mul(foam));

  const cutawayMask = buildCutawayMask(cutaway);
  material.maskNode = cutawayMask;
  material.maskShadowNode = cutawayMask;

  return material;
}

/**
 * Coupled 3D rigid-body marble material reading directly from `MlsMpmEngine`'s
 * zero-copy `marbleStateBuffer` (`4 * MAX_MARBLES` vec4s):
 *   - `[0 .. MAX_MARBLES-1]`:             `posRad`  (`xyz` world pos, `w` radius; `<= 0` inactive)
 *   - `[MAX_MARBLES .. 2*MAX_MARBLES-1]`: `rotQuat` (`xyzw` unit quaternion)
 *   - `[3*MAX_MARBLES .. 4*MAX_MARBLES-1]`: `angMat` (`xyz` angVel, `w` matType `0` steel / `1` glass)
 *
 * Rotates both `positionLocal` and `normalLocal` by `rotQuat` (Hamilton formula) and adds
 * subtle body-space surface cues (machined steel grain vs hand-blown cat's-eye crystal swirl)
 * so 3D rolling motion is immediately visible.
 */
export function createMarbleMaterial(
  marbleStateAttr: THREE.StorageBufferAttribute | THREE.StorageInstancedBufferAttribute,
  cutaway: CutawayUniforms,
): THREE.MeshPhysicalNodeMaterial {
  const marbleBuf = storage(marbleStateAttr, 'vec4').toReadOnly();

  const posRad = marbleBuf.element(instanceIndex);
  const rotQuat = marbleBuf.element(instanceIndex.add(MAX_MARBLES));
  const angMat = marbleBuf.element(instanceIndex.add(MAX_MARBLES * 3));

  // Standard Hamilton quaternion rotation: v' = v + 2 * cross(q.xyz, cross(q.xyz, v) + q.w * v)
  const qv = rotQuat.xyz;
  const qw = rotQuat.w;

  const posCross = cross(qv, positionLocal).add(positionLocal.mul(qw));
  const rotatedPos = positionLocal.add(cross(qv, posCross).mul(2.0));

  const normCross = cross(qv, normalLocal).add(normalLocal.mul(qw));
  const rotatedNormal = normalLocal.add(cross(qv, normCross).mul(2.0)).normalize();

  const activeRadius = max(posRad.w, float(0.0));
  const isGlass = step(float(0.5), angMat.w);

  const material = new THREE.MeshPhysicalNodeMaterial();
  material.positionNode = rotatedPos.mul(activeRadius).add(posRad.xyz);
  material.normalNode = transformNormalToView(rotatedNormal).normalize();

  // Body-space markings in unit-sphere geometry coordinates so rolling spin reads cleanly
  const steelBands = sin(positionGeometry.y.mul(22.0)).mul(0.04).add(1.0);
  const steelMeridian = smoothstep(float(0.92), float(0.99), abs(positionGeometry.x)).mul(0.06);
  const steelColor = vec3(0.84, 0.87, 0.92).mul(steelBands).sub(vec3(steelMeridian));

  // Hand-blown glass cat's-eye ribbon swirl in unit-sphere body coordinates
  const swirlWave = sin(
    positionGeometry.x
      .mul(7.0)
      .add(sin(positionGeometry.y.mul(5.0)).mul(1.8))
      .add(positionGeometry.z.mul(4.5)),
  );
  const ribbon = smoothstep(float(0.25), float(0.85), swirlWave);
  const glassColor = mix(vec3(0.26, 0.72, 0.86), vec3(0.68, 0.96, 1.0), ribbon);

  material.colorNode = mix(steelColor, glassColor, isGlass);
  material.metalnessNode = mix(float(0.96), float(0.08), isGlass);
  material.roughnessNode = mix(float(0.08), float(0.04), isGlass);
  material.clearcoatNode = mix(float(0.22), float(1.0), isGlass);
  material.clearcoatRoughnessNode = mix(float(0.12), float(0.03), isGlass);

  // Luminous aqua-teal Fresnel rim glow on crystal glass marbles
  const ndotv = clamp(abs(dot(normalView, positionViewDirection)), float(0.0), float(1.0));
  const fresnel = pow(float(1.0).sub(ndotv), float(2.8));
  const glassGlow = vec3(0.42, 0.90, 1.0)
    .mul(fresnel.mul(0.75).add(ribbon.mul(0.14)))
    .mul(isGlass);
  material.emissiveNode = glassGlow;

  // Discard inactive slots (`posRad.w <= 0`) and cutaway-clipped front half
  const isActive = posRad.w.greaterThan(0.0001);
  const cutawayMask = buildCutawayMask(cutaway).and(isActive);
  material.maskNode = cutawayMask;
  material.maskShadowNode = cutawayMask;

  return material;
}
