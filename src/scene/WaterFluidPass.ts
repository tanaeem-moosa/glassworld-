import * as THREE from 'three/webgpu';
import type { Node } from 'three/webgpu';
import {
  abs,
  cameraFar,
  cameraNear,
  cameraProjectionMatrix,
  cameraWorldMatrix,
  clamp,
  cross,
  Discard,
  dot,
  exp,
  float,
  Fn,
  If,
  instancedBufferAttribute,
  int,
  Loop,
  max,
  mix,
  modelViewMatrix,
  normalize,
  perspectiveDepthToViewZ,
  positionGeometry,
  pow,
  reflect,
  select,
  smoothstep,
  sqrt,
  step,
  texture,
  uniform,
  uv,
  varying,
  vec2,
  vec3,
  vec4,
  viewportUV,
  viewZToPerspectiveDepth,
} from 'three/tsl';
import { getQualityTier, type QualityTierId } from '../sim/materials.ts';
import type { CutawayUniforms } from './particleMaterials.ts';

// Clear sentinel linear distance for empty (non-water) pixels in waterDepthTarget
const EMPTY_DEPTH_SENTINEL = 1000.0;

// Splat radius multipliers relative to posRad.w (~0.0135..0.0185 in world space)
const DEPTH_SPLAT_SCALE = 1.48;
const THICKNESS_SPLAT_SCALE = 1.85;
const THICKNESS_WEIGHT = 0.048;

// Studio lighting directions matching GlassWorldApp (normalized world space)
const KEY_LIGHT_DIR = vec3(0.45907, 0.72139, 0.52465);
const RIM_LIGHT_DIR = vec3(-0.70353, 0.35176, -0.61559);

/**
 * Full Screen-Space Refractive Fluid Rendering (SSFR) pipeline built cleanly on
 * Three.js r188 `RenderTarget`, `DepthTexture`, `QuadMesh`, and `NodeMaterial`.
 *
 * Passes per frame:
 *  1. Opaque scene -> `bgTarget` (`HalfFloatType` linear HDR + `DepthTexture`)
 *  2. Water depth splats (sphere-impostor billboards synced to `worldRig`) -> `waterDepthTarget`
 *  3. Water additive optical thickness splats (occluded against `bgTarget.depthTexture`) -> `waterThicknessTarget`
 *  4. Separable depth-aware bilateral blur (H -> `blurTempTarget`, V -> `blurDepthTarget`)
 *  5. Refractive fluid composite -> screen (`renderer.setRenderTarget(null)`) with Beer-Lambert
 *     absorption, guarded refraction, Schlick Fresnel + studio sky reflections, key/rim specular,
 *     waterfall spray foam, edge AA, and accurate `depthNode` write so transparent glass vessel
 *     overlays rendered afterward depth-test cleanly against both opaque geometry and water.
 */
export class WaterFluidPass {
  private readonly renderer: THREE.WebGPURenderer;

  // Render targets
  private readonly bgTarget: THREE.RenderTarget;
  private readonly waterDepthTarget: THREE.RenderTarget;
  private readonly waterThicknessTarget: THREE.RenderTarget;
  private readonly blurTempTarget: THREE.RenderTarget;
  private readonly blurDepthTarget: THREE.RenderTarget;

  // Water splat scenes (synced to worldRig transform every frame)
  private readonly waterDepthScene: THREE.Scene;
  private readonly waterDepthRoot: THREE.Group;
  private readonly waterDepthMesh: THREE.InstancedMesh;
  private readonly waterThicknessScene: THREE.Scene;
  private readonly waterThicknessRoot: THREE.Group;
  private readonly waterThicknessMesh: THREE.InstancedMesh;
  private readonly billboardGeo: THREE.PlaneGeometry;

  // Fullscreen passes
  private readonly blurHQuad: THREE.QuadMesh;
  private readonly blurVQuad: THREE.QuadMesh;
  private readonly compositeQuad: THREE.QuadMesh;

  // Materials (tracked for clean disposal)
  private readonly waterDepthMaterial: THREE.NodeMaterial;
  private readonly waterThicknessMaterial: THREE.NodeMaterial;
  private readonly blurHMaterial: THREE.NodeMaterial;
  private readonly blurVMaterial: THREE.NodeMaterial;
  private readonly compositeMaterial: THREE.NodeMaterial;

  // Dynamic uniforms updated per frame / resize / quality change
  private readonly uTexelSize = uniform(new THREE.Vector2(1 / 1280, 1 / 720));
  private readonly uBlurRadius = uniform(7, 'int');
  private readonly uBlurStepScale = uniform(1.35);
  private readonly uCamNear = uniform(0.1);
  private readonly uCamFar = uniform(50.0);
  private readonly uTanHalfFov = uniform(Math.tan(THREE.MathUtils.degToRad(40) * 0.5));
  private readonly uAspect = uniform(16 / 9);
  private readonly uCameraWorldMatrix = uniform(new THREE.Matrix4());

  // Reusable scratch objects (zero per-frame allocations)
  private readonly savedClearColor = new THREE.Color();
  private readonly depthClearColor = new THREE.Color(EMPTY_DEPTH_SENTINEL, 0, 0);
  private readonly zeroClearColor = new THREE.Color(0, 0, 0);
  private readonly tmpPos = new THREE.Vector3();
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpScale = new THREE.Vector3();

  private rtWidth: number;
  private rtHeight: number;
  private fluidWidth: number;
  private fluidHeight: number;
  private ssfrScale: number;

  constructor(
    renderer: THREE.WebGPURenderer,
    width: number,
    height: number,
    particleCount: number,
    posRadAttr: THREE.StorageInstancedBufferAttribute,
    stateAttr: THREE.StorageInstancedBufferAttribute,
    cutaway: CutawayUniforms,
    quality: QualityTierId,
  ) {
    this.renderer = renderer;

    const dpr = renderer.getPixelRatio();
    this.rtWidth = Math.max(1, Math.floor(width * dpr));
    this.rtHeight = Math.max(1, Math.floor(height * dpr));
    this.ssfrScale = getQualityTier(quality).ssfrScale;
    this.fluidWidth = Math.max(1, Math.round(this.rtWidth * this.ssfrScale));
    this.fluidHeight = Math.max(1, Math.round(this.rtHeight * this.ssfrScale));
    this.uTexelSize.value.set(1 / this.fluidWidth, 1 / this.fluidHeight);

    // 1. Opaque scene render target (linear HDR + hardware depth texture)
    const bgDepthTexture = new THREE.DepthTexture(this.rtWidth, this.rtHeight);
    bgDepthTexture.minFilter = THREE.NearestFilter;
    bgDepthTexture.magFilter = THREE.NearestFilter;
    this.bgTarget = new THREE.RenderTarget(this.rtWidth, this.rtHeight, {
      type: THREE.HalfFloatType,
      format: THREE.RGBAFormat,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      depthBuffer: true,
      stencilBuffer: false,
      depthTexture: bgDepthTexture,
    });
    this.bgTarget.texture.name = 'SSFR_BgColor';

    // 2. Water depth target: RGBA16F = (linearViewDist, foamSpeed, coverage=1, 1) — scaled by ssfrScale
    this.waterDepthTarget = new THREE.RenderTarget(this.fluidWidth, this.fluidHeight, {
      type: THREE.HalfFloatType,
      format: THREE.RGBAFormat,
      minFilter: THREE.NearestFilter,
      magFilter: THREE.NearestFilter,
      depthBuffer: true,
      stencilBuffer: false,
    });
    this.waterDepthTarget.texture.name = 'SSFR_WaterDepth';

    // 3. Water additive thickness target: RGBA16F = (opticalThickness, foamAccum, 0, 1)
    this.waterThicknessTarget = new THREE.RenderTarget(this.fluidWidth, this.fluidHeight, {
      type: THREE.HalfFloatType,
      format: THREE.RGBAFormat,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      depthBuffer: false,
      stencilBuffer: false,
    });
    this.waterThicknessTarget.texture.name = 'SSFR_WaterThickness';

    // 4. Separable bilateral blur ping-pong targets
    this.blurTempTarget = new THREE.RenderTarget(this.fluidWidth, this.fluidHeight, {
      type: THREE.HalfFloatType,
      format: THREE.RGBAFormat,
      minFilter: THREE.NearestFilter,
      magFilter: THREE.NearestFilter,
      depthBuffer: false,
      stencilBuffer: false,
    });
    this.blurTempTarget.texture.name = 'SSFR_BlurTemp';

    this.blurDepthTarget = new THREE.RenderTarget(this.fluidWidth, this.fluidHeight, {
      type: THREE.HalfFloatType,
      format: THREE.RGBAFormat,
      minFilter: THREE.NearestFilter,
      magFilter: THREE.NearestFilter,
      depthBuffer: false,
      stencilBuffer: false,
    });
    this.blurDepthTarget.texture.name = 'SSFR_BlurDepth';

    // Shared unit billboard quad geometry: positionLocal.xy in [-1, 1]^2
    this.billboardGeo = new THREE.PlaneGeometry(2, 2);

    // Build water depth splat material & scene
    this.waterDepthMaterial = this.createWaterDepthMaterial(posRadAttr, stateAttr, cutaway);
    this.waterDepthMesh = new THREE.InstancedMesh(
      this.billboardGeo,
      this.waterDepthMaterial,
      particleCount,
    );
    this.waterDepthMesh.frustumCulled = false;
    WaterFluidPass.fillIdentityInstanceMatrices(this.waterDepthMesh);
    this.waterDepthRoot = new THREE.Group();
    this.waterDepthRoot.add(this.waterDepthMesh);
    this.waterDepthScene = new THREE.Scene();
    this.waterDepthScene.add(this.waterDepthRoot);

    // Build water thickness splat material & scene
    this.waterThicknessMaterial = this.createWaterThicknessMaterial(
      posRadAttr,
      stateAttr,
      cutaway,
      bgDepthTexture,
    );
    this.waterThicknessMesh = new THREE.InstancedMesh(
      this.billboardGeo,
      this.waterThicknessMaterial,
      particleCount,
    );
    this.waterThicknessMesh.frustumCulled = false;
    WaterFluidPass.fillIdentityInstanceMatrices(this.waterThicknessMesh);
    this.waterThicknessRoot = new THREE.Group();
    this.waterThicknessRoot.add(this.waterThicknessMesh);
    this.waterThicknessScene = new THREE.Scene();
    this.waterThicknessScene.add(this.waterThicknessRoot);

    // Separable depth-aware bilateral blur passes (Horizontal + Vertical)
    this.blurHMaterial = this.createBilateralBlurMaterial(
      this.waterDepthTarget.texture,
      new THREE.Vector2(1, 0),
    );
    this.blurVMaterial = this.createBilateralBlurMaterial(
      this.blurTempTarget.texture,
      new THREE.Vector2(0, 1),
    );
    this.blurHQuad = new THREE.QuadMesh(this.blurHMaterial);
    this.blurHQuad.name = 'SSFR_BlurH';
    this.blurVQuad = new THREE.QuadMesh(this.blurVMaterial);
    this.blurVQuad.name = 'SSFR_BlurV';

    // Final refractive fluid composite pass -> screen
    this.compositeMaterial = this.createCompositeMaterial(
      this.bgTarget.texture,
      bgDepthTexture,
      this.blurDepthTarget.texture,
      this.waterThicknessTarget.texture,
    );
    this.compositeQuad = new THREE.QuadMesh(this.compositeMaterial);
    this.compositeQuad.name = 'SSFR_Composite';

    this.setQuality(quality);
  }

  /**
   * Builds the camera-aligned sphere-impostor water depth material.
   * Writes linear camera-space distance (`-surfViewPos.z`), `foamSpeed`, and coverage `1.0`,
   * with exact sphere-surface hardware `depthNode` for nearest-surface depth testing.
   */
  private createWaterDepthMaterial(
    posRadAttr: THREE.StorageInstancedBufferAttribute,
    stateAttr: THREE.StorageInstancedBufferAttribute,
    cutaway: CutawayUniforms,
  ): THREE.NodeMaterial {
    const posRad = instancedBufferAttribute<'vec4'>(posRadAttr, 'vec4');
    const state = instancedBufferAttribute<'vec4'>(stateAttr, 'vec4');

    const isWater = float(1.0).sub(step(float(0.5), state.x));
    const splatRadius = posRad.w.mul(DEPTH_SPLAT_SCALE).mul(isWater);

    // Particle center in camera view space (automatically includes worldRig transform!)
    const centerView = modelViewMatrix.mul(vec4(posRad.xyz, 1.0)).xyz;
    const billboardViewPos = vec3(
      centerView.xy.add(positionGeometry.xy.mul(splatRadius)),
      centerView.z,
    );

    const vQuadPos = varying(positionGeometry.xy, 'vWaterDepthQuad');
    const vCenterView = varying(centerView, 'vWaterDepthCenterView');
    const vSplatRadius = varying(splatRadius, 'vWaterDepthRadius');
    const vFoam = varying(clamp(state.z, float(0.0), float(1.0)), 'vWaterDepthFoam');

    const material = new THREE.NodeMaterial();
    material.fog = false;
    material.lights = false;
    material.depthTest = true;
    material.depthWrite = true;
    material.side = THREE.DoubleSide;

    material.vertexNode = cameraProjectionMatrix.mul(vec4(billboardViewPos, 1.0));

    // Shared sphere-impostor view-space surface point
    const r2 = dot(vQuadPos, vQuadPos);
    const nz = sqrt(max(float(0.0), float(1.0).sub(r2)));
    const surfViewPos = vec3(
      vCenterView.xy.add(vQuadPos.mul(vSplatRadius)),
      vCenterView.z.add(nz.mul(vSplatRadius)),
    );

    material.depthNode = clamp(
      viewZToPerspectiveDepth(surfViewPos.z, cameraNear, cameraFar),
      float(0.0),
      float(1.0),
    );

    material.fragmentNode = Fn(() => {
      If(vSplatRadius.lessThanEqual(0.0001).or(r2.greaterThan(1.0)), () => {
        Discard();
      });

      // Exact world-space cutaway clipping on the sphere impostor surface
      const surfWorldPos = cameraWorldMatrix.mul(vec4(surfViewPos, 1.0)).xyz;
      If(cutaway.enabled.greaterThan(0.5).and(surfWorldPos.z.greaterThan(cutaway.z)), () => {
        Discard();
      });

      const linearDist = surfViewPos.z.negate();
      return vec4(linearDist, vFoam, float(1.0), float(1.0));
    })();

    return material;
  }

  /**
   * Builds the additive soft radial splat material accumulating optical thickness (`R`)
   * and splash foam weight (`G`), manually depth-tested against opaque `bgDepthTexture`
   * so water hidden behind cliffs, sand mounds, or marbles does not thicken foreground water.
   */
  private createWaterThicknessMaterial(
    posRadAttr: THREE.StorageInstancedBufferAttribute,
    stateAttr: THREE.StorageInstancedBufferAttribute,
    cutaway: CutawayUniforms,
    bgDepthTexture: THREE.DepthTexture,
  ): THREE.NodeMaterial {
    const posRad = instancedBufferAttribute<'vec4'>(posRadAttr, 'vec4');
    const state = instancedBufferAttribute<'vec4'>(stateAttr, 'vec4');

    const isWater = float(1.0).sub(step(float(0.5), state.x));
    const splatRadius = posRad.w.mul(THICKNESS_SPLAT_SCALE).mul(isWater);

    const centerView = modelViewMatrix.mul(vec4(posRad.xyz, 1.0)).xyz;
    const billboardViewPos = vec3(
      centerView.xy.add(positionGeometry.xy.mul(splatRadius)),
      centerView.z,
    );

    const vQuadPos = varying(positionGeometry.xy, 'vWaterThickQuad');
    const vCenterView = varying(centerView, 'vWaterThickCenterView');
    const vSplatRadius = varying(splatRadius, 'vWaterThickRadius');
    const vFoam = varying(clamp(state.z, float(0.0), float(1.0)), 'vWaterThickFoam');

    const material = new THREE.NodeMaterial();
    material.fog = false;
    material.lights = false;
    material.depthTest = false;
    material.depthWrite = false;
    material.transparent = true;
    material.blending = THREE.AdditiveBlending;
    material.side = THREE.DoubleSide;

    material.vertexNode = cameraProjectionMatrix.mul(vec4(billboardViewPos, 1.0));

    material.fragmentNode = Fn(() => {
      const r2 = dot(vQuadPos, vQuadPos);
      If(vSplatRadius.lessThanEqual(0.0001).or(r2.greaterThan(1.0)), () => {
        Discard();
      });

      const nz = sqrt(max(float(0.0), float(1.0).sub(r2)));
      const surfViewPos = vec3(
        vCenterView.xy.add(vQuadPos.mul(vSplatRadius)),
        vCenterView.z.add(nz.mul(vSplatRadius)),
      );

      // Cutaway check in world space
      const surfWorldPos = cameraWorldMatrix.mul(vec4(surfViewPos, 1.0)).xyz;
      If(cutaway.enabled.greaterThan(0.5).and(surfWorldPos.z.greaterThan(cutaway.z)), () => {
        Discard();
      });

      // Manual occlusion test against opaque scene depth (WebGPU viewportUV is top-down, matching DepthTexture).
      // Explicit mip level 0 emits textureSampleLevel / textureLoad, which is valid in non-uniform control flow after Discard().
      const bgRawDepth = texture(bgDepthTexture, viewportUV, 0).r;
      const bgDist = perspectiveDepthToViewZ(bgRawDepth, this.uCamNear, this.uCamFar).negate();
      const surfDist = surfViewPos.z.negate();
      If(surfDist.greaterThan(bgDist.add(0.015)), () => {
        Discard();
      });

      // Smooth parabolic kernel: (1 - r^2) gives soft, banding-free optical thickness
      const contrib = float(1.0).sub(r2).mul(THICKNESS_WEIGHT);
      return vec4(contrib, vFoam.mul(contrib), float(0.0), float(1.0));
    })();

    return material;
  }

  /**
   * Builds one directional pass of the separable depth-aware bilateral filter.
   * Smooths `waterDepth.r` and `foam.g` over water pixels while preserving crisp silhouettes
   * via `exp(-|dz| * sharpness)` + Gaussian spatial falloff.
   */
  private createBilateralBlurMaterial(
    inputTexture: THREE.Texture,
    axis: THREE.Vector2,
  ): THREE.NodeMaterial {
    const dirNode = vec2(axis.x, axis.y);

    const material = new THREE.NodeMaterial();
    material.fog = false;
    material.lights = false;
    material.depthTest = false;
    material.depthWrite = false;

    material.fragmentNode = Fn(() => {
      const uvNode = uv();
      const center = texture(inputTexture, uvNode, 0).toVar();

      // Empty background pixel — pass through untouched for crisp silhouettes
      const hasWater = center.b.greaterThan(0.5);
      const outColor = center.toVar();

      If(hasWater, () => {
        const radiusF = max(float(this.uBlurRadius), float(1.0));
        const invTwoSigmaSpace2 = float(-0.5).div(
          radiusF.mul(0.52).mul(radiusF.mul(0.52)).add(0.001),
        );
        // Range sharpness preserves depth discontinuities (~0.06..0.10 world units) cleanly
        const depthSharpness = float(18.0);

        const depthSum = center.r.toVar();
        const foamSum = center.g.toVar();
        const weightSum = float(1.0).toVar();

        const stepVec = dirNode.mul(this.uTexelSize).mul(this.uBlurStepScale);

        Loop({ start: int(1), end: this.uBlurRadius, condition: '<=' }, ({ i }) => {
          const fi = float(i);
          const wSpatial = exp(fi.mul(fi).mul(invTwoSigmaSpace2));
          const offset = stepVec.mul(fi);

          // Positive tap (explicit level 0 for WGSL non-uniform control flow safety)
          const uvPos = clamp(uvNode.add(offset), vec2(0.001), vec2(0.999));
          const sPos = texture(inputTexture, uvPos, 0);
          const validPos = step(float(0.5), sPos.b);
          const dzPos = abs(sPos.r.sub(center.r));
          const wPos = wSpatial.mul(exp(dzPos.mul(depthSharpness).negate())).mul(validPos);
          depthSum.addAssign(sPos.r.mul(wPos));
          foamSum.addAssign(sPos.g.mul(wPos));
          weightSum.addAssign(wPos);

          // Negative tap (explicit level 0 for WGSL non-uniform control flow safety)
          const uvNeg = clamp(uvNode.sub(offset), vec2(0.001), vec2(0.999));
          const sNeg = texture(inputTexture, uvNeg, 0);
          const validNeg = step(float(0.5), sNeg.b);
          const dzNeg = abs(sNeg.r.sub(center.r));
          const wNeg = wSpatial.mul(exp(dzNeg.mul(depthSharpness).negate())).mul(validNeg);
          depthSum.addAssign(sNeg.r.mul(wNeg));
          foamSum.addAssign(sNeg.g.mul(wNeg));
          weightSum.addAssign(wNeg);
        });

        const invW = float(1.0).div(max(weightSum, float(0.0001)));
        outColor.assign(vec4(depthSum.mul(invW), foamSum.mul(invW), float(1.0), float(1.0)));
      });

      return outColor;
    })();

    return material;
  }

  /**
   * Builds the final screen-space refractive fluid composite material.
   * Outputs raw linear HDR color directly to WebGPURenderer's default framebuffer target
   * (so WebGPURenderer applies ACESFilmic tone mapping + sRGB encoding exactly once),
   * and writes accurate hardware depth via `depthNode` for subsequent transparent glass overlays.
   */
  private createCompositeMaterial(
    bgColorTexture: THREE.Texture,
    bgDepthTexture: THREE.DepthTexture,
    waterDepthTexture: THREE.Texture,
    waterThicknessTexture: THREE.Texture,
  ): THREE.NodeMaterial {
    const material = new THREE.NodeMaterial();
    material.fog = false;
    material.lights = false;
    material.depthTest = false;
    material.depthWrite = true;

    // Reconstruct camera view-space position from top-down QuadMesh UV + linear distance (>0)
    const uvToViewPos = (sampleUV: Node<'vec2'>, linearDist: Node<'float'>) => {
      const ndcX = sampleUV.x.mul(2.0).sub(1.0);
      // QuadGeometry in WebGPU r188 has uv.y = 0 at TOP (ndcY = +1) and uv.y = 1 at BOTTOM (ndcY = -1)
      const ndcY = float(1.0).sub(sampleUV.y.mul(2.0));
      return vec3(
        ndcX.mul(this.uAspect).mul(this.uTanHalfFov).mul(linearDist),
        ndcY.mul(this.uTanHalfFov).mul(linearDist),
        linearDist.negate(),
      );
    };

    // Shared depth lookup for both fragmentNode and depthNode
    const uvBase = uv();
    const bgRawDepthBase = texture(bgDepthTexture, uvBase, 0).r;
    const bgDistBase = perspectiveDepthToViewZ(bgRawDepthBase, this.uCamNear, this.uCamFar).negate();
    const waterSampleBase = texture(waterDepthTexture, uvBase, 0);
    const waterDistBase = waterSampleBase.r;
    const hasWaterBase = waterSampleBase.b
      .greaterThan(0.5)
      .and(waterDistBase.lessThan(bgDistBase.add(0.012)));

    const waterClipDepth = clamp(
      viewZToPerspectiveDepth(waterDistBase.negate(), this.uCamNear, this.uCamFar),
      float(0.0),
      float(1.0),
    );
    material.depthNode = select(hasWaterBase, waterClipDepth, bgRawDepthBase);

    material.fragmentNode = Fn(() => {
      const uvNode = uv();
      const bgSample = texture(bgColorTexture, uvNode, 0);
      const bgRawDepth = texture(bgDepthTexture, uvNode, 0).r;
      const bgDist = perspectiveDepthToViewZ(bgRawDepth, this.uCamNear, this.uCamFar).negate();

      const waterData = texture(waterDepthTexture, uvNode, 0);
      const waterDist = waterData.r;
      const hasWater = waterData.b
        .greaterThan(0.5)
        .and(waterDist.lessThan(bgDist.add(0.012)));

      const finalRgb = bgSample.rgb.toVar();

      If(hasWater, () => {
        const dx = vec2(this.uTexelSize.x, 0.0);
        const dy = vec2(0.0, this.uTexelSize.y);

        const uvR = clamp(uvNode.add(dx), vec2(0.001), vec2(0.999));
        const uvL = clamp(uvNode.sub(dx), vec2(0.001), vec2(0.999));
        // Top-down UV: uv - dy is UP (+Y in view space), uv + dy is DOWN (-Y in view space)
        const uvU = clamp(uvNode.sub(dy), vec2(0.001), vec2(0.999));
        const uvD = clamp(uvNode.add(dy), vec2(0.001), vec2(0.999));

        const sR = texture(waterDepthTexture, uvR, 0);
        const sL = texture(waterDepthTexture, uvL, 0);
        const sU = texture(waterDepthTexture, uvU, 0);
        const sD = texture(waterDepthTexture, uvD, 0);

        const pC = uvToViewPos(uvNode, waterDist);
        const pR = uvToViewPos(uvR, sR.r);
        const pL = uvToViewPos(uvL, sL.r);
        const pU = uvToViewPos(uvU, sU.r);
        const pD = uvToViewPos(uvD, sD.r);

        // One-sided finite differences at silhouettes to avoid normal spikes
        const diffR = select(sR.b.greaterThan(0.5), abs(sR.r.sub(waterDist)), float(999.0));
        const diffL = select(sL.b.greaterThan(0.5), abs(sL.r.sub(waterDist)), float(999.0));
        const diffU = select(sU.b.greaterThan(0.5), abs(sU.r.sub(waterDist)), float(999.0));
        const diffD = select(sD.b.greaterThan(0.5), abs(sD.r.sub(waterDist)), float(999.0));

        const ddx = select(
          diffR.lessThanEqual(diffL),
          select(sR.b.greaterThan(0.5), pR.sub(pC), vec3(0.01, 0.0, 0.0)),
          pC.sub(pL),
        );
        const ddy = select(
          diffU.lessThanEqual(diffD),
          select(sU.b.greaterThan(0.5), pU.sub(pC), vec3(0.0, 0.01, 0.0)),
          pC.sub(pD),
        );

        // cross(+X, +Y) = +Z pointing toward camera in view space
        const rawN = cross(ddx, ddy);
        const nLen = sqrt(max(dot(rawN, rawN), float(1e-10)));
        const normalViewRaw = rawN.div(nLen);
        const normalView = select(
          nLen.greaterThan(1e-5),
          select(normalViewRaw.z.greaterThanEqual(0.0), normalViewRaw, normalViewRaw.negate()),
          vec3(0.0, 0.0, 1.0),
        );

        const viewDirView = normalize(pC.negate());

        // Transform to world space so sky reflections & key specular stay world-anchored during orbit
        const normalWorld = normalize(this.uCameraWorldMatrix.mul(vec4(normalView, 0.0)).xyz);
        const viewDirWorld = normalize(this.uCameraWorldMatrix.mul(vec4(viewDirView, 0.0)).xyz);
        const reflWorld = reflect(viewDirWorld.negate(), normalWorld);

        // Optical thickness + aerated foam intensity
        const thickData = texture(waterThicknessTexture, uvNode, 0);
        const thickness = max(thickData.r, float(0.02));
        const thicknessFoam = thickData.g.div(max(thickness, float(0.06)));
        const foamSpeed = clamp(max(waterData.g, thicknessFoam.mul(0.85)), float(0.0), float(1.0));

        // Guarded screen-space refraction (view +Y maps to top-down -uv.y)
        const refractStrength = float(0.042).mul(clamp(thickness.mul(1.6), float(0.22), float(1.0)));
        const refractOffset = vec2(normalView.x, normalView.y.negate()).mul(refractStrength);
        const refractUV = clamp(uvNode.add(refractOffset), vec2(0.002), vec2(0.998));

        // Prevent foreground opaque objects (cliffs/marbles) from leaking into refracted background
        const bgRefractRawDepth = texture(bgDepthTexture, refractUV, 0).r;
        const bgRefractDist = perspectiveDepthToViewZ(
          bgRefractRawDepth,
          this.uCamNear,
          this.uCamFar,
        ).negate();
        const safeRefractUV = select(
          bgRefractDist.greaterThan(waterDist.sub(0.02)),
          refractUV,
          uvNode,
        );
        const bgRefracted = texture(bgColorTexture, safeRefractUV, 0).rgb;

        // Beer-Lambert optical absorption (crystal aqua-blue depth tint)
        const absorption = exp(thickness.mul(float(-1.9)).mul(vec3(0.55, 0.16, 0.06)));
        // Subtle subsurface turquoise scatter so deep pools glow rather than collapsing to black
        const deepScatter = vec3(0.018, 0.085, 0.125).mul(float(1.0).sub(absorption.r));
        const transmitted = bgRefracted.mul(absorption).add(deepScatter);

        // Schlick Fresnel (F0 = 0.02 for water IOR 1.333)
        const cosTheta = clamp(dot(normalView, viewDirView), float(0.0), float(1.0));
        const fresnel = float(0.02).add(
          float(0.98).mul(pow(float(1.0).sub(cosTheta), float(5.0))),
        );

        // Studio sky & softbox reflection gradient matching GlassWorld's studio environment
        const skyT = clamp(reflWorld.y.mul(0.5).add(0.5), float(0.0), float(1.0));
        const nadirCol = vec3(0.06, 0.17, 0.26);
        const horizonCol = vec3(0.18, 0.28, 0.40);
        const zenithCol = vec3(0.58, 0.78, 0.96);
        const skyBase = select(
          skyT.greaterThan(0.5),
          mix(horizonCol, zenithCol, skyT.sub(0.5).mul(2.0)),
          mix(nadirCol, horizonCol, skyT.mul(2.0)),
        );
        // Overhead warm studio softbox panel reflection for liquid highlights
        const softbox = smoothstep(float(0.68), float(0.94), dot(reflWorld, KEY_LIGHT_DIR));
        const envReflection = skyBase.add(vec3(0.95, 0.92, 0.86).mul(softbox).mul(0.65));

        // Crisp directional key specular + cool rim specular
        const halfKey = normalize(KEY_LIGHT_DIR.add(viewDirWorld));
        const ndothKey = max(dot(normalWorld, halfKey), float(0.0));
        const keySpec = vec3(1.0, 0.96, 0.90).mul(
          pow(ndothKey, float(220.0)).mul(2.4).add(pow(ndothKey, float(34.0)).mul(0.18)),
        );

        const halfRim = normalize(RIM_LIGHT_DIR.add(viewDirWorld));
        const ndothRim = max(dot(normalWorld, halfRim), float(0.0));
        const rimSpec = vec3(0.48, 0.74, 1.0).mul(pow(ndothRim, float(44.0)).mul(0.32));

        // Combine refracted body + Fresnel studio reflections + crisp specular highlights
        const liquidColor = mix(transmitted, envReflection, clamp(fresnel.mul(1.15), float(0.0), float(0.92)))
          .add(keySpec)
          .add(rimSpec);

        // White spray & waterfall splash foam + subtle thin crest foam (WGSL requires low < high in smoothstep)
        const thinCrest = float(1.0)
          .sub(smoothstep(float(0.03), float(0.14), thickness))
          .mul(smoothstep(float(0.28), float(0.75), foamSpeed));
        const foamFactor = clamp(
          smoothstep(float(0.30), float(0.92), foamSpeed).mul(0.55).add(thinCrest.mul(0.22)),
          float(0.0),
          float(0.62),
        );
        const foamShade = float(0.62).add(max(dot(normalWorld, KEY_LIGHT_DIR), float(0.0)).mul(0.45));
        const foamColor = vec3(0.92, 0.96, 1.0).mul(foamShade);

        const shadedWater = mix(liquidColor, foamColor, foamFactor);

        // Subtle silhouette edge anti-aliasing blend into background
        const edgeCoverage = clamp(
          smoothstep(float(0.012), float(0.075), thickness).max(foamFactor.mul(0.32)),
          float(0.0),
          float(1.0),
        );
        finalRgb.assign(mix(bgSample.rgb, shadedWater, edgeCoverage));
      });

      return vec4(finalRgb, float(1.0));
    })();

    return material;
  }

  public setQuality(quality: QualityTierId): void {
    const tier = getQualityTier(quality);
    const taps = Math.max(2, Math.min(16, Math.round(tier.blurTaps)));
    this.uBlurRadius.value = taps;
    // Scale stride gently so lower tap counts still bridge inter-particle gaps cleanly
    this.uBlurStepScale.value = taps <= 5 ? 1.55 : taps <= 8 ? 1.35 : 1.2;

    if (Math.abs(tier.ssfrScale - this.ssfrScale) > 1e-4) {
      this.ssfrScale = tier.ssfrScale;
      this.applyFluidSize();
    }
  }

  private applyFluidSize(): void {
    this.fluidWidth = Math.max(1, Math.round(this.rtWidth * this.ssfrScale));
    this.fluidHeight = Math.max(1, Math.round(this.rtHeight * this.ssfrScale));
    this.uTexelSize.value.set(1 / this.fluidWidth, 1 / this.fluidHeight);
    this.waterDepthTarget.setSize(this.fluidWidth, this.fluidHeight);
    this.waterThicknessTarget.setSize(this.fluidWidth, this.fluidHeight);
    this.blurTempTarget.setSize(this.fluidWidth, this.fluidHeight);
    this.blurDepthTarget.setSize(this.fluidWidth, this.fluidHeight);
  }

  public resize(width: number, height: number): void {
    const dpr = this.renderer.getPixelRatio();
    const w = Math.max(1, Math.floor(width * dpr));
    const h = Math.max(1, Math.floor(height * dpr));
    if (w === this.rtWidth && h === this.rtHeight) return;

    this.rtWidth = w;
    this.rtHeight = h;

    if (this.bgTarget.depthTexture?.image) {
      this.bgTarget.depthTexture.image.width = w;
      this.bgTarget.depthTexture.image.height = h;
    }
    this.bgTarget.setSize(w, h);
    this.applyFluidSize();
  }

  public render(
    scene: THREE.Scene,
    camera: THREE.PerspectiveCamera,
    worldRig: THREE.Group,
    hiddenDuringOpaque: THREE.Object3D[],
  ): void {
    const renderer = this.renderer;

    // Keep camera uniforms synchronized
    camera.updateMatrixWorld();
    this.uCamNear.value = camera.near;
    this.uCamFar.value = camera.far;
    this.uTanHalfFov.value = Math.tan(THREE.MathUtils.degToRad(camera.fov) * 0.5);
    this.uAspect.value = camera.aspect;
    this.uCameraWorldMatrix.value.copy(camera.matrixWorld);

    // Sync water splat roots with worldRig transform (locks SSFR during tilts & 180° flips)
    worldRig.updateMatrixWorld(true);
    worldRig.matrixWorld.decompose(this.tmpPos, this.tmpQuat, this.tmpScale);
    this.waterDepthRoot.position.copy(this.tmpPos);
    this.waterDepthRoot.quaternion.copy(this.tmpQuat);
    this.waterDepthRoot.scale.copy(this.tmpScale);
    this.waterDepthRoot.updateMatrixWorld(true);

    this.waterThicknessRoot.position.copy(this.tmpPos);
    this.waterThicknessRoot.quaternion.copy(this.tmpQuat);
    this.waterThicknessRoot.scale.copy(this.tmpScale);
    this.waterThicknessRoot.updateMatrixWorld(true);

    // Save renderer state
    const prevTarget = renderer.getRenderTarget();
    const prevAutoClear = renderer.autoClear;
    renderer.getClearColor(this.savedClearColor);
    const prevClearAlpha = renderer.getClearAlpha();

    // Save visibility of objects hidden during opaque capture (e.g. glass vessel & droplet mesh)
    const prevVisible: boolean[] = new Array(hiddenDuringOpaque.length);
    for (let i = 0; i < hiddenDuringOpaque.length; i++) {
      prevVisible[i] = hiddenDuringOpaque[i].visible;
      hiddenDuringOpaque[i].visible = false;
    }

    try {
      // Pass 1: Opaque scene (sand, terrain, marbles, shadows, background) -> bgTarget + depth
      renderer.autoClear = true;
      renderer.setRenderTarget(this.bgTarget);
      renderer.render(scene, camera);
    } finally {
      // Restore hidden objects immediately after opaque pass
      for (let i = 0; i < hiddenDuringOpaque.length; i++) {
        hiddenDuringOpaque[i].visible = prevVisible[i];
      }
    }

    try {
      // Pass 2: Water sphere-impostor depth -> waterDepthTarget (native GPULoadOp.Clear via autoClear)
      renderer.autoClear = true;
      renderer.setRenderTarget(this.waterDepthTarget);
      renderer.setClearColor(this.depthClearColor, 0);
      renderer.render(this.waterDepthScene, camera);

      // Pass 3: Water additive optical thickness (occluded against bgTarget.depthTexture)
      renderer.setRenderTarget(this.waterThicknessTarget);
      renderer.setClearColor(this.zeroClearColor, 0);
      renderer.render(this.waterThicknessScene, camera);

      // Pass 4: Separable depth-aware bilateral blur (H -> blurTempTarget, V -> blurDepthTarget)
      renderer.autoClear = false;
      renderer.setRenderTarget(this.blurTempTarget);
      this.blurHQuad.render(renderer);

      renderer.setRenderTarget(this.blurDepthTarget);
      this.blurVQuad.render(renderer);

      // Pass 5: Refractive fluid composite directly to screen (linear HDR -> renderer's _renderOutput)
      renderer.setRenderTarget(null);
      renderer.setClearColor(this.savedClearColor, prevClearAlpha);
      renderer.autoClear = true;
      this.compositeQuad.render(renderer);
    } finally {
      renderer.setClearColor(this.savedClearColor, prevClearAlpha);
      renderer.autoClear = prevAutoClear;
      renderer.setRenderTarget(prevTarget);
    }
  }

  private static fillIdentityInstanceMatrices(mesh: THREE.InstancedMesh): void {
    const arr = mesh.instanceMatrix.array as Float32Array;
    arr.fill(0);
    for (let i = 0; i < mesh.count; i++) {
      const o = i * 16;
      arr[o] = 1;
      arr[o + 5] = 1;
      arr[o + 10] = 1;
      arr[o + 15] = 1;
    }
    mesh.instanceMatrix.needsUpdate = true;
  }

  public dispose(): void {
    this.bgTarget.depthTexture?.dispose();
    this.bgTarget.dispose();
    this.waterDepthTarget.dispose();
    this.waterThicknessTarget.dispose();
    this.blurTempTarget.dispose();
    this.blurDepthTarget.dispose();

    this.waterDepthMesh.dispose();
    this.waterThicknessMesh.dispose();
    this.billboardGeo.dispose();
    this.waterDepthMaterial.dispose();
    this.waterThicknessMaterial.dispose();
    this.blurHMaterial.dispose();
    this.blurVMaterial.dispose();
    this.compositeMaterial.dispose();
  }
}
