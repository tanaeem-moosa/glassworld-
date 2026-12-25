import * as THREE from 'three/webgpu';
import {
  VESSELS,
  VESSEL_DIMENSIONS,
  hourglassRadius,
  isVesselId,
  type VesselId,
  type VesselInfo,
} from '../sim/sdfConfig.ts';
import {
  createCutawayMaskNode,
  type CutawayUniforms,
} from './terrainMesh.ts';

export {
  VESSELS,
  VESSEL_DIMENSIONS,
  hourglassRadius,
  isVesselId,
  type VesselId,
  type VesselInfo,
};

export interface VesselHandle {
  group: THREE.Group;
  setLedAccent(enabled: boolean): void;
  updateLed(timeSec: number): void;
  dispose(): void;
}

const LED_OFF_COLOR = 0x1e2430;
const LED_ACTIVE_EMISSIVE = 2.0;
const LED_ACTIVE_LIGHT_INTENSITY = 1.1;

function createGlassMaterial(cutaway: CutawayUniforms): THREE.MeshPhysicalNodeMaterial {
  return new THREE.MeshPhysicalNodeMaterial({
    color: new THREE.Color(0xeef6ff),
    metalness: 0.0,
    roughness: 0.06,
    transmission: 0.92,
    ior: 1.48,
    thickness: 0.08,
    transparent: true,
    opacity: 0.26,
    side: THREE.DoubleSide,
    depthWrite: false,
    maskNode: createCutawayMaskNode(cutaway),
  });
}

/**
 * Builds a closed rounded-rectangular tube geometry lying flat in the XZ plane
 * to hug the top perimeter of the terrarium slate pedestal.
 */
function createRoundedRectRingGeometry(
  halfSpan: number,
  cornerRadius: number,
  tubeRadius: number,
): THREE.TubeGeometry {
  const r = Math.min(cornerRadius, halfSpan * 0.45);
  const inner = halfSpan - r;
  const cornerArcSegments = 8;
  const pts: THREE.Vector3[] = [];

  const corners: readonly [number, number, number][] = [
    [inner, inner, 0],
    [-inner, inner, Math.PI * 0.5],
    [-inner, -inner, Math.PI],
    [inner, -inner, Math.PI * 1.5],
  ];

  for (const [cx, cz, startAngle] of corners) {
    for (let i = 0; i <= cornerArcSegments; i++) {
      const a = startAngle + (Math.PI * 0.5 * i) / cornerArcSegments;
      pts.push(new THREE.Vector3(cx + Math.cos(a) * r, 0, cz + Math.sin(a) * r));
    }
  }

  const curve = new THREE.CatmullRomCurve3(pts, true, 'centripetal', 0.2);
  return new THREE.TubeGeometry(curve, 128, tubeRadius, 12, true);
}

export function buildVesselGroup(
  vessel: VesselId,
  cutaway: CutawayUniforms,
): VesselHandle {
  const group = new THREE.Group();
  group.name = `vessel-${vessel}`;

  const geometries = new Set<THREE.BufferGeometry>();
  const materials = new Set<THREE.Material>();

  const trackGeo = <T extends THREE.BufferGeometry>(geo: T): T => {
    geometries.add(geo);
    return geo;
  };
  const trackMat = <T extends THREE.Material>(mat: T): T => {
    materials.add(mat);
    return mat;
  };

  const glassMat = trackMat(createGlassMaterial(cutaway));
  const ledMat = trackMat(
    new THREE.MeshStandardNodeMaterial({
      color: new THREE.Color(LED_OFF_COLOR),
      emissive: new THREE.Color(0x38bdf8),
      emissiveIntensity: 0.0,
      roughness: 0.22,
      metalness: 0.1,
    }),
  );

  const ledLight = new THREE.PointLight(0x38bdf8, 0.0, 2.5, 2.0);
  ledLight.visible = false;
  ledLight.name = 'vessel-led-light';
  group.add(ledLight);

  if (vessel === 'terrarium') {
    const size = (VESSEL_DIMENSIONS.boxHalfExtent + 0.025) * 2;
    const boxGeo = trackGeo(new THREE.BoxGeometry(size, size, size));
    const glassMesh = new THREE.Mesh(boxGeo, glassMat);
    glassMesh.renderOrder = 10;
    glassMesh.name = 'vessel-glass';
    group.add(glassMesh);

    // Subtle crisp glass rim edges (clipped in sync with cutaway)
    const edgesGeo = trackGeo(new THREE.EdgesGeometry(boxGeo));
    const edgeMat = trackMat(
      new THREE.LineBasicNodeMaterial({
        color: 0xaad4ff,
        transparent: true,
        opacity: 0.35,
        maskNode: createCutawayMaskNode(cutaway),
      }),
    );
    const frame = new THREE.LineSegments(edgesGeo, edgeMat);
    frame.renderOrder = 11;
    frame.name = 'vessel-frame';
    group.add(frame);

    // Sleek dark slate pedestal under the terrarium
    const baseGeo = trackGeo(new THREE.BoxGeometry(size * 1.04, 0.06, size * 1.04));
    const baseMat = trackMat(
      new THREE.MeshStandardNodeMaterial({
        color: 0x161922,
        roughness: 0.45,
        metalness: 0.55,
      }),
    );
    const base = new THREE.Mesh(baseGeo, baseMat);
    base.position.y = -VESSEL_DIMENSIONS.boxHalfExtent - 0.06;
    base.receiveShadow = true;
    base.name = 'vessel-pedestal';
    group.add(base);

    // Integrated RGB LED accent ring hugging the pedestal top bevel
    const ledGeo = trackGeo(
      createRoundedRectRingGeometry(size * 0.506, 0.08, 0.011),
    );
    const ledRing = new THREE.Mesh(ledGeo, ledMat);
    ledRing.position.y = -VESSEL_DIMENSIONS.boxHalfExtent - 0.027;
    ledRing.name = 'vessel-led-ring';
    group.add(ledRing);

    ledLight.position.set(0, -VESSEL_DIMENSIONS.boxHalfExtent + 0.06, 0);
  } else {
    // 3D Lathe hourglass from the exact shared hourglassRadius(y) curve
    const wallOffset = 0.024;
    const segments = 64;
    const points: THREE.Vector2[] = [];
    const h = VESSEL_DIMENSIONS.hgHalfHeight + 0.015;
    for (let i = 0; i <= segments; i++) {
      const y = -h + (2 * h * i) / segments;
      const r = hourglassRadius(y) + wallOffset;
      points.push(new THREE.Vector2(r, y));
    }

    const latheGeo = trackGeo(new THREE.LatheGeometry(points, 64));
    const glassMesh = new THREE.Mesh(latheGeo, glassMat);
    glassMesh.renderOrder = 10;
    glassMesh.name = 'vessel-glass';
    group.add(glassMesh);

    // Brushed titanium/brass top & bottom caps + 3 slender support rods
    const capRadius = hourglassRadius(h) + wallOffset + 0.05;
    const capMat = trackMat(
      new THREE.MeshStandardNodeMaterial({
        color: 0x262a34,
        roughness: 0.32,
        metalness: 0.78,
      }),
    );
    const capGeo = trackGeo(new THREE.CylinderGeometry(capRadius, capRadius, 0.05, 48));

    const topCap = new THREE.Mesh(capGeo, capMat);
    topCap.position.y = h + 0.025;
    topCap.castShadow = true;
    topCap.receiveShadow = true;
    topCap.name = 'vessel-top-cap';
    group.add(topCap);

    const botCap = new THREE.Mesh(capGeo, capMat);
    botCap.position.y = -h - 0.025;
    botCap.castShadow = true;
    botCap.receiveShadow = true;
    botCap.name = 'vessel-bottom-cap';
    group.add(botCap);

    const rodGeo = trackGeo(new THREE.CylinderGeometry(0.016, 0.016, h * 2 + 0.05, 16));
    const rodDist = capRadius - 0.04;
    for (let k = 0; k < 3; k++) {
      const theta = (k * Math.PI * 2) / 3 + Math.PI / 6;
      const rod = new THREE.Mesh(rodGeo, capMat);
      rod.position.set(Math.cos(theta) * rodDist, 0, Math.sin(theta) * rodDist);
      rod.castShadow = true;
      rod.receiveShadow = true;
      group.add(rod);
    }

    // Integrated RGB LED accent torus ring nestled on the bottom cap under the lower bulb
    const ledRadius = hourglassRadius(-h) + wallOffset + 0.014;
    const ledGeo = trackGeo(new THREE.TorusGeometry(ledRadius, 0.012, 16, 64));
    const ledRing = new THREE.Mesh(ledGeo, ledMat);
    ledRing.rotation.x = Math.PI * 0.5;
    ledRing.position.y = -h + 0.006;
    ledRing.name = 'vessel-led-ring';
    group.add(ledRing);

    ledLight.position.set(0, -h + 0.14, 0);
  }

  let ledEnabled = false;
  let lastTimeSec = 0;
  const scratchColor = new THREE.Color();

  const applyLedColor = (timeSec: number): void => {
    const hue = ((timeSec * 0.08) % 1.0 + 1.0) % 1.0;
    scratchColor.setHSL(hue, 0.85, 0.56);
    ledMat.color.copy(scratchColor);
    ledMat.emissive.copy(scratchColor);
    ledLight.color.copy(scratchColor);
  };

  const setLedAccent = (enabled: boolean): void => {
    ledEnabled = enabled;
    if (enabled) {
      applyLedColor(lastTimeSec);
      ledMat.emissiveIntensity = LED_ACTIVE_EMISSIVE;
      ledLight.intensity = LED_ACTIVE_LIGHT_INTENSITY;
      ledLight.visible = true;
    } else {
      ledMat.color.setHex(LED_OFF_COLOR);
      ledMat.emissiveIntensity = 0.0;
      ledLight.intensity = 0.0;
      ledLight.visible = false;
    }
  };

  const updateLed = (timeSec: number): void => {
    lastTimeSec = timeSec;
    if (!ledEnabled) {
      return;
    }
    applyLedColor(timeSec);
  };

  const dispose = (): void => {
    for (const geo of geometries) {
      geo.dispose();
    }
    for (const mat of materials) {
      mat.dispose();
    }
    geometries.clear();
    materials.clear();
  };

  return {
    group,
    setLedAccent,
    updateLed,
    dispose,
  };
}
