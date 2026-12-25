import * as THREE from 'three/webgpu';

export type VesselId = 'terrarium' | 'hourglass';

export interface VesselInfo {
  id: VesselId;
  label: string;
}

export const VESSELS: readonly VesselInfo[] = [
  { id: 'terrarium', label: 'Glass Terrarium' },
  { id: 'hourglass', label: '3D Glass Hourglass' },
] as const;

export function isVesselId(value: string): value is VesselId {
  return VESSELS.some((v) => v.id === value);
}

/**
 * Single source of truth for 3D vessel dimensions in world space [-1, 1]^3.
 * Passed directly to MlsMpmEngine uniforms AND used to generate Three.js glass meshes.
 */
export const VESSEL_DIMENSIONS = {
  boxHalfExtent: 0.86,
  hgHalfHeight: 0.88,
  hgNeckRadius: 0.14,
  hgBulbRadius: 0.72,
} as const;

/**
 * Exact JS mirror of hourglassRadius(y) in src/sim/mlsMpmShaders.wgsl.
 */
export function hourglassRadius(y: number): number {
  const h = VESSEL_DIMENSIONS.hgHalfHeight;
  const t = Math.min(1, Math.max(0, Math.abs(y) / h));
  const waist = Math.pow(t, 1.55);
  const capTaper = 1.0 - 0.16 * Math.pow(Math.max(0, (t - 0.72) / 0.28), 2.0);
  return (
    (VESSEL_DIMENSIONS.hgNeckRadius +
      (VESSEL_DIMENSIONS.hgBulbRadius - VESSEL_DIMENSIONS.hgNeckRadius) * waist) *
    capTaper
  );
}

function createGlassMaterial(): THREE.MeshPhysicalMaterial {
  return new THREE.MeshPhysicalMaterial({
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
  });
}

export function buildVesselGroup(vessel: VesselId): THREE.Group {
  const group = new THREE.Group();
  const glassMat = createGlassMaterial();

  if (vessel === 'terrarium') {
    const size = (VESSEL_DIMENSIONS.boxHalfExtent + 0.025) * 2;
    const boxGeo = new THREE.BoxGeometry(size, size, size);
    const glassMesh = new THREE.Mesh(boxGeo, glassMat);
    glassMesh.renderOrder = 10;
    group.add(glassMesh);

    // Subtle crisp glass rim edges
    const edges = new THREE.EdgesGeometry(boxGeo);
    const edgeMat = new THREE.LineBasicMaterial({
      color: 0xaad4ff,
      transparent: true,
      opacity: 0.35,
    });
    const frame = new THREE.LineSegments(edges, edgeMat);
    frame.renderOrder = 11;
    group.add(frame);

    // Sleek dark slate pedestal under the terrarium
    const baseGeo = new THREE.BoxGeometry(size * 1.04, 0.06, size * 1.04);
    const baseMat = new THREE.MeshStandardMaterial({
      color: 0x161922,
      roughness: 0.45,
      metalness: 0.55,
    });
    const base = new THREE.Mesh(baseGeo, baseMat);
    base.position.y = -VESSEL_DIMENSIONS.boxHalfExtent - 0.06;
    group.add(base);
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

    const latheGeo = new THREE.LatheGeometry(points, 64);
    const glassMesh = new THREE.Mesh(latheGeo, glassMat);
    glassMesh.renderOrder = 10;
    group.add(glassMesh);

    // Brushed brass/titanium top & bottom caps + 3 slender support rods
    const capRadius = hourglassRadius(h) + wallOffset + 0.05;
    const capMat = new THREE.MeshStandardMaterial({
      color: 0x262a34,
      roughness: 0.32,
      metalness: 0.78,
    });
    const capGeo = new THREE.CylinderGeometry(capRadius, capRadius, 0.05, 48);

    const topCap = new THREE.Mesh(capGeo, capMat);
    topCap.position.y = h + 0.025;
    group.add(topCap);

    const botCap = new THREE.Mesh(capGeo, capMat);
    botCap.position.y = -h - 0.025;
    group.add(botCap);

    const rodGeo = new THREE.CylinderGeometry(0.016, 0.016, h * 2 + 0.05, 16);
    const rodDist = capRadius - 0.04;
    for (let k = 0; k < 3; k++) {
      const theta = (k * Math.PI * 2) / 3 + Math.PI / 6;
      const rod = new THREE.Mesh(rodGeo, capMat);
      rod.position.set(Math.cos(theta) * rodDist, 0, Math.sin(theta) * rodDist);
      group.add(rod);
    }
  }

  return group;
}
