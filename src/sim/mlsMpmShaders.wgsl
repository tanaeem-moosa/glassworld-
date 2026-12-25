// 3D MLS-MPM Compute Shaders (WebGPU / WGSL)
// Fixed-point atomic grid accumulation + Drucker-Prager granular plasticity + weakly compressible fluid.

struct SimParams {
  gridRes: u32,
  particleCount: u32,
  vesselType: u32,    // 0 = terrarium box, 1 = 3D hourglass
  _pad0: u32,

  dt: f32,
  gravityX: f32,
  gravityY: f32,
  gravityZ: f32,

  boxHalfExtent: f32, // world-space half-extent for terrarium (e.g. 0.86)
  hgHalfHeight: f32,  // hourglass half-height in world space (e.g. 0.88)
  hgNeckRadius: f32,  // hourglass neck radius in world space (e.g. 0.14)
  hgBulbRadius: f32,  // hourglass bulb radius in world space (e.g. 0.72)

  stiffness: f32,     // fluid bulk modulus
  sandMu: f32,        // sand shear stiffness
  sandLambda: f32,    // sand bulk stiffness
  frictionAlpha: f32, // Drucker-Prager friction coefficient
};

struct GridCell {
  vx: atomic<i32>,
  vy: atomic<i32>,
  vz: atomic<i32>,
  mass: atomic<i32>,
};

@group(0) @binding(0) var<uniform> params: SimParams;
// Shared zero-copy with Three.js StorageInstancedBufferAttribute:
// posRad: xyz = world position in [-1, 1]^3, w = render radius
@group(0) @binding(1) var<storage, read_write> posRad: array<vec4<f32>>;
// colMat: rgb = color, a = material code (0.0 = water, 0.5 = wet sand, 1.0 = dry sand)
@group(0) @binding(2) var<storage, read> colMat: array<vec4<f32>>;
// velJ: xyz = velocity in grid units/s, w = J (volume ratio for fluid)
@group(0) @binding(3) var<storage, read_write> velJ: array<vec4<f32>>;
// APIC affine velocity matrix C (3 rows stored as vec4)
@group(0) @binding(4) var<storage, read_write> cRow0: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> cRow1: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> cRow2: array<vec4<f32>>;
// Deformation gradient F (3 rows stored as vec4) for granular sand
@group(0) @binding(7) var<storage, read_write> fRow0: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> fRow1: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> fRow2: array<vec4<f32>>;
// 3D Eulerian grid
@group(0) @binding(10) var<storage, read_write> grid: array<GridCell>;

const FIXED_POINT: f32 = 65536.0;
const INV_FIXED_POINT: f32 = 1.0 / 65536.0;

fn gridIndex(ix: u32, iy: u32, iz: u32) -> u32 {
  let n = params.gridRes;
  return (iz * n + iy) * n + ix;
}

fn worldToGrid(wpos: vec3<f32>) -> vec3<f32> {
  return (wpos * 0.5 + 0.5) * f32(params.gridRes);
}

fn gridToWorld(gpos: vec3<f32>) -> vec3<f32> {
  return (gpos / f32(params.gridRes)) * 2.0 - 1.0;
}

// Single-source-of-truth hourglass profile (matches src/scene/vessels.ts)
fn hourglassRadius(y: f32) -> f32 {
  let h = params.hgHalfHeight;
  let t = clamp(abs(y) / h, 0.0, 1.0);
  // Smooth waist near y=0, swelling into a rounded bulb, tapering slightly at the flat caps
  let waist = pow(t, 1.55);
  let capTaper = 1.0 - 0.16 * pow(max(0.0, (t - 0.72) / 0.28), 2.0);
  return mix(params.hgNeckRadius, params.hgBulbRadius, waist) * capTaper;
}

// Signed distance to interior of active vessel in world space.
// Negative = inside vessel, Positive = outside wall.
fn vesselSDF(p: vec3<f32>) -> f32 {
  if (params.vesselType == 0u) {
    // Terrarium box
    let b = vec3<f32>(params.boxHalfExtent);
    let q = abs(p) - b;
    return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
  } else {
    // 3D Hourglass
    let r = length(vec2<f32>(p.x, p.z));
    let maxR = hourglassRadius(p.y);
    let dRadial = r - maxR;
    let dCap = abs(p.y) - params.hgHalfHeight;
    return max(dRadial, dCap);
  }
}

fn vesselNormal(p: vec3<f32>) -> vec3<f32> {
  let eps = 0.004;
  let dx = vesselSDF(p + vec3<f32>(eps, 0.0, 0.0)) - vesselSDF(p - vec3<f32>(eps, 0.0, 0.0));
  let dy = vesselSDF(p + vec3<f32>(0.0, eps, 0.0)) - vesselSDF(p - vec3<f32>(0.0, eps, 0.0));
  let dz = vesselSDF(p + vec3<f32>(0.0, 0.0, eps)) - vesselSDF(p - vec3<f32>(0.0, 0.0, eps));
  let n = vec3<f32>(dx, dy, dz);
  let len = length(n);
  if (len < 1e-6) {
    return vec3<f32>(0.0, 1.0, 0.0);
  }
  return n / len;
}

fn det3(m: mat3x3<f32>) -> f32 {
  return dot(m[0], cross(m[1], m[2]));
}

// ---------------------------------------------------------------------------
// Pass 1: Clear Grid
// ---------------------------------------------------------------------------
@compute @workgroup_size(64)
fn clearGrid(@builtin(global_invocation_id) id: vec3<u32>) {
  let total = params.gridRes * params.gridRes * params.gridRes;
  if (id.x >= total) {
    return;
  }
  atomicStore(&grid[id.x].vx, 0);
  atomicStore(&grid[id.x].vy, 0);
  atomicStore(&grid[id.x].vz, 0);
  atomicStore(&grid[id.x].mass, 0);
}

// ---------------------------------------------------------------------------
// Pass 2: Particle to Grid (P2G)
// ---------------------------------------------------------------------------
@compute @workgroup_size(64)
fn p2g(@builtin(global_invocation_id) id: vec3<u32>) {
  let idx = id.x;
  if (idx >= params.particleCount) {
    return;
  }

  let pr = posRad[idx];
  let cm = colMat[idx];
  let vj = velJ[idx];
  let matType = cm.a; // 0.0 = water, 0.5 = wet sand, 1.0 = dry sand

  let x = worldToGrid(pr.xyz);
  let v = vj.xyz;

  let C = mat3x3<f32>(cRow0[idx].xyz, cRow1[idx].xyz, cRow2[idx].xyz);

  // Compute stress tensor (Kirchhoff / Cauchy scaled by -dt * 4 * vol)
  // Using vol = 1.0, mass = 1.0 (sand slightly denser: 1.4)
  let isWater = matType < 0.25;
  let pMass = select(1.4, 1.0, isWater);
  var stress = mat3x3<f32>(
    vec3<f32>(0.0),
    vec3<f32>(0.0),
    vec3<f32>(0.0)
  );

  if (isWater) {
    let J = clamp(vj.w, 0.55, 1.5);
    let pressure = clamp(params.stiffness * (1.0 / (J * J * J) - 1.0), -0.15 * params.stiffness, 12.0 * params.stiffness);
    // Small isotropic shear viscosity from symmetric velocity gradient
    let visc = 0.08;
    let symC = 0.5 * (C + transpose(C));
    stress = mat3x3<f32>(
      vec3<f32>(-pressure, 0.0, 0.0),
      vec3<f32>(0.0, -pressure, 0.0),
      vec3<f32>(0.0, 0.0, -pressure)
    ) + visc * symC;
  } else {
    // Granular sand: Neo-Hookean / StVK elastic stress with Drucker-Prager yield cap
    let F = mat3x3<f32>(fRow0[idx].xyz, fRow1[idx].xyz, fRow2[idx].xyz);
    let J = clamp(det3(F), 0.5, 1.5);
    let cohesion = select(0.0, 1.8, matType < 0.75); // wet sand has cohesion

    // Left Cauchy-Green tensor B = F * F^T
    let B = F * transpose(F);
    let traceB = B[0][0] + B[1][1] + B[2][2];
    let iso = traceB / 3.0;
    let Bdev = B - mat3x3<f32>(
      vec3<f32>(iso, 0.0, 0.0),
      vec3<f32>(0.0, iso, 0.0),
      vec3<f32>(0.0, 0.0, iso)
    );

    // Hydrostatic pressure (positive in compression, zero or small cohesion in tension)
    let rawPressure = -params.sandLambda * (J - 1.0);
    let pressure = max(rawPressure, -cohesion);

    // Deviatoric shear stress, clamped by Drucker-Prager cone
    var shear = params.sandMu * Bdev;
    let shearNorm = sqrt(
      dot(shear[0], shear[0]) +
      dot(shear[1], shear[1]) +
      dot(shear[2], shear[2]) +
      1e-8
    );
    let yieldLimit = max(0.0, params.frictionAlpha * max(pressure, 0.0) + cohesion);
    if (shearNorm > yieldLimit) {
      shear = shear * (yieldLimit / shearNorm);
    }

    stress = mat3x3<f32>(
      vec3<f32>(-pressure, 0.0, 0.0),
      vec3<f32>(0.0, -pressure, 0.0),
      vec3<f32>(0.0, 0.0, -pressure)
    ) + shear;
  }

  // MLS-MPM affine momentum matrix: eq = -dt * 4 * stress + pMass * C
  let eq = (-params.dt * 4.0) * stress + pMass * C;

  // Quadratic B-spline weights
  let base = vec3<i32>(floor(x - vec3<f32>(0.5)));
  let fx = x - vec3<f32>(base);
  let w0 = 0.5 * (1.5 - fx) * (1.5 - fx);
  let w1 = 0.75 - (fx - 1.0) * (fx - 1.0);
  let w2 = 0.5 * (fx - 0.5) * (fx - 0.5);
  let weights = array<vec3<f32>, 3>(w0, w1, w2);

  let n = i32(params.gridRes);
  for (var gz: i32 = 0; gz < 3; gz = gz + 1) {
    let iz = base.z + gz;
    if (iz < 0 || iz >= n) { continue; }
    let wz = weights[gz].z;
    for (var gy: i32 = 0; gy < 3; gy = gy + 1) {
      let iy = base.y + gy;
      if (iy < 0 || iy >= n) { continue; }
      let wyz = weights[gy].y * wz;
      for (var gx: i32 = 0; gx < 3; gx = gx + 1) {
        let ix = base.x + gx;
        if (ix < 0 || ix >= n) { continue; }
        let weight = weights[gx].x * wyz;
        let dpos = vec3<f32>(f32(gx), f32(gy), f32(gz)) - fx;

        let momentum = weight * (pMass * v + eq * dpos);
        let mContrib = weight * pMass;

        let cellIdx = gridIndex(u32(ix), u32(iy), u32(iz));
        atomicAdd(&grid[cellIdx].vx, i32(round(momentum.x * FIXED_POINT)));
        atomicAdd(&grid[cellIdx].vy, i32(round(momentum.y * FIXED_POINT)));
        atomicAdd(&grid[cellIdx].vz, i32(round(momentum.z * FIXED_POINT)));
        atomicAdd(&grid[cellIdx].mass, i32(round(mContrib * FIXED_POINT)));
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Pass 3: Update Grid (gravity + 3D SDF vessel boundary conditions)
// ---------------------------------------------------------------------------
@compute @workgroup_size(64)
fn updateGrid(@builtin(global_invocation_id) id: vec3<u32>) {
  let n = params.gridRes;
  let total = n * n * n;
  if (id.x >= total) {
    return;
  }

  let massInt = atomicLoad(&grid[id.x].mass);
  if (massInt <= 0) {
    return;
  }

  let mass = f32(massInt) * INV_FIXED_POINT;
  var vel = vec3<f32>(
    f32(atomicLoad(&grid[id.x].vx)) * INV_FIXED_POINT,
    f32(atomicLoad(&grid[id.x].vy)) * INV_FIXED_POINT,
    f32(atomicLoad(&grid[id.x].vz)) * INV_FIXED_POINT
  ) / mass;

  // Apply 3D gravity vector
  let g = vec3<f32>(params.gravityX, params.gravityY, params.gravityZ);
  vel += params.dt * g;

  // Mild global damping for long-term stability
  vel *= 0.9992;

  // Compute grid cell world position
  let ix = id.x % n;
  let iy = (id.x / n) % n;
  let iz = id.x / (n * n);
  let gpos = vec3<f32>(f32(ix), f32(iy), f32(iz));
  let wpos = gridToWorld(gpos);

  // Outer domain safety margin (2 cells)
  let margin = 2u;
  if (ix < margin && vel.x < 0.0) { vel.x = 0.0; }
  if (ix >= n - margin && vel.x > 0.0) { vel.x = 0.0; }
  if (iy < margin && vel.y < 0.0) { vel.y = 0.0; }
  if (iy >= n - margin && vel.y > 0.0) { vel.y = 0.0; }
  if (iz < margin && vel.z < 0.0) { vel.z = 0.0; }
  if (iz >= n - margin && vel.z > 0.0) { vel.z = 0.0; }

  // Active 3D vessel SDF collision
  let dist = vesselSDF(wpos);
  if (dist > -0.025) {
    let normal = vesselNormal(wpos); // points outward
    let vn = dot(vel, normal);
    if (vn > 0.0) {
      // Remove outward normal velocity + subtle wall friction
      let vt = vel - vn * normal;
      vel = vt * 0.94;
    }
    if (dist > 0.0) {
      // Gentle inward push if cell is slightly outside SDF
      vel -= normal * min(dist * 18.0, 2.5);
    }
  }

  // Clamp velocity for CFL safety
  let speed = length(vel);
  let maxSpeed = 0.45 / max(params.dt, 1e-4);
  if (speed > maxSpeed) {
    vel *= maxSpeed / speed;
  }

  atomicStore(&grid[id.x].vx, i32(round(vel.x * FIXED_POINT)));
  atomicStore(&grid[id.x].vy, i32(round(vel.y * FIXED_POINT)));
  atomicStore(&grid[id.x].vz, i32(round(vel.z * FIXED_POINT)));
}

// ---------------------------------------------------------------------------
// Pass 4: Grid to Particle (G2P)
// ---------------------------------------------------------------------------
@compute @workgroup_size(64)
fn g2p(@builtin(global_invocation_id) id: vec3<u32>) {
  let idx = id.x;
  if (idx >= params.particleCount) {
    return;
  }

  let pr = posRad[idx];
  let cm = colMat[idx];
  let matType = cm.a;
  let isWater = matType < 0.25;

  let x = worldToGrid(pr.xyz);
  let base = vec3<i32>(floor(x - vec3<f32>(0.5)));
  let fx = x - vec3<f32>(base);
  let w0 = 0.5 * (1.5 - fx) * (1.5 - fx);
  let w1 = 0.75 - (fx - 1.0) * (fx - 1.0);
  let w2 = 0.5 * (fx - 0.5) * (fx - 0.5);
  let weights = array<vec3<f32>, 3>(w0, w1, w2);

  var newV = vec3<f32>(0.0);
  var newC = mat3x3<f32>(
    vec3<f32>(0.0),
    vec3<f32>(0.0),
    vec3<f32>(0.0)
  );

  let n = i32(params.gridRes);
  for (var gz: i32 = 0; gz < 3; gz = gz + 1) {
    let iz = base.z + gz;
    if (iz < 0 || iz >= n) { continue; }
    let wz = weights[gz].z;
    for (var gy: i32 = 0; gy < 3; gy = gy + 1) {
      let iy = base.y + gy;
      if (iy < 0 || iy >= n) { continue; }
      let wyz = weights[gy].y * wz;
      for (var gx: i32 = 0; gx < 3; gx = gx + 1) {
        let ix = base.x + gx;
        if (ix < 0 || ix >= n) { continue; }
        let weight = weights[gx].x * wyz;
        let dpos = vec3<f32>(f32(gx), f32(gy), f32(gz)) - fx;

        let cellIdx = gridIndex(u32(ix), u32(iy), u32(iz));
        let gVel = vec3<f32>(
          f32(atomicLoad(&grid[cellIdx].vx)) * INV_FIXED_POINT,
          f32(atomicLoad(&grid[cellIdx].vy)) * INV_FIXED_POINT,
          f32(atomicLoad(&grid[cellIdx].vz)) * INV_FIXED_POINT
        );

        newV += weight * gVel;
        // Outer product 4 * weight * gVel * dpos^T (column-major in WGSL)
        let s = 4.0 * weight;
        newC[0] += s * gVel * dpos.x;
        newC[1] += s * gVel * dpos.y;
        newC[2] += s * gVel * dpos.z;
      }
    }
  }

  // Advect particle position in grid space
  var nextX = x + params.dt * newV;
  let minBound = 2.0;
  let maxBound = f32(params.gridRes) - 3.0;
  nextX = clamp(nextX, vec3<f32>(minBound), vec3<f32>(maxBound));

  // Project back inside vessel SDF if needed
  var nextWorld = gridToWorld(nextX);
  let sdf = vesselSDF(nextWorld);
  if (sdf > -0.012) {
    let normal = vesselNormal(nextWorld);
    nextWorld -= normal * (sdf + 0.012);
    let vn = dot(newV, normal);
    if (vn > 0.0) {
      newV -= vn * normal;
    }
  }

  // Update J (water) or F (sand with plastic return mapping)
  var nextJ = velJ[idx].w;
  if (isWater) {
    let divV = newC[0][0] + newC[1][1] + newC[2][2];
    nextJ = clamp(nextJ * (1.0 + params.dt * divV), 0.55, 1.45);
  } else {
    let I = mat3x3<f32>(
      vec3<f32>(1.0, 0.0, 0.0),
      vec3<f32>(0.0, 1.0, 0.0),
      vec3<f32>(0.0, 0.0, 1.0)
    );
    let Fprev = mat3x3<f32>(fRow0[idx].xyz, fRow1[idx].xyz, fRow2[idx].xyz);
    var F = (I + params.dt * newC) * Fprev;

    // Drucker-Prager plastic projection on F:
    // 1. Clamp volume ratio J (no tension beyond cohesion)
    let J = clamp(det3(F), 0.65, 1.25);
    let cohesion = select(0.0, 0.06, matType < 0.75);
    if (J > 1.0 + cohesion) {
      // Tension release: reset deformation gradient to identity
      F = I;
    } else {
      // Project excessive shear strain back onto the friction cone
      let traceF = (F[0][0] + F[1][1] + F[2][2]) / 3.0;
      let Fiso = mat3x3<f32>(
        vec3<f32>(traceF, 0.0, 0.0),
        vec3<f32>(0.0, traceF, 0.0),
        vec3<f32>(0.0, 0.0, traceF)
      );
      let Fdev = F - Fiso;
      let devNorm = sqrt(
        dot(Fdev[0], Fdev[0]) +
        dot(Fdev[1], Fdev[1]) +
        dot(Fdev[2], Fdev[2]) +
        1e-8
      );
      let maxDev = max(0.02, params.frictionAlpha * max(1.0 - J, 0.0) * 1.4 + cohesion);
      if (devNorm > maxDev) {
        F = Fiso + Fdev * (maxDev / devNorm);
      }
    }

    fRow0[idx] = vec4<f32>(F[0], 0.0);
    fRow1[idx] = vec4<f32>(F[1], 0.0);
    fRow2[idx] = vec4<f32>(F[2], 0.0);
  }

  posRad[idx] = vec4<f32>(nextWorld, pr.w);
  velJ[idx] = vec4<f32>(newV, nextJ);
  cRow0[idx] = vec4<f32>(newC[0], 0.0);
  cRow1[idx] = vec4<f32>(newC[1], 0.0);
  cRow2[idx] = vec4<f32>(newC[2], 0.0);
}
