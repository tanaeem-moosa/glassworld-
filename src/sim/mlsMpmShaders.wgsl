// 3D MLS-MPM Compute Shaders (WebGPU / WGSL)
// Fixed-point atomic grid accumulation + Drucker-Prager granular plasticity + weakly compressible fluid
// + 3D analytical vessel & terrain SDFs + live wetness advection + closed-loop waterfall
// + coupled 3D rigid-body marbles + interactive 3D brush tools.
//
// WEBGPU BASELINE COMPATIBILITY:
// Uses 1 uniform buffer (binding 0) + EXACTLY 8 storage buffers (bindings 1..8).

// Explicit 16-byte aligned uniform layout (176 bytes total; verified against MlsMpmEngine.ts)
struct SimParams {
  // Byte   0.. 15: [gridRes, particleCount, vesselType (0=terrarium, 1=hourglass), terrainType (0..3)]
  simMeta: vec4<u32>,
  // Byte  16.. 31: [waterfallEnabled, marblesEnabled, sisyphusEnabled, frameCounter]
  flags: vec4<u32>,
  // Byte  32.. 47: [dt, gravityX, gravityY, gravityZ] (gravity in grid units/s^2)
  sim: vec4<f32>,
  // Byte  48.. 63: [boxHalfExtent, hgHalfHeight, hgNeckRadius, hgBulbRadius]
  vesselDims: vec4<f32>,
  // Byte  64.. 79: [stiffness, sandMu, sandLambda, frictionAlpha]
  matParams: vec4<f32>,
  // Byte  80.. 95: [emitterPos.xyz, emitterRadius]
  wfEmitter: vec4<f32>,
  // Byte  96..111: [emitterVel.xyz (grid units/s), drainMaxY]
  wfVelDrain: vec4<f32>,
  // Byte 112..127: [drainPos.xyz, drainRadius]
  wfDrain: vec4<f32>,
  // Byte 128..143: [brushPos.xyz, brushRadius]
  brushPosRad: vec4<f32>,
  // Byte 144..159: [brushVel.xyz (world units/s), brushMode (0=off,1=sculpt,2=pour_water,3=pour_sand,4=wet_spray)]
  brushVelMode: vec4<f32>,
  // Byte 160..175: [timeSec, brushActive (0/1), 0.0, 0.0]
  sisyphus: vec4<f32>,
};

struct GridCell {
  vx: atomic<i32>,
  vy: atomic<i32>,
  vz: atomic<i32>,
  mass: atomic<i32>,
  waterMass: atomic<i32>,
};

@group(0) @binding(0) var<uniform> params: SimParams;
// Shared zero-copy with Three.js: xyz = world pos in [-1, 1]^3, w = render radius
@group(0) @binding(1) var<storage, read_write> posRad: array<vec4<f32>>;
// Shared zero-copy with Three.js: rgb = base/dry albedo, a = legacy matKind (0 water / 1 sand)
@group(0) @binding(2) var<storage, read_write> colMat: array<vec4<f32>>;
// Shared zero-copy with Three.js: x = matKind (0 water / 1 sand), y = wetness [0..1], z = foamSpeed [0..1], w = grainHash [0..1]
@group(0) @binding(3) var<storage, read_write> state: array<vec4<f32>>;
// Internal: xyz = velocity in grid units/s, w = J (volume ratio for fluid)
@group(0) @binding(4) var<storage, read_write> velJ: array<vec4<f32>>;
// Internal: 6 vec4 per particle at idx * 6u + k: k=0..2 = APIC affine C columns, k=3..5 = deformation gradient F columns
@group(0) @binding(5) var<storage, read_write> particleAux: array<vec4<f32>>;
// Internal: 3D Eulerian grid (GRID_RES^3 cells, 20 bytes/cell)
@group(0) @binding(6) var<storage, read_write> grid: array<GridCell>;
// Shared zero-copy with Three.js: MAX_MARBLES * 4 = 24 vec4s:
//   [0..5]:   posRad  (xyz world pos, w radius; w <= 0 inactive)
//   [6..11]:  rotQuat (xyzw unit quaternion)
//   [12..17]: velMass (xyz world velocity in world units/s, w = invMass)
//   [18..23]: angMat  (xyz angular velocity in rad/s, w = matType 0.0 steel / 1.0 glass)
@group(0) @binding(7) var<storage, read_write> marbleState: array<vec4<f32>>;
// Internal: MAX_MARBLES * 6 = 36 atomic<i32> reaction impulses [fx, fy, fz, tx, ty, tz]
@group(0) @binding(8) var<storage, read_write> marbleAccum: array<atomic<i32>>;

const FIXED_POINT: f32 = 65536.0;
const INV_FIXED_POINT: f32 = 1.0 / 65536.0;
const MAX_MARBLES: u32 = 6u;
const MARBLE_FP: f32 = 4096.0;
const INV_MARBLE_FP: f32 = 1.0 / 4096.0;

// ---------------------------------------------------------------------------
// Math & Hash Helpers
// ---------------------------------------------------------------------------

fn hashU32(v: u32) -> u32 {
  var x = v;
  x = ((x >> 16u) ^ x) * 0x45d9f3bu;
  x = ((x >> 16u) ^ x) * 0x45d9f3bu;
  x = (x >> 16u) ^ x;
  return x;
}

fn rand01(seed: u32) -> f32 {
  return f32(hashU32(seed) & 0x00ffffffu) / 16777216.0;
}

// Safe smoothstep allowing edge0 > edge1 (matches src/sim/sdfConfig.ts identically)
fn safeSmoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
  let t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0);
  return t * t * (3.0 - 2.0 * t);
}

fn smin(a: f32, b: f32, k: f32) -> f32 {
  let h = max(k - abs(a - b), 0.0) / k;
  return min(a, b) - h * h * k * 0.25;
}

fn smax(a: f32, b: f32, k: f32) -> f32 {
  return -smin(-a, -b, k);
}

fn sdBox(p: vec3<f32>, b: vec3<f32>) -> f32 {
  let q = abs(p) - b;
  return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}

fn det3(m: mat3x3<f32>) -> f32 {
  return dot(m[0], cross(m[1], m[2]));
}

fn gridIndex(ix: u32, iy: u32, iz: u32) -> u32 {
  let n = params.simMeta.x;
  return (iz * n + iy) * n + ix;
}

fn worldToGrid(wpos: vec3<f32>) -> vec3<f32> {
  return (wpos * 0.5 + 0.5) * f32(params.simMeta.x);
}

fn gridToWorld(gpos: vec3<f32>) -> vec3<f32> {
  return (gpos / f32(params.simMeta.x)) * 2.0 - 1.0;
}

// ---------------------------------------------------------------------------
// Analytical Vessel & Interior Terrain SDFs (exact parity with src/sim/sdfConfig.ts)
// ---------------------------------------------------------------------------

fn hourglassRadius(y: f32) -> f32 {
  let h = params.vesselDims.y;
  let t = clamp(abs(y) / h, 0.0, 1.0);
  let waist = select(0.0, pow(max(t, 1e-7), 1.55), t > 0.0);
  let capU = max(0.0, (t - 0.72) / 0.28);
  let capTaper = 1.0 - 0.16 * capU * capU;
  return mix(params.vesselDims.z, params.vesselDims.w, waist) * capTaper;
}

// NEGATIVE = inside vessel interior, POSITIVE = outside glass wall
fn vesselSDF(p: vec3<f32>) -> f32 {
  if (params.simMeta.z == 0u) {
    let b = vec3<f32>(params.vesselDims.x);
    return sdBox(p, b);
  } else {
    let r = length(p.xz);
    let maxR = hourglassRadius(p.y);
    let dRadial = r - maxR;
    let dCap = abs(p.y) - params.vesselDims.y;
    return max(dRadial, dCap);
  }
}

// POSITIVE = open air / navigable fluid space, NEGATIVE = inside solid rock terrain
fn terrainHourglassTerraces(p: vec3<f32>) -> f32 {
  let r = length(p.xz);
  let invR = 1.0 / (r + 0.001);
  let cx = p.x * invR;
  let cz = p.z * invR;

  let ridgeLower = cx * (cx * cx - 3.0 * cz * cz);
  let ridgeUpper = cz * (3.0 * cx * cx - cz * cz);

  let lowerStep1 = 0.09 * safeSmoothstep(0.14, 0.22, r);
  let lowerStep2 = 0.095 * safeSmoothstep(0.25, 0.33, r);
  let lowerStep3 = 0.095 * safeSmoothstep(0.36, 0.44, r);
  let lowerCanyon = 0.036 * ridgeLower * safeSmoothstep(0.14, 0.34, r);
  let hLower = -0.82 + lowerStep1 + lowerStep2 + lowerStep3 + lowerCanyon;
  let dLower = (p.y - hLower) * 0.78;

  let upperStep1 = 0.085 * safeSmoothstep(0.21, 0.27, r);
  let upperStep2 = 0.085 * safeSmoothstep(0.29, 0.35, r);
  let upperCanyon = 0.028 * ridgeUpper * safeSmoothstep(0.18, 0.34, r);
  let hUpper = 0.38 + upperStep1 + upperStep2 + upperCanyon;

  let dUpperTop = (p.y - hUpper) * 0.80;
  let dUpperBottom = 0.26 - p.y;
  let dUpperHole = 0.19 - r;
  let dUpper = smax(smax(dUpperTop, dUpperBottom, 0.026), dUpperHole, 0.028);

  return min(dLower, dUpper);
}

fn terrainWaterfallCanyon(p: vec3<f32>) -> f32 {
  let zAbs = abs(p.z);

  let canyonWalls = 0.19 * safeSmoothstep(0.16, 0.72, zAbs) * safeSmoothstep(0.32, -0.22, p.x);
  let ledgeSlope = -0.055 * (p.x + 0.40) * safeSmoothstep(0.22, -0.15, p.x);
  let rockRipple = 0.018 * sin(p.x * 7.2 + p.z * 2.8) * cos(p.z * 5.4 - p.x * 2.2);
  let yCliff = p.y - canyonWalls - ledgeSlope - rockRipple;

  let dTier1 = sdBox(vec3<f32>(p.x + 0.77, yCliff + 0.32, p.z), vec3<f32>(0.43, 0.68, 1.0));
  let dTier2 = sdBox(vec3<f32>(p.x + 0.65, yCliff + 0.49, p.z), vec3<f32>(0.55, 0.51, 1.0));
  let dTier3 = sdBox(vec3<f32>(p.x + 0.55, yCliff + 0.66, p.z), vec3<f32>(0.65, 0.34, 1.0));

  let drainDist = length(vec2<f32>(p.x - 0.58, p.z));
  let basinRim = 0.035 * safeSmoothstep(0.46, 0.85, zAbs);
  let basinDish = -0.025 * safeSmoothstep(0.42, 0.0, drainDist);
  let hFloor = -0.82 + basinRim + basinDish + 0.008 * sin(p.x * 5.0) * cos(p.z * 5.0);
  let dFloor = p.y - hFloor;

  let dLedges = smin(smin(dTier1, dTier2, 0.045), dTier3, 0.045);
  return smin(dLedges, dFloor, 0.055) * 0.84;
}

fn terrainMarbleDunes(p: vec3<f32>) -> f32 {
  let r2 = min(p.x * p.x + p.z * p.z, 1.25);

  let bowl = -0.64 + 0.13 * r2;
  let tilt = -0.065 * p.x - 0.035 * p.z;
  let duneRidge = 0.068 * sin(p.x * 2.5 - 0.55 * sin(p.z * 2.3)) * cos(p.z * 1.85 + 0.3);
  let poolDist = length(vec2<f32>(p.x - 0.42, p.z - 0.22));
  let sidePool = -0.105 * safeSmoothstep(0.48, 0.0, poolDist);

  let h = clamp(bowl + tilt + duneRidge + sidePool, -0.74, -0.36);
  return (p.y - h) * 0.85;
}

fn terrainSDF(p: vec3<f32>) -> f32 {
  let t = params.simMeta.w;
  if (t == 1u) {
    return terrainHourglassTerraces(p);
  } else if (t == 2u) {
    return terrainWaterfallCanyon(p);
  } else if (t == 3u) {
    return terrainMarbleDunes(p);
  }
  return 10.0;
}

// Combined world obstacle SDF: NEGATIVE = navigable fluid space, POSITIVE = inside wall or solid terrain
fn solidSDF(p: vec3<f32>) -> f32 {
  return max(vesselSDF(p), -terrainSDF(p));
}

// Gradient of solidSDF: points from navigable space INTO the solid obstacle
fn solidNormal(p: vec3<f32>) -> vec3<f32> {
  let eps = 0.004;
  let dx = solidSDF(p + vec3<f32>(eps, 0.0, 0.0)) - solidSDF(p - vec3<f32>(eps, 0.0, 0.0));
  let dy = solidSDF(p + vec3<f32>(0.0, eps, 0.0)) - solidSDF(p - vec3<f32>(0.0, eps, 0.0));
  let dz = solidSDF(p + vec3<f32>(0.0, 0.0, eps)) - solidSDF(p - vec3<f32>(0.0, 0.0, eps));
  let n = vec3<f32>(dx, dy, dz);
  let len = length(n);
  if (len < 1e-6) {
    return vec3<f32>(0.0, 1.0, 0.0);
  }
  return n / len;
}

// ---------------------------------------------------------------------------
// Pass 1: Clear Grid & Marble Reaction Accumulators
// ---------------------------------------------------------------------------
@compute @workgroup_size(64)
fn clearGrid(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x < MAX_MARBLES * 6u) {
    atomicStore(&marbleAccum[id.x], 0);
  }
  let n = params.simMeta.x;
  let total = n * n * n;
  if (id.x >= total) {
    return;
  }
  atomicStore(&grid[id.x].vx, 0);
  atomicStore(&grid[id.x].vy, 0);
  atomicStore(&grid[id.x].vz, 0);
  atomicStore(&grid[id.x].mass, 0);
  atomicStore(&grid[id.x].waterMass, 0);
}

// ---------------------------------------------------------------------------
// Pass 2: Particle to Grid (P2G)
// ---------------------------------------------------------------------------
@compute @workgroup_size(64)
fn p2g(@builtin(global_invocation_id) id: vec3<u32>) {
  let idx = id.x;
  if (idx >= params.simMeta.y) {
    return;
  }

  let pr = posRad[idx];
  let st = state[idx];
  let vj = velJ[idx];
  let isWater = st.x < 0.5;
  let wetness = clamp(st.y, 0.0, 1.0);

  let x = worldToGrid(pr.xyz);
  let v = vj.xyz;

  let auxBase = idx * 6u;
  let C = mat3x3<f32>(
    particleAux[auxBase + 0u].xyz,
    particleAux[auxBase + 1u].xyz,
    particleAux[auxBase + 2u].xyz
  );

  let pMass = select(1.4, 1.0, isWater);
  let dt = params.sim.x;
  let stiffness = params.matParams.x;
  let sandMu = params.matParams.y;
  let sandLambda = params.matParams.z;
  let frictionAlpha = params.matParams.w;

  var stress = mat3x3<f32>(
    vec3<f32>(0.0),
    vec3<f32>(0.0),
    vec3<f32>(0.0)
  );

  if (isWater) {
    let J = clamp(vj.w, 0.55, 1.5);
    let pressure = clamp(stiffness * (1.0 / (J * J * J) - 1.0), -0.15 * stiffness, 12.0 * stiffness);
    let visc = 0.08;
    let symC = 0.5 * (C + transpose(C));
    stress = mat3x3<f32>(
      vec3<f32>(-pressure, 0.0, 0.0),
      vec3<f32>(0.0, -pressure, 0.0),
      vec3<f32>(0.0, 0.0, -pressure)
    ) + visc * symC;
  } else {
    let F = mat3x3<f32>(
      particleAux[auxBase + 3u].xyz,
      particleAux[auxBase + 4u].xyz,
      particleAux[auxBase + 5u].xyz
    );
    let J = clamp(det3(F), 0.5, 1.5);
    let cohesion = wetness * 10.0;
    let effFriction = frictionAlpha + safeSmoothstep(0.20, 0.65, wetness) * 0.48;

    let B = F * transpose(F);
    let traceB = B[0][0] + B[1][1] + B[2][2];
    let iso = traceB / 3.0;
    let Bdev = B - mat3x3<f32>(
      vec3<f32>(iso, 0.0, 0.0),
      vec3<f32>(0.0, iso, 0.0),
      vec3<f32>(0.0, 0.0, iso)
    );

    let rawPressure = -sandLambda * (J - 1.0);
    let pressure = max(rawPressure, -cohesion);

    var shear = sandMu * Bdev;
    let shearNorm = sqrt(
      dot(shear[0], shear[0]) +
      dot(shear[1], shear[1]) +
      dot(shear[2], shear[2]) +
      1e-8
    );
    let yieldLimit = max(0.0, effFriction * max(pressure, 0.0) + cohesion);
    if (shearNorm > yieldLimit) {
      shear = shear * (yieldLimit / shearNorm);
    }

    stress = mat3x3<f32>(
      vec3<f32>(-pressure, 0.0, 0.0),
      vec3<f32>(0.0, -pressure, 0.0),
      vec3<f32>(0.0, 0.0, -pressure)
    ) + shear;
  }

  let eq = (-dt * 4.0) * stress + pMass * C;

  // Quadratic B-spline weights
  let base = vec3<i32>(floor(x - vec3<f32>(0.5)));
  let fx = x - vec3<f32>(base);
  let w0 = 0.5 * (1.5 - fx) * (1.5 - fx);
  let w1 = 0.75 - (fx - 1.0) * (fx - 1.0);
  let w2 = 0.5 * (fx - 0.5) * (fx - 0.5);
  let weights = array<vec3<f32>, 3>(w0, w1, w2);

  let n = i32(params.simMeta.x);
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

        let momentum = clamp(weight * (pMass * v + eq * dpos), vec3<f32>(-200.0), vec3<f32>(200.0));
        let mContrib = weight * pMass;
        let mFixed = i32(round(mContrib * FIXED_POINT));

        let cellIdx = gridIndex(u32(ix), u32(iy), u32(iz));
        atomicAdd(&grid[cellIdx].vx, i32(round(momentum.x * FIXED_POINT)));
        atomicAdd(&grid[cellIdx].vy, i32(round(momentum.y * FIXED_POINT)));
        atomicAdd(&grid[cellIdx].vz, i32(round(momentum.z * FIXED_POINT)));
        atomicAdd(&grid[cellIdx].mass, mFixed);
        if (isWater) {
          atomicAdd(&grid[cellIdx].waterMass, mFixed);
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Pass 3: Update Grid (gravity + interactive sculpt + marble coupling + 3D SDF boundaries)
// ---------------------------------------------------------------------------
@compute @workgroup_size(64)
fn updateGrid(@builtin(global_invocation_id) id: vec3<u32>) {
  let n = params.simMeta.x;
  let total = n * n * n;
  if (id.x >= total) {
    return;
  }

  let massInt = atomicLoad(&grid[id.x].mass);
  if (massInt <= 0) {
    return;
  }

  let mass = f32(massInt) * INV_FIXED_POINT;
  let waterMassInt = atomicLoad(&grid[id.x].waterMass);
  let waterFrac = clamp(f32(waterMassInt) / f32(massInt), 0.0, 1.0);

  var vel = vec3<f32>(
    f32(atomicLoad(&grid[id.x].vx)) * INV_FIXED_POINT,
    f32(atomicLoad(&grid[id.x].vy)) * INV_FIXED_POINT,
    f32(atomicLoad(&grid[id.x].vz)) * INV_FIXED_POINT
  ) / mass;

  let dt = params.sim.x;
  let dxWorld = 2.0 / f32(n);
  let invDxWorld = 0.5 * f32(n);

  // Apply 3D gravity vector
  vel += dt * params.sim.yzw;

  // Mild global damping for long-term stability
  vel *= 0.9992;

  // Compute grid cell world position
  let ix = id.x % n;
  let iy = (id.x / n) % n;
  let iz = id.x / (n * n);
  let wpos = gridToWorld(vec3<f32>(f32(ix), f32(iy), f32(iz)));

  // Interactive 3D Sculpt / Push brush (brushMode == 1)
  let brushMode = u32(round(params.brushVelMode.w));
  if (params.sisyphus.y > 0.5 && brushMode == 1u) {
    let bPos = params.brushPosRad.xyz;
    let bRad = max(params.brushPosRad.w, 0.05);
    let toCell = wpos - bPos;
    let bDist = length(toCell);
    if (bDist < bRad) {
      let falloff = 1.0 - bDist / bRad;
      let wBrush = falloff * falloff;
      let pushDir = select(vec3<f32>(0.0, 1.0, 0.0), toCell / bDist, bDist > 1e-4);
      let bVelGrid = clamp(params.brushVelMode.xyz * 8.5, vec3<f32>(-28.0), vec3<f32>(28.0));
      let targetPush = bVelGrid + pushDir * 3.8 + vec3<f32>(0.0, 3.2, 0.0);
      vel = mix(vel, targetPush, clamp(wBrush * 0.42, 0.0, 0.65));
    }
  }

  // Two-way coupling with active 3D rigid-body marbles (crisp trench plowing & berm ridges)
  if (params.flags.y == 1u) {
    for (var m: u32 = 0u; m < MAX_MARBLES; m = m + 1u) {
      let mPR = marbleState[m];
      if (mPR.w <= 0.0) { continue; }
      let relWorld = wpos - mPR.xyz;
      let dist = length(relWorld);
      let influenceR = mPR.w + 0.024;
      if (dist < influenceR) {
        let nrm = select(vec3<f32>(0.0, 1.0, 0.0), relWorld / dist, dist > 1e-5);
        let mVelWorld = marbleState[2u * MAX_MARBLES + m].xyz;
        let mAng = marbleState[3u * MAX_MARBLES + m].xyz;
        let surfVelWorld = mVelWorld + cross(mAng, relWorld);

        let cellVelWorld = vel * dxWorld;
        let relVel = cellVelWorld - surfVelWorld;
        let vn = dot(relVel, nrm);
        let penWeight = 1.0 - safeSmoothstep(mPR.w - 0.015, influenceR, dist);

        let vt = relVel - vn * nrm;
        let dragCoeff = mix(0.42, 0.14, waterFrac);
        let dvNormal = select(vec3<f32>(0.0), -vn * nrm, vn < 0.0);

        // Plow sand sideways and slightly upward to build crisp twin berms flanking carved trenches
        let lateralXZ = vec2<f32>(relWorld.x, relWorld.z);
        let latLen = length(lateralXZ);
        let latDir = select(vec2<f32>(0.0), lateralXZ / latLen, latLen > 1e-4);
        let mHorizSpeed = length(vec2<f32>(mVelWorld.x, mVelWorld.z));
        let bermFactor = (1.0 - waterFrac) * clamp(mHorizSpeed * 1.45, 0.0, 0.85) * penWeight;
        let plowVec = vec3<f32>(latDir.x, 0.35, latDir.y) * (bermFactor * 0.42);

        let dvWorld = (dvNormal - vt * dragCoeff) * penWeight + plowVec;

        vel += dvWorld * invDxWorld;
        if (dist < mPR.w) {
          vel += nrm * min((mPR.w - dist) * 22.0, 3.0);
        }

        // Accumulate opposite reaction impulse & torque onto marble (softened clamp so heavy steel plows smoothly)
        let reactImp = clamp(-dvWorld * mass * 0.55, vec3<f32>(-14.0), vec3<f32>(14.0));
        let torqueImp = clamp(cross(relWorld, reactImp), vec3<f32>(-6.0), vec3<f32>(6.0));
        let aBase = m * 6u;
        atomicAdd(&marbleAccum[aBase + 0u], i32(round(reactImp.x * MARBLE_FP)));
        atomicAdd(&marbleAccum[aBase + 1u], i32(round(reactImp.y * MARBLE_FP)));
        atomicAdd(&marbleAccum[aBase + 2u], i32(round(reactImp.z * MARBLE_FP)));
        atomicAdd(&marbleAccum[aBase + 3u], i32(round(torqueImp.x * MARBLE_FP)));
        atomicAdd(&marbleAccum[aBase + 4u], i32(round(torqueImp.y * MARBLE_FP)));
        atomicAdd(&marbleAccum[aBase + 5u], i32(round(torqueImp.z * MARBLE_FP)));
      }
    }
  }

  // Outer domain safety margin (2 cells)
  let margin = 2u;
  if (ix < margin && vel.x < 0.0) { vel.x = 0.0; }
  if (ix >= n - margin && vel.x > 0.0) { vel.x = 0.0; }
  if (iy < margin && vel.y < 0.0) { vel.y = 0.0; }
  if (iy >= n - margin && vel.y > 0.0) { vel.y = 0.0; }
  if (iz < margin && vel.z < 0.0) { vel.z = 0.0; }
  if (iz >= n - margin && vel.z > 0.0) { vel.z = 0.0; }

  // Combined 3D vessel + interior terrain SDF collision with water-blended friction
  let wallFriction = mix(0.92, 0.992, waterFrac);
  let dist = solidSDF(wpos);
  if (dist > -0.028) {
    let normal = solidNormal(wpos); // points INTO solid obstacle
    let vn = dot(vel, normal);
    if (vn > 0.0) {
      let vt = vel - vn * normal;
      vel = vt * wallFriction;
    }
    if (dist > 0.0) {
      vel -= normal * min(dist * 18.0, 2.5);
    }
  }

  // Static-friction micro-creep arrest on resting sand dunes & carved ridges
  let preClampSpeed = length(vel);
  if (waterFrac < 0.25) {
    let gridScale = f32(params.simMeta.x) / 48.0;
    let creep = safeSmoothstep(0.0, 0.38 * gridScale, preClampSpeed);
    vel *= mix(0.72, 1.0, creep);
  }

  // Clamp velocity for CFL safety
  let speed = length(vel);
  let maxSpeed = 0.45 / max(dt, 1e-4);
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
  if (idx >= params.simMeta.y) {
    return;
  }

  let pr = posRad[idx];
  var st = state[idx];
  let auxBase = idx * 6u;
  let dt = params.sim.x;
  let brushMode = u32(round(params.brushVelMode.w));

  // Interactive Pour Water (2) / Pour Sand (3) recycling
  if (params.sisyphus.y > 0.5 && (brushMode == 2u || brushMode == 3u)) {
    let bPos = params.brushPosRad.xyz;
    let bRad = max(params.brushPosRad.w, 0.06);
    if (((idx + params.flags.w * 97u) % 96u == 0u) && length(pr.xyz - bPos) > bRad * 1.15) {
      let seedBase = idx * 1664525u + params.flags.w * 1013904223u;
      let u1 = rand01(seedBase + 1u);
      let u2 = rand01(seedBase + 2u);
      let u3 = rand01(seedBase + 3u);
      let ang = u1 * 6.2831853;
      let rad = sqrt(u2) * bRad * 0.52;
      let yJit = (u3 - 0.5) * bRad * 0.45;
      var spawnPos = bPos + vec3<f32>(cos(ang) * rad, yJit, sin(ang) * rad);
      let sdfSpawn = solidSDF(spawnPos);
      if (sdfSpawn > -0.025) {
        spawnPos -= solidNormal(spawnPos) * (sdfSpawn + 0.03);
      }

      let bVelBase = clamp(params.brushVelMode.xyz * 5.5, vec3<f32>(-10.0), vec3<f32>(10.0));
      let jitterVel = vec3<f32>((u1 - 0.5) * 1.4, select(-3.6, -4.8, brushMode == 2u), (u2 - 0.5) * 1.4);
      let spawnVel = bVelBase + jitterVel;

      if (brushMode == 2u) {
        // Pour Water
        let tint = 0.92 + u3 * 0.14;
        colMat[idx] = vec4<f32>(min(1.0, 0.11 * tint), min(1.0, 0.60 * tint), min(1.0, 0.93 * tint), 0.0);
        state[idx] = vec4<f32>(0.0, 0.0, 0.35, st.w);
      } else {
        // Pour Sand (linear RGB)
        let grain = 0.88 + u3 * 0.22;
        colMat[idx] = vec4<f32>(min(1.0, 0.68 * grain), min(1.0, 0.45 * grain), min(1.0, 0.18 * grain), 1.0);
        state[idx] = vec4<f32>(1.0, 0.0, 0.0, st.w);
      }

      posRad[idx] = vec4<f32>(spawnPos, pr.w);
      velJ[idx] = vec4<f32>(spawnVel, 1.0);
      particleAux[auxBase + 0u] = vec4<f32>(0.0);
      particleAux[auxBase + 1u] = vec4<f32>(0.0);
      particleAux[auxBase + 2u] = vec4<f32>(0.0);
      particleAux[auxBase + 3u] = vec4<f32>(1.0, 0.0, 0.0, 0.0);
      particleAux[auxBase + 4u] = vec4<f32>(0.0, 1.0, 0.0, 0.0);
      particleAux[auxBase + 5u] = vec4<f32>(0.0, 0.0, 1.0, 0.0);
      return;
    }
  }

  let isWater = st.x < 0.5;
  var wetness = clamp(st.y, 0.0, 1.0);
  var foamSpeed = clamp(st.z, 0.0, 1.0);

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
  var localWaterRatio: f32 = 0.0;

  let n = i32(params.simMeta.x);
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
        let s = 4.0 * weight;
        newC[0] += s * gVel * dpos.x;
        newC[1] += s * gVel * dpos.y;
        newC[2] += s * gVel * dpos.z;

        if (!isWater) {
          let cMassInt = atomicLoad(&grid[cellIdx].mass);
          if (cMassInt > 0) {
            let cWaterInt = atomicLoad(&grid[cellIdx].waterMass);
            localWaterRatio += weight * clamp(f32(cWaterInt) / f32(cMassInt), 0.0, 1.0);
          }
        }
      }
    }
  }

  // Advect particle position in grid space
  var nextX = x + dt * newV;
  let minBound = 2.0;
  let maxBound = f32(params.simMeta.x) - 3.0;
  nextX = clamp(nextX, vec3<f32>(minBound), vec3<f32>(maxBound));
  var nextWorld = gridToWorld(nextX);

  // Project back into navigable space (vessel + interior terrain SDF)
  let sdf = solidSDF(nextWorld);
  if (sdf > -0.012) {
    let normal = solidNormal(nextWorld);
    nextWorld -= normal * (sdf + 0.012);
    let vn = dot(newV, normal);
    if (vn > 0.0) {
      newV -= vn * normal;
    }
  }

  // Project particles cleanly out of active 3D marble spheres
  if (params.flags.y == 1u) {
    let invDxWorld = 0.5 * f32(params.simMeta.x);
    for (var m: u32 = 0u; m < MAX_MARBLES; m = m + 1u) {
      let mPR = marbleState[m];
      if (mPR.w <= 0.0) { continue; }
      let rel = nextWorld - mPR.xyz;
      let dist = length(rel);
      let minDist = mPR.w + 0.010;
      if (dist < minDist) {
        let nrm = select(vec3<f32>(0.0, 1.0, 0.0), rel / dist, dist > 1e-5);
        nextWorld = mPR.xyz + nrm * minDist;
        // Delicate Zen-garden berm lift flanking the miniature marble track
        if (!isWater) {
          let latLen = length(vec2<f32>(rel.x, rel.z));
          let latDir = select(vec2<f32>(0.0), vec2<f32>(rel.x, rel.z) / latLen, latLen > 1e-4);
          nextWorld.x += latDir.x * 0.005;
          nextWorld.z += latDir.y * 0.005;
          nextWorld.y += 0.008;
        }
        let mVelGrid = marbleState[2u * MAX_MARBLES + m].xyz * invDxWorld;
        let relV = newV - mVelGrid;
        let vn = dot(relV, nrm);
        if (vn < 0.0) {
          newV -= vn * nrm;
        }
      }
    }
  }

  // Closed-loop GPU waterfall drain -> emitter recycle
  var nextJ = velJ[idx].w;
  var recycledWaterfall = false;
  if (params.flags.x == 1u && isWater) {
    let drainDist = length(nextWorld.xz - params.wfDrain.xz);
    if (nextWorld.y < params.wfVelDrain.w && drainDist < params.wfDrain.w) {
      let seedBase = idx * 747796405u + params.flags.w * 2891336453u;
      let uGate = rand01(seedBase);
      // Bottom layer always recycles; upper drain band recycles smoothly so plunge pool stays full
      if (nextWorld.y < params.wfVelDrain.w - 0.055 || uGate < 0.42) {
        let u1 = rand01(seedBase + 11u);
        let u2 = rand01(seedBase + 23u);
        let u3 = rand01(seedBase + 37u);
        let ang = u1 * 6.2831853;
        let rad = sqrt(u2) * params.wfEmitter.w;
        let yJit = (u3 - 0.5) * params.wfEmitter.w * 0.65;
        nextWorld = params.wfEmitter.xyz + vec3<f32>(cos(ang) * rad * 0.65, yJit, sin(ang) * rad);
        newV = params.wfVelDrain.xyz + vec3<f32>((u1 - 0.5) * 0.9, (u3 - 0.5) * 0.6, (u2 - 0.5) * 1.1);
        nextJ = 1.0;
        newC = mat3x3<f32>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
        foamSpeed = 0.12;
        recycledWaterfall = true;
      }
    }
  }

  if (isWater) {
    if (!recycledWaterfall) {
      let gridScale = f32(params.simMeta.x) / 48.0;
      let divV = newC[0][0] + newC[1][1] + newC[2][2];
      nextJ = clamp(nextJ * (1.0 + dt * divV), 0.55, 1.45);
      foamSpeed = clamp(
        mix(foamSpeed * 0.94, safeSmoothstep(13.0 * gridScale, 32.0 * gridScale, length(newV)), 0.35),
        0.0,
        1.0
      );
    }
  } else {
    // Live wetness advection from neighboring water cells
    if (localWaterRatio > 0.06) {
      let soakStep = clamp((localWaterRatio - 0.06) * 2.2 * dt * 18.0, 0.0, 0.16);
      wetness = clamp(wetness + soakStep * (1.0 - wetness), 0.0, 1.0);
    }

    // Interactive Wet Mist Spray brush (brushMode == 4)
    if (params.sisyphus.y > 0.5 && brushMode == 4u) {
      let bDist = length(nextWorld - params.brushPosRad.xyz);
      let bRad = max(params.brushPosRad.w, 0.05);
      if (bDist < bRad) {
        let spray = (1.0 - bDist / bRad) * 0.22;
        wetness = clamp(wetness + spray, 0.0, 1.0);
      }
    }

    // Update deformation gradient F with Drucker-Prager plastic return mapping
    let I = mat3x3<f32>(
      vec3<f32>(1.0, 0.0, 0.0),
      vec3<f32>(0.0, 1.0, 0.0),
      vec3<f32>(0.0, 0.0, 1.0)
    );
    let Fprev = mat3x3<f32>(
      particleAux[auxBase + 3u].xyz,
      particleAux[auxBase + 4u].xyz,
      particleAux[auxBase + 5u].xyz
    );
    var F = (I + dt * newC) * Fprev;

    let J = clamp(det3(F), 0.55, 1.35);
    let cohesionPlastic = wetness * 0.22;
    if (J > 1.0 + cohesionPlastic) {
      if (wetness < 0.08) {
        // Dry cohesionless sand gently relaxes tension so grains pour cleanly through the hourglass waist
        F = I + (F - I) * 0.65;
      } else {
        // Cohesive kinetic/wet sand rescales isotropically to the cohesion cap (preserves 3D rotation!)
        let s = pow((1.0 + cohesionPlastic) / J, 0.3333333);
        F = F * s;
      }
    }

    // Rotation-preserving shear return mapping on B = F * F^T (pure rotations have dev(B) == 0)
    let B = F * transpose(F);
    let iso = max((B[0][0] + B[1][1] + B[2][2]) / 3.0, 0.25);
    let Bdev = B - mat3x3<f32>(
      vec3<f32>(iso, 0.0, 0.0),
      vec3<f32>(0.0, iso, 0.0),
      vec3<f32>(0.0, 0.0, iso)
    );
    let devNorm = sqrt(
      dot(Bdev[0], Bdev[0]) +
      dot(Bdev[1], Bdev[1]) +
      dot(Bdev[2], Bdev[2]) +
      1e-8
    );
    let effFriction = params.matParams.w + safeSmoothstep(0.20, 0.65, wetness) * 0.48;
    let maxDev = max(0.015, effFriction * max(1.0 - J, 0.0) * 2.2 + cohesionPlastic * 2.4);
    if (devNorm > maxDev) {
      let shrink = (1.0 - maxDev / devNorm) * (0.48 / iso);
      let M = I - shrink * Bdev;
      F = M * F;
    }

    particleAux[auxBase + 3u] = vec4<f32>(F[0], 0.0);
    particleAux[auxBase + 4u] = vec4<f32>(F[1], 0.0);
    particleAux[auxBase + 5u] = vec4<f32>(F[2], 0.0);
  }

  posRad[idx] = vec4<f32>(nextWorld, pr.w);
  velJ[idx] = vec4<f32>(newV, nextJ);
  state[idx] = vec4<f32>(st.x, wetness, foamSpeed, st.w);
  particleAux[auxBase + 0u] = vec4<f32>(newC[0], 0.0);
  particleAux[auxBase + 1u] = vec4<f32>(newC[1], 0.0);
  particleAux[auxBase + 2u] = vec4<f32>(newC[2], 0.0);
}

// ---------------------------------------------------------------------------
// Pass 5: Update 3D Rigid-Body Marbles
// ---------------------------------------------------------------------------
var<workgroup> wgMarblePosRad: array<vec4<f32>, 6>;
var<workgroup> wgMarbleVelMass: array<vec4<f32>, 6>;

@compute @workgroup_size(8)
fn updateMarbles(@builtin(local_invocation_id) lid: vec3<u32>) {
  let m = lid.x;
  let inRange = m < MAX_MARBLES;

  var pos = vec3<f32>(0.0);
  var r: f32 = 0.0;
  var q = vec4<f32>(0.0, 0.0, 0.0, 1.0);
  var vel = vec3<f32>(0.0);
  var invMass: f32 = 0.0;
  var ang = vec3<f32>(0.0);
  var matType: f32 = 0.0;
  var isActive = false;

  let dt = params.sim.x;
  let dxWorld = 2.0 / f32(params.simMeta.x);

  if (inRange && params.flags.y == 1u) {
    let mPR = marbleState[m];
    if (mPR.w > 0.0) {
      isActive = true;
      pos = mPR.xyz;
      r = mPR.w;
      q = marbleState[MAX_MARBLES + m];
      let vm = marbleState[2u * MAX_MARBLES + m];
      vel = vm.xyz;
      invMass = vm.w;
      let am = marbleState[3u * MAX_MARBLES + m];
      ang = am.xyz;
      matType = am.w;

      let invI = invMass / max(0.4 * r * r, 1e-5);

      // Gravity converted from grid units/s^2 to world units/s^2
      vel += dt * (params.sim.yzw * dxWorld);

      // MPM sand/water reaction impulse & torque
      let aBase = m * 6u;
      let reactImp = vec3<f32>(
        f32(atomicLoad(&marbleAccum[aBase + 0u])) * INV_MARBLE_FP,
        f32(atomicLoad(&marbleAccum[aBase + 1u])) * INV_MARBLE_FP,
        f32(atomicLoad(&marbleAccum[aBase + 2u])) * INV_MARBLE_FP
      );
      let torqueImp = vec3<f32>(
        f32(atomicLoad(&marbleAccum[aBase + 3u])) * INV_MARBLE_FP,
        f32(atomicLoad(&marbleAccum[aBase + 4u])) * INV_MARBLE_FP,
        f32(atomicLoad(&marbleAccum[aBase + 5u])) * INV_MARBLE_FP
      );
      vel += clamp(reactImp * invMass, vec3<f32>(-0.45), vec3<f32>(0.45)) * 0.85;
      ang += clamp(torqueImp * invI, vec3<f32>(-5.0), vec3<f32>(5.0)) * 0.65;

      // Optional Sisyphus concentric non-colliding Zen tracks for miniature 1/5th-scale marbles
      if (params.flags.z == 1u) {
        var theta = 0.0;
        var roseR = 0.34;
        if (m == 0u) {
          // Outer 5-petal rose for steel bearing
          theta = 0.52 * params.sisyphus.x;
          roseR = 0.56 + 0.10 * sin(2.5 * theta);
        } else if (m == 1u) {
          // Middle counter-rotating 4-petal rose for crystal glass bead
          theta = -0.68 * params.sisyphus.x + 1.5707963;
          roseR = 0.32 + 0.08 * sin(2.0 * theta);
        } else if (m == 2u) {
          // Inner spiral for third miniature steel bearing
          theta = 0.88 * params.sisyphus.x + 3.1415926;
          roseR = 0.13 + 0.05 * sin(1.5 * theta);
        } else {
          theta = 0.45 * params.sisyphus.x + f32(m) * 1.9;
          roseR = 0.44 + 0.04 * sin(2.0 * theta);
        }
        let targetXZ = vec2<f32>(cos(theta), sin(theta)) * roseR;
        let toTarget = targetXZ - pos.xz;
        let pull = clamp(toTarget * 6.5 - vel.xz * 1.6, vec2<f32>(-3.2), vec2<f32>(3.2));
        vel.x += dt * pull.x;
        vel.z += dt * pull.y;
      }

      // Allow Sculpt brush to gently push marbles
      let brushMode = u32(round(params.brushVelMode.w));
      if (params.sisyphus.y > 0.5 && brushMode == 1u) {
        let bRad = max(params.brushPosRad.w, 0.06) + r;
        let toMarble = pos - params.brushPosRad.xyz;
        let bDist = length(toMarble);
        if (bDist < bRad) {
          let w = 1.0 - bDist / bRad;
          let push = clamp(params.brushVelMode.xyz * 0.45, vec3<f32>(-1.8), vec3<f32>(1.8));
          vel += dt * push * w * 8.0;
        }
      }

      // Subtle aerodynamic / rolling damping
      vel *= 0.996;
      ang *= 0.992;

      // Integrate position
      pos += dt * vel;
    }
    wgMarblePosRad[m] = vec4<f32>(pos, r);
    wgMarbleVelMass[m] = vec4<f32>(vel, invMass);
  }

  // Uniform control flow barrier before symmetric marble-vs-marble collisions
  workgroupBarrier();

  if (isActive) {
    // Marble-vs-marble elastic collisions
    for (var j: u32 = 0u; j < MAX_MARBLES; j = j + 1u) {
      if (j == m) { continue; }
      let otherPR = wgMarblePosRad[j];
      if (otherPR.w <= 0.0) { continue; }
      let otherVM = wgMarbleVelMass[j];
      let delta = pos - otherPR.xyz;
      let dist = length(delta);
      let minDist = r + otherPR.w;
      if (dist < minDist) {
        let nrm = select(vec3<f32>(1.0, 0.0, 0.0), delta / dist, dist > 1e-5);
        let invSum = max(invMass + otherVM.w, 1e-6);
        let share = invMass / invSum;
        pos += nrm * (minDist - dist) * share;

        let relV = vel - otherVM.xyz;
        let vn = dot(relV, nrm);
        if (vn < 0.0) {
          let restitution = 0.55;
          vel -= nrm * ((1.0 + restitution) * vn * share);
        }
      }
    }

    // Marble-vs-solidSDF collisions (2 iterations for clean wall + terrain corner resolution)
    let bounce = select(0.28, 0.38, matType > 0.5);
    for (var iter: u32 = 0u; iter < 2u; iter = iter + 1u) {
      let sdf = solidSDF(pos);
      let pen = sdf + r;
      if (pen > 0.0) {
        let nrm = solidNormal(pos); // points INTO solid
        pos -= nrm * pen;
        let vn = dot(vel, nrm);
        if (vn > 0.0) {
          let vt = vel - vn * nrm;
          vel = vt * 0.985 - nrm * (vn * bounce);

          // Rolling without slip: outward surface normal = -nrm
          let outN = -nrm;
          let spin = dot(ang, outN) * outN;
          let rollAng = cross(outN, vt) / max(r, 0.02) + spin * 0.97;
          ang = mix(ang, rollAng, 0.45);
        }
      }
    }

    // Velocity safety clamps
    let spd = length(vel);
    if (spd > 3.5) {
      vel *= 3.5 / spd;
    }
    let angSpd = length(ang);
    if (angSpd > 25.0) {
      ang *= 25.0 / angSpd;
    }

    // Quaternion integration: dq = 0.5 * dt * omega_quat * q
    let dq = vec4<f32>(
      0.5 * dt * (q.w * ang + cross(ang, q.xyz)),
      -0.5 * dt * dot(ang, q.xyz)
    );
    let qNext = q + dq;
    let qLen = length(qNext);
    q = select(vec4<f32>(0.0, 0.0, 0.0, 1.0), qNext / qLen, qLen > 1e-5);

    marbleState[m] = vec4<f32>(pos, r);
    marbleState[MAX_MARBLES + m] = q;
    marbleState[2u * MAX_MARBLES + m] = vec4<f32>(vel, invMass);
    marbleState[3u * MAX_MARBLES + m] = vec4<f32>(ang, matType);
  }
}
