import { terrainUvSeam as seam } from "../materials/street-material-constants";

// Address both charts independently. Interpolating UVs between them would
// stretch every texel between two unrelated parts of a repeating texture.
export const terrainSeamShader = `
struct TerrainChart {
  uv: vec2f,
  dx: vec2f,
  dy: vec2f,
}
fn terrainChart(uv: vec2f) -> TerrainChart {
  return TerrainChart(uv, dpdx(uv), dpdy(uv));
}
// The decoder only pairs charts with the same handedness. Extract their
// relative rotation from the two footprints for offsets and normal vectors.
fn terrainChartRotation(uv: vec2f, other: TerrainChart) -> mat2x2f {
  let dx = dpdx(uv);
  let dy = dpdy(uv);
  let axis = vec2f(dot(dx,other.dx)+dot(dy,other.dy),
    dx.x*other.dx.y-dx.y*other.dx.x+dy.x*other.dy.y-dy.y*other.dy.x);
  let r = axis/max(length(axis),1e-12);
  return mat2x2f(r,vec2f(-r.y,r.x));
}
fn terrainNeighbour(source: texture_2d<f32>, s: sampler, chart: TerrainChart) -> vec4f {
  return textureSampleGrad(source,s,chart.uv,chart.dx,chart.dy);
}
// The higher feature wins more of the overlap. At the split, exchanging
// the charts gives complementary shares. Equal heights get half each.
fn terrainSeamHeight(source: texture_2d<f32>, local: vec3f, chart: TerrainChart, proximity: f32) -> vec4f {
  if (proximity <= 0.) { return vec4f(local,0.); }
  let across = terrainSurfaceChannels(terrainNeighbour(source,baseSampler,chart));
  let share = proximity*smoothstep(-.5,.5,(across.x-local.x)*${seam.heightPreference}.0);
  return vec4f(mix(local,across,share),share);
}
fn terrainSeamColor(source: texture_2d<f32>, local: vec3f, chart: TerrainChart, share: f32) -> vec3f {
  if (share <= 0.) { return local; }
  return mix(local,terrainNeighbour(source,roadSurfaceSampler,chart).rgb,share);
}
fn terrainSeamNormal(source: texture_2d<f32>, local: vec2f, chart: TerrainChart, turn: mat2x2f, share: f32) -> vec2f {
  if (share <= 0.) { return local; }
  let across = terrainNeighbour(source,roadSurfaceSampler,chart).rg;
  return mix(local,.5+(across-.5)*turn,share);
}
`;

export const terrainSeamStart = `
  var chart: TerrainChart;
  var turn: mat2x2f;
  var proximity = vec4f(0.);
  var shares = vec4f(0.);
  if (road.featureFlags.z != 0.) {
    chart = terrainChart(v.layerUvs.zw);
    turn = terrainChartRotation(secondaryUv,chart);
    let distance = (1.-v.decalBlendAndPlantLight.x)*${seam.rangeMeters}.0;
    proximity = second*(1.-smoothstep(0.,${seam.overlapMeters},distance));
    // Keep colour and normal samples continuous even before height maps
    // are resident. Once available, height decides which features survive.
    shares = .5*proximity;
  }`;
