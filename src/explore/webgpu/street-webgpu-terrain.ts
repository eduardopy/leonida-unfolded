import { sectorSurfaceShader } from "./street-webgpu-sector-surface";
import type { TerrainSectorInputs } from "./street-webgpu-sector-views";
import { streetWebgpuRoadTableShader } from "./street-webgpu-road";
import { terrainWaterShader } from "./street-webgpu-terrain-water";
import { terrainSeamShader, terrainSeamStart } from "./street-webgpu-terrain-seams";
import type { StreetTextureHandle } from "../materials/street-texture-handle";
import type { Bounds } from "../../map/native-spatial";
import {
  terrainAuxiliaryBlend,
  terrainSurfaceNormal,
  spxUv3StaticLayout as spxLayout,
  terrainParallaxControls as pxm,
  streetVegetationDither as gradientNoise,
} from "../materials/street-material-constants";
import { terrainSectorMeters } from "../world/street-grid";
import {
  roadDetailFarDepth,
  roadHeightMinimumContribution,
  roadWeightBaseline,
  roadWeightDenominatorMinimum,
} from "../materials/street-road-material";
import {
  terrainProjectedDetailFloor,
  terrainProjectedDetailGain,
  terrainProjectedDetailMipBias,
  streetSectorRelief,
  type TerrainLayers,
} from "../terrain/street-terrain-material";
import {
  streetWebgpuFrameQuality,
  streetWebgpuTerrainNormalBinding,
  streetWebgpuTerrainParallaxControlBinding,
  streetWebgpuSectorBlendBindings,
  streetWebgpuTerrainNormalSamplerBinding,
  streetWebgpuTerrainTable as terrainTable,
  streetWebgpuTerrainMaskSamplerBinding,
  streetWebgpuTerrainSectorPageMode,
  streetGroundSunReflection,
  streetWebgpuTerrainProjectionMode as terrainProjection,
} from "./street-webgpu-constants";

export type StreetWebgpuTerrainInputs = {
  material: TerrainLayers;
  colors: readonly StreetTextureHandle[];
  heights?: readonly StreetTextureHandle[];
  mask?: StreetTextureHandle;
  maskClamp: boolean;
  atlas?: StreetTextureHandle;
  sectorBlend?: {
    texture: StreetTextureHandle;
    bounds: Bounds;
    normal?: StreetTextureHandle;
    relief?: TerrainSectorInputs;
  };
  parallaxControl?: StreetTextureHandle;
  surfaceNormal?: StreetTextureHandle;
  details?: readonly StreetTextureHandle[];
  normals?: readonly (StreetTextureHandle | undefined)[];
  tint?: StreetTextureHandle;
  vertexTint: boolean;
};

export function terrainSurfaceNormalShader(enabled: boolean) {
  if (!enabled)
    return `
fn sampleSurfaceNormal(v: Vertex) -> vec2f { return vec2f(0.); }`;
  const inset = terrainSurfaceNormal.insetTexels / terrainSurfaceNormal.insetSide;
  return `
@group(2) @binding(${streetWebgpuTerrainNormalBinding}) var terrainNormalMap: texture_2d<f32>;
@group(2) @binding(${streetWebgpuTerrainNormalSamplerBinding}) var terrainNormalSampler: sampler;

fn sampleSurfaceNormal(v: Vertex) -> vec2f {
  let mode = road.staticDetail1;
  let source = select(v.uv, select(v.layerUvs.xy, v.layerUvs.zw, mode.x == 3.), mode.x != 1.);
  let uv = source * road.staticScale.xy + road.staticScale.zw;
  let inset = select(0., ${inset}, mode.y != 0.);
  // Clamp or wrap in the sampler so out-of-range slopes keep their footprint.
  return textureSample(terrainNormalMap, terrainNormalSampler, uv*(1.-2.*inset)+inset).rg*2.-1.;
}
`;
}

export const streetWebgpuTerrainShader = (separateControl: boolean, sectorDetail = false) => `
${terrainWaterShader}
${terrainSeamShader}
@group(2) @binding(${streetWebgpuTerrainMaskSamplerBinding}) var terrainMaskSampler: sampler;
${
  sectorDetail
    ? `
@group(2) @binding(${streetWebgpuSectorBlendBindings.normal}) var sectorSurface: texture_2d<f32>;
@group(2) @binding(${streetWebgpuSectorBlendBindings.relief}) var sectorFields: texture_2d<f32>;
@group(2) @binding(${streetWebgpuSectorBlendBindings.atlas}) var sectorAtlas: texture_2d_array<f32>;
${sectorSurfaceShader}
`
    : ""
}
${separateControl ? `@group(2) @binding(${streetWebgpuTerrainParallaxControlBinding}) var parallaxControl: texture_2d<f32>;` : ""}

fn terrainDetailGain(fine: vec3f, coarse: vec3f) -> f32 {
  let luminance = vec3(.2126,.7152,.0722);
  return (dot(linearColor(fine), luminance)+${terrainProjectedDetailFloor})/
    (dot(linearColor(coarse), luminance)+${terrainProjectedDetailFloor})-1.0;
}
fn terrainLayerDetail(source: texture_2d<f32>, uv: vec2<f32>) -> f32 {
  return terrainDetailGain(textureSample(source, roadSurfaceSampler, uv).rgb,
    textureSampleBias(source, roadSurfaceSampler, uv, ${terrainProjectedDetailMipBias}.0).rgb);
}
fn applyTerrainTint(base: vec3<f32>, tint: vec3<f32>, mode: f32, scale: f32, amount: f32) -> vec3<f32> {
  let scaled = tint*scale;
  let recolored = select(scaled*dot(base, vec3(.2125,.7154,.0721)), clamp(scaled*base, vec3(0.0), vec3(1.0)), mode == 1.0);
  return mix(base, recolored, amount);
}
fn terrainNormalTap(source: texture_2d<f32>,uv: vec2<f32>,nativeSampler:bool)->vec2<f32>{
  if(nativeSampler){return textureSample(source,roadSurfaceSampler,uv).rg;}
  return textureSample(source,baseSampler,uv).rg;
}
fn unpackTerrainNormal(rg: vec2<f32>, strength: f32) -> vec3<f32> {
  let xy = (rg*2.0-1.0)*strength;
  return safeNormalize(vec3(xy,sqrt(max(.0001,1.0-dot(xy,xy)))));
}
// Decode original linear RGBA or BC7 after filtering. Road height and the
// sector relief table have different layouts and do not use this function.
fn terrainSurfaceChannels(sampled: vec4f) -> vec3f {
  return sampled.bag; // height, tint control, roughness
}
// The SPX height reads share a pair of tangent frames. Select the same
// frame for the coordinate and its footprint when fetching a layer.
fn spxLayerUv(pair: vec4f, secondary: f32) -> vec2f {
  return select(pair.xy, pair.zw, secondary == 1.);
}
fn spxHeight(source: texture_2d<f32>, secondary: f32, pair: vec4f, dx: vec4f, dy: vec4f) -> f32 {
  return terrainSurfaceChannels(textureSampleGrad(source,baseSampler,spxLayerUv(pair,secondary),
    spxLayerUv(dx,secondary),spxLayerUv(dy,secondary))).r;
}
fn spxWeightedSum(weight: vec4f, value: vec4f) -> f32 {
  let xy = fma(weight.y,value.y,weight.x*value.x);
  return fma(weight.w,value.w,fma(weight.z,value.z,xy));
}
fn terrainStepDither(pixel: vec2f, depth: f32, flags: u32) -> f32 {
  let sampleIndex = flags >> ${streetWebgpuFrameQuality.temporalSampleShift}u;
  let phase = f32((sampleIndex+${pxm.phaseOffset}u) & ${streetWebgpuFrameQuality.temporalSampleMask}u);
  let pos = fma(vec2f(phase),vec2f(${pxm.phaseStride}),pixel);
  let pattern = fract(${gradientNoise.scale}*fract(fma(${gradientNoise.x},pos.x,${gradientNoise.y}*pos.y)));
  let strength = select(${pxm.spatialDither}.0,${pxm.temporalDither}.0,(flags & ${streetWebgpuFrameQuality.temporalEnabled}u) != 0u);
  return pattern*(strength*saturate(1.-depth*${pxm.ditherDepthScale}));
}
fn terrainParallaxOffset(heightMap: texture_2d<f32>, uv: vec2f, dx: vec2f, dy: vec2f,
    ray: vec2f, amplitude: f32, center: f32, steps: i32, dither: f32) -> vec2f {
  if (steps <= 0 || amplitude == 0.0) { return vec2(0.0); }
  let start = ray * (center * amplitude);
  let descent = ray * -amplitude;
  let step = 1.0 / (f32(steps) + dither);
  let delta = descent * step;
  var point = uv + start;
  let first = terrainSurfaceChannels(textureSampleGrad(heightMap,baseSampler,point,dx,dy)).r;
  var lastHeight = 1.0;
  var lastGap = lastHeight - (first+${pxm.initialHeightEpsilon});
  if (lastGap <= 0.0) { return start; }
  let end = min(steps,${pxm.marchLimit});
  for (var i = 1; i <= end; i++) {
    point += delta;
    let level = lastHeight - step;
    let height = terrainSurfaceChannels(textureSampleGrad(heightMap,baseSampler,point,dx,dy)).r;
    let gap = level-height;
    if (gap <= 0.0 || i == end) {
      let divisor = lastGap-gap;
      var hit = height;
      if (divisor > 0.0) { hit = fma(lastGap,level,-lastHeight*gap)*(1.0/divisor); }
      return fma(descent,vec2f(1.0-saturate(hit)),start);
    }
    lastHeight = level;
    lastGap = gap;
  }
  return start + descent;
}
fn terrainReliefField(fields: texture_2d<f32>, slot: u32, field: u32) -> f32 {
  let index = slot*${streetSectorRelief.tableRowTexels}u+field;
  let address = vec2<i32>(i32(index%${streetSectorRelief.mapSide}u),
    i32(index/${streetSectorRelief.mapSide}u)+${2 * streetSectorRelief.mapSide});
  let bytes = vec4<u32>(round(255.0*textureLoad(fields,address,0)));
  return bitcast<f32>(bytes.x|(bytes.y<<8u)|(bytes.z<<16u)|(bytes.w<<24u));
}
// XYZ carries the tangent-space normal and W carries the linear albedo gain.
fn terrainSectorRelief(uv: vec2<f32>, reciprocalDepth: f32, base: vec3<f32>,
    projection: vec2f, fields: texture_2d<f32>, detailAtlas: texture_2d_array<f32>) -> vec4<f32> {
  let planar = projection*${streetSectorRelief.planarScale}.0;
  let dx = dpdx(planar);
  let dy = dpdy(planar);
  let fade = clamp((${streetSectorRelief.fadeEnd}.0-1.0/reciprocalDepth)/
    (${streetSectorRelief.fadeEnd}.0-${streetSectorRelief.fadeStart}.0),0.0,1.0);
  if (fade<=0.0) { return vec4(base,1.0); }
  let cell = clamp(vec2<i32>(uv*${streetSectorRelief.mapSide}.0),vec2(0),
    vec2(${streetSectorRelief.mapSide - 1}));
  let rows = vec4<u32>(round(255.0*textureLoad(fields,cell,0)));
  let weights = textureLoad(fields,cell+vec2(0,${streetSectorRelief.mapSide}),0);
  var normal = base;
  var colorGain = 1.0;
  for (var lane=0u; lane<4u; lane++) {
    let row = rows[lane];
    let weight = weights[lane];
    if (row==0u || weight<=0.0) { continue; }
    let scale = vec2(terrainReliefField(fields,row,0u),terrainReliefField(fields,row,1u));
    let strength = terrainReliefField(fields,row,2u);
    let slice = i32(terrainReliefField(fields,row,3u));
    if (slice < 0) { continue; }
    let atlas = textureSampleGrad(detailAtlas,roadSurfaceSampler,planar*scale,slice,dx*scale,dy*scale);
    let colorStrength = clamp(fade*terrainReliefField(fields,row,4u),0.0,1.0);
    colorGain *= 1.0-weight*colorStrength*(2.0*atlas.r-1.0);
    let mixAmount = clamp(fade*strength,0.0,1.0);
    let detailXY = (2.0*atlas.rg-1.0)*clamp(fade*max(1.0,strength),0.0,1.0)*weight;
    let detailZ = sqrt(max(.0001,1.0-dot(detailXY,detailXY)));
    normal = safeNormalize(vec3(normal.xy+mixAmount*detailXY,normal.z*mix(1.0,detailZ,mixAmount)));
  }
  return vec4(normal,colorGain);
}
${terrainFragment(false, separateControl, sectorDetail)}
`;

export function streetWebgpuTerrainTableShader(arrayBindings: readonly number[]) {
  const arraySampler = (name: string, sample: string, extra = "", parameter = "") =>
    terrainArraySampler(arrayBindings, name, sample, extra, parameter);
  return `
struct LayeredTerrainRow {
  material: RoadMaterial,
  textures: array<vec4u, ${terrainTable.textureWords / 4}>,
}
@group(2) @binding(${terrainTable.tableBinding}) var<storage, read> layeredTerrainRows: array<LayeredTerrainRow>;
${arrayBindings
  .map(
    (binding, i) => `@group(2) @binding(${binding}) var layeredTexture${i}: texture_2d_array<f32>;`,
  )
  .join("\n")}
${arraySampler("sampleLayeredTerrain", "textureSample")}
${arraySampler("sampleLayeredTerrainCoarse", "textureSampleBias", `, ${terrainProjectedDetailMipBias}.0`)}
${arraySampler("sampleLayeredTerrainBias", "textureSampleBias", ", bias", ", bias: f32")}
${arraySampler("sampleLayeredTerrainLevel", "textureSampleLevel", ", level", ", level: f32")}
${arraySampler("sampleLayeredTerrainGrad", "textureSampleGrad", ", dx, dy", ", dx: vec2f, dy: vec2f")}
fn terrainTextureSlot(row: LayeredTerrainRow, role: u32) -> u32 {
  return row.textures[role/4u][role%4u];
}
fn sampleTerrainTableNormal(slot: u32, uv: vec2f, nativeSampler: bool) -> vec2f {
  if (nativeSampler) { return sampleLayeredTerrain(slot,roadSurfaceSampler,uv).rg; }
  return sampleLayeredTerrain(slot,baseSampler,uv).rg;
}
fn sampleTerrainTableDetail(row: LayeredTerrainRow, uv: vec2f, weight: f32, inRange: bool, lane: u32, sourceSampler: sampler) -> vec3f {
  let dx = dpdx(uv);
  let dy = dpdy(uv);
  if (!inRange || weight <= 0.0) { return vec3(.5); }
  let slot = terrainTextureSlot(row,${terrainTable.detailTextureStart}u + lane);
  return sampleLayeredTerrainGrad(slot,sourceSampler,uv,dx,dy).rgb;
}
fn terrainRowMode(row: LayeredTerrainRow) -> u32 {
  return terrainTextureSlot(row,${terrainTable.modeWord}u) & ${terrainTable.modeMask}u;
}
fn terrainRowClamps(row: LayeredTerrainRow, flag: u32) -> bool {
  return (terrainTextureSlot(row,${terrainTable.modeWord}u) & flag) != 0u;
}
fn sampleTerrainTint(row: LayeredTerrainRow, uv: vec2f) -> vec4f {
  let slot = terrainTextureSlot(row,14u);
  if (terrainRowClamps(row,${terrainTable.clampTintBit}u)) {
    return sampleLayeredTerrain(slot,roadTintSampler,uv);
  }
  return sampleLayeredTerrain(slot,baseSampler,uv);
}
fn sampleTerrainTintLevel(row: LayeredTerrainRow, uv: vec2f, level: f32) -> vec4f {
  let slot = terrainTextureSlot(row,14u);
  if (terrainRowClamps(row,${terrainTable.clampTintBit}u)) {
    return sampleLayeredTerrainLevel(slot,roadTintSampler,uv,level);
  }
  return sampleLayeredTerrainLevel(slot,baseSampler,uv,level);
}
fn sampleTerrainMask(row: LayeredTerrainRow, uv: vec2f) -> vec4f {
  let slot = terrainTextureSlot(row,0u);
  if (terrainRowClamps(row,${terrainTable.clampMaskBit}u)) {
    return sampleLayeredTerrain(slot,roadTintSampler,uv);
  }
  return sampleLayeredTerrain(slot,baseSampler,uv);
}
fn terrainArrayDetail(slot: u32, uv: vec2f) -> f32 {
  return terrainDetailGain(sampleLayeredTerrain(slot,roadSurfaceSampler,uv).rgb,
    sampleLayeredTerrainCoarse(slot,roadSurfaceSampler,uv).rgb);
}
fn roadMeanTerrainTable(slot: u32, uv: vec2f, reference: f32) -> f32 {
  if (reference >= 0.0) { return reference; }
  return dot(linearColor(sampleLayeredTerrainLevel(slot,baseSampler,uv,12.0).rgb),vec3(.2126,.7152,.0722));
}
${streetWebgpuRoadTableShader}
override terrainTableCullBackFaces: bool = true;
@vertex fn vertexTerrainTable(@location(0) point: vec4f, @location(1) uv: vec2f,
  @location(2) normal: vec4f, @location(3) tint: vec4f,
  @location(4) secondaryUv: vec2f, @location(5) thirdUv: vec2f, @location(6) weights: vec4f,
  @location(7) tangent: vec4f, @location(8) secondTangent: vec4f, @location(9) blend: vec4f,
  @location(${terrainTable.metadataLocation}) metadata: vec2u) -> Vertex {
  let materialIndex = metadata.y & ${terrainTable.layerMask}u;
  let row = layeredTerrainRows[materialIndex];
  var v = buildVertex(point,uv,normal,tint,metadata.x);
  if (terrainRowMode(row) != ${terrainTable.ordinaryMode}u) {
    v = buildRoadVertex(point,uv,normal,tint,secondaryUv,thirdUv,weights,tangent,secondTangent,blend,
      metadata.x,row.material);
  }
  v.flags |= materialIndex << ${terrainTable.materialShift}u;
  if ((metadata.y & ${terrainTable.metadataCullBackBit}u) != 0u) {
    v.flags |= ${terrainTable.vertexCullBackBit}u;
  }
  return v;
}
${terrainFragment(true)}
`;
}

function terrainArraySampler(
  arrayBindings: readonly number[],
  name: string,
  sample: string,
  extra: string,
  parameter: string,
) {
  return `fn ${name}(location: u32, sourceSampler: sampler, uv: vec2f${parameter}) -> vec4f {
  let layer = i32(location & ${terrainTable.layerMask}u);
  switch location >> ${terrainTable.materialShift}u {
    ${arrayBindings
      .map(
        (_, i) => `case ${i}u: {
      return ${sample}(layeredTexture${i},sourceSampler,uv,layer${extra}); }`,
      )
      .join("\n")}
    default: { return vec4f(0.0); }
  }
}`;
}

function terrainFragment(batch: boolean, separateControl = false, sectorDetail = false) {
  const controlMap = separateControl ? "parallaxControl" : "roadDetail";
  const sample = (name: string, role: number, sampler: string, uv: string) =>
    batch
      ? `sampleLayeredTerrain(terrainTextureSlot(row,${role}u),${sampler},${uv})`
      : `textureSample(${name},${sampler},${uv})`;
  const detail = (i: number) =>
    batch
      ? `terrainArrayDetail(terrainTextureSlot(row,${i + 1}u),uv${i})`
      : `terrainLayerDetail(roadColor${i},uv${i})`;
  const firstHeight = (i: number) => {
    const value = `terrainSurfaceChannels(${sample(`roadHeight${i}`, 5 + i, "baseSampler", `uv${i}`)})`;
    return batch ? value : `terrainSeamHeight(roadHeight${i},${value},chart,proximity[${i}])`;
  };
  const colorTap = (i: number) => {
    const value = `${sample(`roadColor${i}`, 1 + i, "roadSurfaceSampler", `uv${i}`)}.rgb`;
    return batch ? value : `terrainSeamColor(roadColor${i},${value},chart,shares[${i}])`;
  };
  const normalDetail = (i: number, lane: string) => {
    const uv = `uv${i}*vec2(road.detailU.${lane},road.detailV.${lane})`;
    return batch
      ? `sampleTerrainTableDetail(row,${uv},weights.${lane},inRange,${i}u,baseSampler)`
      : `sampleRoadDetail(${uv},weights.${lane},inRange,road.detailLayers.${lane},baseSampler)`;
  };
  return `
${
  batch
    ? `@fragment fn fragmentTerrainTable(v: Vertex, @builtin(front_facing) front: bool) -> SceneFragment {
  if (terrainTableCullBackFaces && !front && (v.flags & ${terrainTable.vertexCullBackBit}u) != 0u) { discard; }
  let row = layeredTerrainRows[v.flags>>${terrainTable.materialShift}u];
  if (terrainRowMode(row) == ${terrainTable.ordinaryMode}u) {
    let uv = select(v.uv,clamp(v.uv,vec2(0.0),vec2(1.0)),projectedVertex(v));
    return sceneFragment(shadeOrdinarySurface(v,sampleLayeredTerrain(terrainTextureSlot(row,${terrainTable.projectedColor}u),baseSampler,uv)));
  }
  if (terrainRowMode(row) == ${terrainTable.roadMode}u) {
    return sceneFragment(shadeRoadTable(v,row));
  }
  let road = row.material;`
    : `@fragment fn fragmentTerrain(v: Vertex) -> SceneFragment {
  if (road.flags.w == ${streetWebgpuTerrainSectorPageMode.baked}.0 || road.flags.w == ${streetWebgpuTerrainSectorPageMode.relief}.0 || road.flags.w==${streetWebgpuTerrainSectorPageMode.surface}.0) {
    let uv = (v.world.xy - road.primary.xy) * road.primary.zw;
    var color = textureSample(roadColor0,terrainMaskSampler,uv).rgb;
    var detail = unpackTerrainNormal(textureSample(roadNormal0,terrainMaskSampler,uv).rg,1.0);
    if (road.flags.w!=${streetWebgpuTerrainSectorPageMode.baked}.0) {
      let projection=road.secondary.xy+uv*road.secondary.zw;
      ${
        sectorDetail
          ? `if(road.flags.w==${streetWebgpuTerrainSectorPageMode.surface}.0){
        let surface=sampleSectorSurface(projection,1./v.position.w,vec2u(road.flags.xy),SectorMaterial(linearColor(color),detail,0.));
        detail=surface.normal;
        color=srgbColor(surface.color);
      }`
          : ""
      }
      let relief = terrainSectorRelief(uv,v.position.w,detail,projection,${sectorDetail ? "sectorFields,sectorAtlas" : "roadHeight0,roadDetail"});
      detail = relief.xyz;
      if (relief.w != 1.0) {
        color = srgbColor(linearColor(color)*relief.w);
      }
    }
    let base = surfaceNormalOf(v);
    let east = safeNormalize(vec3(1.0,0.0,0.0)-base*base.x);
    let north = cross(base,east);
    let normal = safeNormalize(east*detail.x+north*detail.y+base*detail.z);
    return sceneFragment(shadeSurface(v,vec4(color,1.0),true,true,normal,true));
  }`
}
  let projectedSpx = ${batch ? "false" : `road.terrainFlags.z == ${terrainProjection.spxProjected}.0`};
  let spxStatic = ${batch ? "false" : `road.terrainFlags.z == ${terrainProjection.spxStatic}.0 || projectedSpx`};
  let spxFrame = spxStatic || road.terrainFlags.z == ${terrainProjection.spxLocal}.0;
  let vertexWeights = road.flags.y != 0.0;
  let maskUv = select(v.uv, v.layerUvs.zw, road.flags.x == 3.0);
  let mask = select(${batch ? "sampleTerrainMask(row,maskUv)" : "textureSample(roadMask,terrainMaskSampler,maskUv)"}.rgb, v.roadWeights.rgb, vertexWeights);
  var weights = vec4(mask, max(0.0, 1.0-dot(mask,vec3(1.0))));
  if (road.terrainFlags.x != 0.0) {
    let residual = max(0.0,1.0-dot(v.roadWeights.rgb,vec3(1.0)));
    weights = mix(weights,vec4(v.roadWeights.rgb,residual),v.roadWeights.a);
  }
  let localBlend = road.terrainFlags.y != 0.0;
  if (localBlend) { weights = clamp(weights,vec4(0.0),vec4(1.0)); }
  let detailWeights = weights/max(dot(weights,vec4(1.0)),${roadWeightDenominatorMinimum});
  let uv = v.uv * road.primary.xy + road.primary.zw;
  let second = road.uvLanes;
  let parallax = road.terrainVertexFlags.w != 0.0;
  let secondaryUv = select(v.layerUvs.xy, v.layerUvs.xy*road.packedHeight.xy+road.packedHeight.zw,parallax || spxStatic);
  ${batch ? "" : terrainSeamStart}
  var uv0 = mix(uv,secondaryUv,second.x);
  var uv1 = mix(uv,secondaryUv,second.y);
  var uv2 = mix(uv,secondaryUv,second.z);
  var uv3 = mix(uv,secondaryUv,second.w);
  var packedAlpha = vec4(0.0);
  var roughness = vec4f(${streetGroundSunReflection.perceptualRoughness});
  var localHeights = vec4f(.5);
  var initialHeights = vec4f(.5);
  var sectorWeight = 0.0;
  var sectorColor = vec3(0.0);
  let baseNormal = surfaceNormalOf(v);
  var sectorNormal = baseNormal;
  if (road.flags.z != 0.0) {
    let h0 = ${firstHeight(0)};
    let h1 = ${firstHeight(1)};
    let h2 = ${firstHeight(2)};
    let h3 = ${firstHeight(3)};
    ${batch ? "" : "shares = vec4f(h0.w,h1.w,h2.w,h3.w);"}
    packedAlpha = vec4(h0.y,h1.y,h2.y,h3.y);
    roughness = vec4f(h0.b,h1.b,h2.b,h3.b);
    let height = vec4(h0.r,h1.r,h2.r,h3.r);
    localHeights = height;
    initialHeights = height;
    weights = clamp(weights*max(vec4(${roadHeightMinimumContribution}),(height-road.cutoff)*road.gain),vec4(0.0),vec4(1.0));
    ${
      batch
        ? ""
        : `if (road.flags.w >= ${streetWebgpuTerrainSectorPageMode.blend}.0) {
      let uv = (v.world.xy-road.secondary.xy)*road.secondary.zw;
      let inset = vec2(0.5)/vec2f(textureDimensions(diffuse));
      let page = textureSample(diffuse,baseSampler,clamp(uv,inset,1.0-inset));
      var pageHeight=page.a;
      sectorColor = linearColor(page.rgb);
      ${
        sectorDetail
          ? `if (road.flags.w >= ${streetWebgpuTerrainSectorPageMode.blendNormal}.0) {
        var detail = unpackTerrainNormal(textureSample(sectorSurface,baseSampler,clamp(uv,inset,1.-inset)).rg,1.);
        if (road.flags.w >= ${streetWebgpuTerrainSectorPageMode.blendRelief}.0) {
          // The compact page is bounded by the mesh. Its fine detail is
          // anchored to the whole sector, including across adjacent meshes.
          let p = (v.world.xy-road.parallaxOrigin.xy)/${terrainSectorMeters}.0;
          let projection=vec2f(p.x,1.-p.y);
          if(road.flags.w==${streetWebgpuTerrainSectorPageMode.blendSurface}.0){
            let surface=sampleSectorSurface(projection,1./v.position.w,vec2u(road.parallaxOrigin.zw),
              SectorMaterial(sectorColor,detail,page.a));
            sectorColor=surface.color;
            detail=surface.normal;
            pageHeight=surface.height;
          }
          let relief = terrainSectorRelief(uv,v.position.w,detail,projection,sectorFields,sectorAtlas);
          detail = relief.xyz;
          sectorColor *= relief.w;
        }
        let east = safeNormalize(vec3f(1.,0.,0.)-baseNormal*baseNormal.x);
        let north = cross(baseNormal,east);
        sectorNormal = safeNormalize(east*detail.x+north*detail.y+baseNormal*detail.z);
      }`
          : ""
      }
      let auxiliary = v.decalBlendAndPlantLight.x;
      let fifth = auxiliary * max(${roadHeightMinimumContribution}, pageHeight);
      weights *= clamp(1.0-${terrainAuxiliaryBlend.localFadeScale}.0*(auxiliary-${terrainAuxiliaryBlend.localFadeStart}),0.0,1.0);
      let peak = max(max(fifth,max(max(weights.x,weights.y),max(weights.z,weights.w))),${roadWeightDenominatorMinimum});
      let fifthPowered = pow(fifth/peak,${terrainAuxiliaryBlend.power}.0)-${roadWeightBaseline};
      weights = pow(weights/peak,road.powers)-${roadWeightBaseline};
      let denominator = max(fifthPowered + dot(weights,vec4(1.0)),${roadWeightDenominatorMinimum});
      weights = clamp(weights/denominator,vec4(0.0),vec4(1.0));
      sectorWeight = clamp(fifthPowered/denominator+dot(weights,road.references),0.0,1.0);

    } else {`
    }
    weights /= max(max(max(weights.x,weights.y),max(weights.z,weights.w)),${roadWeightDenominatorMinimum});
    weights = pow(weights,road.powers)-${roadWeightBaseline};
    if (vertexWeights || localBlend || road.terrainFlags.w != 0.0) {
      weights = clamp(weights/max(dot(weights,vec4(1.0))-${roadWeightBaseline},${roadWeightDenominatorMinimum}),vec4(0.0),vec4(1.0));
    } else {
      weights = max(vec4(0.0),weights);
      weights /= max(dot(weights,vec4(1.0)),${roadWeightDenominatorMinimum});
    }
    ${batch ? "" : "}"}
  } else {
    weights /= max(dot(weights,vec4(1.0)),${roadWeightDenominatorMinimum});
  }
  ${
    batch
      ? ""
      : `if (parallax) {
    // Sampling mip zero inside the half-texel border clamps the repeating
    // linear sampler to the edge of the control map.
    let sectorUv = (v.world.xy-road.parallaxOrigin.xy)/${terrainSectorMeters}.0;
    let inset = vec2(0.5)/vec2f(textureDimensions(${controlMap}));
    let controlUv = clamp(vec2(sectorUv.x,1.0-sectorUv.y),inset,1.0-inset);
    let control = textureSampleLevel(${controlMap},baseSampler,controlUv,${separateControl ? "" : "0,"}0.0).r;
    let flags = u32(frame.viewport.z);
    let bypass = (flags & ${streetWebgpuFrameQuality.terrainBypassControl}u) != 0u;
    let fade = v.bitangentAndOpacity.w * select(1.0-control,1.0,bypass);
    let view = v.atlasUvOrParallax.xyz;
    let alternateXY = vec2f(v.roadTangent.w,v.decalBlendAndPlantLight.y);
    if (spxFrame) {
      // Accumulate scales in pairs, then apply the per-view falloff. Keep
      // both rounded trial UVs as the origins of the final correction.
      let scale = road.parallaxRefine*${pxm.layerWeightScale};
      let depth = spxWeightedSum(weights.yxwz,scale.yxwz)*fade;
      let center = spxWeightedSum(weights.yxwz,(scale*road.parallaxCenter).yxwz)*fade;
      let rays = -vec4f(safeNormalize(view).xy,safeNormalize(vec3f(alternateXY,view.z)).xy);
      let trial = fma(rays,vec4f(center),vec4f(uv,secondaryUv));
      // Compute gradients of the shifted pair before the per-pixel gate.
      // The height read thus includes variation in weights and fade.
      let trialDx = dpdx(trial);
      let trialDy = dpdy(trial);
      let neighbourRay = turn*rays.zw;
      let neighbourTrial = terrainChart(fma(neighbourRay,vec2f(center),chart.uv));
      if (depth > 0.) {
        var shifted = vec4f(
          spxHeight(roadHeight0,second.x,trial,trialDx,trialDy),
          spxHeight(roadHeight1,second.y,trial,trialDx,trialDy),
          spxHeight(roadHeight2,second.z,trial,trialDx,trialDy),
          spxHeight(roadHeight3,second.w,trial,trialDx,trialDy));
        ${Array.from(
          { length: 4 },
          (_, i) => `if (shares[${i}] > 0.) {
          let height = terrainSurfaceChannels(terrainNeighbour(roadHeight${i},baseSampler,neighbourTrial));
          shifted[${i}] = mix(shifted[${i}],height.r,shares[${i}]);
        }`,
        ).join("\n        ")}
        let remaining = 1.-spxWeightedSum(weights,shifted);
        let corrected = fma(rays*(-${pxm.spxRefinement}*depth),vec4f(remaining),trial);
        chart.uv = fma(neighbourRay*(-${pxm.spxRefinement}*depth),vec2f(remaining),neighbourTrial.uv);
        uv0 = spxLayerUv(corrected,second.x);
        uv1 = spxLayerUv(corrected,second.y);
        uv2 = spxLayerUv(corrected,second.z);
        uv3 = spxLayerUv(corrected,second.w);
      }
    } else {
      // Use the original upper-left quad footprint throughout the walk.
      let dx = mat4x2(dpdxCoarse(uv0),dpdxCoarse(uv1),dpdxCoarse(uv2),dpdxCoarse(uv3));
      let dy = mat4x2(dpdyCoarse(uv0),dpdyCoarse(uv1),dpdyCoarse(uv2),dpdyCoarse(uv3));
      let stepReduction = saturate(v.atlasUvOrParallax.w);
      let budget = i32(fma(-${pxm.uvStepReduction}.0,stepReduction,${pxm.baseSteps}.0));
      let steps = i32(min(${pxm.maxSteps}.0,f32(budget)*fade));
      let dither = terrainStepDither(v.position.xy,1.0/v.position.w,flags);
      let peak = max(max(weights.x,weights.y),max(weights.z,weights.w));
      let lane = select(select(select(0u,1u,weights.y==peak),2u,weights.z==peak),3u,weights.w==peak);
      let primary = safeNormalize(view);
      let alternate = safeNormalize(vec3f(alternateXY,view.z));
      let ray = select(primary.xy,alternate.xy,second[lane] != 0.0)/min(${pxm.minimumViewZ},primary.z);
      // One factor from the selected weight, three from the peak gate.
      let gain = fade*saturate(peak*peak*peak);
      let amplitude = road.parallaxRefine[lane]*((${pxm.layerWeightScale}*peak)*gain);
      let center = road.parallaxCenter[lane];
      var offset = vec2(0.0);
      switch lane {
        case 0u: { offset = terrainParallaxOffset(roadHeight0,uv0,dx[0],dy[0],ray,amplitude,center,steps,dither); }
        case 1u: { offset = terrainParallaxOffset(roadHeight1,uv1,dx[1],dy[1],ray,amplitude,center,steps,dither); }
        case 2u: { offset = terrainParallaxOffset(roadHeight2,uv2,dx[2],dy[2],ray,amplitude,center,steps,dither); }
        default: { offset = terrainParallaxOffset(roadHeight3,uv3,dx[3],dy[3],ray,amplitude,center,steps,dither); }
      }
      uv0 += offset; uv1 += offset; uv2 += offset; uv3 += offset;
    }
    if (road.featureFlags.z != 0.) { chart = terrainChart(chart.uv); }
    ${Array.from(
      { length: 4 },
      (
        _,
        i,
      ) => `var post${i} = terrainSurfaceChannels(textureSample(roadHeight${i},baseSampler,uv${i}));
    if (shares[${i}] > 0.) {
      let other = terrainSurfaceChannels(terrainNeighbour(roadHeight${i},baseSampler,chart));
      post${i} = mix(post${i},other,shares[${i}]);
    }`,
    ).join("\n    ")}
    packedAlpha = vec4(post0.g,post1.g,post2.g,post3.g);
    roughness = vec4(post0.b,post1.b,post2.b,post3.b);
    localHeights = vec4(post0.r,post1.r,post2.r,post3.r);
  }
  // Remove the routed contribution once, even if the SPX control is still loading.
  if (road.flags.w >= ${streetWebgpuTerrainSectorPageMode.blend}.0) {
    weights *= 1.0-road.references;
  }`
  }
  let spxDetailReady = spxStatic && road.featureFlags.x != 0.0;
  let materialDetailReady = (parallax || (spxFrame && !spxStatic)) && road.featureFlags.x != 0.0;
  var fineGain = vec4f(1.);
  var resolvedNormal = select(vec3(0.0),sectorNormal,sectorWeight>0.0);
  if (road.featureFlags.y != 0.0 || spxDetailReady || materialDetailReady) {
    ${Array.from({ length: 4 }, (_, i) => {
      const lane = "xyzw"[i];
      const tap = batch
        ? `sampleTerrainTableNormal(terrainTextureSlot(row,${10 + i}u),uv${i},spxFrame || parallax)`
        : `terrainSeamNormal(roadNormal${i},terrainNormalTap(roadNormal${i},uv${i},spxFrame || parallax),chart,turn,shares[${i}])`;
      return `let rg${i} = select(vec2(0.5),${tap},road.normalAvailability.${lane} != 0.0);
    var n${i} = unpackTerrainNormal(rg${i},road.baseNormalStrength.${lane});`;
    }).join("\n    ")}
    ${
      batch
        ? ""
        : `if (spxDetailReady || materialDetailReady) {
      let depth = 1.0/v.position.w;
      let distanceFade = clamp((${spxLayout.detailFadeEndDepthMeters}.0-depth)/
        ${spxLayout.detailFadeEndDepthMeters - spxLayout.detailFadeStartDepthMeters}.0,0.0,1.0);
      let fade = clamp(distanceFade*road.detailNormalStrength,vec4(0.0),vec4(1.0));
      ${Array.from({ length: 4 }, (_, i) => {
        const lane = "xyzw"[i];
        return `let repeat${i} = vec2(road.detailU.${lane},road.detailV.${lane});
      var fine${i} = sampleRoadDetail(uv${i}*repeat${i},
        weights.${lane}, fade.${lane}>0. || (materialDetailReady && distanceFade>0.),
        road.detailLayers.${lane},roadSurfaceSampler);
      if (shares.${lane}>0. && weights.${lane}>0. && distanceFade>0.) {
        let across = textureSampleGrad(roadDetail,roadSurfaceSampler,chart.uv*repeat${i},
          i32(road.detailLayers.${lane}),chart.dx*repeat${i},chart.dy*repeat${i}).rgb;
        fine${i} = mix(fine${i},vec3f(.5+(across.rg-.5)*turn,across.b),shares.${lane});
      }
      if (fade.${lane}>0. && weights.${lane}>0.) {
        n${i} = roadNormalDirection(fine${i}.rg,weights.${lane},fade.${lane},(rg${i}*2.-1.)*road.baseNormalStrength.${lane});
      }`;
      }).join("\n      ")}
      if (materialDetailReady) {
        // The same displaced taps drive the normal, albedo and roughness.
        let signedDetail = (vec4f(fine0.b,fine1.b,fine2.b,fine3.b)*2.-1.)*weights;
        fineGain = 1. + signedDetail*road.detailStrength;
        roughness = saturate(roughness + max(-signedDetail,vec4f(0.))*road.staticFlags
          + .5*max(signedDetail,vec4f(0.))*road.decalFlags);
      }
    }`
    }
    ${
      batch
        ? ""
        : `var overlayXY = vec2f(0.);
    if (road.staticDetail1.x != 0.) {
      let strength = max(${terrainSurfaceNormal.minimumStrength},
        (1.-sectorWeight)*(1.-v.secondaryTangent.w)*dot(weights,road.staticDetail0));
      overlayXY = sampleSurfaceNormal(v)*strength;
    }`
    }
    let directions = mat4x3<f32>(n0,n1,n2,n3);
    if (dot(weights,weights)>0.0) {
      if (spxFrame || parallax) {
        // Interpolate the signed bitangents directly. Reconstructing them
        // from the interpolated normal and tangent changes the secondary
        // normal frame on curved or mirrored faces.
        let primary = mat3x3f(safeNormalize(v.roadTangent.xyz),
          safeNormalize(v.bitangentAndOpacity.xyz),baseNormal);
        let alternate = mat3x3f(safeNormalize(v.secondaryTangent.xyz),
          safeNormalize(v.secondaryBitangent),baseNormal);
        let secondaryWeights = weights*second;
        let direction = primary*(directions*(weights-secondaryWeights)) +
          alternate*(directions*secondaryWeights) + sectorNormal*sectorWeight;
        resolvedNormal = safeNormalize(direction);
        ${
          batch
            ? ""
            : `if (road.staticDetail1.x != 0.) {
          // Reorient the layer sum by the independent surface normal. Order matters.
          var basis = alternate;
          if (road.staticDetail1.z != 0.) { basis = primary; }
          let z = sqrt(max(.0001, 1. - dot(overlayXY,overlayXY)));
          let t = vec3f(overlayXY, z+1.);
          let u = (transpose(basis)*direction) * vec3f(-1.,-1.,1.);
          resolvedNormal = basis*safeNormalize(t*(dot(t,u)/t.z)-u);
        }`
        }
        // Roughness depends on the eye angle to each layer before blending.
        let eye = safeNormalize(frame.eye.xyz-v.world);
        let cosines = mix((eye*primary)*directions,(eye*alternate)*directions,second);
        let grazing = pow(1.0-saturate(cosines),vec4f(10.0));
        roughness *= 1.0 + road.parallaxStrengthOrGrazing*grazing;
      } else if (vertexWeights || any(second>vec4(0.0))) {
        let secondWeights = weights*second;
        var direction = roadNormalInWorld(directions*(weights-secondWeights),v.roadTangent,baseNormal);
        if (any(secondWeights>vec4(0.0))) {
          direction += roadNormalInWorld(directions*secondWeights,v.secondaryTangent,baseNormal);
        }
        direction += sectorNormal * sectorWeight;
        if (dot(direction,direction)>.000001) { resolvedNormal = safeNormalize(direction); }
      } else {
        let tangent = safeNormalize(v.roadTangent.xyz);
        let bitangent = safeNormalize(cross(tangent,baseNormal))*sign(v.roadTangent.w);
        let direction = directions*weights;
        resolvedNormal = safeNormalize(tangent*direction.x+bitangent*direction.y+baseNormal*direction.z);
      }
    }
  }
  var response=dryGround;
  // Local DPM supplies the same material roughness as the neighbouring
  // relief surface. A seam with no height offset still receives daylight.
  let localDpm = road.terrainFlags.z == ${terrainProjection.localDpm}.0;
  if ((parallax || spxFrame || localDpm) && road.flags.z!=0.) {
    let n=select(baseNormal,resolvedNormal,dot(resolvedNormal,resolvedNormal)>0.);
    let dry=dot(roughness,weights)+sectorWeight*${streetGroundSunReflection.perceptualRoughness};
    response.resolved=true;
    response.roughness=filteredRoughness(n,dry);
    if (parallax) {
      let relief = (localHeights-${terrainAuxiliaryBlend.heightMidpoint})*road.staticMarch + road.staticControlChannels;
      // Keep the same contribution as the material mix. A fifth sector
      // layer has no local height and must fade the relief back to zero.
      response.height = dot(weights,relief);
      response.hasRelief = dot(weights,vec4f(1.)) > ${roadWeightDenominatorMinimum};
    }
    // Blend alpha and transmission separately. Sector layers contribute no
    // local transmission, and this term affects only the directional light.
    response.transmission=saturate(dot(weights,packedAlpha)*dot(weights,road.staticSurface));
    if (parallax && frame.skyLight.w>0.) {
      response.water = terrainWaterCoverage(v,n,weights,initialHeights,
        localHeights,road.staticMarch,road.staticControlChannels);
    }
  }
  // Projected SPX can carry four fully authored local colors. Only use the
  // shared atlas unconditionally when the local color inputs are unavailable.
  if (road.terrainFlags.z == ${terrainProjection.detail}.0 || (projectedSpx && !localBlend)) {
    let detail = vec4(${detail(0)},${detail(1)},
      ${detail(2)},${detail(3)});
    let detailMix = select(detailWeights,weights*(1.0-v.decalBlendAndPlantLight.x),projectedSpx);
    let gain = clamp(1.0+dot(detail,detailMix),${terrainProjectedDetailGain.minimum},${terrainProjectedDetailGain.maximum});
    let atlas = ${sample("diffuse", terrainTable.projectedColor, "baseSampler", "clamp(v.atlasUvOrParallax.xy,vec2(0.0),vec2(1.0))")}.rgb;
    let color = srgbColor(clamp(linearColor(atlas)*gain,vec3(0.0),vec3(1.0)));
    if (projectedSpx && dot(resolvedNormal,resolvedNormal)>0.0) {
      resolvedNormal = safeNormalize(mix(resolvedNormal,baseNormal,v.decalBlendAndPlantLight.x));
    }
    return sceneFragment(shadeSurfaceWithRoom(v,vec4(color,1.0),true,true,resolvedNormal,true,vec4f(0.),false,unresolvedPlant,response));
  }
  let decode = !vertexWeights && !localBlend;
  let raw0 = ${colorTap(0)};
  let raw1 = ${colorTap(1)};
  let raw2 = ${colorTap(2)};
  let raw3 = ${colorTap(3)};
  var c0 = select(raw0,linearColor(raw0),decode);
  var c1 = select(raw1,linearColor(raw1),decode);
  var c2 = select(raw2,linearColor(raw2),decode);
  var c3 = select(raw3,linearColor(raw3),decode);
  var v0 = c0; var v1 = c1; var v2 = c2; var v3 = c3;
  if (road.terrainVertexFlags.x != 0.0) {
    let tint = linearColor(v.tint.rgb);
    let amount = road.vertexTintAmount*select(vec4(1.0),mix(packedAlpha,1.0-packedAlpha,road.vertexInvertAlpha),road.terrainVertexFlags.z != 0.0);
    v0 = applyTerrainTint(c0,tint,road.terrainVertexMode.x,road.vertexTintScale.x,amount.x);
    v1 = applyTerrainTint(c1,tint,road.terrainVertexMode.y,road.vertexTintScale.y,amount.y);
    v2 = applyTerrainTint(c2,tint,road.terrainVertexMode.z,road.vertexTintScale.z,amount.z);
    v3 = applyTerrainTint(c3,tint,road.terrainVertexMode.w,road.vertexTintScale.w,amount.w);
    if (road.terrainVertexFlags.y != 0.0) {
      c0=v0; c1=v1; c2=v2; c3=v3;
    }
  }
  if (road.terrainTintFlags.x != 0.0) {
    var tintUv = select(select(v.uv,v.layerUvs.xy,road.terrainTintFlags.y==2.0),v.layerUvs.zw,road.terrainTintFlags.y==3.0);
    if (road.terrainTintFlags.z != 0.0) { tintUv = tintUv*(508.0/512.0)+2.0/512.0; }
    let tint = ${batch ? "sampleTerrainTint(row,tintUv)" : "textureSample(roadTint,roadTintSampler,tintUv)"}.rgb;
    let amount = road.tintAmount*select(vec4(1.0),packedAlpha,road.terrainTintFlags.w != 0.0);
    c0 = applyTerrainTint(c0,tint,road.terrainTintMode.x,road.tintScale.x,amount.x);
    c1 = applyTerrainTint(c1,tint,road.terrainTintMode.y,road.tintScale.y,amount.y);
    c2 = applyTerrainTint(c2,tint,road.terrainTintMode.z,road.tintScale.z,amount.z);
    c3 = applyTerrainTint(c3,tint,road.terrainTintMode.w,road.tintScale.w,amount.w);
  }
  if (road.terrainVertexFlags.x != 0.0) {
    c0=mix(c0,v0,v.tint.a); c1=mix(c1,v1,v.tint.a); c2=mix(c2,v2,v.tint.a); c3=mix(c3,v3,v.tint.a);
  }
  if (materialDetailReady) {
    c0 *= fineGain.x; c1 *= fineGain.y; c2 *= fineGain.z; c3 *= fineGain.w;
  } else if (road.featureFlags.x != 0.0 && !spxStatic) {
    let inRange = v.position.w*${roadDetailFarDepth}.0>1.0;
    let d0 = ${normalDetail(0, "x")};
    let d1 = ${normalDetail(1, "y")};
    let d2 = ${normalDetail(2, "z")};
    let d3 = ${normalDetail(3, "w")};
    c0 *= roadDetailGain(d0.b,weights.x,road.detailStrength.x);
    c1 *= roadDetailGain(d1.b,weights.y,road.detailStrength.y);
    c2 *= roadDetailGain(d2.b,weights.z,road.detailStrength.z);
    c3 *= roadDetailGain(d3.b,weights.w,road.detailStrength.w);
  }
  let color = srgbColor(c0*weights.x+c1*weights.y+c2*weights.z+c3*weights.w+sectorColor*sectorWeight);
  ${
    batch
      ? ""
      : `if (spxStatic) {
    let atlas = textureSample(diffuse,baseSampler,clamp(v.atlasUvOrParallax.xy,vec2(0.0),vec2(1.0))).rgb;
    let requiresNativeDetail = v.position.w > 1.0/${spxLayout.detailFadeEndDepthMeters}.0;
    let useAtlas = (requiresNativeDetail && !spxDetailReady) || v.decalBlendAndPlantLight.x > 0.0;
    if (useAtlas) { response.hasRelief = false; }
    let local = shadeSurfaceWithRoom(v,vec4(color,1.0),true,true,resolvedNormal,true,vec4f(0.),false,unresolvedPlant,response);
    let fallback = shadeSurface(v,vec4(atlas,1.0),true,false,vec3(0.0),false);
    return sceneFragment(select(local,fallback,useAtlas));
  }`
  }
  return sceneFragment(shadeSurfaceWithRoom(v,vec4(color,1.0),true,true,resolvedNormal,true,vec4f(0.),false,unresolvedPlant,response));
}
`;
}
