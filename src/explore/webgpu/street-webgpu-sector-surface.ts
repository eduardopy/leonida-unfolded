import { sectorSurface } from "../terrain/street-sector-surface";
import { streetSectorRelief } from "../terrain/street-terrain-material";
import {
  terrainSectorWeightShape,
  terrainAuxiliaryBlend,
} from "../materials/street-material-constants";
import {
  roadWeightBaseline,
  roadWeightDenominatorMinimum,
} from "../materials/street-road-material";
import { streetWebgpuSectorBlendBindings as bindings } from "./street-webgpu-constants";
const { header, row, weightSide, samplesPerPoint } = sectorSurface;
const { mapSide, fadeEnd, fadeStart } = streetSectorRelief;

export const sectorSurfaceShader = `
@group(2) @binding(${bindings.normals}) var sectorNormals: texture_2d_array<f32>;
@group(2) @binding(${bindings.secondaryNormals}) var sectorNormals2: texture_2d_array<f32>;
@group(2) @binding(${bindings.colors}) var sectorColors: texture_2d_array<f32>;
@group(2) @binding(${bindings.heights}) var sectorHeights: texture_2d_array<f32>;
@group(2) @binding(${bindings.secondaryHeights}) var sectorHeights2: texture_2d_array<f32>;

struct SectorMaterial {
  color: vec3f,
  normal: vec3f,
  height: f32,
};
fn rowValue(slot:u32,field:u32)->f32 {
  return terrainReliefField(sectorFields,slot,field);
}
fn sourceSample(a:texture_2d_array<f32>,b:texture_2d_array<f32>,
  mask:u32,layer:u32,uv:vec2f,dx:vec2f,dy:vec2f)->vec4f {
  let bit=1u<<layer;
  let prior=countOneBits(mask&(bit-1u));
  if ((mask&bit)!=0u) { return textureSampleGrad(b,roadSurfaceSampler,uv,prior,dx,dy); }
  return textureSampleGrad(a,roadSurfaceSampler,uv,layer-prior,dx,dy);
}

fn controlTexel(at:u32)->vec4f {
  return textureLoad(sectorFields,vec2i(i32(at%${mapSide}u),i32(at/${mapSide}u)+${2 * mapSide}),0);
}

struct SectorControl {
  slots:vec4u,
  weights:vec4f,
  tint:vec3f,
  correction:vec3f,
};
fn sectorControl(at:u32)->SectorControl {
  let weights=controlTexel(at+1u).rgb;
  return SectorControl(vec4u(round(controlTexel(at)*255.)),
    vec4f(weights,saturate(1.-dot(weights,vec3f(1.)))),
    linearColor(controlTexel(at+2u).rgb),linearColor(controlTexel(at+3u).rgb));
}

// Match the page writer. Weights interpolate only within the same material ID.
fn sectorControlAt(p:vec2f)->SectorControl {
  let start=u32(rowValue(0u,${header.start}u));
  let origin=vec2f(rowValue(0u,${header.u}u),rowValue(0u,${header.v}u));
  let size=vec2u(u32(rowValue(0u,${header.width}u)),u32(rowValue(0u,${header.height}u)));
  let cell=clamp(p*${weightSide}.0-.5-origin,vec2f(0.),vec2f(size)-1.);
  let ij=min(vec2u(cell),size-2u);
  let f=cell-vec2f(ij);
  let stride=${samplesPerPoint}u;
  let at=start+stride*(ij.x+size.x*ij.y);
  let a=sectorControl(at);
  let b=sectorControl(at+stride);
  let c=sectorControl(at+stride*size.x);
  let d=sectorControl(at+stride*(size.x+1u));
  let top=select(a.weights,mix(a.weights,b.weights,f.x),a.slots==b.slots);
  let bottom=select(c.weights,mix(c.weights,d.weights,f.x),c.slots==d.slots);
  return SectorControl(a.slots,select(top,mix(top,bottom,f.y),a.slots==c.slots),
    mix(mix(a.tint,b.tint,f.x),mix(c.tint,d.tint,f.x),f.y),
    mix(mix(a.correction,b.correction,f.x),mix(c.correction,d.correction,f.x),f.y));
}

fn tintSectorColor(color:vec3f,tint:vec3f,gain:f32,amount:f32)->vec3f {
  return mix(color,tint*(dot(color,vec3f(.2125,.7154,.0721))*gain),amount);
}

fn sampleSectorSurface(p:vec2f,depth:f32,masks:vec2u,base:SectorMaterial)->SectorMaterial {
  let dx=dpdx(p);
  let dy=dpdy(p);
  let fade=saturate((${fadeEnd}.0-depth)/${fadeEnd - fadeStart}.0);
  if(fade==0.){return base;}
  let control=sectorControlAt(p);
  var weights=control.weights;
  var powers=vec4f(1.);
  var alpha=vec4f(0.);
  var gain=0.;
  var scale:array<vec2f,4>;
  var uv:array<vec2f,4>;
  for(var i=0u;i<4u;i++){
    if(weights[i]<=0.){continue;}
    let s=control.slots[i];
    if(s==0u){return base;}
    scale[i]=vec2f(rowValue(s,${row.u}u),rowValue(s,${row.v}u));
    uv[i]=p*scale[i]+vec2f(rowValue(s,${row.du}u),rowValue(s,${row.dv}u));
    let h=sourceSample(sectorHeights,sectorHeights2,masks.y,u32(rowValue(s,${row.height}u)),
      uv[i],dx*scale[i],dy*scale[i]);
    gain+=weights[i]*rowValue(s,${row.surfaceGain}u);
    alpha[i]=h.a;
    weights[i]=saturate(weights[i]*max(${terrainSectorWeightShape.minimumHeightScale},
      (h.b-rowValue(s,${row.bias}u))*rowValue(s,${row.gain}u)));
    powers[i]=rowValue(s,${row.power}u);
  }
  let peak=max(max(max(weights.x,weights.y),max(weights.z,weights.w)),${terrainSectorWeightShape.minimumPeak});
  weights=pow(weights/peak,powers)-${roadWeightBaseline};
  weights=saturate(weights/max(dot(weights,vec4f(1.)),${roadWeightDenominatorMinimum}));
  var color=vec3f(0.);
  var xy=vec2f(0.);
  var pageAlpha=0.;
  for(var i=0u;i<4u;i++){
    let w=weights[i];
    if(w<=0.){continue;}
    let s=control.slots[i];
    let du=dx*scale[i];
    let dv=dy*scale[i];
    let normal=sourceSample(sectorNormals,sectorNormals2,masks.x,u32(rowValue(s,${row.normal}u)),uv[i],du,dv).rg;
    xy+=w*rowValue(s,${row.normalGain}u)*(normal*2.-1.);
    let albedo=textureSampleGrad(sectorColors,roadSurfaceSampler,uv[i],u32(rowValue(s,${row.color}u)),du,dv).rgb;
    let amount=rowValue(s,${row.tintAmount}u);
    let corrected=tintSectorColor(albedo,control.correction,rowValue(s,${row.correctionGain}u),
      rowValue(s,${row.correctionAmount}u)*select(alpha[i],1.-alpha[i],amount>0.));
    color+=w*tintSectorColor(corrected,control.tint,rowValue(s,${row.tintGain}u),amount*alpha[i]);
    pageAlpha+=w*alpha[i]*rowValue(s,${row.pageAlphaGain}u);
  }
  let height=saturate(mix(${terrainAuxiliaryBlend.heightMidpoint},pageAlpha,gain));
  let n=safeNormalize(vec3f(xy,sqrt(max(.0001,1.-dot(xy,xy)))));
  return SectorMaterial(mix(base.color,saturate(color),fade),safeNormalize(mix(base.normal,n,fade)),
    mix(base.height,height,fade));
}
`;
