import type { StreetSectorReliefImage } from "../terrain/street-terrain-material";
import type { StreetTextureHandle } from "../materials/street-texture-handle";
import type { StreetWebgpuPreview } from "./street-webgpu-preview";
import { sectorSurface } from "../terrain/street-sector-surface";

export type TerrainSectorInputs = {
  image: StreetSectorReliefImage;
  packed: StreetTextureHandle;
  atlas: StreetTextureHandle[];
  surface?: {
    colors: StreetTextureHandle[];
    heights: StreetTextureHandle[];
    normals: StreetTextureHandle[];
  };
};

// A live array can outlast both its staging data and its individual
// texture. Use its descriptor only to reconstruct the split. The ordered
// array cache still verifies the complete group and refreshes its lifetime.
function arrayLayout(gpu: StreetWebgpuPreview, handle: StreetTextureHandle) {
  const id = gpu.detailIds.get(handle);
  if (id !== undefined) {
    for (const entry of gpu.detailArrays.values()) {
      if (entry.sourceIds.includes(id)) return entry.texture;
    }
  }
}

// RG and RGBA maps can each have two different physical layouts, even on
// one patch. Keep their compression and authored mips. Each bit indicates
// that a source is in the second array. The shader counts preceding bits
// to recover its original layer index.
function splitSources(gpu: StreetWebgpuPreview, maps: StreetTextureHandle[]) {
  if (!maps.length || maps.length > sectorSurface.maxMaps || new Set(maps).size !== maps.length)
    return;
  const groups: StreetTextureHandle[][] = [[], []];
  let first = "";
  let mask = 0;
  for (const [i, handle] of maps.entries()) {
    const source = gpu.textureSources.get(handle);
    const resident = source
      ? undefined
      : (gpu.textures.get(handle)?.texture ?? arrayLayout(gpu, handle));
    const level = source?.levels[0] ?? resident;
    const spec = source ?? resident;
    if (!level || !spec) {
      gpu.missingTextureInputs.add(handle);
      return;
    }
    const key = `${level.width},${level.height},${spec.format},${spec.mipLevelCount}`;
    first ||= key;
    const other = key !== first;
    if (other) mask |= 1 << i;
    groups[Number(other)].push(handle);
  }
  const main = gpu.roadDetailArray(groups[0], true);
  const extra = groups[1].length ? gpu.roadDetailArray(groups[1], true) : undefined;
  if (!main || (groups[1].length && !extra)) return;
  return { main: main.entry, extra: extra?.entry, mask };
}

export function sectorViews(
  gpu: StreetWebgpuPreview,
  relief: TerrainSectorInputs | undefined,
  bound: { inspectionLayers?: GPUTexture[]; sectorViews?: readonly GPUTextureView[] },
  normal?: GPUTextureView,
) {
  if (!gpu.supportsSectorBlendDetail || !relief) return;
  const maps = relief.surface;
  if (!maps && !relief.atlas.length) return;
  if (!gpu.hasTextureInput(relief.packed))
    gpu.installTexture(relief.packed, relief.image, undefined, true);
  const fields = gpu.textureForDraw(relief.packed);
  if (!fields) return;
  const atlas = relief.atlas.length ? gpu.roadDetailArray(relief.atlas, true) : undefined;
  if (!atlas && relief.atlas.length) return;
  fields.surfaceFrame = gpu.frame;
  const views = [
    normal ?? gpu.fallback.view,
    fields.view,
    atlas?.entry.view ?? gpu.emptyDetailArray,
  ];
  bound.inspectionLayers?.push(fields.texture);
  if (atlas) bound.inspectionLayers?.push(atlas.entry.texture);
  bound.sectorViews = views;
  if (!maps || new Set(maps.colors).size !== maps.colors.length) return { atlas: Boolean(atlas) };
  const normals = splitSources(gpu, maps.normals);
  const colors = gpu.roadDetailArray(maps.colors, true);
  const heights = splitSources(gpu, maps.heights);
  if (!colors || !normals || !heights) return { atlas: Boolean(atlas) };
  for (const binding of [normals.main, normals.extra, colors.entry, heights.main, heights.extra]) {
    views.push(binding?.view ?? gpu.emptyDetailArray);
    if (binding) bound.inspectionLayers?.push(binding.texture);
  }
  return { atlas: Boolean(atlas), mask: [normals.mask, heights.mask] as const };
}
