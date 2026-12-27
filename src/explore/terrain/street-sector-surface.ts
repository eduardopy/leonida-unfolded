import type { PreparedSectorPage } from "./street-dynamic-terrain";
import { terrainSectorMeters } from "../world/street-grid";
import {
  streetSectorRelief,
  terrainHeightPrefix,
  terrainNativeColorPrefix,
  terrainNormalPrefix,
  type StreetTerrainSampleImage,
} from "./street-terrain-material";

// A page covers a mesh footprint. Its small baked mips are a good fallback
// but can be much coarser than the repeating layer textures. Retain a crop
// of the discrete controls so the near pass can resolve the same layers at
// the actual pixel footprint, including where two unequal pages meet.
export const sectorSurface = {
  // One mask fits exactly in a float in the layered material uniform.
  maxMaps: 24,
  weightSide: 2048,
  // 4 packed RGBA8 samples per control point. Cap the extra data at 1 MiB.
  maximumSamples: 65536,
  samplesPerPoint: 4,
  header: { start: 0, u: 1, v: 2, width: 3, height: 4 },
  // The first five values are the existing fine relief atlas parameters.
  row: {
    u: 5,
    v: 6,
    du: 7,
    dv: 8,
    normalGain: 9,
    normal: 10,
    color: 11,
    height: 12,
    gain: 13,
    bias: 14,
    power: 15,
    tintAmount: 16,
    tintGain: 17,
    correctionAmount: 18,
    correctionGain: 19,
    pageAlphaGain: 20,
    surfaceGain: 21,
  },
} as const;

export function planSectorSurface(
  source: PreparedSectorPage["source"],
  sector: PreparedSectorPage["inputs"]["sector"],
  needed: ReadonlySet<number>,
) {
  const { weightSide: side, maximumSamples, maxMaps, samplesPerPoint } = sectorSurface;
  const [left, bottom, right, top] = source.bounds;
  const [x, y] = source.control.sector.origin;
  const cell = (uv: number) => Math.floor(side * uv - 0.5);
  const u = cell((left - x) / terrainSectorMeters);
  const v = cell(1 - (top - y) / terrainSectorMeters);
  const width = cell((right - x) / terrainSectorMeters) + 2 - u;
  const height = cell(1 - (bottom - y) / terrainSectorMeters) + 2 - v;
  if (
    !needed.size ||
    needed.size > streetSectorRelief.maximumRows ||
    width * height > maximumSamples
  )
    return;
  const layers = [...needed].map((id) => sector.rows[id]);
  if (
    layers.some(
      (m) =>
        !m ||
        !Number.isFinite(m.normalGain) ||
        !Number.isFinite(m.pageAlphaGain) ||
        !Number.isFinite(m.surfaceGain),
    )
  )
    return;
  const list = (role: "height" | "normal" | "color", prefix: string) =>
    [...new Set(layers.map((m) => prefix + m[role]))].sort();
  const maps = {
    normals: list("normal", terrainNormalPrefix),
    colors: list("color", terrainNativeColorPrefix),
    heights: list("height", terrainHeightPrefix),
  };
  if (Object.values(maps).some((keys) => keys.length > maxMaps)) return;
  return { u, v, width, height, maps, texels: samplesPerPoint * width * height };
}

type Plan = NonNullable<ReturnType<typeof planSectorSurface>>;
export function writeSectorSurface(
  table: DataView,
  plan: Plan,
  ids: readonly number[],
  { index, weightMap, sector }: PreparedSectorPage["inputs"],
  power: (strength: number) => number,
  sampleTint: (u: number, v: number, dest: Uint8ClampedArray, offset: number) => void,
) {
  const { header, row, weightSide: side } = sectorSurface;
  const { width, height, u, v, maps } = plan;
  const start = (ids.length + 1) * streetSectorRelief.tableRowTexels;
  const field = (i: number, value: number) => table.setFloat32(i * 4, value, true);
  field(header.start, start);
  field(header.u, u);
  field(header.v, v);
  field(header.width, width);
  field(header.height, height);
  const slots = new Uint8Array(256);
  for (const [i, id] of ids.entries()) {
    const m = sector.rows[id];
    const slot = i + 1;
    slots[id] = slot;
    const put = (at: number, value: number) =>
      field(slot * streetSectorRelief.tableRowTexels + at, value);
    put(row.u, m.sx);
    put(row.v, m.sy);
    put(row.du, m.ox);
    put(row.dv, m.oy);
    put(row.normalGain, m.normalGain);
    put(row.normal, maps.normals.indexOf(terrainNormalPrefix + m.normal));
    put(row.color, maps.colors.indexOf(terrainNativeColorPrefix + m.color));
    put(row.height, maps.heights.indexOf(terrainHeightPrefix + m.height));
    put(row.gain, m.gain);
    put(row.bias, m.bias);
    put(row.power, power(m.strength));
    put(row.tintAmount, m.tint?.tintAmount ?? 0);
    put(row.tintGain, m.tint?.tintGain ?? 0);
    put(row.correctionAmount, m.tint?.correctionAmount ?? 0);
    put(row.correctionGain, m.tint?.correctionGain ?? 0);
    put(row.pageAlphaGain, m.pageAlphaGain);
    put(row.surfaceGain, m.surfaceGain);
  }
  const dest = new Uint8ClampedArray(table.buffer, table.byteOffset + start * 4, plan.texels * 4);
  const pixel = (im: StreetTerrainSampleImage, s: number, t: number) => {
    const col = Math.max(0, Math.min(im.width - 1, Math.floor(s * im.width)));
    const row = Math.max(0, Math.min(im.height - 1, Math.floor(t * im.height)));
    return (row * im.width + col) * 4;
  };
  for (let y = 0; y < height; y++)
    for (let x = 0; x < width; x++) {
      const s = (u + x + 0.5) / side;
      const t = (v + y + 0.5) / side;
      const a = pixel(index, s, t),
        b = pixel(weightMap, s, t);
      const out = 4 * sectorSurface.samplesPerPoint * (x + y * width);
      for (let j = 0; j < 4; j++) {
        dest[out + j] = slots[index.rgba[a + j]];
        dest[out + 4 + j] = weightMap.rgba[b + j];
      }
      sampleTint(s, t, dest, out + 8);
    }
}
