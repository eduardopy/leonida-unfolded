import assert from "node:assert/strict";
import { test } from "bun:test";
import { prepareTerrainSeams } from "../src/explore/assets/street-terrain-seams";
import { terrainUvSeam } from "../src/explore/materials/street-material-constants";
import type { TerrainLayers } from "../src/explore/terrain/street-terrain-material";

function fixture() {
  const material: TerrainLayers = {
    textures: [],
    primary: [1, 1, 0, 0],
    maskUV: 3,
    layerUV: [1, 0, 1, 0],
    vertexBlend: true,
    nativeLocalBlend: true,
    spxLocal: true,
    sectorHeightBlend: true,
    parallax: { control: "test", center: [0.5, 0.5, 0.5, 0.5], depthScale: [1, 1, 1, 1] },
    heightGain: [1, 1, 1, 1],
    heightBias: [0, 0, 0, 0],
    powers: [2, 2, 2, 2],
  };
  // Two half-metre faces sharing an edge. One UV chart turns a quarter turn
  // and moves to a different place on the texture. Include an earlier part.
  const xy = [
    [0, 0],
    [1, 0],
    [0, 0.5],
    [1, 0],
    [0, 0],
    [1, -0.5],
  ];
  const part = {
    base: 1,
    first: 3,
    uvStart: 2,
    vertices: [0, 0, 0, 0, ...xy.flatMap(([x, y]) => [x, y, 0, 1])],
    primary: [0, 0, ...xy.flat()],
    indices: [0, 0, 0, 1, 2, 3, 4, 5, 6],
    secondary: Float32Array.of(0, 0, 1, 0, 0, 0.5, 0.25, 1.5, 0.25, 0.5, 0.75, 1.5),
    weights: Uint8Array.from(xy.flatMap(() => [80, 95, 80, 255])),
    normals: Int16Array.from(xy.flatMap(() => [0, 0, 32767])),
    third: new Float32Array(12).fill(0.75),
    sectorWeights: new Uint8Array(6),
  };
  return { part, material };
}

test("matching edges extend both charts while keeping the painted material and geometry", () => {
  const { material, part } = fixture();
  const { third, sectorWeights, ...inputs } = part;
  const before = structuredClone(inputs);
  prepareTerrainSeams(material, part);
  assert.equal(material.spxSeam, true);
  assert.deepEqual(inputs, before);
  assert.deepEqual([...third], [0.25, 0.5, 0.25, 1.5, -0.25, 0.5, 1, 0, 0, 0, 1, -0.5]);
  const half = 255 - Math.round((0.5 * 255) / terrainUvSeam.rangeMeters);
  assert.deepEqual([...sectorWeights], [255, 255, half, 255, 255, half]);
  // Reversing submission order cannot change which side supplies the pebble.
  const reverse = fixture();
  reverse.part.indices.splice(3, 6, 4, 5, 6, 1, 2, 3);
  prepareTerrainSeams(reverse.material, reverse.part);
  assert.deepEqual(reverse.part.third, third);
  assert.deepEqual(reverse.part.sectorWeights, sectorWeights);
});

type Fixture = ReturnType<typeof fixture>;
function unchanged({ material, part }: Fixture) {
  const before = structuredClone(part);
  prepareTerrainSeams(material, part);
  assert.equal(material.spxSeam, undefined);
  assert.deepEqual(part, before);
}

test("a point contact, a wrap, a fold or a hard edge is not a repairable join", () => {
  const edits: ((p: Fixture["part"]) => void)[] = [
    (p) => (p.vertices[4 * 4] += 0.001),
    (p) => (p.primary[8] += 0.01),
    (p) => (p.normals[9] = 30),
    (p) => p.weights[12]++,
    (p) => p.indices.splice(6, 3, 5, 4, 6),
    (p) => p.secondary.set([1, 0, 0, 0, 1, -0.5], 6),
    (p) => p.secondary.set([3, 2, 2, 2, 3, 1.5], 6),
    (p) => (p.secondary[10] = -0.5),
    (p) => (p.secondary[7] = 8),
    (p) => (p.secondary[7] = 0.5),
  ];
  for (const edit of edits) {
    const f = fixture();
    edit(f.part);
    unchanged(f);
  }
});

test("collapsed edges and ambiguous joins keep the original streams", () => {
  const collapsed = fixture();
  collapsed.part.vertices[8] = collapsed.part.vertices[16] = 0;
  unchanged(collapsed);

  const duplicateFace = fixture();
  duplicateFace.part.indices.push(1, 2, 3);
  unchanged(duplicateFace);

  const junction = fixture();
  // Three coincident copies of the first corner cannot pick a unique chart.
  junction.part.vertices[12] = junction.part.vertices[13] = 0;
  junction.part.primary[6] = junction.part.primary[7] = 0;
  unchanged(junction);
});

test("a distant third vertex anchors the chart outside the overlap", () => {
  const { part, material } = fixture();
  part.vertices[13] = 2;
  part.secondary[5] = 2;
  prepareTerrainSeams(material, part);
  assert.equal(material.spxSeam, true);
  assert.equal(part.sectorWeights[2], 0);
  assert.deepEqual([...part.third.subarray(4, 6)], [-1.75, 0.5]);
});

function sharedCorner(shift: number) {
  const f = fixture();
  const p = f.part;
  // Vertex 3 lies halfway between two parallel splits. Its neighbours
  // agree on the first chart but may lead to different places on the next.
  for (const [x, y] of [
    [1, 1],
    [0, 1],
    [0, 1],
    [1, 1],
    [1, 1.5],
  ]) {
    p.vertices.push(x, y, 0, 1);
    p.primary.push(x, y);
    p.normals = Int16Array.of(...p.normals, 0, 0, 32767);
    p.weights = Uint8Array.of(...p.weights, 80, 95, 80, 255);
  }
  p.indices.push(7, 8, 3, 9, 10, 11);
  p.sectorWeights = new Uint8Array(11);
  p.third = new Float32Array(22).fill(0.75);
  p.secondary = Float32Array.of(
    ...p.secondary,
    1,
    1,
    0,
    1,
    shift - 0.75,
    0.5,
    shift - 0.75,
    1.5,
    shift - 1.25,
    1.5,
  );
  return f;
}

test("an equidistant corner has a stable projection unless the two charts diverge", () => {
  const a = sharedCorner(0.02);
  const b = sharedCorner(0.02);
  b.part.indices.splice(3, 12, 9, 10, 11, 7, 8, 3, 4, 5, 6, 1, 2, 3);
  prepareTerrainSeams(a.material, a.part);
  prepareTerrainSeams(b.material, b.part);
  assert.ok(a.material.spxSeam);
  assert.deepEqual([...a.part.third.subarray(4, 6)], [-0.25, 0.5]);
  assert.deepEqual(a.part.third, b.part.third);
  assert.deepEqual(a.part.sectorWeights, b.part.sectorWeights);
  unchanged(sharedCorner(4));
});

test("live masks, tint, normals and sector blending retain their own coordinates", () => {
  const blocked: Partial<TerrainLayers>[] = [
    { spxLocal: undefined },
    { spxStatic: true },
    { vertexWeightUV: [0, 1, 1, 0] },
    { parallax: undefined },
    { nativeLocalBlend: undefined },
    { vertexBlend: undefined },
    { maskUV: undefined },
    { secondaryTransform: [1, 2, 0, 0] },
    { layerUV: [0, 0, 0, 0] },
    { sectorBlendPage: "page" },
    { sectorReroute: [0, 1, 0, 0] },
    {
      tint: {
        texture: "test",
        mode: [1, 1, 1, 1],
        amount: [1, 1, 1, 1],
        scale: [1, 1, 1, 1],
        maskAlpha: false,
        uv: 3,
        inset: false,
      },
    },
    {
      surfaceNormal: {
        texture: "test",
        transform: [1, 1, 0, 0],
        strengths: [1, 1, 1, 1],
        uv: 3,
        repeat: false,
        inset: false,
        usePrimary: false,
      },
    },
  ];
  for (const patch of blocked) {
    const f = fixture();
    Object.assign(f.material, patch);
    unchanged(f);
  }
  const occupied = fixture();
  occupied.part.sectorWeights[0] = 1;
  unchanged(occupied);
  const paint = fixture();
  paint.part.weights[11] = 254;
  unchanged(paint);
});

test("a mask on the far side of the neighbouring triangle protects all of its UVs", () => {
  const f = fixture(),
    p = f.part;
  // The new face touches the proposed overlap only at the off-edge corner.
  p.vertices.push(0, 1, 0, 1, 1, 1, 0, 1);
  p.primary.push(0, 1, 1, 1);
  p.indices.push(3, 7, 8);
  p.sectorWeights = new Uint8Array(8);
  p.third = new Float32Array(16).fill(0.75);
  p.secondary = Float32Array.of(...p.secondary, 0, 1, 1, 1);
  p.normals = Int16Array.of(...p.normals, 0, 0, 32767, 0, 0, 32767);
  p.weights = Uint8Array.of(...p.weights, 80, 95, 80, 255, 80, 95, 80, 120);
  unchanged(f);
});
