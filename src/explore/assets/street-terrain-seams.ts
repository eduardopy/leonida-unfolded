import { terrainUvSeam as seam } from "../materials/street-material-constants";
import type { TerrainLayers } from "../terrain/street-terrain-material";

type Part = {
  vertices: readonly number[];
  base: number;
  indices: readonly number[];
  first: number;
  normals: Int16Array;
  primary: readonly number[];
  uvStart: number;
  secondary: Float32Array;
  weights: Uint8Array;
  third: Float32Array;
  sectorWeights: Uint8Array;
};

// A split UV has two copies of the same vertex. Only the secondary
// coordinates and their tangent frame may differ across the split.
function matchingVertices(part: Part) {
  const { vertices, base, primary, uvStart, normals, weights, sectorWeights } = part;
  const count = sectorWeights.length;
  const mate = new Int32Array(count).fill(-1);
  const lookup = new Map<number, number>();
  let pairs = 0;
  for (let i = 0; i < count; i++) {
    const u = uvStart + 2 * i;
    // Bucket by the two UV components. Check every match exactly, so a
    // collision or coincident surfaces cannot join unrelated charts.
    const key = primary[u] * seam.uvBucketScale + primary[u + 1];
    const j = lookup.get(key);
    if (j === undefined) {
      lookup.set(key, i);
      continue;
    }
    const v = uvStart + 2 * j;
    const a = 4 * (base + i),
      b = 4 * (base + j);
    if (
      primary[u] !== primary[v] ||
      primary[u + 1] !== primary[v + 1] ||
      vertices[a] !== vertices[b] ||
      vertices[a + 1] !== vertices[b + 1] ||
      vertices[a + 2] !== vertices[b + 2]
    )
      continue;
    if (mate[j] !== -1) {
      // No unique opposite chart at a junction.
      if (mate[j] >= 0) {
        mate[mate[j]] = -2;
        pairs--;
      }
      mate[j] = -2;
      continue;
    }
    if (
      normals[3 * i] !== normals[3 * j] ||
      normals[3 * i + 1] !== normals[3 * j + 1] ||
      normals[3 * i + 2] !== normals[3 * j + 2] ||
      weights[4 * i] !== weights[4 * j] ||
      weights[4 * i + 1] !== weights[4 * j + 1] ||
      weights[4 * i + 2] !== weights[4 * j + 2]
    ) {
      mate[j] = -2;
      continue;
    }
    mate[i] = j;
    mate[j] = i;
    pairs++;
  }
  return pairs >= 2 ? mate : undefined;
}

function seamAxes(part: Part, mate: Int32Array) {
  const { vertices, base, indices, first, secondary, weights } = part;
  const count = mate.length;

  // The third coordinates still sample the mask if even one corner of a
  // face has partial paint. Preserve that face and its entire vertex ring.
  const masked = new Uint8Array(count);
  for (let i = first; i < indices.length; i += 3) {
    const a = indices[i] - base,
      b = indices[i + 1] - base,
      c = indices[i + 2] - base;
    if (weights[a * 4 + 3] !== 255 || weights[b * 4 + 3] !== 255 || weights[c * 4 + 3] !== 255)
      masked[a] = masked[b] = masked[c] = 1;
  }

  const protectedUV = new Uint8Array(count);
  const pending = new Map<number, number>();
  const endpoints = new Uint8Array(count);
  const edges: number[] = [];
  function edge(a: number, b: number, c: number) {
    const x = mate[a],
      y = mate[b];
    if (x < 0 || y < 0 || a === b || a === y) return;
    const i = 4 * (base + a),
      j = 4 * (base + b);
    if (
      vertices[i] === vertices[j] &&
      vertices[i + 1] === vertices[j + 1] &&
      vertices[i + 2] === vertices[j + 2]
    )
      return;
    if (pending.has(a * count + b)) {
      // Several faces claim this side of the edge.
      protectedUV[a] = protectedUV[b] = 1;
      return;
    }
    pending.set(a * count + b, c);
    const opposite = pending.get(y * count + x);
    if (opposite === undefined) return;
    // Ignore a whole repeat. Require similar texel density and the same
    // orientation. A mirrored fold needs a different normal transform.
    const u = secondary[2 * b] - secondary[2 * a],
      v = secondary[2 * b + 1] - secondary[2 * a + 1];
    const s = secondary[2 * y] - secondary[2 * x],
      t = secondary[2 * y + 1] - secondary[2 * x + 1];
    const du = secondary[2 * a] - secondary[2 * x],
      dv = secondary[2 * a + 1] - secondary[2 * x + 1];
    if (
      Math.max(
        Math.abs(du - Math.round(du)),
        Math.abs(dv - Math.round(dv)),
        Math.abs(u - s),
        Math.abs(v - t),
      ) <= seam.repeatTolerance
    )
      return;
    const scale = (u * u + v * v) / (s * s + t * t);
    if (!(scale >= 1 / seam.maxStretch ** 2 && scale <= seam.maxStretch ** 2)) return;
    const side =
      u * (secondary[2 * c + 1] - secondary[2 * a + 1]) - v * (secondary[2 * c] - secondary[2 * a]);
    const other =
      s * (secondary[2 * opposite + 1] - secondary[2 * x + 1]) -
      t * (secondary[2 * opposite] - secondary[2 * x]);
    if (!(side * other < 0)) return;
    edges.push(a, b);
    endpoints[a] = endpoints[b] = endpoints[x] = endpoints[y] = 1;
  }
  for (let i = first; i < indices.length; i += 3) {
    const a = indices[i] - base,
      b = indices[i + 1] - base,
      c = indices[i + 2] - base;
    if (masked[a] || masked[b] || masked[c]) protectedUV[a] = protectedUV[b] = protectedUV[c] = 1;
    edge(a, b, c);
    edge(b, c, a);
    edge(c, a, b);
  }
  if (!edges.length) return;
  // Each off-edge vertex can store just one continuation. If it touches
  // unrelated charts, their endpoints can be close here but far apart on
  // the other side. Do not stretch a texture across that junction.
  const neighbours = new Map<number, number[]>();
  function span(a: number, b: number) {
    return Math.hypot(
      secondary[2 * a] - secondary[2 * b],
      secondary[2 * a + 1] - secondary[2 * b + 1],
    );
  }
  function visit(c: number, a: number) {
    if (endpoints[c] || !endpoints[a]) return;
    const adjacent = neighbours.get(c);
    if (!adjacent) {
      neighbours.set(c, [a]);
      return;
    }
    if (adjacent.includes(a)) return;
    for (const b of adjacent) {
      const here = span(a, b),
        across = span(mate[a], mate[b]);
      if (Math.max(here, across) > seam.maxStretch * Math.min(here, across) + seam.repeatTolerance)
        protectedUV[a] = protectedUV[b] = 1;
    }
    adjacent.push(a);
  }
  for (let i = first; i < indices.length; i += 3) {
    const a = indices[i] - base,
      b = indices[i + 1] - base,
      c = indices[i + 2] - base;
    if (!endpoints[a] && !endpoints[b] && !endpoints[c]) continue;
    if (endpoints[a] && endpoints[b] && endpoints[c]) {
      // No interior anchor.
      protectedUV[a] = protectedUV[b] = protectedUV[c] = 1;
      continue;
    }
    visit(a, b);
    visit(a, c);
    visit(b, c);
    visit(b, a);
    visit(c, a);
    visit(c, b);
  }
  // Admit both sides of an edge together. Pick a stable reference for
  // triangles that meet the seam at just one corner.
  const axis = new Map<number, number>();
  function link(a: number, b: number) {
    const previous = axis.get(a);
    if (previous === undefined || b < previous) axis.set(a, b);
  }
  for (let i = 0; i < edges.length; i += 2) {
    const a = edges[i],
      b = edges[i + 1],
      x = mate[a],
      y = mate[b];
    if (protectedUV[a] || protectedUV[b] || protectedUV[x] || protectedUV[y]) continue;
    link(a, b);
    link(b, a);
    link(x, y);
    link(y, x);
  }
  return axis.size ? axis : undefined;
}

// Rotate and scale around the matching edge to extend the opposite chart
// over the first ring of triangles. Fade by distance along the surface.
function extendCharts(part: Part, mate: Int32Array, axis: Map<number, number>) {
  const { vertices, base, indices, first, secondary, third, sectorWeights } = part;
  for (const a of axis.keys()) {
    third[2 * a] = secondary[2 * mate[a]];
    third[2 * a + 1] = secondary[2 * mate[a] + 1];
    sectorWeights[a] = 255;
  }
  const toByte = 255 / seam.rangeMeters;
  const maxInterior = Math.floor(255 - seam.overlapMeters * toByte);
  const closest = new Map<number, { distance: number; edge: number }>();
  function extend(a: number, b: number, c: number) {
    if (sectorWeights[c] === 255) return;
    if (sectorWeights[a] !== 255) {
      if (sectorWeights[b] !== 255) return;
      a = b;
    }
    if (b === a || sectorWeights[b] !== 255) b = axis.get(a)!;
    if (a > b) [a, b] = [b, a];
    const i = 4 * (a + base),
      j = 4 * (b + base),
      k = 4 * (c + base);
    const x = vertices[k] - vertices[i],
      y = vertices[k + 1] - vertices[i + 1],
      z = vertices[k + 2] - vertices[i + 2];
    const dx = vertices[j] - vertices[i],
      dy = vertices[j + 1] - vertices[i + 1],
      dz = vertices[j + 2] - vertices[i + 2];
    const edgeLength2 = dx * dx + dy * dy + dz * dz;
    if (!(edgeLength2 > 0)) return;
    const projection = Math.min(1, Math.max(0, (x * dx + y * dy + z * dz) / edgeLength2));
    const distance = Math.hypot(x - projection * dx, y - projection * dy, z - projection * dz);
    // Compare distances before quantization. Break ties by vertex index
    // so the result does not depend on triangle order.
    const edge = a * mate.length + b;
    const previous = closest.get(c);
    if (
      previous &&
      (distance > previous.distance || (distance === previous.distance && edge >= previous.edge))
    )
      return;
    const start = mate[a],
      end = mate[b];
    const u = secondary[2 * b] - secondary[2 * a],
      v = secondary[2 * b + 1] - secondary[2 * a + 1];
    const s = secondary[2 * end] - secondary[2 * start],
      t = secondary[2 * end + 1] - secondary[2 * start + 1];
    const length2 = u * u + v * v;
    if (!(length2 > 0)) return;
    closest.set(c, { distance, edge });
    sectorWeights[c] = Math.max(0, Math.min(maxInterior, 255 - Math.round(distance * toByte)));
    const real = (u * s + v * t) / length2,
      imag = (u * t - v * s) / length2;
    const du = secondary[2 * c] - secondary[2 * a],
      dv = secondary[2 * c + 1] - secondary[2 * a + 1];
    third[2 * c] = secondary[2 * start] + real * du - imag * dv;
    third[2 * c + 1] = secondary[2 * start + 1] + imag * du + real * dv;
  }
  for (let i = first; i < indices.length; i += 3) {
    const a = indices[i] - base,
      b = indices[i + 1] - base,
      c = indices[i + 2] - base;
    extend(a, b, c);
    extend(b, c, a);
    extend(c, a, b);
  }
}

// Run once per material during decode. On fully painted local SPX faces
// the third UV and sector weight are both unused. Keep their original
// meaning everywhere else, including triangles next to a live mask.
export function prepareTerrainSeams(material: TerrainLayers, part: Part) {
  if (
    !material.spxLocal ||
    material.spxStatic ||
    !material.vertexBlend ||
    !material.nativeLocalBlend ||
    !material.parallax ||
    !material.layerUV?.some(Boolean) ||
    material.vertexWeightUV ||
    material.secondaryTransform ||
    material.maskUV !== 3 ||
    material.tint?.uv ||
    material.surfaceNormal?.uv === 3 ||
    material.sectorBlendPage ||
    material.sectorReroute ||
    part.sectorWeights.some(Boolean)
  )
    return;
  const mate = matchingVertices(part);
  if (!mate) return;
  const axis = seamAxes(part, mate);
  if (!axis) return;
  extendCharts(part, mate, axis);
  material.spxSeam = true;
}
