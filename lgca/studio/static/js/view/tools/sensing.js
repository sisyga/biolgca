// What a rule can sense at a node, computed from the channel counts of a frame: the same quantities
// that alignment, contact guidance, density dependence and their kin are made of.
import { neighbour } from './geometry.js';

/** `{cells, moving, resting, perSpecies, channels, around, nodesAround, heading, headingAround, uphill}` of node `index`. */
export function senses(frame, info, index) {
  const { n_species: S, K, velocitychannels: V, c } = info, size = S * K, dimensions = c[0].length;
  const total = (node) => { let n = 0; for (let i = node * size; i < (node + 1) * size; i += 1) n += frame.counts[i]; return n; };
  const flux = (node, into) => {
    for (let s = 0; s < S; s += 1) for (let i = 0; i < V; i += 1) { const n = frame.counts[node * size + s * K + i]; if (n) for (let axis = 0; axis < dimensions; axis += 1) into[axis] += n * c[i][axis]; }
    return into;
  };
  const here = frame.counts.subarray(index * size, (index + 1) * size), perSpecies = new Array(S).fill(0);
  let resting = 0, occupied = 0;
  for (let i = 0; i < size; i += 1) { perSpecies[Math.floor(i / K)] += here[i]; if (i % K >= V) resting += here[i]; if (here[i]) occupied += 1; }
  const cells = perSpecies.reduce((sum, n) => sum + n, 0), headingAround = new Array(dimensions).fill(0), uphill = new Array(dimensions).fill(0);
  let around = 0, nodesAround = 0;
  for (let i = 0; i < V; i += 1) {
    const node = neighbour(index, i, info);
    if (node === null) continue;
    const n = total(node); around += n; nodesAround += 1; flux(node, headingAround);
    for (let axis = 0; axis < dimensions; axis += 1) uphill[axis] += n * c[i][axis];
  }
  return { cells, moving: cells - resting, resting, occupied, channels: size, perSpecies, around, nodesAround, heading: flux(index, new Array(dimensions).fill(0)), headingAround, uphill };
}

/** What changed between two states of the lattice (channel counts), cell by cell as far as counts tell.
 *  A birth and a death at the same node cancel out. */
export function changes(before, after, info) {
  const { n_species: S, K } = info, size = S * K, result = { born: 0, died: 0, switched: 0, turned: 0, nodes: 0 };
  for (let start = 0; start < before.length; start += size) {
    let up = 0, down = 0, turned = 0, any = false;
    for (let s = 0; s < S; s += 1) {
      let more = 0, less = 0;
      for (let i = start + s * K; i < start + (s + 1) * K; i += 1) { const d = after[i] - before[i]; if (d > 0) more += d; else less -= d; }
      if (more || less) any = true;
      turned += Math.min(more, less);
      if (more > less) up += more - less; else down += less - more;
    }
    if (!any) continue;
    result.nodes += 1; result.turned += turned; result.switched += Math.min(up, down);
    if (up > down) result.born += up - down; else result.died += down - up;
  }
  return result;
}

/** How many cells sit in moving and in rest channels. */
export function movers(counts, info) {
  const { K, velocitychannels: V } = info; let moving = 0, resting = 0;
  for (let i = 0; i < counts.length; i += 1) if (counts[i]) { if (i % K < V) moving += counts[i]; else resting += counts[i]; }
  return { moving, resting };
}

/** Colour of one species as shown: `['#3ddc84', ...]`, and their names. */
export const speciesOf = (doc, n) => Array.from({ length: n }, (_, i) => ({ name: doc?.studio?.species?.[i]?.name || (n === 1 ? 'cells' : `type ${'ABCDEFGH'[i] || i + 1}`), color: doc?.studio?.species?.[i]?.color || ['#3ddc84', '#ff5d73', '#5aa2ff', '#ffc845', '#d07bff', '#35d6e6', '#ff9a4d', '#b6e34b'][i % 8] }));
