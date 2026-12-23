// What β does, drawn: how a lone cell chooses among the directions of the lattice when a cue points along
// the arrow, P ∝ exp(β · cos). The area of a petal is its probability. The arrow can be turned.
import { html, useState, useRef } from '../lib.js';
import { formatNumber } from '../ui.js';
import { info, doc } from '../store.js';
import { velocities, CUE_POINTS, CUE_UNITS } from './facts.js';

/** Probabilities of the velocity channels and of resting, for a cue of strength 1 at `angle`. */
export function chances({ beta, shape, angle = 0 }) {
  const c = velocities(), rest = info.value?.restchannels ?? doc.value?.model.state.restchannels ?? 0;
  const along = (vector) => vector[0] * Math.cos(angle) + (vector[1] || 0) * Math.sin(angle);
  const score = (vector) => {
    if (shape === 'rest') return 0;
    const cos = along(vector);
    return shape === 'axis' ? cos * cos - vector.reduce((sum, x) => sum + x * x, 0) / Math.max(vector.length, 1) : cos;
  };
  const scores = c.map((vector) => beta * score(vector)), restScore = shape === 'rest' ? beta : 0;
  const top = Math.max(...scores, rest ? restScore : -Infinity);
  const weights = scores.map((value) => Math.exp(value - top)), restWeight = rest * Math.exp(restScore - top);
  const total = weights.reduce((sum, value) => sum + value, 0) + restWeight;
  return { c, p: weights.map((value) => value / total), rest: restWeight / total };
}

const percent = (p) => `${p > 0 && p < 0.005 ? '<1' : Math.round(100 * p)} %`;

export function Rose({ beta: given, shape, name, size = 64 }) {
  const [unit, strength] = CUE_UNITS[name] || ['a cue of strength 1', 1], beta = typeof given === 'number' ? given * strength : null;
  const [angle, setAngle] = useState(0);
  const svg = useRef(null), turning = useRef(false);
  if (!shape || beta === null) return null;
  const { c, p, rest } = chances({ beta, shape, angle }), chance = chances({ beta: 0, shape, angle });
  const flat = c.map((vector, i) => ({ vector, p: p[i], i })).filter(({ vector }) => Math.hypot(vector[0], vector[1] || 0) > 0.1);
  const middle = 50, radius = 38;
  // directions in the plane; in 3D those that differ only in depth share a petal
  const petals = [];
  for (const { vector, p: chanceOf } of flat) {
    const a = Math.atan2(vector[1] || 0, vector[0]), same = petals.find((petal) => Math.abs(petal.a - a) < 1e-6);
    if (same) same.p += chanceOf; else petals.push({ a, p: chanceOf });
  }
  const half = petals.length > 2 ? (Math.PI / petals.length) * 0.82 : 0.55;
  const wedge = (a, r) => `M${middle} ${middle}L${middle + r * Math.cos(a - half)} ${middle - r * Math.sin(a - half)}A${r} ${r} 0 0 0 ${middle + r * Math.cos(a + half)} ${middle - r * Math.sin(a + half)}Z`;
  const cosTo = (a) => Math.cos(a - angle);
  const best = petals.reduce((sum, petal) => sum + ((shape === 'axis' ? Math.abs(cosTo(petal.a)) : cosTo(petal.a)) > 0.86 ? petal.p : 0), 0);
  const base = chance.c.reduce((sum, vector, i) => { const a = Math.atan2(vector[1] || 0, vector[0]); return sum + ((shape === 'axis' ? Math.abs(cosTo(a)) : cosTo(a)) > 0.86 && Math.hypot(vector[0], vector[1] || 0) > 0.1 ? chance.p[i] : 0); }, 0);
  const shown = shape === 'rest' ? rest : best, without = shape === 'rest' ? chance.rest : base;
  const turn = (event) => {
    const box = svg.current.getBoundingClientRect();
    setAngle(Math.atan2(box.top + box.height / 2 - event.clientY, event.clientX - box.left - box.width / 2));
  };
  const can = shape !== 'rest' && c[0].length > 1;
  const tip = shape === 'rest'
    ? `With β = ${formatNumber(given)}, a lone cell rests in ${percent(rest)} of the steps (${percent(without)} without the cue).`
    : `With β = ${formatNumber(given)} and ${unit} as the cue, a lone cell goes the way of the arrow in ${percent(best)} of the steps; without the cue in ${percent(without)}. Larger petals are more likely directions. The arrow: ${CUE_POINTS[name] || 'where the cue points'}.${can ? ' Drag to turn it.' : ''}`;
  const at = (r, side = 0) => `${middle + r * Math.cos(angle) - side * Math.sin(angle)} ${middle - r * Math.sin(angle) - side * Math.cos(angle)}`;
  return html`<figure class="rose" data-tip=${tip} style=${{ width: `${size}px` }}>
    <svg ref=${svg} viewBox="0 0 100 100" width=${size} height=${size} role="img" aria-label=${tip} style=${{ cursor: can ? 'grab' : 'default' }}
      onPointerDown=${(event) => { if (!can) return; turning.current = true; svg.current.setPointerCapture(event.pointerId); turn(event); }}
      onPointerMove=${(event) => { if (turning.current) turn(event); }} onPointerUp=${() => { turning.current = false; }}>
      <circle cx=${middle} cy=${middle} r=${radius} class="rose-ring" />
      ${petals.map(({ a, p: chanceOf }) => html`<path class="rose-petal" d=${wedge(a, Math.max(1.5, radius * Math.sqrt(chanceOf)))} />`)}
      ${rest > 0 && html`<circle cx=${middle} cy=${middle} r=${Math.max(2, radius * Math.sqrt(rest) * (shape === 'rest' ? 1 : 0.55))} class="rose-rest" />`}
      ${shape !== 'rest' && html`<path class="rose-arrow" d=${`M${at(48)}L${at(40, 5)}L${at(40, -5)}Z${shape === 'axis' ? `M${at(-48)}L${at(-40, 5)}L${at(-40, -5)}Z` : ''}`} />`}
    </svg><figcaption class="num">${percent(shown)}</figcaption></figure>`;
}
