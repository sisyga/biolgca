// The thin layer above the lattice, a 2D canvas: ticks of the axes, scale bar, outlines of nodes, the time
// axis of a kymograph. It is drawn only when something in it changed; pictures and videos include it.
import { nodePosition, outline, DY } from './renderer/geometry.js';
import { STRIP, LANES } from './renderer/renderer.js';

const FONT = '"Instrument Sans", system-ui, sans-serif';
const inks = (paper) => (paper ? { strong: '#1b2830', weak: '#5c6b76', line: 'rgba(40, 60, 75, .45)', plate: 'rgba(255, 255, 255, .82)', band: 'rgba(40, 60, 75, .06)', frame: true } : { strong: '#dbe6ec', weak: '#8da0ac', line: 'rgba(170, 200, 215, .38)', plate: 'rgba(6, 11, 15, .72)', band: 'rgba(160, 195, 212, .055)' });

/** Steps of 1, 2, 5 x 10^n; the smallest that is at least `size`. */
export function niceTick(size) { const power = 10 ** Math.floor(Math.log10(Math.max(size, 1e-9))); return Math.max(1, [1, 2, 5, 10].find((f) => f * power >= size - 1e-9) * power); }

/** Draws the layer; `ctx` is scaled to CSS pixels. `gutter`: width at the left edge that tools cover: labels keep out of it. `marks`: [{nodes, colour, width}] to outline. */
export function drawOverlay(ctx, { layout, camera, width, height, paper, axes, marks = [], kymograph = null, crowds = [], gutter = 0, clear = true }) {
  if (clear) ctx.clearRect(0, 0, width, height);
  if (!layout) return;
  const ink = inks(paper);
  ctx.font = `500 11px ${FONT}`; ctx.lineWidth = 1; ctx.lineJoin = 'round'; ctx.setLineDash([]);
  if (layout.d === 3) drawBoxAxes(ctx, layout, camera, ink, axes);
  else if (layout.d === 1) drawTimeAxis(ctx, layout, camera, width, height, ink, kymograph, gutter);
  else { if (axes) drawAxes(ctx, layout, camera, width, height, ink, gutter); else drawScaleBar(ctx, layout, camera, width, height, ink); }
  if (crowds.length) {               // number of cells where a channel holds several
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillStyle = paper ? '#ffffff' : '#04120c';
    for (const [wx, wy, n, r] of crowds) { const size = Math.min(15, r * camera.scale * 1.55); if (size < 7) continue; ctx.font = `700 ${size}px ${FONT}`; const [x, y] = camera.toScreen(wx, wy); ctx.fillText(String(n), x, y + 0.5); }
  }
  for (const mark of marks) drawMark(ctx, layout, camera, mark, paper);
}

function text(ctx, value, x, y, colour, align = 'center', baseline = 'middle', plate = null) {
  ctx.textAlign = align; ctx.textBaseline = baseline;
  if (plate) { const w = ctx.measureText(value).width + 8, left = align === 'center' ? x - w / 2 : align === 'right' ? x - w + 4 : x - 4; ctx.fillStyle = plate; ctx.beginPath(); ctx.roundRect(left, y - 8, w, 16, 3); ctx.fill(); }
  ctx.fillStyle = colour; ctx.fillText(value, x, y);
}

function drawAxes(ctx, layout, camera, width, height, ink, gutter) {
  const { bounds, lx, ly, geometry } = layout, [left, top] = camera.toScreen(bounds.x0, bounds.y1), [right, bottom] = camera.toScreen(bounds.x1, bounds.y0);
  const h = geometry === 'hex' ? DY : 1, stepX = niceTick(52 / camera.scale), stepY = niceTick(38 / (camera.scale * h));
  const y = Math.min(bottom, height - 20), x = Math.max(left, gutter + 26), inX = bottom > height - 20, inY = left < gutter + 26;
  ctx.strokeStyle = ink.line; ctx.beginPath(); if (ink.frame) ctx.rect(left - 0.5, top - 0.5, right - left + 1, bottom - top + 1);
  for (let i = 0; i < lx; i += stepX) { const [px] = camera.toScreen(i, 0); if (px > Math.max(left, 14) - 1 && px < Math.min(right, width - 14) + 1) { ctx.moveTo(px, y + 2); ctx.lineTo(px, y + 6); } }
  for (let j = 0; j < ly; j += stepY) { const [, py] = camera.toScreen(0, j * h); if (py > Math.max(top, 8) - 1 && py < Math.min(bottom, height - 8) + 1) { ctx.moveTo(x - 2, py); ctx.lineTo(x - 6, py); } }
  ctx.stroke();
  for (let i = 0; i < lx; i += stepX) { const [px] = camera.toScreen(i, 0); if (px > Math.max(left, 14) - 1 && px < Math.min(right, width - 14) + 1 && !(inX && px < gutter + 34)) text(ctx, String(i), px, y + 13, ink.weak, 'center', 'middle', inX ? ink.plate : null); }
  for (let j = 0; j < ly; j += stepY) { const [, py] = camera.toScreen(0, j * h); if (py > Math.max(top, 8) - 1 && py < Math.min(bottom, height - 8) + 1 && !(inX && py > height - 28)) text(ctx, String(j), x - 9, py, ink.weak, 'right', 'middle', inY ? ink.plate : null); }
}

function drawScaleBar(ctx, layout, camera, width, height, ink) {
  const nodes = niceTick(64 / camera.scale), size = nodes * camera.scale, x = width - 16 - size, y = height - 12, [right, bottom] = camera.toScreen(layout.bounds.x1, layout.bounds.y0);
  if (size > width * 0.5) return;
  const label = nodes === 1 ? '1 node' : `${nodes} nodes`, over = bottom > y - 20 && right > x - 8;
  if (over) { ctx.fillStyle = ink.plate; ctx.beginPath(); ctx.roundRect(x - 8, y - 21, size + 16, 28, 4); ctx.fill(); }
  ctx.strokeStyle = ink.strong; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x + size, y); ctx.stroke(); ctx.lineWidth = 1;
  text(ctx, label, x + size / 2, y - 10, ink.strong);
}

/** Centre and radius of a channel on the screen: `[x, y, radius]`. */
export function channelPlace(layout, camera, node, channel) {
  const [x, y, z, r] = layout.slots.rings.subarray(4 * channel, 4 * channel + 4), home = nodePosition(layout, node);
  if (layout.d === 1) return [camera.toScreen(node, 0)[0], LANES * (0.5 - 0.27 * y), Math.max(5, Math.min(LANES * 0.12, camera.scale * 0.5))];
  const [px, py, w = 1] = camera.toScreen(home[0] + x, home[1] + y, home[2] + z);
  return [px, py, Math.max(4, (1.3 * r * (layout.d === 3 ? camera.pixelsPerUnit : camera.scale)) / w)];
}

function drawMark(ctx, layout, camera, { nodes, channel, colour, width = 1.5 }, paper) {
  if (!nodes?.length) return;
  ctx.lineWidth = width; ctx.strokeStyle = colour || (paper ? '#12181d' : '#ffffff');
  if (channel !== undefined && channel !== null) { const [x, y, r] = channelPlace(layout, camera, nodes[0], channel); ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); ctx.stroke(); return; }
  if (layout.d === 1) { for (const node of nodes) { const [x] = camera.toScreen(node, 0), w = Math.max(3, camera.scale); ctx.strokeRect(x - w / 2, 4, w, LANES - 8); } return; }
  if (layout.d === 3) {
    for (const node of nodes) { const [x, y, z] = nodePosition(layout, node), [px, py, w] = camera.toScreen(x, y, z); ctx.beginPath(); ctx.arc(px, py, Math.max(4, (0.52 * camera.pixelsPerUnit) / w), 0, 2 * Math.PI); ctx.stroke(); }
    return;
  }
  // only edges between a marked node and one that is not: the outline of the region
  const corners = outline(layout.geometry), n = corners.length, edges = new Map(), key = (x, y) => `${Math.round(x * 50)},${Math.round(y * 50)}`;
  for (const node of nodes) {
    const [x, y] = nodePosition(layout, node);
    for (let k = 0; k < n; k += 1) {
      const a = [x + corners[k][0], y + corners[k][1]], b = [x + corners[(k + 1) % n][0], y + corners[(k + 1) % n][1]], back = `${key(...b)};${key(...a)}`;
      if (edges.has(back)) edges.delete(back); else edges.set(`${key(...a)};${key(...b)}`, [a, b]);
    }
  }
  ctx.beginPath();
  for (const [a, b] of edges.values()) { ctx.moveTo(...camera.toScreen(...a)); ctx.lineTo(...camera.toScreen(...b)); }
  ctx.lineCap = 'round'; ctx.stroke(); ctx.lineCap = 'butt';
}

function drawTimeAxis(ctx, layout, camera, width, height, ink, kymograph, gutter) {
  const [left] = camera.toScreen(layout.bounds.x0, 0), [right] = camera.toScreen(layout.bounds.x1, 0), x = Math.max(left, gutter + 50), plate = left < gutter + 50 ? ink.plate : null, lane = LANES * 0.27, middle = LANES / 2, from0 = Math.max(0, left), to0 = Math.min(width, right);
  // a band for every lane, so that one sees at a glance which cells move where
  ctx.fillStyle = ink.band; for (const y of layout.R > 0 ? [middle - lane, middle, middle + lane] : [middle - lane, middle + lane]) { ctx.beginPath(); ctx.roundRect(from0, y - lane / 2 + 1.5, to0 - from0, lane - 3, 3); ctx.fill(); }
  ctx.strokeStyle = ink.line; ctx.beginPath(); ctx.moveTo(Math.max(0, left), STRIP - 0.5); ctx.lineTo(Math.min(width, right), STRIP - 0.5); ctx.stroke();
  text(ctx, 'right →', x - 9, middle - lane, ink.weak, 'right', 'middle', plate); if (layout.R > 0) text(ctx, 'rest', x - 9, middle, ink.weak, 'right', 'middle', plate); text(ctx, '← left', x - 9, middle + lane, ink.weak, 'right', 'middle', plate);
  const stepX = niceTick(52 / camera.scale);
  for (let i = 0; i < layout.lx; i += stepX) { const [px] = camera.toScreen(i, 0); if (px > 14 && px < width - 14) { ctx.fillStyle = ink.line; ctx.fillRect(px - 0.5, STRIP - 5, 1, 4); text(ctx, String(i), px, STRIP - 12, ink.weak); } }
  if (!kymograph?.history.count) return;
  const { history, row0, rowHeight, count } = kymograph, last = count - 1, every = Math.max(1, Math.ceil(44 / rowHeight));
  // ticks at round steps: the distance of steps between rows may change during a run
  const from = Math.max(history.first, Math.floor(row0)), to = Math.min(last, Math.ceil(row0 + (height - STRIP) / rowHeight));
  if (to <= from) return;
  const tick = niceTick(((history.stepOf(to) - history.stepOf(from)) / (to - from)) * every);
  ctx.strokeStyle = ink.line; let previous = -Infinity;
  for (let step = Math.ceil(history.stepOf(from) / tick) * tick; step <= history.stepOf(to); step += tick) {
    const row = history.rowOf(step), y = STRIP + (row + 0.5 - row0) * rowHeight;
    if (row < 0 || y < STRIP + 5 || y > height - 6 || y - previous < 14) continue;
    previous = y; ctx.beginPath(); ctx.moveTo(x - 6, y); ctx.lineTo(x - 2, y); ctx.stroke(); text(ctx, String(step), x - 9, y, ink.weak, 'right', 'middle', plate);
  }
  text(ctx, 'step', x - 9, STRIP - 12, ink.weak, 'right', 'middle', plate);
}

function drawBoxAxes(ctx, layout, camera, ink, axes) {
  if (!axes || !camera.m) return;
  const { bounds: b, dims } = layout, nearest = (candidates) => candidates.reduce((best, p) => { const s = camera.toScreen(...p[0]); return !best || s[1] > best.s[1] ? { s, p } : best; }, null).p;
  // label the lower edge of every axis that is nearest to the viewer
  const edges = { x: [[b.y0], [b.y1]].map(([y]) => [[(b.x0 + b.x1) / 2, y, b.z0], (t) => [t, y, b.z0]]), y: [[b.x0], [b.x1]].map(([x]) => [[x, (b.y0 + b.y1) / 2, b.z0], (t) => [x, t, b.z0]]) };
  const centre = camera.toScreen(...camera.center);
  const label = (value, p, strong) => { const [x, y] = camera.toScreen(...p), dx = x - centre[0], dy = y - centre[1], n = Math.hypot(dx, dy) || 1; text(ctx, value, x + (dx / n) * (strong ? 22 : 12), y + (dy / n) * (strong ? 22 : 12), strong ? ink.strong : ink.weak); };
  for (const [index, axis] of ['x', 'y'].entries()) { const [, at] = nearest(edges[axis]), n = dims[index]; if (index === 0 || Math.hypot(...[0, 1].map((k) => camera.toScreen(...at(0))[k] - camera.toScreen(...nearest(edges.x)[1](0))[k])) > 14) label('0', at(0), false); label(String(n - 1), at(n - 1), false); label(axis, at((n - 1) / 2), true); }
  const corner = [[b.x0, b.y0], [b.x1, b.y0], [b.x0, b.y1], [b.x1, b.y1]].reduce((best, [x, y]) => { const s = camera.toScreen(x, y, 0); return !best || s[0] < best.s[0] ? { s, x, y } : best; }, null), n = dims[2];
  label(String(n - 1), [corner.x, corner.y, n - 1], false); label('z', [corner.x, corner.y, (n - 1) / 2], true);
}
