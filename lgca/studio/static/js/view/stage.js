// The stage: connects the renderer with the running model, the pointer and the clock, and offers other
// modules what they may use of the lattice view (`stage`, docs/development/studio.md).
import { signal, effect, untracked } from '../lib.js';
import { frame as liveFrame, info, view, setView } from '../store.js';
import { onEveryFrame, want } from '../connection.js';
import { Renderer, STRIP, LANES } from './renderer/renderer.js';
import { layoutOf, sameLayout, frameFits, nodeAtWorld, nodePosition, nodeIndex } from './renderer/geometry.js';
import { PlaneCamera, OrbitCamera } from './renderer/camera.js';
import { drawOverlay, channelPlace } from './overlay.js';
import { look, fitting, paper } from './look.js';
import { begin, printSize, withResolution } from './press.js';

/** Why there is no picture: null, 'webgl' (no WebGL2) or 'lost' (the graphics card took it away). */
export const trouble = signal(null);
/** What the colours on view mean: `{type: 'bar' | 'wheel' | 'ball' | 'species', key, colours, range, whole}`. */
export const scale = signal(null);
/** The same for what lies below: `{type: 'bar' | 'lines' | 'arrows', key, colours, range, every}`, or null. */
export const scaleBelow = signal(null);
/** How a 3D lattice is turned: right, up and towards the eye, in its own axes; null in the plane. */
export const turned = signal(null);
/** The colour behind the lattice on the dark field; css/view.css has the same (--field). */
/** The node under the pointer (flat index), or null. */
export const hovered = signal(null);
/** Whether single channels are large enough to be told apart. */
export const near = signal(false);
/** Whether the view shows the whole lattice, as after "Fit". */
export const fitted = signal(true);

let renderer = null, overlay = null, layout = null, override = null, waiting = null;
let plane = new PlaneCamera(), orbit = new OrbitCamera();
const camera = () => (layout?.d === 3 ? orbit : plane);
let request = 0, lastTick = 0, overlayStale = true, scaleText = '';
let glide = null, interval = 100, lastArrival = 0;
const time = { row0: 0, following: true, height: 8, count: 0 };       // the kymograph: first row on view, pixels per row, rows up to the frame on view
const TOOLS = 50;                                            // px at the left edge that the tool bar covers
const marks = new Map(), taps = new Set(), still = matchMedia('(prefers-reduced-motion: reduce)');
let shownFrame = null;
let late = 0, sluggish = false;                              // a computer without a fast graphics card: no gliding

export const stage = {
  element: null, canvas: null,
  /** The frame on view. */
  shown: signal(null),
  /** null (pan and zoom), or `{name, cursor, down(node, event), move(node, event), up(event), hover(node, event)}`; `fine`: hears of every move, not only of a new node. */
  tool: signal(null),

  /** The node at a point of the window, or null. */
  nodeAt(clientX, clientY) {
    if (!layout || !this.canvas) return null;
    const box = this.canvas.getBoundingClientRect(), x = clientX - box.left, y = clientY - box.top;
    if (x < 0 || y < 0 || x > box.width || y > box.height) return null;
    if (layout.d === 3) return pick(x, y);
    const [wx, wy] = plane.toWorld(x, y);
    return layout.d === 1 ? (Math.round(wx) >= 0 && Math.round(wx) < layout.lx ? Math.round(wx) : null) : nodeAtWorld(layout, wx, wy);
  },
  /** The channel of `node` that is nearest to a point of the window. */
  channelAt(clientX, clientY, node) {
    const box = this.canvas.getBoundingClientRect(), x = clientX - box.left, y = clientY - box.top; let best = null, least = Infinity;
    for (let k = 0; k < layout.K; k += 1) { const [px, py] = channelPlace(layout, camera(), node, k), distance = Math.hypot(px - x, py - y); if (distance < least) { least = distance; best = k; } }
    return best;
  },
  /** The node in the middle of a flat view; null outside the lattice, and in 3D. */
  middle() { return layout?.d === 2 ? nodeAtWorld(layout, ...plane.toWorld(plane.width / 2, plane.height / 2)) : null; },
  /** Centre and size of a node in CSS pixels, from the upper left corner of `element`. */
  nodeCenter(index) {
    if (!layout || index === null || index < 0 || index >= layout.N) return null;
    const [x, y, z] = nodePosition(layout, index);
    if (layout.d === 3) { if (!orbit.m) return null; const [px, py, w] = orbit.toScreen(x, y, z); return { x: px, y: py, size: orbit.pixelsPerUnit / w }; }
    const [px, py] = plane.toScreen(x, y);
    return { x: px, y: layout.d === 1 ? LANES / 2 : py, size: plane.scale };
  },
  /** Show this frame in place of the running model; null: the running model again. With `frame.glide` true the
   *  cells glide in from the nodes they came from, as after a step. */
  show(frame) {
    override = frame;
    const next = frame ?? liveFrame.value;
    if (next && renderer && frameFits(layout, next)) display(next, false, !!frame?.glide || follows(shownFrame, next));
  },
  /** Outline nodes (flat indices); null: none. `key`: outlines with different keys stay side by side. */
  highlight(nodes, colour = null, { key = 'default', width = 1.75, channel = null } = {}) {
    if (nodes?.length) marks.set(key, { nodes: Array.from(nodes), colour, width, channel }); else marks.delete(key);
    overlayStale = true; refresh();
  },
  /** A picture of the view: `{scale: 2, legend: true, title: '', background, type}`, or for print `{width: 85, dpi: 300}`
   *  with the width in millimetres -> Promise<Blob>. */
  async toBlob({ scale: factor = 2, width = null, dpi = 300, type = 'image/png', quality = 0.95, ...options } = {}) {
    if (!renderer || !shownFrame) throw new Error('there is nothing to draw yet');
    const size = width ? printSize({ width, dpi }) : { width: Math.round((region().width + 28) * factor), factor }, job = this.begin({ ...options, ...size, sharp: true });
    try {
      const canvas = job.draw(shownFrame), blob = await new Promise((resolve, reject) => { canvas.toBlob((made) => (made ? resolve(made) : reject(new Error('the picture is too large for this browser'))), type, quality); });
      return width && type === 'image/png' ? await withResolution(blob, dpi) : blob;
    } finally { job.end(); }
  },
  /** Many pictures of one size (press.js): `{width, height, factor, legend, title, background}` -> job with `draw`, `measure`, `end`. */
  begin(options = {}) {
    if (!renderer || !shownFrame) throw new Error('there is nothing to draw yet');
    time.count ||= renderer.history?.count ?? 0;
    return begin({ renderer, layout, plane: Object.assign(new PlaneCamera(), plane), orbit: Object.assign(new OrbitCamera(), orbit), time: { ...time }, look: renderer.look, axes: view.value.axes !== false, rowsUpTo }, options);
  },
  /** The view as a video stream, with its axes and scale bar. */
  stream(fps = 30) {
    const canvas = document.createElement('canvas'), ctx = canvas.getContext('2d', { alpha: false });
    canvas.width = this.canvas.width & ~1; canvas.height = this.canvas.height & ~1;      // video codecs want even sizes
    const copy = () => { ctx.drawImage(this.canvas, 0, 0, canvas.width, canvas.height); ctx.drawImage(overlay, 0, 0, canvas.width, canvas.height); };
    const media = canvas.captureStream(fps), tap = () => { if (media.getTracks().every((track) => track.readyState === 'ended')) taps.delete(tap); else copy(); };
    taps.add(tap); draw(0);
    return media;
  },
  /** Show the whole lattice. */
  fit() { if (!layout) return; if (layout.d === 3) orbit.fit(); else plane.fit(); time.following = true; fitted.value = true; refresh(); },
  zoom(factor) { zoomAt(factor, plane.width / 2, plane.height / 2); },
  /** Bring a node to the middle, with about `across` nodes on view; `bottom`: height at the lower edge that a panel covers. */
  focus(node, { across = 9, bottom = 0 } = {}) {
    if (!layout) return; if (layout.d === 3) { covered = bottom && bottom + 34; makeRoom(); refresh(); return; }
    const [x, y] = nodePosition(layout, node), [low, high] = plane.limits(), wide = plane.width - TOOLS;
    const scale = Math.max(low, Math.min(high, layout.d === 1 ? wide / (2 * across) : Math.min(wide, plane.height - bottom) / across));
    plane.goal = { scale, x: x - TOOLS / 2 / scale, y: layout.d === 1 ? plane.y : y - bottom / 2 / scale, anchor: null }; plane.fitted = false; overlayStale = true; refresh();
  },
  /** Where the view is, to return to it later with `place`. */
  whereabouts() { return { layout, fitted: camera().fitted, x: plane.goal?.x ?? plane.x, y: plane.goal?.y ?? plane.y, scale: plane.goal?.scale ?? plane.scale, turned: [orbit.yaw, orbit.pitch, orbit.zoomed, ...orbit.shift] }; },
  place(at) {
    covered = 0; makeRoom(); if (!at || at.layout !== layout || layout.d === 3) { refresh(); return; }
    if (at.fitted) this.fit(); else { plane.goal = { x: at.x, y: at.y, scale: at.scale, anchor: null }; plane.fitted = false; refresh(); }
  },
  /** null, or a function that is told the node of a click (without a tool in hand). */
  clicked: signal(null),
  /** Draw soon (at most once per screen refresh). */
  refresh() { overlayStale = true; refresh(); },
};

// ------------------------------------------------------------ frames and models

/** Height at the lower edge of a 3D view that a panel covers. */
let covered = 0;
const makeRoom = () => { orbit.goalInset = Math.min(orbit.height * 0.6, Math.max(look.peek()?.cut ? 60 : 0, covered)); };
const follows = (before, after) => !!before && before.run === after.run && after.step === before.step + 1;

function display(frame, live, steps) {
  const ok = renderer.setFrame(frame, live); if (!ok) return;
  const now = performance.now();
  if (steps && !sluggish && !still.matches && view.value.glide !== false && fitting.value?.mode === 'cells') {
    const wait = live ? interval : 1000;
    glide = wait < 30 ? null : { start: now, length: typeof frame.glide === 'number' ? frame.glide : wait > 500 ? 420 : wait, eased: Math.max(0, Math.min(1, (wait - 120) / 240)) };
  } else glide = null;
  shownFrame = frame; stage.shown.value = frame;
  if (layout.d !== 2 || plane.scale > 62) overlayStale = true;
  refresh();
}

/** A frame of the running model. Its `info` may still be under way when a model is replaced. */
function accept(frame) {
  if (!renderer) return;
  if (!frame?.counts || !layout || frame.run !== layout.run || !frameFits(layout, frame)) { waiting = frame ?? null; return; }
  waiting = null;
  const now = performance.now(), passed = now - lastArrival; lastArrival = now;
  interval = passed > 900 ? passed : interval > 900 ? passed : interval + (passed - interval) * 0.3;
  if (override) { if (renderer.history) renderer.history.push(frame); return; }
  display(frame, true, follows(shownFrame, frame));
}

function adopt(model) {
  const next = model ? layoutOf(model) : null; if (!next || !renderer) return;
  if (layout && layout.run === next.run && sameLayout(layout, next)) return;
  const same = sameLayout(layout, next);
  layout = next; override = null; glide = null; late = 0; sluggish = false; shownFrame = null; time.row0 = 0; time.following = true;
  renderer.setLayout(layout); hovered.value = null; marks.clear();
  if (!same) { orbit = Object.assign(new OrbitCamera(), { width: plane.width, height: plane.height }); }
  orbit.setBox(layout.bounds); plane.bounds = layout.d === 1 ? { ...layout.bounds, y0: 0, y1: 1e-6 } : layout.bounds;
  measurePadding(); if (!same) plane.fitted = true;
  if (plane.fitted) plane.fit(false);
  const candidate = waiting ?? liveFrame.value; if (candidate) accept(candidate);
  overlayStale = true; refresh();
}
function measurePadding() {
  const axes = view.value.axes !== false, tools = 52;       // the tool bar, 46 px wide, at the left edge
  plane.pad = layout?.d === 1 ? { left: tools + 52, right: 18, top: 0, bottom: 0 } : { left: tools + (axes ? 28 : 4), right: 14, top: 6, bottom: 24 };
}

// ------------------------------------------------------------ drawing

function refresh() { if (!request && renderer) request = requestAnimationFrame(tick); }

function tick(now) {
  request = 0;
  const passed = now - lastTick, dt = Math.min(64, passed || 16); lastTick = now;
  if (glide && passed < 1000) { late = passed > 70 ? late + 1 : Math.max(0, late - 2); if (late > 12) { sluggish = true; glide = null; } }
  if (!layout) { renderer.clear(); return; }
  let moving = camera().advance(dt, layout.d === 3 && !!view.value.rotate && !still.matches);
  if (moving) overlayStale = true;
  let left = 0;
  if (glide) {
    const t = Math.min(1, Math.max(0, (performance.now() - glide.start) / glide.length)), smooth = t * t * (3 - 2 * t);
    left = 1 - (t + (smooth - t) * glide.eased); if (t >= 1) { glide = null; if (plane.scale > 62) overlayStale = true; } else moving = true;
  }
  if (layout.d === 1 && scroll(dt)) { moving = true; overlayStale = true; }
  draw(left);
  if (moving) refresh();
}
const renderOptions = (left) => ({ glide: left, kymograph: layout.d === 1 ? { row0: time.row0, rowHeight: time.height, count: time.count } : null });
const overlayOptions = (list = [...marks.values()]) => ({ layout, camera: camera(), width: renderer.width, height: renderer.height, paper: paper.value, axes: view.value.axes !== false, marks: list, gutter: TOOLS,
  kymograph: layout.d === 1 ? { history: renderer.history, row0: time.row0, rowHeight: time.height, count: time.count } : null,
  crowds: numbered() ? renderer.crowds(plane.view()) : [] });
/** Whether the cells are large enough to carry the number of cells of a channel. */
const numbered = () => layout.d === 2 && plane.scale > 62 && !glide && fitting.value?.mode === 'cells';

function draw(left) {
  renderer.render(camera(), renderOptions(left));
  const shown = renderer.scale(), below = renderer.scaleBelow(), text = JSON.stringify([shown, below, look.value?.mode]);
  if (text !== scaleText) { scaleText = text; scale.value = shown; scaleBelow.value = below; }
  const axes = layout.d === 3 ? orbit.axes : null; if (String(axes) !== String(turned.value)) turned.value = axes;
  const close = layout.d === 1 || (layout.d === 2 ? plane.scale >= 22 : orbit.pixelsPerUnit / orbit.distance >= 40); if (near.value !== close) near.value = close;
  if (fitted.value !== (camera().fitted && time.following)) fitted.value = camera().fitted && time.following;
  if (overlayStale || layout.d === 3) {
    overlayStale = false;
    const ctx = overlay.getContext('2d'); ctx.setTransform(renderer.dpr, 0, 0, renderer.dpr, 0, 0);
    const list = [...marks.values()], node = hovered.value;
    if (node !== null && !stage.tool.value && (layout.d !== 2 || plane.scale > 4)) list.push({ nodes: [node], colour: paper.value ? 'rgba(20, 40, 52, .8)' : 'rgba(235, 246, 250, .75)', width: 1.25 });
    drawOverlay(ctx, overlayOptions(list));
  }
  for (const tap of taps) tap();
}

/** Rows of a kymograph up to a past frame, or all. */
export const rowsUpTo = (history, frame) => { const row = frame ? history.rowOf(frame.step) : -1; return row < 0 ? history.count : row + 1; };

/** Keeps the newest row of a kymograph at the bottom, gliding; true while it moves. */
function scroll(dt) {
  time.height = Math.max(1, Math.min(plane.scale, 24));
  const { history } = renderer, rows = (renderer.height - STRIP) / time.height; time.count = rowsUpTo(history, override);
  const end = Math.max(history.first, time.count - rows);
  if (!time.following) { time.row0 = Math.max(history.first, Math.min(end, time.row0)); if (time.row0 >= end - 0.01) time.following = true; return false; }
  const way = end - time.row0; if (Math.abs(way) < 0.02 || Math.abs(way) > rows) { time.row0 = end; return false; }
  time.row0 += way * (1 - Math.exp(-dt / 70)); return true;
}

/** The part of the view that a picture shows: the lattice with its axes, as far as it is on view. */
function region() {
  const { width, height } = renderer;
  if (layout.d === 3) {
    const { x0, x1, y0, y1, z0, z1 } = layout.bounds, points = [0, 1, 2, 3, 4, 5, 6, 7].map((i) => orbit.toScreen(i & 1 ? x1 : x0, i & 2 ? y1 : y0, i & 4 ? z1 : z0)), m = 34;
    const xs = points.map((p) => p[0]), ys = points.map((p) => p[1]);
    return clip(Math.min(...xs) - m, Math.min(...ys) - m, Math.max(...xs) + m, Math.max(...ys) + m, width, height);
  }
  const { x0, x1, y0, y1 } = layout.bounds, [left, top] = plane.toScreen(x0, y1), [right, bottom] = plane.toScreen(x1, y0), axes = view.value.axes !== false;
  if (layout.d === 1) { const rows = STRIP + (time.count - time.row0) * time.height + 8; return clip(left - 54, 0, right + 14, Math.max(STRIP + 40, rows), width, height); }
  return clip(left - (axes ? 34 : 10), top - 10, right + 12, bottom + (axes ? 32 : 10), width, height);
}
const clip = (x0, y0, x1, y1, width, height) => { const x = Math.max(0, x0), y = Math.max(0, y0); return { x, y, width: Math.min(width, x1) - x, height: Math.min(height, y1) - y }; };

// ------------------------------------------------------------ pointing

/** The node of a 3D lattice under a point: on the cut if there is one, otherwise the nearest one with cells. */
function pick(x, y) {
  const shown = shownFrame, cut = fitting.value?.cut; if (!shown || !orbit.m) return null;
  const { lx, ly, lz, S, K } = layout, slots = S * K, unit = orbit.pixelsPerUnit, axis = 'xyz'.indexOf(cut?.axis), side = cut && orbit.back[axis] < 0 ? -1 : 1;
  let best = null, depth = Infinity;
  const field = fitting.value?.mode === 'field';
  for (let i = 0; i < lx; i += 1) for (let j = 0; j < ly; j += 1) for (let k = 0; k < lz; k += 1) {
    const along = cut ? [i, j, k][axis] : 0; if (cut && (along - cut.at) * side > 0) continue;
    const m = orbit.m, w = m[3] * i + m[7] * j + m[11] * k + m[15]; if (w >= depth) continue;
    const px = ((m[0] * i + m[4] * j + m[8] * k + m[12]) / w * 0.5 + 0.5) * orbit.width - x, py = (0.5 - (m[1] * i + m[5] * j + m[9] * k + m[13]) / w * 0.5) * orbit.height - y, r = (0.42 * unit) / w;
    if (px * px + py * py > r * r) continue;
    const node = nodeIndex(layout, i, j, k);
    if (!(cut && along === cut.at) && !field) { let n = 0; for (let slot = node * slots; slot < (node + 1) * slots; slot += 1) n += shown.counts[slot]; if (!n) continue; }
    best = node; depth = w;
  }
  return best;
}

function zoomAt(factor, x, y) {
  if (!layout) return;
  if (layout.d === 3) orbit.zoom(factor); else {
    if (layout.d === 1 && !time.following && y > STRIP) { const row = time.row0 + (y - STRIP) / time.height; const next = Math.max(1, Math.min(24, time.height * factor)); time.row0 = row - (y - STRIP) / next; }
    plane.zoom(factor, x, y);
  }
  overlayStale = true; refresh();
}

/** Pointer, wheel and keys on the canvas; returns a function that lets go. */
function listen(element) {
  const pointers = new Map(); let drag = null, pinch = null;
  const at = (event) => { const box = stage.canvas.getBoundingClientRect(); return [event.clientX - box.left, event.clientY - box.top]; };
  const onLattice = (event) => event.target === stage.canvas;       // not a tool or panel that lies over it
  const hover = (event) => { const node = event && !drag && onLattice(event) && event.pointerType !== 'touch' ? stage.nodeAt(event.clientX, event.clientY) : null; const tool = stage.tool.value, fresh = node !== hovered.value; if (fresh) { hovered.value = node; overlayStale = true; refresh(); } if (fresh || (tool?.fine && event)) tool?.hover?.(node, event); };
  const on = {
    pointerdown(event) {
      if (!onLattice(event)) return;
      const [x, y] = at(event); pointers.set(event.pointerId, [x, y]); stage.canvas.setPointerCapture(event.pointerId); stage.canvas.focus({ preventScroll: true });
      if (pointers.size === 2) { if (drag?.tool) stage.tool.value?.up?.(event); drag = null; const [a, b] = [...pointers.values()]; pinch = Math.hypot(a[0] - b[0], a[1] - b[1]); return; }
      const tool = stage.tool.value;
      drag = { x, y, tool: tool?.down && event.button === 0 ? tool : null, turn: layout?.d === 3 && event.button === 0 && !event.shiftKey, moved: 0, v: [0, 0], t: event.timeStamp };
      if (drag.tool) drag.tool.down(stage.nodeAt(event.clientX, event.clientY), event); else element.classList.add('dragging');
    },
    pointermove(event) {
      if (!pointers.has(event.pointerId)) { hover(event); return; }
      const [x, y] = at(event); pointers.set(event.pointerId, [x, y]);
      if (pointers.size === 2 && pinch) { const [a, b] = [...pointers.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]); zoomAt(d / pinch, (a[0] + b[0]) / 2, (a[1] + b[1]) / 2); pinch = d; return; }
      if (!drag) return;
      if (drag.tool) { const node = stage.nodeAt(event.clientX, event.clientY); hovered.value = node; drag.tool.move?.(node, event); return; }
      const dx = x - drag.x, dy = y - drag.y, dt = Math.max(1, event.timeStamp - drag.t); Object.assign(drag, { x, y, t: event.timeStamp, moved: drag.moved + Math.abs(dx) + Math.abs(dy), v: [dx / dt, dy / dt] });
      if (!layout) return;
      if (layout.d === 3) { orbit.spin = [0, 0]; if (drag.turn) orbit.rotate(dx, dy); else orbit.pan(dx, dy); } else if (layout.d === 1) {
        const y0 = plane.y; plane.pan(dx, 0); plane.y = y0; if (dy) { time.following = false; time.row0 -= dy / time.height; }
      } else plane.pan(dx, dy);
      if (hovered.value !== null) { hovered.value = null; } overlayStale = true; refresh();
    },
    pointerup(event) {
      if (!pointers.delete(event.pointerId)) return;
      if (drag?.tool) drag.tool.up?.(event); else if (drag?.turn && event.timeStamp - drag.t < 40 && Math.hypot(...drag.v) > 0.25) { orbit.fling(...drag.v); refresh(); }
      if (drag && !drag.tool && drag.moved < 4 && event.type === 'pointerup' && event.button === 0) { const node = stage.nodeAt(event.clientX, event.clientY); if (node !== null) stage.clicked.value?.(node); }
      pinch = null; drag = null; element.classList.remove('dragging'); hover(event);
    },
    pointerleave() { if (!drag) hover(null); },
    wheel(event) {
      if (!onLattice(event)) return;
      event.preventDefault(); const [x, y] = at(event), delta = event.deltaY * (event.deltaMode === 1 ? 18 : event.deltaMode === 2 ? 300 : 1);
      if (layout?.d === 1 && event.shiftKey) { time.following = false; time.row0 += (event.deltaY || event.deltaX) / time.height; overlayStale = true; refresh(); return; }
      zoomAt(Math.exp(-Math.max(-240, Math.min(240, delta)) * (event.ctrlKey ? 0.01 : 0.0022)), x, y);
    },
    dblclick(event) { if (!stage.tool.value && onLattice(event)) stage.fit(); },
    keydown(event) {
      if (event.target !== stage.canvas || event.ctrlKey || event.metaKey || event.altKey || !layout) return;
      const pan = { ArrowLeft: [60, 0], ArrowRight: [-60, 0], ArrowUp: [0, 60], ArrowDown: [0, -60] }[event.key];
      if (pan) { if (layout.d === 3) orbit.rotate(pan[0] / 3, pan[1] / 3); else if (layout.d === 1) { plane.pan(pan[0], 0); if (pan[1]) { time.following = false; time.row0 -= pan[1] / time.height; } } else plane.pan(...pan); overlayStale = true; refresh(); } else if (event.key === '+' || event.key === '=') stage.zoom(1.4);
      else if (event.key === '-') stage.zoom(1 / 1.4); else if (event.key === '0') stage.fit(); else return;
      event.preventDefault(); event.stopPropagation();
    },
  };
  on.pointercancel = on.pointerup;
  for (const [type, handler] of Object.entries(on)) element.addEventListener(type, handler, type === 'wheel' ? { passive: false } : undefined);
  return () => { for (const [type, handler] of Object.entries(on)) element.removeEventListener(type, handler); };
}

// ------------------------------------------------------------ mounting

/** Bring the stage to life in `element`, which holds the two canvases; returns a function that ends it. */
export function mountStage(element, canvas, layer) {
  try { renderer = new Renderer(canvas); } catch (error) { console.warn(error); trouble.value = 'webgl'; if (!/no WebGL2/.test(error.message)) throw error; return () => {}; }
  overlay = layer; Object.assign(stage, { element, canvas }); trouble.value = null; layout = null;
  const size = () => {
    const width = element.clientWidth, height = element.clientHeight, dpr = Math.min(3, devicePixelRatio || 1); if (!width || !height) return;
    if (width === renderer.width && height === renderer.height && dpr === renderer.dpr) return;
    renderer.resize(width, height, dpr); overlay.width = canvas.width; overlay.height = canvas.height;
    measurePadding(); plane.resize(width, height); orbit.resize(width, height); overlayStale = true;
    if (layout && request) { cancelAnimationFrame(request); request = 0; } if (layout) { if (layout.d === 1) scroll(1e4); draw(0); } else renderer.clear();
  };
  const observer = new ResizeObserver(size); observer.observe(element); size();
  // a window that moves to a sharper screen keeps its size, so the observer stays silent
  let sharpness = null;
  const onScreen = () => { sharpness?.removeEventListener('change', onScreen); sharpness = matchMedia(`(resolution: ${devicePixelRatio || 1}dppx)`); sharpness.addEventListener('change', onScreen); size(); };
  onScreen();
  const lost = (event) => { event.preventDefault(); trouble.value = 'lost'; cancelAnimationFrame(request); request = 0; };
  const restored = () => { renderer.setup(); trouble.value = null; overlayStale = true; refresh(); };
  canvas.addEventListener('webglcontextlost', lost); canvas.addEventListener('webglcontextrestored', restored);
  document.fonts?.ready.then(() => stage.refresh());       // the labels, once their font is there
  const ends = [
    listen(element),
    onEveryFrame((frame) => accept(frame)),
    effect(() => { const model = info.value; untracked(() => adopt(model)); }),
    effect(() => {
      const next = look.value; void view.value; if (!next) return;
      untracked(() => {
        renderer.setLook(next);
        measurePadding(); makeRoom(); if (plane.fitted) plane.fit(false); overlayStale = true; refresh();
      });
    }),
    effect(() => {                                  // fields and traits that only the view knows it needs
      const now = fitting.value; if (!now) return;
      const all = now.d === 1, model = info.value;     // a kymograph also keeps the fields that are not on view
      const what = all ? { fields: model.fields.map((f) => f.name), traits: [...model.traits] } : { fields: now.field && (now.mode === 'field' || ['field', 'contours'].includes(now.overlay)) ? [now.field] : [], traits: now.trait && (now.mode === 'trait' || (now.mode === 'cells' && now.colouring === 'trait')) ? [now.trait] : [] };
      untracked(() => { if (JSON.stringify(what) !== asked) { asked = JSON.stringify(what); want('stage', what); } });
    }),
    effect(() => { const { cursor } = stage.tool.value ?? {}; element.style.cursor = cursor ?? ''; element.classList.toggle('with-tool', !!stage.tool.value); }),
  ];
  const wake = () => { if (!document.hidden) { overlayStale = true; refresh(); } };
  document.addEventListener('visibilitychange', wake);
  return () => { for (const end of ends) end(); observer.disconnect(); sharpness?.removeEventListener('change', onScreen); cancelAnimationFrame(request); request = 0; document.removeEventListener('visibilitychange', wake); canvas.removeEventListener('webglcontextlost', lost); canvas.removeEventListener('webglcontextrestored', restored); Object.assign(stage, { element: null, canvas: null }); renderer = null; };
}
let asked = '';

/** Fix the range of a colour scale, or (`null`) let it follow the values again. */
export function setRange(key, range) {
  const ranges = { ...view.value.ranges }; if (range) ranges[key] = range; else delete ranges[key];
  setView({ ranges });
}
/** For tests: the renderer and the cameras. */
export const inside = () => ({ renderer, layout, plane, orbit, time });
