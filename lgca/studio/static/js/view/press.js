// Pictures and films of the view, drawn on a canvas of their own by a second renderer, so that the stage goes on
// undisturbed (docs/development/studio.md, "Pictures and videos"). Sizes in here are "points": the pixels of the
// layout, of which `factor` pixels of the picture make one, so that text and lines keep their proportions.
import { Renderer, STRIP } from './renderer/renderer.js';
import { PlaneCamera, OrbitCamera } from './renderer/camera.js';
import { drawOverlay } from './overlay.js';
import { legendRows, drawLegend } from './picture.js';
import { toHex } from './colormaps.js';

const FONT = '"Instrument Sans", system-ui, sans-serif', PAD = 14, HEAD = 30, MOST = 8192;
const MM = 25.4, POINTS = 11.5;           // the text of the axes and the legend has this many layout pixels

/** Pixels, and pixels per layout pixel, of a picture for print whose text has `points` (1/72 inch) on paper. */
export function printSize({ width = 85, dpi = 300, points = 8 }) { return { width: Math.round((width / MM) * dpi), factor: ((points / 72) * dpi) / POINTS }; }

const between = (value, low, high) => Math.max(low, Math.min(high, value));

/** The part of the plane to draw and the room around it, for a view that is `pinned` to what the stage shows. */
function planeFrame({ layout, plane, axes }) {
  const b = layout.bounds, v = plane.fitted ? b : plane.view(), whole = { x0: b.x0, x1: b.x1, y0: b.y0, y1: b.y1 };
  const part = { x0: Math.max(b.x0, v.x0), x1: Math.min(b.x1, v.x1), y0: Math.max(b.y0, v.y0), y1: Math.min(b.y1, v.y1) }, world = part.x1 - part.x0 > 0.2 && part.y1 - part.y0 > 0.2 ? part : whole;
  const near = (a, c) => Math.abs(a - c) < 1e-6;      // axes stand beside the lattice where its edge is on view, otherwise in it
  return { world, pad: { left: near(world.x0, b.x0) ? (axes ? 34 : 6) : 0, right: near(world.x1, b.x1) ? 10 : 0, top: near(world.y1, b.y1) ? 8 : 0, bottom: near(world.y0, b.y0) ? (axes ? 28 : 34) : 0 } };
}

/** Where the lattice goes in `width` layout pixels (and `height`, if it is given): `{height, camera, kymograph(frame)}`. */
function arrange({ layout, plane, orbit, time, history, axes, width, height, rowsUpTo }) {
  if (layout.d === 3) return arrangeBox({ layout, orbit, axes, width, height });
  const camera = new PlaneCamera();
  if (layout.d === 1) {
    const { x0, x1 } = layout.bounds, scale = plane.fitted ? (width - 58 - 12) / (x1 - x0) : plane.scale * (width / plane.width), row = between(scale, 1, 24);
    const seen = plane.fitted ? Math.min(time.count - history.first, (plane.height - STRIP) / time.height) : (plane.height - STRIP) / time.height;
    const tall = height ?? Math.round(STRIP + between(seen * row, 90, 1.4 * width) + 8);
    Object.assign(camera, { width, height: tall, scale, fitted: false, x: plane.fitted ? (x0 + x1) / 2 - 23 / scale : plane.x, y: 0 });
    const rows = (tall - STRIP - 8) / row;
    return { height: tall, camera, kymograph: (frame) => { const count = rowsUpTo(history, frame); return { history, count, rowHeight: row, row0: time.following || count < time.row0 ? Math.max(history.first, count - rows) : time.row0 }; } };
  }
  const { world, pad } = planeFrame({ layout, plane, axes }), w = world.x1 - world.x0, h = world.y1 - world.y0;
  let scale = (width - pad.left - pad.right) / w;
  const tall = height ?? Math.max(60, Math.ceil(h * scale + pad.top + pad.bottom)); scale = Math.min(scale, Math.max(0.05, (tall - pad.top - pad.bottom) / h));
  Object.assign(camera, { width, height: tall, scale, fitted: false, x: (world.x0 + world.x1) / 2 + (pad.right - pad.left) / 2 / scale, y: (world.y0 + world.y1) / 2 + (pad.top - pad.bottom) / 2 / scale });
  return { height: tall, camera };
}

function arrangeBox({ layout, orbit, axes, width, height }) {
  const camera = Object.assign(new OrbitCamera(), { yaw: orbit.yaw, pitch: orbit.pitch, zoomed: orbit.zoomed, goalZoom: orbit.zoomed, fitted: false }), scratch = new Float32Array(16);
  camera.setBox(layout.bounds);
  const { x0, x1, y0, y1, z0, z1 } = layout.bounds, margin = axes ? 30 : 10;
  if (Math.abs(orbit.zoomed - 1) > 0.02) {              // zoomed in: the same part of the box as on the stage
    const tall = height ?? Math.round((width * (orbit.height - orbit.inset)) / orbit.width), ratio = Math.min(width, tall) / orbit.size;
    camera.resize(width, tall); camera.shift = orbit.shift.map((v) => v * ratio); return { height: tall, camera };
  }
  const box = () => { camera.matrix(scratch); const p = Array.from({ length: 8 }, (_, i) => camera.toScreen(i & 1 ? x1 : x0, i & 2 ? y1 : y0, i & 4 ? z1 : z0)), xs = p.map((q) => q[0]), ys = p.map((q) => q[1]); return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)]; };
  camera.resize(width, width); const [l, t, r, b] = box(), grow = (width - 2 * margin) / (r - l), tall = height ?? Math.ceil((b - t) * grow + 2 * margin);
  const zoom = Math.min(grow, (tall - 2 * margin) / (b - t)); camera.resize(width, tall); camera.zoomed = camera.goalZoom = (zoom * width) / Math.min(width, tall);
  const [l2, t2, r2, b2] = box(); camera.shift = [width / 2 - (l2 + r2) / 2, tall / 2 - (t2 + b2) / 2];
  return { height: tall, camera };
}

/**
 * Start a series of pictures of one size. `scene`: what the stage has - `{renderer, layout, plane, orbit, time, look, axes, rowsUpTo}`;
 * the rest as `stage.begin` in the notes. `sharp`: four samples per pixel also without a graphics card.
 */
export function begin(scene, { width = 960, height = null, factor = 1, legend = true, title = '', background = null, sharp = false, axes = scene.axes } = {}) {
  const { renderer: main, layout, plane, orbit, time } = scene, bright = background ? background === 'bright' : scene.look.paper;
  const limit = Math.min(1, MOST / width); factor *= limit; width = Math.round(width * limit); if (height) height = Math.round(height * limit);
  const lattice = document.createElement('canvas'), renderer = new Renderer(lattice, { sharp });
  const canvas = document.createElement('canvas'), ctx = canvas.getContext('2d', { alpha: false, willReadFrequently: !sharp });
  renderer.setLayout(layout); renderer.steady = true; renderer.block = main.block; renderer.side = main.side; renderer.setLook({ ...main.look, paper: bright });
  if (main.history) renderer.history = main.history;
  for (const [key, range] of main.ranges) renderer.ranges.set(key, Object.assign(Object.create(Object.getPrototypeOf(range)), range, { patience: Infinity }));   // the scales as on the stage
  const inner = width / factor - 2 * PAD, head = title ? HEAD : 0;
  let foot = 0, rows = [], place = null, ended = false;
  const parts = () => (legend ? [renderer.scale(), renderer.scaleBelow()].filter(Boolean) : []);
  const settle = (frame) => {        // sizes, once the first frame is known
    if (place) return;
    renderer.setFrame(frame, false); ctx.canvas.width = 8; rows = legendRows(ctx, parts(), inner, FONT); foot = rows.length ? rows.reduce((sum, row) => sum + row.height, 0) + 12 : 0;
    const room = height ? Math.max(60, height / factor - head - foot - 2 * PAD) : null;
    place = arrange({ ...scene, layout, plane, orbit, time, history: renderer.history, axes, width: inner, height: room });
    canvas.width = width; canvas.height = height ?? 2 * Math.round(((place.height + head + foot + 2 * PAD) * factor) / 2);
    renderer.resize(inner, place.height, factor);
  };
  const job = {
    canvas, renderer, factor,
    get width() { return canvas.width; }, get height() { return canvas.height; },
    /** Widen the colour ranges to this frame, so that they stay the same in all pictures. */
    measure(frame) { renderer.setFrame(frame, false); renderer.scale(); renderer.scaleBelow(); },
    draw(frame, { title: text = title, glide = 0 } = {}) {
      if (ended) throw new Error('these pictures were ended already');
      settle(frame); if (!renderer.setFrame(frame, false)) throw new Error('the model was replaced meanwhile');
      const kymograph = place.kymograph?.(frame) ?? null, { camera } = place, top = PAD + head;
      renderer.render(camera, { glide, kymograph });
      ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.globalAlpha = 1; ctx.fillStyle = toHex(renderer.stageColour); ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(lattice, Math.round(PAD * factor), Math.round(top * factor));
      ctx.setTransform(factor, 0, 0, factor, PAD * factor, top * factor); ctx.save();
      const count = layout.d === 2 && camera.scale > 62 && renderer.look.mode === 'cells' && !glide ? renderer.crowds(camera.view()) : [];
      drawOverlay(ctx, { layout, camera, width: inner, height: place.height, paper: bright, axes, kymograph, crowds: count, clear: false });
      ctx.restore(); ctx.setTransform(factor, 0, 0, factor, 0, 0);
      const strong = bright ? '#15202a' : '#e6edf1', weak = bright ? '#46545f' : '#a5b6c1';
      if (title) { ctx.fillStyle = strong; ctx.textAlign = 'left'; ctx.textBaseline = 'middle'; ctx.font = `600 15px ${FONT}`; ctx.fillText(shorten(ctx, text, inner - 4), PAD + 2, PAD + 10); }
      const now = parts(); let y = top + place.height + 12;
      rows.forEach((row, i) => { if (now[row.part ?? i]) drawLegend(ctx, now[row.part], row, { x: PAD + 4, y, width: Math.min(inner - 8, 280), paper: bright, strong, weak, font: FONT }); y += row.height; });
      return canvas;
    },
    end() { if (ended) return; ended = true; renderer.end(); lattice.width = lattice.height = 1; },
  };
  return job;
}

/** A title that fits: the end, with the step, stays. */
function shorten(ctx, text, room) {
  if (ctx.measureText(text).width <= room) return text;
  const at = text.lastIndexOf(', step '), tail = at > 0 ? text.slice(at) : ''; let head = at > 0 ? text.slice(0, at) : text;
  while (head.length > 3 && ctx.measureText(`${head}…${tail}`).width > room) head = head.slice(0, -1);
  return `${head.trimEnd()}…${tail}`;
}

// ------------------------------------------------------------ resolution of a PNG file

const table = Array.from({ length: 256 }, (_, n) => { let c = n; for (let k = 0; k < 8; k += 1) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; return c >>> 0; });
/** Writes the resolution into a PNG file, so that it has its size in millimetres when it is placed in a text. */
export async function withResolution(blob, dpi) {
  const bytes = new Uint8Array(await blob.arrayBuffer()), chunk = new Uint8Array(21), view = new DataView(chunk.buffer), perMetre = Math.round(dpi / 0.0254);
  view.setUint32(0, 9); chunk.set([0x70, 0x48, 0x59, 0x73], 4); view.setUint32(8, perMetre); view.setUint32(12, perMetre); chunk[16] = 1;
  let crc = 0xffffffff; for (let i = 4; i < 17; i += 1) crc = table[(crc ^ chunk[i]) & 255] ^ (crc >>> 8); view.setUint32(17, (crc ^ 0xffffffff) >>> 0);
  return new Blob([bytes.subarray(0, 33), chunk, bytes.subarray(33)], { type: 'image/png' });       // after the header (8 + 25 bytes)
}
