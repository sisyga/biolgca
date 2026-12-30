// Draws a frame with WebGL2. Knows nothing about the document, the page or the pointer: it is given the
// lattice (`setLayout`), the look (`setLook`), a frame (`setFrame`) and a camera.
import { Program, DataTexture } from './gl.js';
import * as SHADERS from './shaders.js';
import { movesInSpace, speciesColours as speciesColoursOf, extent, lightFromAbove, AutoRange } from './derive.js';
import { density, flux, speciesColours, occupied, within } from './packed.js';
import { frameFits, visibleNodes, nodePosition } from './geometry.js';
import { History1D } from './history1d.js';
import { stops, dimmed, lookupTable, onPaper, mix, sample, directionColour, COLORMAPS } from '../colormaps.js';

const { NOTHING } = SHADERS;
const GEOMETRIES = { lin: 0, square: 1, hex: 2, cubic: 3, moore: 3 };
const unit = (rgb) => rgb.map((v) => v / 255);
const smoothstep = (a, b, x) => { const t = Math.max(0, Math.min(1, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
const TEXTURE_WIDTH = 2048, QUADS = 2 ** 20;
/** Lattices with more channels than this list only the cells in view, or in space at most `CELLS` of them. */
const MANY = 4e6, CELLS = 12e6;
/** Height of the lanes with the present cells above a kymograph, and where the kymograph starts, CSS pixels. */
export const LANES = 92, STRIP = 112;
/** Room for an arrow in 3D, CSS pixels: where nodes are closer together, several share one. */
const ROOM = 10;
/** Contour lines divide the range of a field in this many steps. */
export const LEVELS = 10;
/** Where the colours of the arrows in the flow begin on their colormap. */
const FAINT = 0.3;
/** Cells that rest or are balanced, between arrows. */
const GREY = { dark: [122, 130, 137], paper: [160, 167, 172] };

let software = null;
function drawnBySoftware() {
  if (software !== null) return software;
  const gl = document.createElement('canvas').getContext('webgl2'); if (!gl) return false;       // once is enough: a page may hold few contexts
  const names = gl.getExtension('WEBGL_debug_renderer_info'), name = names ? gl.getParameter(names.UNMASKED_RENDERER_WEBGL) : '';
  gl.getExtension('WEBGL_lose_context')?.loseContext();
  software = /swiftshader|llvmpipe|softpipe|software|basic render/i.test(name); return software;
}

export class Renderer {
  /** `sharp`: every sample that the picture can have, whatever it costs. */
  constructor(canvas, { sharp = false } = {}) {
    this.canvas = canvas; this.software = !sharp && drawnBySoftware(); this.steady = false; this.block = 1;    // no graphics card: leave out what costs most
    const gl = canvas.getContext('webgl2', { alpha: false, antialias: !this.software, powerPreference: 'high-performance' });
    if (!gl) throw new Error('no WebGL2');
    this.gl = gl; this.width = 1; this.height = 1; this.dpr = 1;
    this.matrix = new Float32Array(16); this.boost = 1; this.layout = null; this.frame = null; this.look = null; this.ranges = new Map();
    this.setup();
  }

  /** Everything that lives on the graphics card; again after a lost context. */
  setup() {
    const { gl } = this;
    this.programs = new Map();
    this.textures = { values: new DataTexture(gl), under: new DataTexture(gl), field: new DataTexture(gl), flux: new DataTexture(gl), moves: new DataTexture(gl), vector: new DataTexture(gl), slots: new DataTexture(gl), history: new DataTexture(gl), list: new DataTexture(gl),
      lut: new DataTexture(gl, { filter: 'linear' }), fieldLut: new DataTexture(gl, { filter: 'linear' }), cyclic: new DataTexture(gl, { filter: 'linear', wrap: 'repeat' }) };
    this.textures.cyclic.fill('rgba', 256, 1, lookupTable(COLORMAPS.compass.table));
    this.plain = gl.createVertexArray();
    this.quads = gl.createVertexArray(); this.quadIndices = gl.createBuffer(); this.quadRoom = 0;      // two triangles per sprite
    gl.bindVertexArray(this.quads); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.quadIndices);
    this.box = gl.createVertexArray(); this.boxBuffer = gl.createBuffer();
    gl.bindVertexArray(this.box); gl.bindBuffer(gl.ARRAY_BUFFER, this.boxBuffer); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);
    this.stale();
    if (this.layout) this.uploadBox();
    if (this.look) { const look = this.look; this.look = null; this.setLook(look); }
  }
  /** A program, compiled when it is first needed; `defines` make variants of it. */
  program(name, defines) {
    const key = defines ? name + JSON.stringify(defines) : name;
    if (!this.programs.has(key)) this.programs.set(key, new Program(this.gl, SHADERS[name], name, defines));
    return this.programs.get(key);
  }
  /** Two triangles for each of `count` sprites of `program`, a million at a time: the list of their corners stays small. */
  drawQuads(program, count) {
    const { gl } = this, some = Math.min(count, QUADS); if (!count) return;
    gl.bindVertexArray(this.quads);
    if (some > this.quadRoom) {
      this.quadRoom = Math.min(QUADS, Math.max(1024, Math.ceil(1.5 * some))); const indices = new Uint32Array(6 * this.quadRoom);
      for (let i = 0, at = 0, v = 0; i < this.quadRoom; i += 1, v += 4) { indices[at++] = v; indices[at++] = v + 1; indices[at++] = v + 2; indices[at++] = v + 2; indices[at++] = v + 1; indices[at++] = v + 3; }
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);
    }
    for (let from = 0; from < count; from += QUADS) { program.set({ u_from: from }); gl.drawElements(gl.TRIANGLES, 6 * Math.min(QUADS, count - from), gl.UNSIGNED_INT, 0); }
    gl.bindVertexArray(this.plain);
  }
  /** Give the memory of the graphics card back; the renderer is of no use afterwards. */
  end() { this.gl.getExtension('WEBGL_lose_context')?.loseContext(); }
  /** Forget what was computed for the frame on view. */
  stale() { this.done = {}; this.historyShown = null; }

  resize(width, height, dpr) {
    this.width = width; this.height = height; this.dpr = dpr;
    const w = Math.max(1, Math.round(width * dpr)), h = Math.max(1, Math.round(height * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; }
  }

  setLayout(layout) {
    this.layout = layout; this.frame = null; this.ranges.clear(); this.stale();
    this.rows = Math.ceil(layout.N / TEXTURE_WIDTH); this.room = this.rows * TEXTURE_WIDTH;
    this.scalar = new Float32Array(this.room); this.scalar2 = new Float32Array(this.room);
    this.arrows = null; this.part = null; this.block = 1; this.moves = undefined; this.lights = null; this.vector = null; this.bytes = null; this.pairs = null;
    this.history = layout.d === 1 ? new History1D(layout) : null;
    this.uploadBox();
    if (this.look) this.uploadSlots();
  }
  uploadBox() {
    const { gl } = this, { x0, x1, y0, y1, z0, z1 } = this.layout.bounds;
    const p = (i) => [i & 1 ? x1 : x0, i & 2 ? y1 : y0, i & 4 ? z1 : z0], points = [];
    for (let i = 0; i < 8; i += 1) for (const bit of [1, 2, 4]) if (!(i & bit)) points.push(...p(i), ...p(i | bit));
    gl.bindBuffer(gl.ARRAY_BUFFER, this.boxBuffer); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(points), gl.STATIC_DRAW);
  }

  /**
   * How it looks: `{mode, species, field, trait, overlay, colouring, colormap, fieldmap, paper, smooth, channels,
   * cut: {axis, at} or null, ranges: {key: [low, high]}, palette: [[r, g, b]], stage: [r, g, b]}`.
   */
  setLook(look) {
    const old = this.look; this.look = look;
    this.tint = this.layout && ['density', 'flow'].includes(look.mode) && (look.species !== null || this.layout.S === 1) ? look.palette[look.species ?? 0] : [150, 178, 196];
    this.colours = stops(look.colormap, { tint: this.tint, paper: look.paper });
    if (look.mode === 'flow' || (look.mode === 'flux' && look.d === 3)) this.colours = Array.from({ length: 17 }, (_, i) => sample(this.colours, FAINT + (1 - FAINT) * (i / 16)));     // thin arrows need a colour that stands out from the ground
    this.stageColour = look.paper ? [255, 255, 255] : look.stage; this.ground = look.paper ? [255, 255, 255] : mix(look.stage, [126, 170, 190], 0.055);
    this.fieldColours = dimmed(stops(look.fieldmap, { paper: look.paper }), this.ground, look.paper);
    this.textures.lut.fill('rgba', 256, 1, lookupTable(this.colours)); this.textures.fieldLut.fill('rgba', 256, 1, lookupTable(this.fieldColours));
    this.palette = look.paper ? look.palette.map(onPaper) : look.palette;
    if (this.layout) this.uploadSlots();
    if (!old || ['mode', 'species', 'field', 'trait', 'overlay', 'colouring', 'paper'].some((key) => old[key] !== look[key]) || String(old.palette) !== String(look.palette) || JSON.stringify(old.ranges) !== JSON.stringify(look.ranges)) this.stale();
  }
  uploadSlots() {
    const { S, K, V, c, slots } = this.layout, n = S * K, data = new Float32Array(4 * n * 4), rest = this.look.paper ? [110, 120, 128] : [222, 231, 236];
    for (let i = 0; i < n; i += 1) {
      const k = i % K, s = Math.floor(i / K);
      const colour = this.look.colouring === 'direction' && this.layout.d < 3 ? (k < V ? channelColour(c[k], this.look.paper) : rest) : this.palette[s] ?? [150, 160, 170];
      data.set([...unit(colour), 1], 4 * (n + i));
      if (i < K && k < V) data.set([...c[k], 0], 4 * (2 * n + i));
    }
    data.set(slots.offsets, 0); data.set(slots.rings, 4 * 3 * n);
    this.textures.slots.fill('rgbaf', n, 4, data);
  }

  /** `live`: a new state of the running model, which the history of a 1D lattice keeps. */
  setFrame(frame, live = true) {
    if (!frameFits(this.layout, frame)) return false;
    this.frame = frame; const shown = this.historyShown; this.done = {};
    if (this.history) { if (live) this.history.push(frame); this.historyShown = shown; }
    return true;
  }
  resetRanges() { for (const range of this.ranges.values()) range.clear(); this.done = {}; }

  // ------------------------------------------------------------ numbers per node

  /** Compute something once per frame. */
  once(key, compute) { if (!(key in this.done)) this.done[key] = compute(); return this.done[key]; }
  /** The range of a colour scale: fixed by the user, or following the values. */
  range(key, low, high, options) {
    const fixed = this.look.ranges?.[key]; if (fixed) return fixed;
    if (!this.ranges.has(key)) this.ranges.set(key, new AutoRange(this.steady || this.layout.d === 1 ? { ...options, patience: Infinity } : options));
    const range = this.ranges.get(key); range.update(low, high); return [range.low, range.high];
  }
  /** Copy numbers to a texture; NaN becomes NOTHING, vectors their length. */
  upload(texture, { data, shape }, scratch) {
    const { N } = this.layout, width = data.length / N;
    if (width === 1) for (let i = 0; i < N; i += 1) { const v = data[i]; scratch[i] = v === v ? v : NOTHING; } // eslint-disable-line no-self-compare
    else for (let i = 0, at = 0; i < N; i += 1) { let sum = 0; for (let k = 0; k < width; k += 1, at += 1) sum += data[at] * data[at]; scratch[i] = Math.sqrt(sum); }
    texture.fill('r', TEXTURE_WIDTH, this.rows, scratch);
    return width === 1 || shape.length === this.layout.dims.length ? null : extent(scratch, N);
  }
  scalarOf(kind, name, texture, scratch) {
    const source = (kind === 'field' ? this.frame.fields : this.frame.traits)?.[name];
    if (!source || source.data.length % this.layout.N) return null;
    const lengths = this.upload(texture, source, scratch), [low, high] = lengths ?? (Number.isFinite(source.min) ? [source.min, source.max] : extent(source.data));
    const even = !!lengths && high - low < 0.01 * high;       // directions only: the colour would say nothing
    return { kind: even && this.layout.d === 2 ? 0 : 1, even, range: this.range(`${kind}:${name}`, low, high) };
  }
  /** Values and scale of the nodes for a mode, in the texture `values`. */
  values(mode = this.look.mode) {
    return this.once(`values:${mode}`, () => {
      const { frame, layout, look, textures } = this;
      if (mode === 'density' || mode === 'flow') {
        const max = density(frame, layout, look.species, this.scalar);
        textures.values.fill('r', TEXTURE_WIDTH, this.rows, this.scalar);
        return { kind: mode === 'flow' ? 0 : 1, range: this.range(look.species === null ? 'density' : `density:${look.species}`, 0, max, { whole: true }) };
      }
      if (mode === 'flux') {
        this.vector ??= new Float32Array(2 * this.room);
        const max = flux(frame, layout, look.species, this.vector);
        textures.values.fill('rg', TEXTURE_WIDTH, this.rows, this.vector);
        return { kind: 2, range: this.range('flux', 0, max, {}) };
      }
      if (mode === 'species') return this.mixture(textures.values);
      if (mode === 'field' || mode === 'trait') return this.scalarOf(mode, look[mode], textures.values, this.scalar) ?? { kind: 0, range: [0, 1] };
      return { kind: 0, range: [0, 1] };
    });
  }
  /** 3D: net movement as arrows and balls, one for a node or a block of nodes; `side` of the cut is open. */
  spaceMoves(side = this.side ?? 1) {
    const { look, layout, textures, block } = this, cut = look.cut && { axis: 'xyz'.indexOf(look.cut.axis), at: look.cut.at, side }; this.side = side;
    return this.once(`moves:${block}:${cut ? [cut.axis, cut.at, side] : ''}`, () => {
      this.vector ??= new Float32Array(4 * this.room); flux(this.frame, layout, look.species, this.vector, 4);
      const light = this.light(), cells = density(this.frame, layout, look.species, this.scalar2), found = movesInSpace(this.vector, this.scalar2, light, layout, block, cut, this.moves), count = found.moving + found.still;
      this.moves = found.data;
      const rows = Math.ceil((2 * count) / TEXTURE_WIDTH), had = textures.moves.key ? textures.moves.height : 0;
      textures.moves.allocate('rgbaf', TEXTURE_WIDTH, Math.max(1, had, rows)); if (rows) textures.moves.write(0, rows, this.moves.length >= 4 * TEXTURE_WIDTH * rows ? this.moves : (this.moves = grown(this.moves, 4 * TEXTURE_WIDTH * rows)));
      for (const other of Object.keys(this.done)) if (other.startsWith('moves:')) delete this.done[other];       // there is one texture
      return { moving: found.moving, still: found.still, cells, range: this.range('flux', 0, found.most, {}) };
    });
  }
  /** Nodes along each axis that share an arrow: more where nodes are small on the screen or the lattice is so full that arrows hide each other. */
  blockFor(size) {
    const { layout, look, block } = this, far = Math.max(1, Math.min(16, Math.ceil(ROOM / size - (block > 1 ? 0 : 0.1)))); if (look.cut) return far;
    const full = this.once(`full:${look.species}`, () => { density(this.frame, layout, look.species, this.scalar2); let n = 0; for (let i = 0; i < layout.N; i += 1) if (this.scalar2[i]) n += 1; return n / layout.N; });
    return Math.max(far, full > (block > 1 ? 0.25 : 0.35) ? 2 : 1);
  }
  mixture(texture, far = false) {
    const { frame, layout } = this; this.bytes ??= new Uint8Array(4 * this.room);
    const top = this.once('top', () => density(frame, layout, null, this.scalar2)), range = this.range('species', 0, top, { whole: true });
    speciesColours(frame, layout, this.palette, far ? Math.min(4, range[1]) : range[1], this.bytes, this.look.paper, far ? 0.62 : undefined);
    texture.fill('rgba', TEXTURE_WIDTH, this.rows, this.bytes);
    return { kind: 3, range };
  }
  /** Nodes too small for single cells: their colours mixed, or what else the colour of a cell means. */
  under() {
    const { colouring, trait } = this.look;
    if (colouring === 'trait' && trait) return { ...this.values('trait'), texture: this.textures.values };
    if (colouring === 'direction') return { ...this.values('flux'), range: [0, 1], texture: this.textures.values };
    return this.once('under', () => ({ ...this.mixture(this.textures.under, true), texture: this.textures.under }));
  }
  fieldBelow() { return this.once('field', () => (this.look.field && ['field', 'contours'].includes(this.look.overlay) ? this.scalarOf('field', this.look.field, this.textures.field, this.scalar2) : null)); }
  fluxAbove() {
    return this.once('flux', () => {
      if (this.look.mode === 'flux') return { ...this.values('flux'), texture: this.textures.values };
      const { layout } = this; this.vector ??= new Float32Array(2 * this.room);
      const max = flux(this.frame, layout, this.look.species, this.vector, 2);
      this.textures.flux.fill('rg', TEXTURE_WIDTH, this.rows, this.vector);
      return { range: this.range('flux', 0, max, {}), texture: this.textures.flux };
    });
  }
  /** The vectors of a field on view, in the plane; null if it has none. They are drawn as arrows above its colours. */
  vectors() {
    const { look, layout } = this; if (layout.d !== 2 || !look.field || (look.mode !== 'field' && look.overlay !== 'field')) return null;
    return this.once('vectors', () => {
      const data = this.frame.fields?.[look.field]?.data; if (data?.length !== 2 * layout.N) return null;
      this.arrows ??= new Float32Array(2 * this.room); this.arrows.set(data); this.textures.vector.fill('rg', TEXTURE_WIDTH, this.rows, this.arrows);
      let most = 0; for (let i = 0; i < data.length; i += 2) most = Math.max(most, data[i] ** 2 + data[i + 1] ** 2);
      return { texture: this.textures.vector, range: [0, Math.max(1e-12, look.ranges?.[`field:${look.field}`]?.[1] ?? Math.sqrt(most))] };
    });
  }
  /** Sends pairs of numbers, one per sprite, to the texture `list`; returns how many. */
  instancesOf(key, most, write) {
    return this.once(`instances:${key}`, () => {
      const { textures } = this, room = Math.ceil(most() / TEXTURE_WIDTH);
      if (!(this.pairs?.length >= 2 * TEXTURE_WIDTH * room)) this.pairs = new Uint32Array(2 * TEXTURE_WIDTH * room);
      const count = write(this.pairs), rows = Math.ceil(count / TEXTURE_WIDTH), had = textures.list.key ? textures.list.height : 0;
      textures.list.allocate('pairs', TEXTURE_WIDTH, Math.max(rows > had ? Math.min(room, Math.ceil(1.3 * rows) + 1) : had, 1));
      if (rows) textures.list.write(0, rows, this.pairs);
      for (const other of Object.keys(this.done)) if (other.startsWith('instances:')) delete this.done[other];   // there is one list
      return count;
    });
  }
  cellInstances() {
    const { frame, layout, look } = this, slots = layout.N * layout.S * layout.K, part = slots > MANY ? this.part : null, all = { i0: 0, i1: layout.lx, j0: 0, j1: layout.ly };
    const found = () => (slots > MANY ? this.once(`found:${look.species}:${part ? Object.values(part) : ''}`, () => within(frame, layout, look.species, part ?? all)) : slots);
    return this.instancesOf(`cells:${look.species}:${part ? Object.values(part) : ''}`, () => Math.min(found(), slots > MANY ? CELLS : slots), (out) => {
      const count = slots > MANY ? within(frame, layout, look.species, part ?? all, out, Math.ceil(found() / CELLS)) : occupied(frame, layout, out, look.species);
      if (layout.d === 3) { const light = this.light(), each = layout.S * layout.K; for (let i = 0; i < 2 * count; i += 2) out[i + 1] = (Math.min(out[i + 1], 0xffffff) | (light[Math.floor(out[i] / each)] << 24)) >>> 0; }
      return count;
    });
  }
  /** 3D: the light at every node (derive.js), in the upper byte of the lists of sprites. */
  light() {
    return this.once('light', () => {
      const { layout } = this, top = density(this.frame, layout, this.look.species, this.scalar2);
      this.lights ??= new Uint8Array(layout.N); return lightFromAbove(this.scalar2, layout, this.lights, 0.9 / Math.max(2, Math.min(top, layout.K)));
    });
  }
  nodeInstances(all) {
    return this.instancesOf(all ? 'all' : `nodes:${this.look.species}`, () => this.layout.N, (out) => {
      const { N } = this.layout; let n = 0;
      if (all) { for (; n < N; n += 1) { out[2 * n] = n; out[2 * n + 1] = 1; } return N; }
      const light = this.layout.d === 3 ? this.light() : null, most = density(this.frame, this.layout, this.look.species, this.scalar2); this.mostCells = Math.max(1, most);
      for (let i = 0; i < N; i += 1) if (this.scalar2[i]) { out[2 * n] = i; out[2 * n + 1] = light ? (this.scalar2[i] | (light[i] << 24)) >>> 0 : this.scalar2[i]; n += 1; }
      return n;
    });
  }

  // ------------------------------------------------------------ drawing

  /** Uniforms that most programs share. */
  shared(program, values, defines) {
    const { layout, textures, look } = this;
    return this.program(program, defines).use().set({
      u_dims: [layout.lx, layout.ly, layout.lz], u_geometry: GEOMETRIES[layout.geometry], u_texwidth: TEXTURE_WIDTH, u_S: layout.S, u_K: layout.K, u_V: layout.V,
      u_values: textures.values.handle, u_lut: textures.lut.handle, u_cyclic: textures.cyclic.handle, u_slots: textures.slots.handle, u_list: textures.list.handle, u_paper: look.paper,
      u_matrix: this.matrix, u_viewport: [this.canvas.width, this.canvas.height], u_radius: this.boost, u_stage: unit(this.stageColour), u_ground: unit(this.ground), ...values,
    });
  }
  clear() { const { gl } = this, [r, g, b] = unit(this.look ? this.stageColour : [8, 14, 18]); gl.viewport(0, 0, this.canvas.width, this.canvas.height); gl.disable(gl.SCISSOR_TEST); gl.clearColor(r, g, b, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); }

  /** `glide`: how far the cells still are from their node, 1 to 0. */
  render(camera, { glide = 0, kymograph = null } = {}) {
    const { gl } = this; if (gl.isContextLost()) return;
    this.clear(); if (!this.layout || !this.look || !this.frame) return;
    if (this.layout.d === 3) this.drawBox(camera, glide); else if (this.layout.d === 1) this.drawLine(camera, glide, kymograph); else this.drawPlane(camera, glide);
  }

  drawPlane(camera, glide) {
    const { gl, look, layout, dpr, textures } = this, scale = camera.scale * dpr, view = camera.view();
    camera.matrix(this.matrix);
    const cells = look.mode === 'cells', near = cells ? (look.paper ? smoothstep(6, 11, camera.scale) : smoothstep(4.5, 7.5, scale)) : 0;      // on paper small dots are lost
    this.boost = 1 + 0.55 * (1 - smoothstep(12, 44, camera.scale));      // small nodes: larger cells, or they are lost
    const shown = cells ? (near < 1 ? this.under() : { kind: 0, range: [0, 1] }) : this.values(), below = this.fieldBelow();
    const lines = smoothstep(cells ? 20 : 14, cells ? 44 : 26, camera.scale), light = look.paper ? [70, 90, 104] : [150, 190, 208];
    gl.disable(gl.BLEND); gl.disable(gl.DEPTH_TEST); gl.bindVertexArray(this.plain);
    this.shared('plane', { u_origin: [view.x0, view.y0], u_unit: 1 / scale,
      u_kind: shown.kind, u_range: shown.range, u_values: (shown.texture ?? textures.values).handle, u_opacity: cells ? 1 - near : 1, u_blankZero: look.mode === 'density',
      u_field: textures.field.handle, u_fieldLut: textures.fieldLut.handle, u_fieldRange: below?.range ?? [0, 1], u_levels: LEVELS, u_contourColour: look.paper ? [0.1, 0.16, 0.2, 0.7] : [0.94, 0.97, 1, 0.62],
      u_lineColour: [...unit(cells ? light : this.stageColour), lines * (cells ? 0.26 : 0.8)], u_lineWidth: cells ? 1.1 * dpr * 0.75 : Math.max(0.6, 0.02 * scale) },
      { VALUES: shown.kind > 0, FIELD: !!below?.kind && look.overlay === 'field', SMOOTH: look.smooth, CONTOURS: !!below && look.overlay === 'contours', FINE: !this.software && !(dpr >= 1.75 && scale > 6) });
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    const seen = visibleNodes(layout, view), visible = [seen.i0, seen.j0, seen.i1 - seen.i0, seen.j1 - seen.j0];
    const field = this.vectors();
    if (field) this.drawArrows(camera, visible, { above: field, axis: look.axes?.includes(look.field), ink: look.paper ? [0.1, 0.24, 0.36] : [0.74, 0.88, 1], strength: look.mode === 'field' ? 1 : 0.75 });
    if (cells && look.channels && layout.K <= 64) {
      const strength = smoothstep(26, 54, camera.scale);
      if (strength > 0 && visible[2] * visible[3]) {
        const program = this.shared('sockets', { u_scale: scale, u_visible: visible,  u_ink: [...unit(light), strength * 0.42], u_tips: smoothstep(44, 80, camera.scale) });
        this.drawQuads(program, visible[2] * visible[3] * layout.K);
      }
    }
    this.part = near > 0 ? wider(seen, layout) : null;
    if (near > 0) this.drawCells(scale, glide, near);
    if (look.mode === 'flow') this.drawArrows(camera, visible, { above: this.fluxAbove(), tint: shown.range });
    else if (look.overlay === 'arrows' || (look.mode === 'flux' && camera.scale > 17)) this.drawArrows(camera, visible, { above: this.fluxAbove(), whenNear: look.overlay !== 'arrows' });
  }

  drawCells(scale, glide, strength = 1, options = {}) {
    const { gl, look, layout } = this, count = this.cellInstances(), byTrait = look.colouring === 'trait' && look.trait;
    if (!count) return;
    const trait = byTrait ? this.values('trait') : null;
    const program = this.shared('cells', { u_scale: scale, u_glide: glide, u_minimum: 0.8 * this.dpr, u_nose: layout.d === 2 ? smoothstep(20, 36, scale / this.dpr) : 0, u_halo: look.paper ? (layout.d === 2 ? 2.1 : 1.4) : count > 60000 || this.software ? 2.4 : 3.2, u_glow: strength, u_periodic: layout.periodic.map(Number), u_colouring: trait?.kind ? 1 : 0, u_kind: trait?.kind ?? 0, u_range: trait?.range ?? [0, 1],
      u_blankZero: false, u_jitter: 0, u_cut: [0, 0, 0, 0], u_cutting: false, u_solid: false, u_aura: false, u_resting: false, u_fixedRadius: 0, ...options });
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    this.drawQuads(program, count);
  }

  drawArrows(camera, visible, { above, whenNear = false, axis = false, tint = null, ink = this.look.paper ? [0.08, 0.14, 0.18] : [0.96, 0.99, 1], strength: most = 1 }) {
    const { gl, look, dpr } = this, block = whenNear ? 1 : Math.max(1, Math.min(24, Math.ceil(17 / camera.scale)));
    const i0 = Math.floor(visible[0] / block), j0 = Math.floor(visible[1] / block), ni = Math.ceil((visible[0] + visible[2]) / block) - i0, nj = Math.ceil((visible[1] + visible[3]) / block) - j0;
    if (ni <= 0 || nj <= 0) return;
    const strength = most * (whenNear ? smoothstep(17, 30, camera.scale) : 1), edge = look.paper ? [1, 1, 1] : [0.02, 0.05, 0.07];
    const values = { u_flux: above.texture.handle, u_scale: camera.scale * dpr, u_visible: [i0, j0, ni, nj], u_block: block, u_most: above.range[1], u_axis: axis };
    gl.bindVertexArray(this.plain);
    for (const [colour, alpha, grow] of [[edge, 0.6, 1.1 * dpr], [ink, 0.92, 0]]) {
      this.shared('arrows', { ...values, u_ink: [...colour, (tint && !grow ? 1 : alpha) * strength], u_grow: grow, u_tinted: !!tint && !grow, u_kind: 1, u_range: tint ?? [0, 1], u_blankZero: false }); gl.drawArrays(gl.TRIANGLES, 0, 9 * ni * nj);
    }
  }

  // 3D: spheres or cells in a box, optionally cut open
  drawBox(camera, glide) {
    const { gl, look, dpr, layout, textures } = this; camera.matrix(this.matrix); this.boost = 1 + 1.2 * (1 - smoothstep(14, 60, camera.pixelsPerUnit / camera.distance));
    const axis = look.cut ? 'xyz'.indexOf(look.cut.axis) : 0, side = camera.back[axis] < 0 ? -1 : 1, cut = [0, 0, 0, 0]; cut[axis] = side; cut[3] = look.cut ? side * look.cut.at : 0;   // the half towards the eye goes
    const scale = camera.pixelsPerUnit * dpr, depth = [camera.near, camera.far];
    const cells = look.mode === 'cells', field = look.mode === 'field' || (look.mode === 'density' && look.smooth), arrows = look.mode === 'flux', shown = cells || arrows ? { kind: 0, range: [0, 1] } : this.values();
    gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); gl.depthMask(true); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.bindVertexArray(this.box); this.shared('lines', { u_ink: look.paper ? [0.2, 0.28, 0.33, 0.55] : [0.6, 0.76, 0.84, 0.4], u_depth: depth }); gl.drawArrays(gl.LINES, 0, 24);
    if (look.cut) {
      gl.disable(gl.BLEND); gl.bindVertexArray(this.plain);
      this.shared('slice', { u_axis: axis, u_at: look.cut.at - (cells || arrows ? 0.5 * side : 0), u_kind: shown.kind, u_range: shown.range, u_blankZero: look.mode === 'density', u_lineColour: [...unit(this.stageColour), camera.pixelsPerUnit / camera.near > 9 ? 0.55 : 0], u_ground: unit((cells || arrows) && look.paper ? [240, 244, 246] : this.ground) });
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }
    const [right, up, back] = camera.axes, lamp = right.map((v, i) => 0.945 * (-0.45 * v + 0.6 * up[i] + 0.735 * back[i])), solid = { u_lamp: lamp, u_eye: back, u_cut: cut, u_cutting: !!look.cut, u_depth: depth };
    const nodes = { u_scale: scale, u_kind: shown.kind, u_range: shown.range, u_blankZero: false, u_cut: cut, u_cutting: !!look.cut, u_depth: depth };
    if (cells) {
      const common = { u_cut: cut, u_cutting: !!look.cut, u_minimum: 1.3 * dpr, u_depth: depth, u_jitter: 0.42 * (1 - smoothstep(16, 40, camera.pixelsPerUnit / camera.distance)) }, count = this.cellInstances(), pointing = look.colouring === 'direction';
      if (pointing) common.u_jitter = 0;
      this.drawCells(scale, glide, 0, { ...common, u_halo: 1.4, u_solid: true, u_resting: pointing });
      if (pointing) this.drawArrowsInSpace('movers', count, { ...solid, u_glide: glide, u_periodic: layout.periodic.map(Number) });
      if (!look.paper && !pointing && count < 6000) { gl.depthMask(false); this.drawCells(scale, glide, Math.min(0.5, 500 / count), { ...common, u_halo: 3, u_aura: true }); gl.depthMask(true); }
    } else if (arrows) {
      if (!this.steady) { const block = this.blockFor(camera.pixelsPerUnit / camera.distance); if (block !== this.block) { this.block = block; this.ranges.delete('flux'); } }
      const { moving, still, cells: most, range } = this.spaceMoves(side), common = { u_moves: textures.moves.handle, u_block: this.block, u_depth: depth };
      this.drawArrowsInSpace('moves', moving, { ...solid, ...common, u_kind: 1, u_range: range, u_blankZero: false });
      gl.disable(gl.BLEND); gl.enable(gl.SAMPLE_ALPHA_TO_COVERAGE);
      const balls = this.shared('balls', { ...common, u_first: moving, u_most: Math.max(1, most), u_scale: scale, u_grey: unit(look.paper ? GREY.paper : GREY.dark), u_mist: false, u_hard: !gl.getParameter(gl.SAMPLES) }); this.drawQuads(balls, still); gl.disable(gl.SAMPLE_ALPHA_TO_COVERAGE);
    } else if (field) {
      const count = this.nodeInstances(true); gl.enable(gl.BLEND); gl.depthMask(false);
      const spheres = this.shared('spheres', { ...nodes, u_blankZero: look.mode === 'density', u_mist: true, u_most: 1 }); this.drawQuads(spheres, count); gl.depthMask(true);
    } else if (shown.kind) {
      const count = this.nodeInstances(false); gl.disable(gl.BLEND); gl.enable(gl.SAMPLE_ALPHA_TO_COVERAGE);
      const spheres = this.shared('spheres', { ...nodes, u_mist: false, u_most: this.mostCells, u_hard: !gl.getParameter(gl.SAMPLES) }); this.drawQuads(spheres, count); gl.disable(gl.SAMPLE_ALPHA_TO_COVERAGE);
    }
    gl.bindVertexArray(null); gl.disable(gl.DEPTH_TEST);
  }

  /** Solid arrows, with fewer faces where there are many. */
  drawArrowsInSpace(program, count, values) {
    const { gl } = this; if (!count) return;
    const SIDES = this.software || count > 20000 ? 4 : count > 5000 ? 6 : 10;
    gl.bindVertexArray(this.plain); gl.disable(gl.BLEND); this.shared(program, values, { SIDES }); gl.drawArrays(gl.TRIANGLES, 0, 15 * SIDES * count); gl.enable(gl.BLEND);
  }

  // 1D: the cells now on a line, below it what happened so far
  drawLine(camera, glide, { row0, rowHeight, count = this.history.count }) {
    this.boost = 1; const { gl, look, layout, dpr } = this, scale = camera.scale * dpr, top = this.canvas.height - Math.round(STRIP * dpr), shown = this.historyValues();
    gl.disable(gl.DEPTH_TEST); gl.disable(gl.BLEND); gl.enable(gl.SCISSOR_TEST); gl.scissor(0, 0, this.canvas.width, top); gl.bindVertexArray(this.plain);
    this.shared('kymograph', { u_values: this.textures.history.handle, u_corner: [0, top], u_unit: 1 / scale, u_rowUnit: 1 / (rowHeight * dpr), u_x0: camera.x - this.width / 2 / camera.scale, u_row0: row0,
      u_rows: count - this.history.first, u_first: this.history.first, u_capacity: this.history.capacity, u_kind: shown.kind, u_range: shown.range, u_blankZero: look.mode === 'density', u_smooth: look.smooth && look.mode !== 'cells' });
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.disable(gl.SCISSOR_TEST); this.stripMatrix(camera);
    const reach = Math.min(0.42 * scale, 5.5 * dpr);
    this.drawCells(scale, glide, 1, { u_fixedRadius: Math.max(0.9 * dpr, reach * Math.min(1, 1.6 / Math.sqrt(Math.max(1, layout.S * Math.max(1, layout.R) * 0.5)))), u_minimum: 0.9 * dpr });
  }
  /** World to clip space for the strip: x like the kymograph, lanes of the channels from +1 to -1. */
  stripMatrix(camera) { const m = this.matrix, lane = (LANES * 0.27 * 2) / this.height; m.fill(0); m[0] = (2 * camera.scale) / this.width; m[5] = lane; m[15] = 1; m[12] = -camera.x * m[0]; m[13] = 1 - LANES / this.height; }

  /** Rows of the mode on view in the texture `history`; only the last row is sent when a frame arrives. */
  historyValues() {
    const { history, look, layout, textures } = this, mode = look.mode === 'cells' ? 'species' : look.mode;
    const key = `${mode}:${look.species}:${mode === 'field' ? look.field : look.trait}:${history.version}:${look.paper}`, { lx, S } = layout, H = history.capacity;
    return this.once('history', () => {
      let range, options = {};
      const source = mode === 'flux' ? history.flux : mode === 'field' || mode === 'trait' ? history.scalars.get(`${mode}:${look[mode]}`) : history.species;
      if (!source) return { kind: 0, range: [0, 1] };
      const from = this.historyShown?.key === key ? Math.min(this.historyShown.count - 1, history.count - 1) : history.first, first = Math.max(history.first, from);
      let low = Infinity, high = -Infinity;
      const scan = (row) => { const base = (row % H) * lx; for (let x = 0; x < lx; x += 1) { let v; if (source === history.species) { v = 0; for (let s = 0; s < S; s += 1) if (mode === 'species' || look.species === null || s === look.species) v += source[(base + x) * S + s]; } else v = source[base + x]; if (v > -1e38) { if (v < low) low = v; if (v > high) high = v; } } };
      for (let row = first; row < history.count; row += 1) scan(row);
      if (low > high) { low = 0; high = 1; }
      if (mode === 'density' || mode === 'species') options = { whole: true }; else if (mode === 'flux') options = { symmetric: true };
      const name = mode === 'density' && look.species !== null ? `density:${look.species}` : mode === 'field' || mode === 'trait' ? `${mode}:${look[mode]}` : mode;
      range = this.range(name, low, high, options);
      const all = this.historyShown?.key !== key || (mode === 'species' && String(this.historyShown.range) !== String(range)), start = all ? history.first : first;
      const format = mode === 'species' ? 'rgba' : 'r', size = lx * (mode === 'species' ? 4 : 1);
      textures.history.allocate(format, lx, H);
      if (!this.rowBuffer || this.rowBuffer.length !== size || (this.rowBuffer instanceof Uint8Array) !== (mode === 'species')) this.rowBuffer = mode === 'species' ? new Uint8Array(size) : new Float32Array(size);
      const buffer = this.rowBuffer;
      for (let row = start; row < history.count; row += 1) {
        const base = (row % H) * lx;
        if (mode === 'species') speciesColoursOf(history.species.subarray(base * S, (base + lx) * S), { N: lx, S, K: 1 }, this.palette, range[1], buffer, look.paper);
        else for (let x = 0; x < lx; x += 1) { if (source === history.species) { let v = 0; for (let s = 0; s < S; s += 1) if (look.species === null || s === look.species) v += source[(base + x) * S + s]; buffer[x] = v; } else buffer[x] = source[base + x]; }
        textures.history.write(row % H, 1, buffer);
      }
      this.historyShown = { key, count: history.count, range };
      return { kind: mode === 'species' ? 3 : 1, range };
    });
  }

  /** Channels with more than one cell near enough to be read: `[x, y, count]` in world units. */
  crowds(view, limit = 1500) {
    const { layout, look, frame } = this, found = []; if (!frame || frame.bits || look.mode !== 'cells' || layout.d !== 2) return found;
    const { i0, i1, j0, j1 } = visibleNodes(layout, view), slots = layout.S * layout.K; if ((i1 - i0) * (j1 - j0) * slots > 40000) return found;
    for (let i = i0; i < i1; i += 1) for (let j = j0; j < j1; j += 1) {
      const node = i * layout.ly + j; let home = null;
      for (let slot = 0; slot < slots; slot += 1) {
        const n = frame.counts[node * slots + slot]; if (n < 2 || (look.species !== null && Math.floor(slot / layout.K) !== look.species)) continue;
        home ??= nodePosition(layout, node); const [x, y, , r] = layout.slots.offsets.subarray(4 * slot, 4 * slot + 4);
        found.push([home[0] + x, home[1] + y, n, r]); if (found.length >= limit) return found;
      }
    }
    return found;
  }
  /** The field below the cells or its contour lines: for the legend. */
  scaleBelow() {
    if (!this.frame || !this.look || this.layout.d !== 2) return null;
    const below = this.fieldBelow(); if (!below) return null;
    const lines = this.look.overlay === 'contours', key = `field:${this.look.field}`;
    if (below.even && !lines) return { type: 'arrows', key, axis: !!this.look.axes?.includes(this.look.field) };
    return { type: lines ? 'lines' : 'bar', key, colours: this.fieldColours, range: below.range, every: (below.range[1] - below.range[0]) / LEVELS };
  }
  /** What the colours mean: for the legend. */
  scale() {
    if (!this.frame || !this.look) return null;
    const { look, layout } = this, mode = look.mode;
    if (mode === 'cells' || mode === 'species') {
      if (mode === 'cells' && look.colouring === 'trait' && look.trait) return { type: 'bar', key: `trait:${look.trait}`, colours: this.colours, range: this.values('trait').range };
      if (mode === 'cells' && look.colouring === 'direction' && layout.d < 3) return { type: 'wheel' };
      return { type: 'species', only: look.species };
    }
    if (mode === 'flux' && layout.d === 3) return { type: 'bar', key: 'flux', colours: this.colours, range: this.spaceMoves().range, block: this.block, grey: look.paper ? GREY.paper : GREY.dark };
    const shown = layout.d === 1 ? this.historyValues() : this.values();
    if (mode === 'field' && shown.even && layout.d === 2) return { type: 'arrows', key: `field:${look.field}`, axis: !!look.axes?.includes(look.field) };
    if (mode === 'flux' && layout.d === 2) return { type: 'wheel', key: 'flux', range: shown.range };
    return { type: 'bar', key: mode === 'density' || mode === 'flow' ? (look.species === null ? 'density' : `density:${look.species}`) : mode === 'flux' ? 'flux' : `${mode}:${look[mode]}`, colours: this.colours, range: shown.range, whole: mode === 'density' || mode === 'flow' };
  }
}

/** A part of the lattice that stays the same while the view moves a little. */
const wider = ({ i0, i1, j0, j1 }, { lx, ly }) => ({ i0: Math.floor(i0 / 32) * 32, i1: Math.min(lx, Math.ceil(i1 / 32) * 32), j0: Math.floor(j0 / 32) * 32, j1: Math.min(ly, Math.ceil(j1 / 32) * 32) });

/** Colour of a velocity channel in the plane; in space arrows show directions. */
export const channelColour = ([x, y = 0], paper = false) => directionColour(Math.atan2(y, x), paper);
const grown = (old, size) => { const next = new Float32Array(size); next.set(old); return next; };
