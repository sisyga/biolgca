// Colormaps as small tables of sRGB colours, evenly spaced, interpolated linearly.
// viridis, magma, cividis, berlin and RdBu are matplotlib's; 'compass' runs around the hue circle at
// equal lightness and chroma (OKLCH 0.76, 0.13), so that no direction looks stronger than another.

const table = (hex) => hex.match(/.{6}/g).map((c) => [0, 2, 4].map((i) => parseInt(c.slice(i, i + 2), 16)));

/** `kind`: 'sequential' (low to high), 'diverging' (around a middle value), 'cyclic' (angles). */
export const COLORMAPS = {
  glow: { label: 'Cell colour', kind: 'sequential', table: null, help: 'Black to white through the cell colour, as in fluorescence images' },
  fluorescence: { label: 'Fluorescence', kind: 'sequential', table: table('0a121706221c0a3f300f5d44167b571f9a6a2bb87a3ed68a62ea9d93f5b9c8fcdaf4fff6') },
  viridis: { label: 'Viridis', kind: 'sequential', help: 'Even steps; safe for colour blindness and grey print', table: table('44015448186a472d7b4240863b528b33638d2c728e26828e21918c1fa08828ae803fbc735ec96284d44baddc30d8e219fde725') },
  magma: { label: 'Magma', kind: 'sequential', help: 'Even steps; safe for colour blindness and grey print', table: table('0000040a08221d114736106b51127c6a1c818326819c2e7fb73779d0416fe75263f56b5cfc8961fea772fec488fde2a3fcfdbf') },
  cividis: { label: 'Cividis', kind: 'sequential', table: table('00224e002e6a1a386f32436d434e6c535a6d61656f6f70737d7c788c88789b9476aba072bcae6ccdbb63dec958f0d846fee838'), help: 'Looks the same with red-green colour blindness' },
  ocean: { label: 'Ocean', kind: 'sequential', table: table('0a1219101f331630561e477a27609c3479b94f96cf7cb4e0b4d5efecf5fc') },
  grey: { label: 'Grey', kind: 'sequential', table: table('06090c1d22274046505a6169737a828e949aaaafb4c6c9cde2e4e6ffffff') },
  berlin: { label: 'Blue–red, dark middle', kind: 'diverging', table: table('9eb0ff79abed519fd33685ad2868861d4b6114303e111a20190c092b0e014112015b1d087d341e9e513fbe6f63df8f89ffadad') },
  rdbu: { label: 'Blue–red, light middle', kind: 'diverging', table: table('0530611752902a71b23f8ec06bacd19bc9e0c2ddece0ecf3f7f6f6fbe5d8fbccb4f5aa89e48066d05548ba2832930e2667001f') },
  sides: { label: 'Left–right', kind: 'diverging', table: null, help: 'The colours of the directions left and right' },
  compass: { label: 'Compass', kind: 'cyclic', table: table('f98f87f69370f0995be5a14bd7aa42c4b345afbb5296c16679c77c5aca9437ccac0dcbc300c8d82bc4ea4ebdf76db6ff88afffa1a7ffb7a0fbca99efdb93dee88fcbf18db5f78c9ef98f87') },
};
export const SEQUENTIAL = Object.keys(COLORMAPS).filter((name) => COLORMAPS[name].kind !== 'cyclic');

/** '#3ddc84' -> [61, 220, 132]. Anything else gives mid grey. */
export function parseColour(text) {
  const match = /^#?([0-9a-f]{6}|[0-9a-f]{3})$/i.exec(text || '');
  if (!match) return [150, 160, 170];
  const hex = match[1].length === 3 ? [...match[1]].map((c) => c + c).join('') : match[1];
  return [0, 2, 4].map((i) => parseInt(hex.slice(i, i + 2), 16));
}
export const toHex = (rgb) => `#${rgb.map((v) => Math.round(Math.max(0, Math.min(255, v))).toString(16).padStart(2, '0')).join('')}`;
export const mix = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);
/** Relative luminance (WCAG), 0 to 1. */
export const luminance = (rgb) => { const [r, g, b] = rgb.map((v) => { const c = v / 255; return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; }); return 0.2126 * r + 0.7152 * g + 0.0722 * b; };

/** The colour of a species on white: the same hue, dark enough to be seen on paper. */
export function onPaper(rgb) {
  let result = rgb;
  for (let i = 0; i < 12 && luminance(result) > 0.24; i += 1) result = result.map((v) => v * 0.92);
  return result;
}

/** Stops for a field that lies below the cells: dimmed, so that the cells stand out. */
export const dimmed = (colours, ground, paper) => Array.from({ length: 17 }, (_, i) => mix(ground, sample(colours, (i / 16) * (paper ? 0.45 : 0.56)), paper ? 0.7 : 0.62));

function glowTable(tint) {
  const dark = [10, 18, 23], light = mix(tint, [255, 255, 255], 0.86);
  return Array.from({ length: 17 }, (_, i) => { const t = i / 16; return t < 0.7 ? mix(dark, tint, (t / 0.7) ** 0.9) : mix(tint, light, ((t - 0.7) / 0.3) ** 1.2); });
}

/** Colour stops of a colormap. `tint`: colour of 'glow'. `paper`: for a white background; sequential maps
 *  are turned around, so that nothing is light and much is dark. */
export function stops(name, { tint = [61, 220, 132], paper = false } = {}) {
  const map = COLORMAPS[name] ?? COLORMAPS.viridis;
  if (name === 'glow' && paper) { const ink = onPaper(tint); return Array.from({ length: 17 }, (_, i) => { const t = i / 16; return t < 0.6 ? mix([252, 253, 253], ink, t / 0.6) : mix(ink, ink.map((v) => v * 0.35), (t - 0.6) / 0.4); }); }
  if (name === 'sides') { const [right, left] = [0, 12].map((i) => COLORMAPS.compass.table[i]), middle = paper ? [252, 253, 253] : [13, 22, 28]; return Array.from({ length: 17 }, (_, i) => mix(middle, paper ? onPaper(i < 8 ? left : right) : i < 8 ? left : right, Math.abs(i - 8) / 8)); }
  const colours = name === 'glow' ? glowTable(tint) : map.table;
  return paper && map.kind === 'sequential' ? [...colours].reverse() : colours;
}

/** The colour at `t` (0 to 1) of a list of stops, as [r, g, b] in 0..255. */
export function sample(colours, t) {
  const position = Math.max(0, Math.min(1, Number.isFinite(t) ? t : 0)) * (colours.length - 1), i = Math.min(colours.length - 2, Math.floor(position));
  return mix(colours[i], colours[i + 1], position - i);
}
/** 256 x RGBA bytes for a texture. */
export function lookupTable(colours, out = new Uint8Array(1024)) {
  for (let i = 0; i < 256; i += 1) { const c = sample(colours, i / 255); out[4 * i] = c[0]; out[4 * i + 1] = c[1]; out[4 * i + 2] = c[2]; out[4 * i + 3] = 255; }
  return out;
}
export const cssGradient = (colours, direction = 'to right') => `linear-gradient(${direction}, ${colours.map(toHex).join(', ')})`;
/** Colour of a direction (radians, counter-clockwise from the right). */
export const directionColour = (angle, paper = false) => {
  const turn = angle / (2 * Math.PI); const c = sample(COLORMAPS.compass.table, turn - Math.floor(turn));
  return paper ? onPaper(c) : c;
};

/** Directions in space: around the horizon the compass, `up` light and `down` dark. Weak movement fades to the grey
 *  `even` of balanced and resting cells, which no direction has: neither dark nor pale means weak, as it does in the plane. */
export const SPACE = {
  dark: { up: [250, 250, 250], down: [86, 64, 128], even: [122, 130, 137], hue: 1 },
  paper: { up: [240, 242, 244], down: [62, 44, 96], even: [150, 157, 163], hue: 0.86 },
};
/** Colour of a vector in space, `strength` from 0 to 1. `colourOf` in renderer/shaders.js is the same for the graphics card. */
export function spaceColour([x, y, z], strength = 1, paper = false) {
  const { up, down, even, hue } = SPACE[paper ? 'paper' : 'dark'], size = Math.hypot(x, y, z); if (size < 1e-6) return even;
  const around = directionColour(Math.atan2(y, x)).map((v) => v * hue), colour = mix(around, z > 0 ? up : down, (z / size) ** 2);
  return mix(even, colour, 0.3 + 0.7 * Math.max(0, Math.min(1, strength)) ** 0.7);
}
