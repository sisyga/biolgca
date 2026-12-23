// Colours of lines on the panels: the species keep their hue, and get darker or lighter until they stand
// out from the background (contrast 3:1), because the luminous colours of the lattice fade on white.
const cache = new Map();

export function css(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }

const parse = (hex) => [1, 3, 5].map((start) => parseInt(hex.slice(start, start + 2), 16));
const luminance = (rgb) => rgb.map((v) => v / 255).map((v) => (v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4)).reduce((sum, v, i) => sum + v * [0.2126, 0.7152, 0.0722][i], 0);
const contrast = (a, b) => { const [x, y] = [luminance(a), luminance(b)].sort((p, q) => q - p); return (x + 0.05) / (y + 0.05); };

export function lineColour(hex, theme) {
  const key = `${hex}${theme}`;
  if (!cache.has(key)) {
    const surface = parse(css('--panel').length === 7 ? css('--panel') : '#ffffff'), towards = luminance(surface) > 0.4 ? 0 : 255;
    let rgb = /^#[0-9a-f]{6}$/i.test(hex) ? parse(hex) : [120, 120, 120];
    for (let round = 0; round < 24 && contrast(rgb, surface) < 3; round += 1) rgb = rgb.map((v) => v + (towards - v) * 0.07);
    cache.set(key, `rgb(${rgb.map(Math.round).join(' ')})`);
  }
  return cache.get(key);
}
