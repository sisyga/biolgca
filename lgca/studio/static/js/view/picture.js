// A picture of the view for papers and slides: title, lattice and axes, and the legend below.
import { toHex, directionColour } from './colormaps.js';
import { speciesList, scaleLabel } from './look.js';
import { onPaper, parseColour } from './colormaps.js';
import { formatNumber } from '../ui.js';

const FONT = '"Instrument Sans", system-ui, sans-serif';

/** The direction wheel: hue is the direction, brightness the strength. */
export function drawWheel(ctx, x, y, radius, paper) {
  const size = Math.max(1, Math.ceil(radius * 2 * (ctx.getTransform().a || 1))), image = new ImageData(size, size), half = size / 2;
  for (let j = 0; j < size; j += 1) for (let i = 0; i < size; i += 1) {
    const dx = (i + 0.5 - half) / half, dy = -(j + 0.5 - half) / half, r = Math.hypot(dx, dy), at = 4 * (j * size + i); if (r > 1) continue;
    const c = directionColour(Math.atan2(dy, dx)), k = paper ? 0.86 : 0.3 + 0.7 * r ** 0.7, veil = paper ? 0.25 + 0.75 * r : 1;
    for (let n = 0; n < 3; n += 1) image.data[at + n] = 255 * (1 - veil) + c[n] * k * veil; image.data[at + 3] = 255 * Math.min(1, (1 - r) * half);
  }
  const canvas = document.createElement('canvas'); canvas.width = canvas.height = size; canvas.getContext('2d').putImageData(image, 0, 0);
  ctx.drawImage(canvas, x - radius, y - radius, 2 * radius, 2 * radius);
}

/** Lattice (WebGL canvas) and `layer` (axes), cropped to `region` (CSS pixels), on a new canvas. */
export function composePicture({ lattice, layer, factor, region, legend, title, paper, stageColour }) {
  const pad = 14, head = title ? 34 : 0, rows = legend.map((part) => (part.type === 'bar' || part.type === 'wheel' ? 44 : 26)), foot = rows.reduce((a, b) => a + b, 0), width = Math.max(region.width, legend.length ? 300 : 0) + 2 * pad, height = region.height + head + foot + 2 * pad;
  const canvas = document.createElement('canvas'); canvas.width = Math.round(width * factor); canvas.height = Math.round(height * factor);
  const ctx = canvas.getContext('2d'); ctx.scale(factor, factor);
  ctx.fillStyle = toHex(stageColour); ctx.fillRect(0, 0, width + 1, height + 1);
  const strong = paper ? '#15202a' : '#e6edf1', weak = paper ? '#46545f' : '#a5b6c1', x = (width - region.width) / 2, y = pad + head;
  for (const source of [lattice, layer]) ctx.drawImage(source, region.x * factor, region.y * factor, region.width * factor, region.height * factor, x, y, region.width, region.height);
  ctx.textBaseline = 'middle';
  if (title) { ctx.fillStyle = strong; ctx.font = `600 16px ${FONT}`; ctx.fillText(title, pad + 4, pad + 12, width - 2 * pad); }
  for (const [index, part] of legend.entries()) drawLegend(ctx, part, { x: Math.max(pad + 6, x + 6), y: y + region.height + 12 + rows.slice(0, index).reduce((a, b) => a + b, 0), width: Math.min(width - 2 * pad - 12, 280), paper, strong, weak });
  return canvas;
}

/** 'oxygen: a line every 0.1, from 0 to 1' */
export const linesLabel = ({ key, range, every }) => `${scaleLabel(key)}: a line every ${formatNumber(every, 3)}, from ${formatNumber(range[0], 3)} to ${formatNumber(range[1], 3)}`;

function drawLegend(ctx, legend, { x, y, width, paper, strong, weak }) {
  ctx.font = `500 12px ${FONT}`; ctx.fillStyle = weak; ctx.textBaseline = 'middle';
  if (legend.type === 'bar') {
    const gradient = ctx.createLinearGradient(x, 0, x + width, 0); legend.colours.forEach((c, i) => gradient.addColorStop(i / (legend.colours.length - 1), toHex(c)));
    ctx.fillStyle = gradient; ctx.fillRect(x, y, width, 10); ctx.strokeStyle = paper ? 'rgba(40,60,75,.5)' : 'rgba(170,200,215,.35)'; ctx.lineWidth = 0.75; ctx.strokeRect(x, y, width, 10);
    ctx.fillStyle = strong; ctx.textAlign = 'left'; ctx.fillText(formatNumber(legend.range[0], 3), x, y + 21); ctx.textAlign = 'right'; ctx.fillText(formatNumber(legend.range[1], 3), x + width, y + 21);
    ctx.fillStyle = weak; ctx.textAlign = 'center'; ctx.fillText(scaleLabel(legend.key), x + width / 2, y + 21); ctx.textAlign = 'left';
  } else if (legend.type === 'lines') ctx.fillText(linesLabel(legend), x, y + 8);
  else if (legend.type === 'wheel') {
    drawWheel(ctx, x + 15, y + 12, 15, paper); ctx.fillStyle = weak; ctx.fillText('colour: direction of movement', x + 40, y + 5);
    if (legend.range) ctx.fillText(`${paper ? 'saturation' : 'brightness'}: strength, up to ${formatNumber(legend.range[1], 3)}`, x + 40, y + 21);
  } else {
    let at = x;
    for (const { name, color } of speciesList.value) {
      const c = parseColour(color); ctx.fillStyle = toHex(paper ? onPaper(c) : c); ctx.beginPath(); ctx.arc(at + 5, y + 7, 5, 0, 2 * Math.PI); ctx.fill();
      ctx.fillStyle = strong; ctx.fillText(name, at + 16, y + 8); at += 34 + ctx.measureText(name).width;
    }
  }
}
