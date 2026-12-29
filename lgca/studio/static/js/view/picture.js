// The legend of a picture: colour bars, the direction wheel, the types of cells (press.js puts the picture together).
import { toHex, directionColour, spaceColour, onPaper, parseColour } from './colormaps.js';
import { speciesList, scaleLabel } from './look.js';
import { formatNumber } from '../ui.js';

/** A round picture: `colour(right, up, r)` gives [r, g, b] for a point of the unit disc. */
function drawDisc(ctx, x, y, radius, colour) {
  const size = Math.max(1, Math.ceil(radius * 2 * (ctx.getTransform().a || 1))), image = new ImageData(size, size), half = size / 2;
  for (let j = 0; j < size; j += 1) for (let i = 0; i < size; i += 1) {
    const dx = (i + 0.5 - half) / half, dy = -(j + 0.5 - half) / half, r = Math.hypot(dx, dy), at = 4 * (j * size + i); if (r > 1) continue;
    const c = colour(dx, dy, r); for (let n = 0; n < 3; n += 1) image.data[at + n] = c[n]; image.data[at + 3] = 255 * Math.min(1, (1 - r) * half);
  }
  const canvas = document.createElement('canvas'); canvas.width = canvas.height = size; canvas.getContext('2d').putImageData(image, 0, 0);
  ctx.drawImage(canvas, x - radius, y - radius, 2 * radius, 2 * radius);
}
/** The direction wheel: hue is the direction, brightness the strength. */
export const drawWheel = (ctx, x, y, radius, paper) => drawDisc(ctx, x, y, radius, (dx, dy, r) => {
  const k = paper ? 0.86 : 0.3 + 0.7 * r ** 0.7, veil = paper ? 0.25 + 0.75 * r : 1;
  return directionColour(Math.atan2(dy, dx)).map((v) => 255 * (1 - veil) + v * k * veil);
});
/** The directions in space as a ball that is turned like the lattice: each point has the colour of the way out from
 *  the middle. `axes`: right, up and towards the eye (OrbitCamera); `far`: the half of the ball that faces away. */
export const drawBall = (ctx, x, y, radius, paper, [right, up, back], far = false) => drawDisc(ctx, x, y, radius, (dx, dy, r) => {
  const depth = Math.sqrt(Math.max(0, 1 - r * r)) * (far ? -1 : 1);
  return spaceColour([dx * right[0] + dy * up[0] + depth * back[0], dx * right[1] + dy * up[1] + depth * back[1], dy * up[2] + depth * back[2]], 1, paper);
});

/** 'oxygen: a line every 0.1, from 0 to 1' */
export const linesLabel = ({ type, axis, key, range, every }) => (type === 'arrows' ? `${axis ? 'lines' : 'arrows'}: direction of ${scaleLabel(key)}` : `${scaleLabel(key)}: a line every ${formatNumber(every, 3)}, from ${formatNumber(range[0], 3)} to ${formatNumber(range[1], 3)}`);

const keysOf = (legend) => speciesList.value.filter((_, i) => legend.only === undefined || legend.only === null || legend.only === i);
/** How the parts of a legend share the width: `[{part, height, items}]`, the types of cells in as many lines as they need. */
export function legendRows(ctx, parts, width, font) {
  const rows = []; ctx.font = `500 12px ${font}`;
  parts.forEach((part, index) => {
    if (['bar', 'wheel', 'ball'].includes(part.type)) { rows.push({ part: index, height: 40 }); return; }
    if (part.type === 'lines' || part.type === 'arrows') { rows.push({ part: index, height: 20 }); return; }
    let items = [], used = 0;
    for (const item of keysOf(part)) {
      const size = 32 + ctx.measureText(item.name).width;
      if (items.length && used + size > width) { rows.push({ part: index, height: 20, items }); items = []; used = 0; }
      items.push({ ...item, at: used }); used += size;
    }
    if (items.length) rows.push({ part: index, height: 20, items });
  });
  return rows;
}

export function drawLegend(ctx, legend, row, { x, y, width, paper, strong, weak, font, axes }) {
  ctx.font = `500 12px ${font}`; ctx.fillStyle = weak; ctx.textBaseline = 'middle'; ctx.textAlign = 'left';
  if (legend.type === 'bar') {
    const gradient = ctx.createLinearGradient(x, 0, x + width, 0); legend.colours.forEach((c, i) => gradient.addColorStop(i / (legend.colours.length - 1), toHex(c)));
    ctx.fillStyle = gradient; ctx.fillRect(x, y, width, 10); ctx.strokeStyle = paper ? 'rgba(40,60,75,.5)' : 'rgba(170,200,215,.35)'; ctx.lineWidth = 0.75; ctx.strokeRect(x, y, width, 10);
    const [low, high] = legend.range.map((v) => formatNumber(v, 3)), free = width - ctx.measureText(low).width - ctx.measureText(high).width - 16;
    ctx.fillStyle = strong; ctx.fillText(low, x, y + 21); ctx.textAlign = 'right'; ctx.fillText(high, x + width, y + 21);
    ctx.fillStyle = weak; ctx.textAlign = 'center'; ctx.fillText(scaleLabel(legend.key), x + width / 2, y + 21, Math.max(40, free)); ctx.textAlign = 'left';
  } else if (legend.type === 'lines' || legend.type === 'arrows') ctx.fillText(linesLabel(legend), x, y + 7);
  else if (legend.type === 'wheel') {
    drawWheel(ctx, x + 15, y + 13, 15, paper); ctx.fillStyle = weak; ctx.fillText('colour: direction of movement', x + 40, legend.range ? y + 5 : y + 13);
    if (legend.range) ctx.fillText(`${paper ? 'saturation' : 'brightness'}: strength, up to ${formatNumber(legend.range[1], 3)}`, x + 40, y + 21);
  } else if (legend.type === 'ball') {        // a picture cannot be turned: both halves of the ball
    drawBall(ctx, x + 15, y + 13, 15, paper, axes); drawBall(ctx, x + 51, y + 13, 15, paper, axes, true);
    ctx.fillText('direction: towards you, away', x + 76, y + 5); ctx.fillText(legend.range ? `grey: balanced; strongest: ${formatNumber(legend.range[1], 3)}` : 'grey: resting', x + 76, y + 21);
  } else for (const { name, color, at } of row.items) {
    const c = parseColour(color); ctx.fillStyle = toHex(paper ? onPaper(c) : c); ctx.beginPath(); ctx.arc(x + at + 5, y + 7, 5, 0, 2 * Math.PI); ctx.fill();
    ctx.fillStyle = strong; ctx.fillText(name, x + at + 16, y + 8);
  }
}
