// What a brush paints must be in sight: a field appears below the cells, a vector field with arrows, and a
// 3D lattice is cut open so that there is a plane to paint on. The view returns to what it was afterwards.
import { html, effect, untracked, useEffect, useRef } from '../../lib.js';
import { info, view, setView } from '../../store.js';
import { stage } from '../stage.js';
import { active, brush } from './state.js';
import { indexOf, nodeCount } from './geometry.js';

/** What the view needs for the tool in hand, beyond what it shows: changes for `setView`, or null. */
function needed(tool, lattice, now) {
  const changes = {}, d = lattice.dims.length, { field } = brush.value;
  if (tool === 'field' && lattice.fields.some((item) => item.name === field)) {
    const seen = now.mode === 'field' || (d === 2 && now.overlay === 'field');
    if (!seen) Object.assign(changes, d === 2 ? { overlay: 'field' } : { mode: 'field' });
    if (!seen || now.field !== field) changes.field = field;
  }
  if (d === 3 && ['cells', 'field'].includes(tool) && !now.cut) changes.cut = { axis: 'y', at: Math.floor(lattice.dims[1] / 2) };
  return Object.keys(changes).length ? changes : null;
}

let before = null;   // {what the view was} for the keys that were changed here
effect(() => {
  const lattice = info.value, tool = active.value; void brush.value.field;
  if (lattice) untracked(() => {
    if (['cells', 'erase', 'field'].includes(tool)) {
      const now = view.value, changes = needed(tool, lattice, now);
      if (!changes) return;
      before = { ...Object.fromEntries(Object.keys(changes).filter((key) => key !== 'field').map((key) => [key, now[key]])), ...before };
      setView(changes);
    } else if (before) { setView(before); before = null; }
  });
});

const vectors = () => active.value === 'field' && info.value?.dims.length === 2 && !!info.value.fields.find((item) => item.name === brush.value.field)?.vector;

/** The arrows of a vector field while it is painted, on a layer of their own. */
export function FieldArrows() {
  const canvas = useRef(null), wanted = vectors();
  useEffect(() => {
    if (!wanted) return undefined;
    let request = 0, drawn = '', last = null;
    const draw = () => {
      request = requestAnimationFrame(draw);
      const lattice = info.value, layer = canvas.current, data = stage.shown.value?.fields?.[brush.value.field]?.data, nodes = nodeCount(lattice.dims);
      const a = stage.nodeCenter(0), b = stage.nodeCenter(nodes - 1); if (!layer || !data || !a || !b || data.length < 2 * nodes) return;
      const { clientWidth: w, clientHeight: h } = layer, dpr = devicePixelRatio || 1, now = [a.x, a.y, b.x, b.y, w, h, dpr].join();
      if (now === drawn && data === last) return;
      drawn = now; last = data; layer.width = w * dpr; layer.height = h * dpr;
      const ctx = layer.getContext('2d'), every = Math.max(1, Math.ceil(17 / a.size)), reach = 0.42 * Math.min(34, every * a.size), [lx, ly] = lattice.dims;
      let most = 0; for (let i = 0; i < nodes; i += 1) most = Math.max(most, Math.hypot(data[2 * i], data[2 * i + 1])); if (!most) return;
      ctx.scale(dpr, dpr); ctx.strokeStyle = getComputedStyle(layer).color; ctx.lineWidth = 1.4; ctx.lineCap = 'round'; ctx.lineJoin = 'round'; ctx.beginPath();
      for (let x = Math.floor(every / 2) % lx; x < lx; x += every) for (let y = Math.floor(every / 2) % ly; y < ly; y += every) {
        const node = indexOf([x, y], lattice.dims), at = stage.nodeCenter(node), u = data[2 * node], v = data[2 * node + 1], length = Math.hypot(u, v);
        if (length < 0.02 * most || at.x < 0 || at.y < 0 || at.x > w || at.y > h) continue;
        const dx = (u / most) * reach, dy = (-v / most) * reach, tip = [at.x + dx, at.y + dy], head = 0.45;
        ctx.moveTo(at.x - dx, at.y - dy); ctx.lineTo(...tip);
        ctx.moveTo(tip[0] - head * (dx + 0.7 * dy), tip[1] - head * (dy - 0.7 * dx)); ctx.lineTo(...tip); ctx.lineTo(tip[0] - head * (dx - 0.7 * dy), tip[1] - head * (dy + 0.7 * dx));
      }
      ctx.stroke();
    };
    draw();
    return () => cancelAnimationFrame(request);
  }, [wanted]);
  return wanted ? html`<canvas class="field-arrows" ref=${canvas} aria-hidden="true"></canvas>` : null;
}
