// What a brush paints must be in sight: a field appears below the cells, and a
// 3D lattice is cut open so that there is a plane to paint on. The view returns to what it was afterwards.
import { effect, untracked } from '../../lib.js';
import { info, view, setView } from '../../store.js';
import { active, brush } from './state.js';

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
