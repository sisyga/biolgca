// What the tools share: which one is in hand, the brush, the node under the magnifier.
import { signal, batch } from '../../lib.js';

/** 'pointer' | 'inspect' | 'cells' | 'erase' | 'field' */
export const active = signal('pointer');

const KEY = 'studio.brush';
const saved = () => { try { return JSON.parse(localStorage.getItem(KEY)) || {}; } catch { return {}; } };

/** The brush. `radius` counts node spacings. `mode` is for fields: 'set', 'add'; for vector fields 'angle', else along the stroke. */
export const brush = signal({ radius: 2, species: 0, channels: 'all', amount: 1, field: null, value: 1, mode: 'set', soft: true, angle: 0, strength: 1, ...saved() });
export function setBrush(changes) {
  brush.value = { ...brush.value, ...changes };
  localStorage.setItem(KEY, JSON.stringify(brush.value));
}

/** While the start of the model is drawn (drawing.js): `{ready(), keep({tool, field})}`, else null. */
export const keeper = signal(null);

/** The node that the inspector follows, or null. */
export const inspected = signal(null);
/** One step taken apart (js/view/tools/anatomy.js), or null. */
export const anatomy = signal(null);

export function pick(name) {
  batch(() => { active.value = active.value === name && name !== 'pointer' ? 'pointer' : name; });
}
