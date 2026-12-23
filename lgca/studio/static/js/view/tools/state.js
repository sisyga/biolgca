// What the tools share: which one is in hand, the brush, the node under the magnifier.
import { signal, computed, batch } from '../../lib.js';
import { info } from '../../store.js';
import { fitting } from '../look.js';
import { near } from '../stage.js';

/** 'pointer' | 'inspect' | 'draw' | 'erase' */
export const active = signal('pointer');
/** Whether the tool in hand changes the cells or fields. */
export const painting = computed(() => active.value === 'draw' || active.value === 'erase');

/** What a stroke changes: what the view shows. `number` of cells, `direction` of the cells, single `channels`, a `field`, a `trait`. */
export const medium = computed(() => ({ density: 'number', species: 'number', flux: 'direction', flow: 'direction', cells: 'channels', field: 'field', trait: 'trait' })[fitting.value?.mode] ?? null);
/** The field on view, `{name, vector}`, or null. */
export const canvasField = computed(() => (medium.value === 'field' ? info.value?.fields.find((item) => item.name === fitting.value.field) ?? null : null));

const KEY = 'studio.drawing';
const saved = () => { try { return JSON.parse(localStorage.getItem(KEY)) || {}; } catch { return {}; } };

/** The brush. `sizes`: radius in node spacings for every medium; `amount`: cells per node, null: half of the channels;
 *  `headings`: for flux and flow the number of a channel, or 'stroke'; `values`: `field:oxygen`, `trait:kappa` -> number. */
export const brush = signal({ species: 0, amount: null, soft: true, strength: 1, eraseSpecies: null, ...saved(), values: {}, sizes: { number: 2, direction: 2, channels: 0, far: 2, field: 3, trait: 2, ...saved().sizes }, headings: { flux: 0, flow: 'stroke', field: 'stroke', ...saved().headings } });
export function setBrush(changes) {
  brush.value = { ...brush.value, ...changes };
  localStorage.setItem(KEY, JSON.stringify(brush.value));
}

/** Channels too small to be told apart are drawn node by node, with a size of its own. */
const sizeKey = () => (medium.value === 'channels' && !near.value ? 'far' : medium.value ?? 'number');
export const radius = computed(() => brush.value.sizes[sizeKey()]);
export const setRadius = (size) => setBrush({ sizes: { ...brush.value.sizes, [sizeKey()]: size } });
/** The brush changes one channel at a time. */
export const single = computed(() => medium.value === 'channels' && near.value && radius.value === 0);

/** While the start of the model is drawn (drawing.js): `{ready(), keep(what)}`, else null. */
export const keeper = signal(null);

/** The node that the inspector follows, or null. */
export const inspected = signal(null);
/** One step taken apart (js/view/tools/anatomy.js), or null. */
export const anatomy = signal(null);

export function pick(name) {
  batch(() => { active.value = active.value === name && name !== 'pointer' ? 'pointer' : name; });
}
