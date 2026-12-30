// What the view shows, worked out from the settings (store.view), the running model and the document:
// settings that do not fit the model fall back to something that does, without changing the settings.
import { computed } from '../lib.js';
import { view, info, doc, ui, SPECIES_COLORS } from '../store.js';
import { parseColour, COLORMAPS } from './colormaps.js';
import { DIMENSIONS } from './renderer/geometry.js';
import { themeOf } from '../app/themes.js';

/** The modes with their names, as the plots of the package; `when(info)` tells whether a model has something to show. */
export const MODES = [
  { value: 'density', label: 'Density', tip: 'Cells per node', when: () => true },
  { value: 'flux', label: 'Flux', tip: 'Net movement of the cells', when: () => true },
  { value: 'flow', label: 'Flow', tip: 'Net movement as arrows', when: (i) => DIMENSIONS[i.geometry] === 2 },
  { value: 'cells', label: 'Configuration', tip: 'Every cell in its channel', when: () => true },
  { value: 'species', label: 'Types', tip: 'Cell types, mixed by number', when: (i) => i.n_species > 1 },
  { value: 'field', label: 'Field', tip: 'Oxygen, signals, matrix', when: (i) => i.fields.length > 0 },
  { value: 'trait', label: 'Trait', tip: 'Mean trait of the cells', when: (i) => i.traits.length > 0 },
];

/** Fields of directions that count both ways, such as fibres: those that only contact guidance reads. */
export const axes = computed(() => {
  const found = new Set(), others = new Set();
  const walk = (part, cue) => {
    if (!part || typeof part !== 'object') return;
    if (Array.isArray(part)) { for (const one of part) walk(one, cue); return; }
    const own = part.name ?? part.type ?? cue;
    for (const [key, value] of Object.entries(part)) if (key === 'field' && typeof value === 'string') (own === 'contact_guidance' ? found : others).add(value); else walk(value, own);
    if (part.name === 'contact_guidance' && !JSON.stringify(part).includes('"field"')) found.add('director');
  };
  walk(doc.value?.model.dynamics.operators);
  return [...found].filter((name) => !others.has(name));
});

const known = (name, names) => (names.includes(name) ? name : names[0] ?? null);

/** `view` made to fit `info`; pure. */
export function fittingView(settings, model) {
  const d = DIMENSIONS[model.geometry] ?? 2, fields = model.fields.map((f) => f.name);
  const mode = MODES.find((m) => m.value === settings.mode && m.when(model))?.value ?? 'cells';
  let overlay = settings.overlay ?? 'none';
  if (d !== 2 || (['field', 'contours'].includes(overlay) && !fields.length) || (overlay === 'field' && mode === 'field') || (overlay === 'arrows' && mode === 'flow')) overlay = 'none';
  const species = Number.isInteger(settings.species) && settings.species < model.n_species && model.n_species > 1 ? settings.species : null;
  const colouring = settings.colouring === 'trait' && !model.traits.length ? 'species' : settings.colouring ?? 'species';
  const axis = d === 3 && ['x', 'y', 'z'].includes(settings.cut?.axis) ? settings.cut.axis : null, size = axis ? model.dims['xyz'.indexOf(axis)] : 1;
  return { mode, overlay, species, colouring, field: known(settings.field, fields), trait: known(settings.trait, model.traits), cut: axis ? { axis, at: Math.max(0, Math.min(size - 1, Math.round(settings.cut.at ?? size / 2))) } : null, d };
}
/** The colormap of a mode: the user's choice, or one that suits it. */
export function colormapOf(settings, mode, { d = 2, species = null, S = 1, paper = false } = {}) {
  const chosen = settings.colormaps?.[mode] ?? null;
  if (chosen && COLORMAPS[chosen] && COLORMAPS[chosen].kind !== 'cyclic' && !(chosen === 'sides' && d > 1)) return chosen;
  if (mode === 'flux' && d === 1) return 'sides';
  if (mode === 'density') return S === 1 || species !== null ? 'glow' : 'magma';
  if (mode === 'flow' && (S === 1 || species !== null)) return 'glow';
  return mode === 'field' ? 'ocean' : 'viridis';
}

export const speciesList = computed(() => {
  const own = doc.value?.studio?.species ?? [];
  return Array.from({ length: info.value?.n_species ?? own.length }, (_, i) => ({ name: own[i]?.name || `type ${'ABCDEFGH'[i] ?? i + 1}`, color: own[i]?.color || SPECIES_COLORS[i % SPECIES_COLORS.length] }));
});
/** `fittingView` of the model that runs, or null. */
export const fitting = computed(() => (info.value ? fittingView(view.value, info.value) : null));
/** Whether the cells are painted on a light ground: white, for print, or the sheet of a painted design. */
export const paper = computed(() => view.value.background === 'bright' || !!themeOf(ui.value.theme).paper);
/** What the renderer is told (renderer.js, `setLook`). */
export const look = computed(() => {
  const now = fitting.value; if (!now) return null;
  const settings = view.value, S = info.value.n_species, mapped = now.mode === 'cells' ? 'trait' : now.mode;
  return { ...now, axes: axes.value, paper: paper.value, stage: parseColour(themeOf(ui.value.theme).field), smooth: !!settings.smooth, channels: settings.channels !== false, ranges: settings.ranges ?? {}, palette: speciesList.value.map((s) => parseColour(s.color)),
    colormap: colormapOf(settings, mapped, { d: now.d, species: now.species, S, paper: paper.value }), fieldmap: colormapOf(settings, 'field', { d: now.d }) };
});
/** Names for the scale `key` of the renderer: `density`, `density:1`, `flux`, `field:oxygen`, `trait:kappa`. */
export function scaleLabel(key) {
  const [kind, name] = (key ?? '').split(/:(.*)/s);
  if (kind === 'density') return name === undefined ? 'cells per node' : `${speciesList.value[Number(name)]?.name ?? 'cells'} per node`;
  if (kind === 'flux') return info.value?.geometry === 'lin' ? 'net flux (left – right)' : 'net flux';
  return kind === 'trait' ? `mean ${name}` : name ?? '';
}
