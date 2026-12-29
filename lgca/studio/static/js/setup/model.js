// What the Setup tab knows about documents, without any drawing: channels and limits, initial states, which
// rules use a field or a trait, and what must follow when the lattice or the kind of cells changes.
import { computed } from '../lib.js';
import { catalogue, edit, undo, series, defaultSpecies, isVectorField, SPECIES_COLORS } from '../store.js';
import { toast } from '../ui.js';
import { carryDims, carryField, carryRegions, exactCells, moreRoom, scaled } from './carry.js';

export const GEOMETRIES = {
  lin: { label: 'Line', d: 1, v: 2, axes: ['Length'], sizes: [100, 300, 1000], max: 20000, default: [200],
    help: '1D: left or right. Good for fronts and for comparing with equations.' },
  square: { label: 'Square', d: 2, v: 4, axes: ['Width', 'Height'], sizes: [40, 80, 160], max: 1000, default: [50, 50],
    help: '2D, four directions. Patterns may line up with the axes.' },
  hex: { label: 'Hexagonal', d: 2, v: 6, axes: ['Width', 'Rows'], sizes: [40, 80, 160], max: 1000, default: [50, 50],
    help: '2D, six directions. The usual choice: least bias by the lattice.' },
  cubic: { label: 'Cubic', d: 3, v: 6, axes: ['x', 'y', 'z'], sizes: [12, 20, 32], max: 120, default: [16, 16, 16],
    help: '3D, six directions along the axes.' },
  moore: { label: '3D, all', d: 3, v: 26, axes: ['x', 'y', 'z'], sizes: [12, 20, 32], max: 120, default: [16, 16, 16],
    help: '3D, 26 directions with diagonals (Moore). The most even, and the slowest.' },
};
export const BOUNDARIES = {
  periodic: { label: 'Periodic', help: 'Cells that leave on one side return on the other. For a piece of a large tissue.' },
  reflecting: { label: 'Reflecting', help: 'Cells bounce back.' },
  absorbing: { label: 'Absorbing', help: 'Cells that cross the edge are lost.' },
};
export const plural = (n, one, many = `${one}s`) => `${count(n)} ${Math.round(n) === 1 ? one : many}`;
export const count = (n) => Math.round(n).toString().replace(/\B(?=(\d{3})+$)/g, ' ');

// ------------------------------------------------------------- lattice and channels

/** The size of the lattice, one number per axis, also if the document gives one number or none. */
export function dimsOf(space) {
  const geometry = GEOMETRIES[space.geometry] ?? GEOMETRIES.hex;
  const { dims } = space;
  if (Array.isArray(dims)) return dims.length === geometry.d ? dims : geometry.default;
  return dims ? Array(geometry.d).fill(dims) : ({ 1: [100], 2: [50, 50], 3: [10, 10, 10] })[geometry.d];
}
export const nodesOf = (space) => dimsOf(space).reduce((product, n) => product * n, 1);
export const familyOf = (state) => (state.identity_based ? (state.volume_exclusion ? 'ib' : 'nove_ib') : state.volume_exclusion ? 'classical' : 'nove');
/** Rest channels; individual cells without volume exclusion always have exactly one. */
export const restOf = (state) => (familyOf(state) === 'nove_ib' ? 1 : state.restchannels);
export const channelCount = (model, channels = 'all') => {
  const v = GEOMETRIES[model.space.geometry].v, rest = restOf(model.state);
  if (Array.isArray(channels)) return channels.length;
  return channels === 'rest' ? rest : channels === 'velocity' ? v : v + rest;
};
/** The most cells of one type a node can hold in these channels: Infinity without volume exclusion. */
export const cellLimit = (model, channels) => (model.state.volume_exclusion ? channelCount(model, channels) : Infinity);
export const capacityOf = (model) => model.state.capacity ?? channelCount(model);

// ---------------------------------------------------------------- initial state

/** A place as one fraction per axis, read as on the server: a number counts for every axis, the rest is filled in. */
export const positionOf = (value, d, fill) => Array.from({ length: d }, (_, axis) => finite(Array.isArray(value) ? value[axis] : value, fill));
const finite = (value, fill) => (value === null || value === undefined || !Number.isFinite(Number(value)) ? fill : Number(value));

/** A region with every value it needs: files written by hand may leave some out. */
function regionOf(region, d) {
  const { shape = 'everywhere', species, density, channels } = region ?? {};
  const full = { shape: ['disc', 'rectangle'].includes(shape) ? shape : 'everywhere', species: finite(species, 0), density: finite(density, 0), channels: channels ?? 'all', ...(region?.exact ? { exact: true } : {}) };
  if (full.shape === 'disc') return { ...full, center: positionOf(region.center, d, 0.5), radius: finite(region.radius, 0.1) };
  if (full.shape === 'everywhere') return full;
  const from = positionOf(region.from, d, 0), to = positionOf(region.to, d, 1);
  return { ...full, from: from.map((v, axis) => Math.min(v, to[axis])), to: to.map((v, axis) => Math.max(v, from[axis])) };
}

/**
 * How the cells start: `{regions}`, `{array}` (an array kept by the server) or `{initializer}`. The short
 * forms of model files (a density, the initializer "region") are read as the regions they mean.
 */
export function startOf(model) {
  const { state, space } = model, species = state.n_species;
  const everywhere = (density) => Array.from({ length: species }, (_, index) => ({ shape: 'everywhere', species: index, density: density / species, channels: 'all' }));
  if (state.nodes?.$pattern === 'cells') return { regions: (state.nodes.regions ?? []).map((region) => regionOf(region, GEOMETRIES[space.geometry].d)) };
  if (state.nodes) return { array: state.nodes };
  if (state.initializer?.name === 'region') {
    const dims = dimsOf(space), { extent, placement = 'center', density = 1 } = state.initializer.parameters ?? {};
    const sizes = Array.isArray(extent) ? extent : dims.map(() => extent);
    const first = dims.map((n, axis) => (placement === 'corner' || (placement === 'left' && axis === 0) ? 0 : Math.floor((n - sizes[axis]) / 2)));
    return { regions: everywhere(density).map((region) => ({ ...region, shape: 'rectangle', from: first.map((v, i) => v / dims[i]), to: first.map((v, i) => (v + sizes[i]) / dims[i]) })) };
  }
  if (state.initializer) return { initializer: state.initializer };
  return { regions: everywhere(state.density ?? 0.1) };
}

/** Writes regions into the document; one type of cell everywhere stays the plain `density` of a model file. */
export function writeStart(draft, regions) {
  const { state } = draft.model;
  state.initializer = null;
  const [only] = regions;
  if (regions.length === 1 && state.n_species === 1 && only.shape === 'everywhere' && only.channels === 'all' && !only.exact) { state.nodes = null; state.density = only.density; return; }
  state.density = null;
  state.nodes = { $pattern: 'cells', regions };
}

/** The nodes `[first, end)` between two fractions of an axis with `n` nodes; at least one. */
export function nodeRange(low, high, n) {
  const first = Math.min(Math.max(Math.ceil(low * n - 0.5 - 1e-6), 0), n - 1);
  return [first, Math.max(Math.min(Math.ceil(high * n - 0.5 - 1e-6), n), first + 1)];
}

/** The part of the lattice a region covers, as a fraction of its nodes (roughly, clipped at the edges). */
export function coverage(region, model) {
  const dims = dimsOf(model.space);
  if (region.shape === 'rectangle') return dims.reduce((part, n, axis) => { const [first, end] = nodeRange(region.from[axis], region.to[axis], n); return (part * (end - first)) / n; }, 1);
  if (region.shape !== 'disc') return 1;
  let inside = 0, all = 0;
  const steps = dims.map((n) => Math.min(n, dims.length === 3 ? 16 : 48));
  const walk = (axis, point) => {
    if (axis === dims.length) { all += 1; if (insideRegion(region, point, model)) inside += 1; return; }
    for (let i = 0; i < steps[axis]; i += 1) walk(axis + 1, [...point, (i + 0.5) / steps[axis]]);
  };
  walk(0, []);
  return Math.max(inside, 1e-9) / all;
}

/** Height of a row over the width of a node: rows of a hexagonal lattice are closer together. */
export const rowHeight = (geometry) => (geometry === 'hex' ? Math.sqrt(3) / 2 : 1);
/** Lengths of the lattice in node distances, per axis. */
export const extents = (space) => dimsOf(space).map((n, axis) => (axis === 1 ? n * rowHeight(space.geometry) : n));
/** The length a radius of 1 stands for: the shortest side of the lattice, in node distances. */
export const radiusUnit = (space) => Math.min(...extents(space));

export function insideRegion(region, point, model) {
  if (region.shape === 'everywhere') return true;
  if (region.shape === 'rectangle') return point.every((v, axis) => v >= region.from[axis] && v < region.to[axis]);
  const size = extents(model.space);
  const wrap = model.space.boundary === 'periodic', distance = Math.hypot(...point.map((v, axis) => { const step = v - region.center[axis]; return (wrap ? step - Math.round(step) : step) * size[axis]; }));
  return distance <= Math.max(region.radius * radiusUnit(model.space), 0.5);
}

export const cellsIn = (region, model) => region.density * coverage(region, model) * nodesOf(model.space);
export const expectedCells = (regions, model) => regions.reduce((sum, region) => sum + cellsIn(region, model), 0);

/** How many cells the running model started with, or null if its first step is no longer known. A computed
 *  signal: the panel is drawn again when the number changes, not with every frame. */
export const measuredStart = computed(() => { void series.version.value; return series.steps[0] === 0 ? series.values.cells?.[0] ?? null : null; });

// ----------------------------------------------------- following a change of the model

/** The start of `old` as regions, also of an array that has some `like` it; null if there are none. */
const regionsOf = (model) => startOf(model.state.nodes?.like ? { ...model, state: { ...model.state, nodes: model.state.nodes.like } } : model).regions ?? null;

/**
 * Makes a document consistent after a change of the lattice or the cells; returns what had to change, in words.
 * `old` is the model that the starting cells and fields were made for.
 */
function settle(draft, old, before = old) {
  const notes = [], { space, state } = draft.model, geometry = GEOMETRIES[space.geometry];
  const { d } = geometry, moves = space.geometry !== old.space.geometry;
  if (space.boundary === 'inflow' && d !== 2) { space.boundary = 'reflecting'; notes.push('Inflow needs a 2D lattice: the edges now reflect.'); }
  if (Array.isArray(space.dims) && space.dims.length !== d) space.dims = geometry.default;
  if (space.geometry === 'hex' && space.boundary === 'periodic') {
    const dims = dimsOf(space);
    if (dims[1] % 2) { space.dims = [dims[0], dims[1] + 1]; notes.push(`Periodic hexagonal lattices need an even number of rows: now ${dims[1] + 1}.`); }
  }
  if (state.identity_based && state.n_species > 1) { resizeSpecies(draft, null, 1); }
  if (familyOf(state) === 'nove_ib' && state.restchannels !== 1) state.restchannels = 1;
  if (!state.identity_based && Object.keys(state.traits).length) { notes.push('Traits need individual cells: removed.'); state.traits = {}; }
  // A crowding scale of all channels stays one
  if (moves && state.volume_exclusion && state.capacity !== null && state.capacity === channelCount(old)) state.capacity = channelCount(draft.model);

  // Starting cells
  const dims = dimsOf(space), K = channelCount(draft.model);
  if (state.nodes?.$array) {
    const shape = state.nodes.shape.join(), fits = [[...dims, K].join(), [...dims, state.n_species, K].join()];
    const other = familyOf(state) !== familyOf(old.state) && state.nodes.dtype !== 'bool';
    if (!(state.n_species > 1 ? shape === fits[1] : fits.includes(shape)) || other) {
      if (state.nodes.like?.regions.length && state.nodes.like.regions.every((region) => (region.species ?? 0) < state.n_species)) {
        state.nodes = state.nodes.like;
        notes.push('The starting cells were placed one by one for the old lattice: simple shapes now take their place.');
      } else {
        const cells = measuredStart.peek(), density = cells ? cells / nodesOf(before.space) : 0.2 * channelCount(old);
        state.nodes = null;
        const each = Number(Math.min(density / state.n_species, cellLimit(old) * 0.9).toPrecision(2));
        writeStart(draft, Array.from({ length: state.n_species }, (_, species) => ({ shape: 'everywhere', species, density: each, channels: 'all' })));
        notes.push('The starting cells no longer fit: cells now start everywhere, at about the same density.');
      }
    }
  } else if (state.initializer && moves) writeStart(draft, startOf(old).regions ?? []);
  if (state.nodes?.$pattern === 'cells') state.nodes.regions = carryRegions(startOf({ space: old.space, state }).regions, old, draft.model);
  else if (state.density !== null && state.density !== undefined) state.density = scaled(state.density, moreRoom(old, draft.model), cellLimit(draft.model) * state.n_species, nodesOf(space));

  // Fields and traits given node by node or cell by cell
  const oldD = GEOMETRIES[old.space.geometry].d;
  for (const [name, value] of Object.entries(state.fields)) {
    const next = carryField(value, old, draft.model), vector = isVectorField(value, oldD);
    state.fields[name] = next ?? (vector ? { $pattern: 'direction', angle: 0, strength: 1 } : { $pattern: 'constant', value: 1 });
    if (next === null) notes.push(`The field “${name}” no longer fits: it is now ${vector ? 'one direction' : 'the same'} everywhere.`);
  }
  if (['nodes', 'density', 'initializer'].some((key) => JSON.stringify(state[key]) !== JSON.stringify(old.state[key]))) {
    const cells = state.nodes?.$pattern === 'cells' ? exactCells(state.nodes.regions, draft.model) : null;
    for (const [name, value] of Object.entries(state.traits)) if (value?.$array && value.shape[0] !== cells) { state.traits[name] = 1; notes.push(`The trait “${name}” had one value per cell: it is now 1 for all.`); }
  }
  return notes;
}

// The model as it was before its lattice was changed, for as long as nothing else about its start is changed. The
// next lattice takes its start from there: from 2D over 1D to 3D as from 2D to 3D, and back to 2D as it was.
let origin = null;  // {model, key}
const keyOf = (model) => JSON.stringify([model.description.title, model.space, model.state]);
const originOf = (model) => (origin?.key === keyOf(model) ? origin.model : model);

/** Another geometry for the model, with a size that suits its start; `standard`: the usual size of that geometry. */
export function toGeometry(model, geometry, standard) {
  const old = originOf(model);
  return { ...model.space, geometry, dims: carryDims(geometry, GEOMETRIES[geometry].d === dimsOf(model.space).length ? model : old, regionsOf(old), standard) };
}

/** `edit` for changes of the lattice, the cells or their start: keeps the document consistent and says so. */
export function change(label, make, options) {
  let notes = [];
  edit(label, (draft) => {
    const before = structuredClone(draft.model), extra = make(draft), same = (part) => JSON.stringify(draft.model[part]) === JSON.stringify(before[part]);
    const lattice = !same('space') && same('state'), old = lattice ? structuredClone(originOf(before)) : before;
    if (lattice) draft.model.state = structuredClone(old.state);
    notes = [...(Array.isArray(extra) ? extra : []), ...settle(draft, old, before)];
    if (lattice) origin = { model: old, key: keyOf(draft.model) };
  }, options);
  if (notes.length) toast(notes.join(' '), { level: 'warning', duration: 9000, action: { label: 'Undo', onClick: undo } });
}

// ----------------------------------------------------------------------- rules

const ruleInfo = (name) => catalogue.value?.rules.find((rule) => rule.name === name);
const blockInfo = (type) => catalogue.value?.blocks?.blocks?.find((block) => block.type === type);
/** Cues and the rules they make share one entry in the catalogue. */
const termsOf = (rule) => rule.terms ?? rule.parameters?.terms ?? [];

export function ruleTitle(rule) {
  if (rule._label) return rule._label;
  if (rule.parameters?.title) return rule.parameters.title;
  const terms = termsOf(rule).map((term) => term.parameters?.title ?? ruleInfo(term.name)?.title ?? term.name);
  return ruleInfo(rule.name)?.title ?? (terms.length ? terms.join(' + ') : rule.name ?? 'Rule');
}

function blockFamilies(value, found = []) {
  if (Array.isArray(value)) value.forEach((item) => blockFamilies(item, found));
  else if (value && typeof value === 'object') {
    if (value.block) { const { families } = blockInfo(value.block) ?? {}; if (families) found.push(families); }
    Object.values(value).forEach((item) => blockFamilies(item, found));
  }
  return found;
}

const TYPES_ALLOWED = { one: (n) => n === 1, two: (n) => n === 2, 'one or two': (n) => n <= 2, several: (n) => n > 1 };

/** The rules (not muted) that do not work with a kind of cells or a number of types. */
export function unsupported(model, kind, n_species = model.state.n_species) {
  return model.dynamics.operators.filter((rule) => {
    if (rule._muted) return false;
    const entries = [rule, ...termsOf(rule)];
    return entries.some((entry) => {
      const known = ruleInfo(entry.name);
      if (known?.families && !known.families.includes(kind)) return true;
      if (known?.species && !(TYPES_ALLOWED[known.species]?.(n_species) ?? true)) return true;
      return blockFamilies(entry.parameters?.program).some((families) => !families.includes(kind));
    });
  });
}

const FIELD_KEYS = new Set(['field', 'fields', 'production', 'advection', 'signal', 'director', 'velocity', 'chemoattractant']);
const TEXT_KEYS = new Set(['name', 'title', 'text', 'block', 'channels', 'solver', 'sampler', 'type', 'boundary', 'distribution', 'op', 'where', 'into', 'model', 'field', '_id', '_label']);

/** Calls `each(name)` for every use of a field or trait name in a rule and writes back what it returns. */
function visitNames(value, kind, each, types = {}) {
  if (Array.isArray(value)) { value.forEach((item, index) => { if (typeof item !== 'string') visitNames(item, kind, each); else if (types.list) value[index] = each(item); }); return; }
  if (!value || typeof value !== 'object') return;
  const program = value.block ? Object.fromEntries((blockInfo(value.block)?.arguments ?? []).map((argument) => [argument.name, argument.type])) : null;
  const known = program ?? Object.fromEntries((ruleInfo(value.name)?.parameters ?? []).map((parameter) => [parameter.name, parameter.type]));
  for (const [key, item] of Object.entries(value)) {
    if (key.startsWith('_') || key === 'block') continue;
    const type = known[key] ?? types[key];
    const names = kind === 'field'
      ? (type ? ['field', 'vector_field', 'advection'].includes(type) || (program === null && FIELD_KEYS.has(key)) : FIELD_KEYS.has(key))
      : (type ? ['trait', 'probability', ...(program ? [] : ['number', 'integer', 'json'])].includes(type) : !program && !TEXT_KEYS.has(key));
    if (typeof item === 'string') { if (names) value[key] = each(item); continue; }
    if (kind === 'trait' && ['mutation', 'traits'].includes(key) && item && !Array.isArray(item)) {
      value[key] = Object.fromEntries(Object.entries(item).map(([trait, effect]) => [each(trait), effect]));
    } else visitNames(item, kind, each, key === 'parameters' ? { ...known } : { list: names });
  }
}

/** Rules that use the field or trait `name`. */
export function usesOf(model, kind, name) {
  return model.dynamics.operators.filter((rule) => {
    let used = false;
    visitNames(structuredClone(rule), kind, (found) => { used ||= found === name; return found; });
    return used;
  });
}
export function renameUses(draft, kind, from, to) {
  for (const rule of draft.model.dynamics.operators) visitNames(rule, kind, (found) => (found === from ? to : found));
}
/** Names of traits that rules ask for although the model has none of that name (individual cells only). */
export function missingTraits(model) {
  const has = new Set(Object.keys(model.state.traits)), missing = new Set();
  const look = (value, types) => {
    for (const [key, item] of Object.entries(value ?? {})) if (typeof item === 'string' && ['trait', 'probability'].includes(types[key]) && !has.has(item) && /^[A-Za-z_]\w*$/.test(item)) missing.add(item);
  };
  for (const rule of model.dynamics.operators) for (const entry of [rule, ...termsOf(rule)]) {
    look(entry.parameters, Object.fromEntries((ruleInfo(entry.name)?.parameters ?? []).map((parameter) => [parameter.name, parameter.type])));
  }
  return [...missing];
}
/** The rule that changes a field over time, if any. */
export const pdeOf = (model, name) => model.dynamics.operators.find((rule) => rule.name === 'pde' && rule.parameters?.field === name);

// -------------------------------------------------------------------- types of cells

/**
 * Sets the number of types of cells to `size`, without the type `removed` if given. Rules follow: values
 * given per type lose or gain an entry, references move up. Rules only about the removed type are switched
 * off; returns their names in words.
 */
export function resizeSpecies(draft, removed, size) {
  const { state, dynamics } = draft.model, before = state.n_species, off = [];
  const moved = (index) => (removed !== null && index === removed ? null : removed !== null && index > removed ? index - 1 : index < size ? index : null);
  const perType = (list, fill) => { const kept = list.filter((_, index) => moved(index) !== null); while (kept.length < size) kept.push(structuredClone(fill ?? kept.at(-1))); return kept; };
  const LOST = Symbol('lost');
  const reference = (value) => {
    if (typeof value === 'number') return moved(value) ?? LOST;
    if (Array.isArray(value)) { const kept = value.map((index) => moved(index)).filter((index) => index !== null); return kept.length ? kept : LOST; }
    return value;
  };
  let lost = false;
  const walk = (value) => {
    if (Array.isArray(value)) return value.map(walk);
    if (!value || typeof value !== 'object') return value;
    if (Array.isArray(value.cells)) {  // what each type makes and uses in a field rule: the entries of the lost type go
      const cells = value.cells.filter((item) => item?.species === null || item?.species === undefined || reference(item.species) !== LOST);
      return { ...walk({ ...value, cells: undefined }), cells: cells.map(walk) };
    }
    const types = value.block ? Object.fromEntries((blockInfo(value.block)?.arguments ?? []).map((argument) => [argument.name, argument.type])) : {};
    const next = {};
    for (const [key, item] of Object.entries(value)) {
      if (item !== null && (['species', 'to_species', 'from_species'].includes(key) || ['species', 'species_list'].includes(types[key]))) {
        const now = reference(item);
        if (now === LOST) { lost = true; next[key] = null; } else next[key] = now;
      } else next[key] = walk(item);
    }
    return next;
  };
  dynamics.operators = dynamics.operators.map((rule) => {
    lost = false;
    const types = Object.fromEntries((ruleInfo(rule.name)?.parameters ?? []).map((parameter) => [parameter.name, parameter.type]));
    const next = walk(rule);
    if (next.terms?.length > 1 && lost) {  // a combination of cues goes on with the terms that are left
      const kept = rule.terms.filter((term) => term.species === null || term.species === undefined || reference(term.species) !== LOST);
      if (kept.length && kept.length < rule.terms.length) { lost = false; Object.assign(next, walk({ ...rule, terms: kept })); }
    }
    for (const [name, item] of Object.entries(next.parameters ?? {})) {
      if (!Array.isArray(item) || ['program', 'cells', 'reactions', 'advection', 'species', 'terms'].includes(name) || types[name] === 'species_list') continue;
      if (types[name] === 'rates' || (item.length === before && item.every((row) => Array.isArray(row) && row.length === before))) next.parameters[name] = perType(item.map((row) => perType(row, 0)), Array(size).fill(0));
      else if (item.length === before && !item.some(Array.isArray)) next.parameters[name] = size === 1 ? perType(item)[0] : perType(item);
    }
    if (lost && !rule._muted) { next._muted = true; off.push(ruleTitle(rule)); }
    return next;
  });
  const start = startOf(draft.model);
  state.n_species = size;
  if (start.regions) {
    const kept = start.regions.flatMap((region) => { const species = moved(region.species ?? 0); return species === null ? [] : [{ ...region, species }]; });
    for (let index = before; index < size; index += 1) if (kept[0]) kept.push({ ...structuredClone(kept[0]), species: index });
    writeStart(draft, kept);
  }
  const names = draft.studio.species.filter((_, index) => moved(index) !== null).map((item) => (before === 1 && size > 1 && item.name === 'cells' ? { ...item, name: defaultSpecies(0, size).name } : item));
  while (names.length < size) {
    const fresh = defaultSpecies(names.length, size);
    const free = SPECIES_COLORS.find((color) => !names.some((item) => item.color.toLowerCase() === color)) ?? fresh.color;
    names.push({ ...fresh, color: free });
  }
  draft.studio.species = names;
  return off.length ? [`Switched off, because ${off.length > 1 ? 'they were' : 'it was'} about the removed type: ${off.map((name) => `“${name}”`).join(', ')}.`] : [];
}

