// What a worked example needs of the model: types of cells with names, colours and a start, rest channels,
// fields, traits, single cells. `fit` changes a draft of the document and names what the model has; the
// library of rules and the menu "Start from…" of the builder both use it.
import { catalogue, isVectorField, view, setView, SPECIES_COLORS, GEOMETRY } from '../store.js';
import { capacityOf, cellLimit, familyOf, resizeSpecies, startOf, writeStart } from '../setup/model.js';
import { blockTable, walk } from './program.js';

/** Names that nobody chose: a rule that knows better may change them. */
const UNNAMED = /^(cells|type [A-H1-9])$/i;

/** The regions of the start of a type in a document: a `filling` (share of a full node) becomes a density. */
const regionsOf = (model, species, start = []) => start.map(({ filling, ...region }) => ({ ...region, species, density: Math.max(0.1, Number(Math.min(filling * capacityOf(model), cellLimit(model, region.channels)).toPrecision(2))) }));

/** Whether the first type leaves a start all over the lattice, since the rule is about a colony. */
function moves(model, wanted) {
  const { regions } = startOf(model), first = regions?.filter((region) => region.species === 0) ?? [];
  return first.length === 1 && first[0].shape === 'everywhere' && !!wanted[0]?.start?.length && wanted[0].start.every((region) => region.shape !== 'everywhere');
}

/**
 * Give the model the cell types `wanted`: `[{name, color, start: [regions]}]`. Types that the user has named
 * keep their names and their start; new ones and those without a name of their own get what the rule says.
 */
export function giveTypes(draft, wanted = []) {
  const { state } = draft.model, before = state.n_species, given = draft.studio.species.map((item) => !UNNAMED.test(item.name));
  if (!wanted.length || state.identity_based) return;
  if (wanted.length > before) resizeSpecies(draft, null, wanted.length);
  const { regions } = startOf(draft.model), species = draft.studio.species;
  let starts = regions ?? null;
  wanted.forEach((type, index) => {
    if (given[index]) return;
    const color = species.some((item, other) => other !== index && item.color.toLowerCase() === type.color) ? SPECIES_COLORS.find((free) => !species.some((item) => item.color.toLowerCase() === free)) ?? type.color : type.color;
    Object.assign(species[index], { name: type.name, color });
    if (!starts || (index === 0 && before === 1 && !moves(draft.model, wanted))) return;  // the cells that are there stay where they are
    const own = starts.filter((region) => region.species === index);
    if (index >= before || own.every((region) => region.shape === 'everywhere')) starts = [...starts.filter((region) => region.species !== index), ...regionsOf(draft.model, index, type.start)];
  });
  // an example that starts one type everywhere needs room for the others, and enough cells that they meet
  const first = starts?.filter((region) => region.species === 0) ?? [], [wish] = regionsOf(draft.model, 0, wanted[0].start);
  if (!given[0] && wish && first.length === 1 && first[0].shape === 'everywhere' && (first[0].density < wish.density / 3 || first[0].density > 0.7 * capacityOf(draft.model))) first[0].density = wish.density;
  if (starts) writeStart(draft, starts);
}

/** Show the cells in the colours of their types, unless the view does so already. */
export function showTypes() {
  if (view.value.mode !== 'species') setView({ mode: 'cells', colouring: 'species' });
}

/** Fields that the program changes: these are its own, while one that it only reads may be any of the model. */
function writes(program, table) {
  const written = new Set();
  walk(program, (block) => { if (table[block.block]?.shape === 'statement') for (const argument of table[block.block].arguments) if (argument.type === 'field') written.add(block[argument.name]); });
  return written;
}

/** Gives the names that a template uses for fields other names, where the model has a field that will do. */
function fieldNamesFor(template, state, d) {
  const { needs = {} } = template, written = writes(template.program, blockTable(catalogue.value?.blocks)), names = {};
  for (const [wanted, vector] of [...(needs.fields ?? []).map((name) => [name, false]), ...(needs.vector_fields ?? []).map((name) => [name, true])]) {
    const suits = Object.keys(state.fields ?? {}).filter((name) => isVectorField(state.fields[name], d) === vector && !Object.values(names).includes(name));
    if (suits.includes(wanted)) names[wanted] = wanted;
    else if (suits.length && !written.has(wanted)) names[wanted] = suits[0];
    else {
      let free = wanted;
      for (let count = 2; free in (state.fields ?? {}); count += 1) free = `${wanted}${count}`;
      names[wanted] = free;
    }
  }
  return names;
}

const single = (needs) => !!needs.families?.length && needs.families.every((name) => name.endsWith('ib'));
const counted = (needs) => !!needs.families?.length && !needs.families.some((name) => name.endsWith('ib'));

/** Change the draft so that the template works in it; answers its program with the names of this model. */
export function fit(draft, template) {
  const { needs = {} } = template, { state } = draft.model, d = GEOMETRY[draft.model.space.geometry]?.d ?? 2;
  if (single(needs) && state.n_species === 1) state.identity_based = true;
  if (counted(needs) && state.identity_based) { state.identity_based = false; state.traits = {}; }
  if ((needs.restchannels ?? 0) > state.restchannels) state.restchannels = needs.restchannels;
  if (needs.species?.length) giveTypes(draft, needs.species);
  else if ((needs.n_species ?? 1) > state.n_species && !state.identity_based) resizeSpecies(draft, null, needs.n_species);
  const names = fieldNamesFor(template, state, d), table = blockTable(catalogue.value?.blocks);
  for (const [wanted, name] of Object.entries(names)) {
    const vector = (needs.vector_fields ?? []).includes(wanted);
    (state.fields ||= {})[name] ??= structuredClone(needs.starts?.[wanted] ?? (vector ? { $pattern: 'direction', angle: 0, strength: 1 } : { $pattern: 'gradient', axis: 0, from: 0, to: 1 }));
  }
  for (const [name, start] of Object.entries(needs.traits ?? {})) (state.traits ||= {})[name] ??= start;
  const program = structuredClone(template.program ?? []);
  walk(program, (block) => { for (const argument of table[block.block]?.arguments ?? []) if (['field', 'vector_field'].includes(argument.type) && names[block[argument.name]]) block[argument.name] = names[block[argument.name]]; });
  return program;
}

/** Why a template cannot be used in this model, or null. */
export function misfit(template, model) {
  const { needs = {} } = template, { state } = model, d = GEOMETRY[model.space.geometry]?.d ?? 2;
  if (needs.dimensions && ![].concat(needs.dimensions).includes(d)) return `Needs a lattice of ${[].concat(needs.dimensions).join(' or ')} dimensions.`;
  if (single(needs) && state.n_species > 1) return 'Follows single cells, which works with one cell type only.';
  if (needs.families?.length && !single(needs) && !counted(needs) && !needs.families.includes(familyOf(state))) return 'Does not work with this kind of cells.';
  return null;
}

const quoted = (names) => names.map((name) => `“${name}”`).join(names.length > 2 ? ', ' : ' and ');
/** What adding a template changes in the model besides, in words, for "Will also: …"; "" for nothing. */
export function also(template, model, species = []) {
  const { needs = {} } = template, { state } = model, d = GEOMETRY[model.space.geometry]?.d ?? 2, found = [];
  const more = (needs.n_species ?? 1) - state.n_species;
  if (counted(needs) && state.identity_based) found.push('count cells instead of following each one');
  if (more > 0) {
    const names = (needs.species ?? []).map((type, index) => (species[index] && !UNNAMED.test(species[index].name) ? species[index].name : type.name));
    found.push(names.length ? `use the cell types ${quoted(names)}` : `use ${needs.n_species} cell types`);
    if (names.length && !(species[0] && !UNNAMED.test(species[0].name)) && moves(model, needs.species)) found.push('start them in the middle');
  }
  if (single(needs) && !state.identity_based) found.push('follow every cell on its own');
  if ((needs.restchannels ?? 0) > state.restchannels) found.push('add a rest channel');
  const fields = Object.values(fieldNamesFor(template, state, d)).filter((name) => !(name in (state.fields ?? {})));
  if (fields.length) found.push(`add the field${fields.length > 1 ? 's' : ''} ${quoted(fields)}`);
  const traits = Object.keys(needs.traits ?? {}).filter((name) => !(name in (state.traits ?? {})));
  if (traits.length) found.push(`give cells the trait${traits.length > 1 ? 's' : ''} ${quoted(traits)}`);
  return found.join(', ');
}
