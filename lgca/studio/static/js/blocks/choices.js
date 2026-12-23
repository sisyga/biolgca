// What the drop-down lists on the blocks offer: cell types, channels, fields, traits and own parameters of
// the document that is open. Where the model lacks something, the list ends with an entry that creates it.
import { signal } from '../lib.js';
import { doc, fieldNames, traitNames, family, GEOMETRY } from '../store.js';
import { change as changeModel, resizeSpecies } from '../setup/model.js';

/** The rule in the builder: `{key, id, term, kind, title, values, ranges}` (js/blocks/rule.js), or null. */
export const rule = signal(null);
/** A question to the user, shown as a dialog by the builder: `{type, resolve}`. */
export const question = signal(null);
/** Names of the values that the rule remembers ("remember ... as ..."); set by the workspace. */
export const remembered = signal([]);
/** Document edits made while the builder is open count as one step of undo. */
export const mergeKey = () => `builder.${rule.value?.key}`;

const CHANNELS = [{ value: 'all', label: 'any' }, { value: 'rest', label: 'resting' }, { value: 'velocity', label: 'moving' }];

/** `[{value, label, colour, create}]` for an argument of a block; `create` marks an entry that makes something new. */
export function choices(argument) {
  const model = doc.value?.model, species = doc.value?.studio.species ?? [];
  if (!model) return [{ value: argument.default ?? null, label: '' }];
  const list = argument.options?.map((option) => (typeof option === 'object' ? { ...option } : { value: option, label: String(option) }));
  switch (argument.type) {
    case 'species': {
      const any = argument.any ?? (argument.default === null || argument.default === undefined);
      const all = [...(any ? [{ value: null, label: 'any' }] : []), ...(argument.own ? [{ value: 'own', label: 'its own type of' }] : [])];
      return [...all, ...species.map((item, index) => ({ value: index, label: item.name, colour: item.color })), ...(isIdentityBased() ? [] : [{ create: 'species', label: 'New type of cell…' }])];
    }
    case 'channels':
      if (model.state.restchannels || !(list ?? CHANNELS).some((option) => option.value === 'rest')) return list ?? CHANNELS;
      return [...(list ?? CHANNELS).filter((option) => option.value !== 'rest'), { create: 'rest', label: 'resting: add a rest channel…' }];
    case 'field': return [...named(fieldNames.value.scalar), { create: 'field', label: 'New field…' }];
    case 'vector_field': return [...named(fieldNames.value.vector), { create: 'vector_field', label: 'New direction field…' }];
    case 'trait': return [...named(traitNames.value), { create: 'trait', label: 'New trait…' }];
    case 'name': if (argument.of === 'variable') return [...named(remembered.value), { create: 'variable', label: 'New name…' }];
      return [...(list ?? []), ...named(Object.keys(rule.value?.values ?? {})), { create: 'parameter', label: 'New parameter…' }];
    default: return list ?? [{ value: argument.default ?? null, label: String(argument.default ?? '') }];
  }
}
const named = (names) => names.map((name) => ({ value: name, label: name }));

/** Things of the model that a new block takes the first one of (null in the catalogue). */
export const FIRST = new Set(['field', 'vector_field', 'trait']);
/** With one type of cell there is nothing to choose: the field is hidden unless it says something else. */
export const isHidden = (argument, value) => argument.type === 'species' && doc.value?.model.state.n_species === 1 && (value === null || value === 0 || value === 'own');

/** What the model lacks for a block: null, 'species', 'rest', 'identity', 'counted' or 'dimensions'. */
export function lacks(definition) {
  const state = doc.value?.model.state, { families, min_species: species = 1, dimensions } = definition;
  if (!state) return null;
  if (families?.length && !families.includes(family.value)) return isIdentityBased() ? 'counted' : 'identity';
  if (state.n_species < species) return 'species';
  if (definition.needs_rest && !state.restchannels) return 'rest';
  if (dimensions?.length && !dimensions.includes(GEOMETRY[doc.value.model.space.geometry]?.d ?? 2)) return 'dimensions';
  return null;
}

/** The text on the block for a value that the list does not have (any more). */
export function labelFor(argument, value) {
  if (value === null || value === undefined || value === '') return { field: 'choose a field', vector_field: 'choose a field', trait: 'choose a trait', name: 'choose', species: 'any' }[argument.type] ?? 'choose';
  if (argument.type === 'species') return `type ${Number(value) + 1} (missing)`;
  if (argument.type === 'channels' && value === 'rest') return 'resting';
  return `${value} (missing)`;
}

/** Ask for what is missing, change the document and give back the new value; null if the user cancels. */
export async function create(type, argument) {
  if (type === 'rest') { ensure.rest(); return 'rest'; }
  if (type === 'species') return ensure.species(2, true);
  return new Promise((resolve) => { question.value = { type, argument, resolve: (value) => { question.value = null; resolve(value); } }; });
}

const change = (label, make) => changeModel(label, make, { merge: mergeKey() });

/** Changes of the document that blocks need. Everything that exists already stays as it is. */
export const ensure = {
  rest() { if (!doc.value.model.state.restchannels) change('Add a rest channel', (d) => { d.model.state.restchannels = 1; }); },
  /** At least `count` types of cells, or with `more` one more than now; gives the index of the last. */
  species(count, more = false) {
    const now = doc.value.model.state.n_species, target = more ? now + 1 : Math.max(now, count);
    if (target > now) change('New type of cell', (d) => resizeSpecies(d, null, target));
    return target - 1;
  },
  field(name, content) { if (!(name in doc.value.model.state.fields)) change('New field', (d) => { d.model.state.fields[name] = content; }); return name; },
  trait(name, content) {
    if (!(name in doc.value.model.state.traits)) change('New trait', (d) => { d.model.state.identity_based = true; d.model.state.traits[name] = content; });
    return name;
  },
  /** Cells that the model follows one by one, or cells that it counts. */
  identity(single) { if (!!doc.value.model.state.identity_based !== single) change(single ? 'Follow individual cells' : 'Count cells', (d) => { d.model.state.identity_based = single; if (!single) d.model.state.traits = {}; }); },
};

export const speciesCount = () => doc.value?.model.state.n_species ?? 1;
export const isIdentityBased = () => family.value === 'ib' || family.value === 'nove_ib';

