// Worked examples to start from: which ones suit the model, what they need of it, and the names they use.
import { doc, family, fieldNames, traitNames, GEOMETRY } from '../store.js';
import { confirm } from '../ui.js';
import { ensure } from './choices.js';
import { walk } from './program.js';

/** The examples for a rule or a cue that work on the lattice of the model. */
export function templatesFor(blocks, kind) {
  const d = GEOMETRY[doc.value?.model.space.geometry]?.d ?? 2;
  return (blocks?.templates ?? []).filter((template) => (template.kind ?? 'rule') === kind && (!template.needs?.dimensions || template.needs.dimensions.includes(d)));
}

const suits = ({ needs = {} }) => !needs.families || needs.families.includes(family.value);
/** One example each about growth, about cells that meet and about movement; those that suit the model first. */
const TOPICS = [['contact_inhibition', 'logistic_growth', 'evolution'], ['infection', 'go_or_grow', 'predator_prey', 'drug'], ['swirling', 'wound_response', 'persistent_cells']];
export function suggestions(templates, count = 3) {
  const chosen = [];
  for (const topic of TOPICS) {
    const found = topic.map((id) => templates.find((template) => template.id === id)).find((template) => template && suits(template));
    if (found) chosen.push(found);
  }
  for (const template of [...templates.filter(suits), ...templates]) if (chosen.length < count && !chosen.includes(template)) chosen.push(template);
  return chosen.slice(0, count);
}

/**
 * Gives the model what an example needs (types of cells, rest channels, fields, traits) and answers its
 * program with the names of this model; null if the user does not want the change.
 */
export async function adapt(template, table) {
  const needs = template.needs ?? {}, names = { field: {}, vector_field: {}, trait: {} }, state = doc.value.model.state;
  if (needs.families && !needs.families.includes(family.value)) {
    const single = needs.families.some((name) => name.endsWith('ib'));
    if (!single && Object.keys(state.traits).length && !(await confirm({ title: 'Count cells instead of following each one?', text: `“${template.title}” works in models without individual cells. The traits of this model go away.`, action: 'Count cells' }))) return null;
    ensure.identity(single);
  }
  if (needs.restchannels && !state.restchannels) ensure.rest();
  if (needs.n_species > 1) ensure.species(needs.n_species);
  const written = {};                                           // field -> the first block that changes it
  walk(template.program, (block) => { for (const argument of table[block.block]?.arguments ?? []) if (argument.type === 'field' && table[block.block].shape === 'statement') written[block[argument.name]] ??= block.block; });
  for (const name of needs.fields ?? []) {
    const own = fieldNames.value.scalar;
    // A field that is only read may be the one that the model has; one that the rule changes is new.
    names.field[name] = own.includes(name) || !own.length || written[name] ? name : own[0];
    ensure.field(names.field[name], written[name] === 'change_field' ? { $pattern: 'constant', value: 0 } : { $pattern: 'gradient', axis: 0, from: 0, to: 1 });
  }
  for (const name of needs.vector_fields ?? []) {
    names.vector_field[name] = fieldNames.value.vector.includes(name) ? name : fieldNames.value.vector[0] ?? name;
    ensure.field(names.vector_field[name], { $pattern: 'direction', angle: 0, strength: 1 });
  }
  for (const [name, value] of Object.entries(needs.traits ?? {})) { names.trait[name] = name; if (!traitNames.value.includes(name)) ensure.trait(name, value); }
  const program = structuredClone(template.program);
  walk(program, (block) => { for (const argument of table[block.block]?.arguments ?? []) { const to = names[argument.type]?.[block[argument.name]]; if (to) block[argument.name] = to; } });
  return program;
}
