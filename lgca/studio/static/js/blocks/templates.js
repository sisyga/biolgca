// Worked examples to start from: which ones suit the model, what they need of it, and the names they use.
import { doc, family, GEOMETRY } from '../store.js';
import { confirm, toast } from '../ui.js';
import { change } from '../setup/model.js';
import { mergeKey } from './choices.js';
import { also, fit, misfit, showTypes } from './needs.js';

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

/** Changes the model so that an example works in it; its program, or null if the user does not want the change. */
export async function adapt(template) {
  const { needs = {} } = template, { state } = doc.value.model;
  if (misfit(template, doc.value.model)) { toast(misfit(template, doc.value.model), { level: 'warning' }); return null; }
  if (needs.families && !needs.families.some((name) => name.endsWith('ib')) && Object.keys(state.traits).length && !(await confirm({ title: 'Count cells instead of following each one?', text: `“${template.title}” works in models without individual cells. The traits of this model go away.`, action: 'Count cells' }))) return null;
  let program = null;
  if (also(template, doc.value.model)) change(`Prepare the model for “${template.title}”`, (draft) => { program = fit(draft, template); }, { merge: mergeKey() });
  else program = fit(structuredClone(doc.value), template);
  if ((needs.n_species ?? 1) > 1) showTypes();
  return program;
}
