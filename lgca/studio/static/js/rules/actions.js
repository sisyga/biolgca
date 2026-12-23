// Everything the panel does to the document: add, move, combine, repair rules. One undo step each.
import { signal } from '../lib.js';
import { doc, edit, editRule, sealEdit, newId, setUi, undo, undoLabel, isVectorField, fieldNames } from '../store.js';
import { toast } from '../ui.js';
import { change as changeModel, cellLimit, resizeSpecies, startOf, writeStart } from '../setup/model.js';  // keeps the start of the cells and other rules consistent
import { describeName, describeRule, ruleTitle, dimensions, isUnset, isBlocks, DECISION, TERM } from './facts.js';

/** The rule that was just added: its card scrolls into view and lights up. */
export const fresh = signal(null);
/** Cards that show only their first line. */
export const collapsed = signal(new Set());
export function toggleCollapsed(id) { const next = new Set(collapsed.value); if (!next.delete(id)) next.add(id); collapsed.value = next; }

const list = (draft) => draft.model.dynamics.operators;
const inDraft = (draft, rule) => list(draft).find((item) => item._id === rule._id);

// --------------------------------------------------------------------- fields

export const FIELD_START = {
  scalar: { $pattern: 'spot', center: [0.5, 0.5], width: 0.15, height: 1, base: 0 },
  vector: { $pattern: 'direction', angle: 0, strength: 1 },
};
/** Add a field to a draft of the document, under a name that is free. */
export function addField(draft, { name = 'signal', vector = false, pattern } = {}) {
  const fields = draft.model.state.fields ||= {};
  let free = name;
  for (let count = 2; free in fields; count += 1) free = `${name}${count}`;
  fields[free] = structuredClone(pattern || FIELD_START[vector ? 'vector' : 'scalar']);
  return free;
}
const START_OF_FIELD = {
  chemotaxis: { name: 'signal' }, directed_motion: { name: 'flow', vector: true }, contact_guidance: { name: 'director', vector: true },
  pde: { name: 'signal', pattern: { $pattern: 'constant', value: 0 } },
};
export const fieldStart = (ruleName, vector) => START_OF_FIELD[ruleName] || { name: vector ? 'direction' : 'signal', vector };
const isField = (parameter) => parameter.type === 'field' || parameter.type === 'vector_field';

// ------------------------------------------------------------------------ add

/** The parameters a new rule starts with: `start` of the catalogue, and fields, tables and events that fit the model. */
function startParameters(draft, entry) {
  const parameters = structuredClone(entry.start || {}), created = [], state = draft.model.state, n = state.n_species;
  for (const parameter of entry.parameters) {
    if (!isUnset(parameters[parameter.name])) continue;
    if (isField(parameter)) {
      const vector = parameter.type === 'vector_field', fields = state.fields || {}, d = dimensions();
      const fits = Object.keys(fields).filter((name) => isVectorField(fields[name], d) === vector);
      let name = parameter.default && fits.includes(parameter.default) ? parameter.default : fits[0];
      if (entry.name === 'pde') {  // a field that another equation updates already is no good start
        const taken = list(draft).filter((rule) => rule.name === 'pde').map((rule) => rule.parameters?.field);
        name = fits.find((field) => !taken.includes(field));
      }
      if (!name) { name = addField(draft, { ...fieldStart(entry.name, vector), ...(parameter.default ? { name: parameter.default } : {}) }); created.push(name); }
      parameters[parameter.name] = name;
    } else if (parameter.type === 'rates' && parameter.required) {
      parameters[parameter.name] = Array.from({ length: n }, (_, a) => Array.from({ length: n }, (__, b) => (a !== b && Math.abs(a - b) === 1 ? 0.05 : 0)));
    } else if (parameter.type === 'mutation' && parameter.required) {
      const trait = Object.keys(state.traits || {})[0];
      parameters[parameter.name] = { probability: 0.02, traits: { [trait]: { value: 1, operation: 'set' } } };
    } else if (parameter.required && !isUnset(parameter.default)) parameters[parameter.name] = structuredClone(parameter.default);
  }
  return { parameters, created };
}

/** Add a built-in rule at the end of the time step, with what it needs (`requirements`). */
export function addRule(name, { at = null } = {}) {
  const entry = describeName(name), id = newId();
  let created = [];
  const write = requirements(name).length ? changeModel : edit;
  write(`Add “${entry.title}”`, (draft) => {
    for (const need of requirements(name, draft)) if (need.fix) need.fix(draft);
    const start = startParameters(draft, entry), rule = entry.template ? structuredClone(entry.template) : { name, parameters: start.parameters };
    created = start.created;
    list(draft).splice(at ?? list(draft).length, 0, { ...rule, _id: id });
  });
  fresh.value = id;
  if (created.length) toast(`Added the field “${created[0]}” for this rule. You can change its shape in “Setup”.`, { duration: 6000 });
  return id;
}

export const openBuilder = (id, term) => setUi({ screen: 'builder', builder: term === undefined ? id : { id, term } });

/** A rule of one's own; opens the block builder unless `open` is false. `template`: one of the catalogue. */
export function addOwnRule(template = null, { open = true } = {}) {
  const id = newId();
  (template ? changeModel : edit)(template ? `Add “${template.title}”` : 'Create your own rule', (draft) => {
    const program = programFor(draft, template);  // first: with more cell types it renews the list of rules
    list(draft).push({ name: 'blocks.birth_death', _id: id,  // the widest kind; the builder narrows it
      parameters: { title: template?.title || 'My rule', program, values: { ...template?.values }, ranges: structuredClone(template?.ranges || {}) } });
  });
  fresh.value = id;
  if (open) openBuilder(id);
  return id;
}

/** The program of a template with what it needs added to the model, naming the fields that the model has. */
function programFor(draft, template) {
  if (!template) return [];
  const { needs = {} } = template, state = draft.model.state, d = dimensions(), names = {}, fields = state.fields ||= {};
  for (const [wanted, vector] of [...(needs.fields || []).map((name) => [name, false]), ...(needs.vector_fields || []).map((name) => [name, true])]) {
    if (wanted in fields && isVectorField(fields[wanted], d) === vector) continue;
    const other = Object.keys(fields).find((name) => isVectorField(fields[name], d) === vector && !Object.values(names).includes(name));
    names[wanted] = other || addField(draft, { name: wanted, vector });
  }
  const rename = (value) => {
    if (Array.isArray(value)) return value.map(rename);
    if (!value || typeof value !== 'object') return value;
    return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, key === 'field' && typeof item === 'string' ? names[item] || item : rename(item)]));
  };
  if ((needs.restchannels || 0) > state.restchannels) state.restchannels = needs.restchannels;
  if ((needs.n_species || 1) > state.n_species && !state.identity_based) resizeSpecies(draft, null, needs.n_species);
  if (needs.families?.length && needs.families.every((family) => family.includes('ib')) && state.n_species === 1) state.identity_based = true;
  for (const [name, start] of Object.entries(needs.traits || {})) (state.traits ||= {})[name] ??= start;
  return rename(structuredClone(template.program || []));
}
/** Why a template cannot be used in this model, or null. */
export function templateMisfit(template) {
  const { needs = {} } = template, state = doc.value.model.state, family = familyOf(state);
  if (needs.dimensions && ![].concat(needs.dimensions).includes(dimensions())) return `Needs a lattice of ${[].concat(needs.dimensions).join(' or ')} dimensions.`;
  if ((needs.n_species || 1) > state.n_species && state.identity_based) return 'Needs several cell types, which cells with an identity do not have.';
  if (needs.families?.length && !needs.families.includes(family)) {
    if (needs.families.every((item) => item.includes('ib'))) return state.n_species > 1 ? 'Needs cells with an identity, which works with one cell type only.' : null;
    return 'Does not work with this kind of cells.';
  }
  return null;
}

/** What adding a template changes in the model besides, in words: `programFor` does it. */
export function templateAlso(template) {
  const { needs = {} } = template, state = doc.value.model.state, { scalar, vector } = fieldNames.value, also = [];
  if ((needs.n_species || 1) > state.n_species) also.push(`use ${needs.n_species} cell types`);
  if (needs.families?.length && !needs.families.includes(familyOf(state))) also.push('give cells an identity');
  if ((needs.restchannels || 0) > state.restchannels) also.push(needs.restchannels > 1 ? `have ${needs.restchannels} rest channels` : 'add a rest channel');
  const missing = Math.max(0, (needs.fields || []).length - scalar.length) + Math.max(0, (needs.vector_fields || []).length - vector.length);
  if (missing) also.push(missing > 1 ? `add ${missing} fields` : `add the field “${[...(needs.fields || []), ...(needs.vector_fields || [])].at(-1)}”`);
  const traits = Object.keys(needs.traits || {}).filter((name) => !(name in (state.traits || {})));
  if (traits.length) also.push(`give cells the trait${traits.length > 1 ? 's' : ''} ${traits.map((name) => `“${name}”`).join(', ')}`);
  return also.join(', ');
}

// --------------------------------------------------------- change, move, remove

const merges = (rule, name) => ({ merge: `${rule._id}.${name}` });
/** Change a rule; `live`: a slider that is still moving (all its changes are one step of undo). */
export function change(rule, name, label, how, live) {
  editRule(rule._id, label, how, merges(rule, name));
  if (!live) sealEdit();
}
export function setParameter(rule, parameter, value, live) {
  change(rule, parameter.name, `Change ${parameter.label || parameter.name}`, (draft) => {
    draft.parameters ||= {};
    if (value === undefined) delete draft.parameters[parameter.name]; else draft.parameters[parameter.name] = value;
  }, live);
}
export function rename(rule, label) {
  const text = label.trim();
  if (isBlocks(rule)) return editRule(rule._id, 'Rename rule', (draft) => { draft.parameters.title = text || 'My rule'; delete draft._label; });
  return editRule(rule._id, 'Rename rule', (draft) => { if (text && text !== describeRule(rule).title) draft._label = text; else delete draft._label; });
}
export const mute = (rule, on) => editRule(rule._id, on ? 'Switch rule off' : 'Switch rule on', (draft) => { if (on) draft._muted = true; else delete draft._muted; });

export function duplicate(rule) {
  const id = newId();
  edit(`Duplicate “${ruleTitle(rule)}”`, (draft) => {
    const rules = list(draft), at = rules.findIndex((item) => item._id === rule._id), copy = { ...structuredClone(rule), _id: id };
    if (isBlocks(rule)) copy.parameters.title = `${copy.parameters.title} (copy)`; else if (copy._label) copy._label = `${copy._label} (copy)`;
    rules.splice(at + 1, 0, copy);
  });
  fresh.value = id;
}
export function remove(rule) {
  const at = doc.value.model.dynamics.operators.findIndex((item) => item._id === rule._id), label = `Delete “${ruleTitle(rule)}”`;
  edit(label, (draft) => { list(draft).splice(at, 1); });
  toast(`Deleted “${ruleTitle(rule)}”.`, { duration: 8000, action: { label: 'Undo', onClick: () => (undoLabel.value === label ? undo()
    : edit(`Bring back “${ruleTitle(rule)}”`, (draft) => { list(draft).splice(Math.min(at, list(draft).length), 0, structuredClone(rule)); })) } });
}
export function move(id, to) {
  const from = doc.value.model.dynamics.operators.findIndex((item) => item._id === id);
  if (from < 0 || from === to || to < 0 || to >= doc.value.model.dynamics.operators.length) return false;
  edit('Reorder rules', (draft) => { const [rule] = list(draft).splice(from, 1); list(draft).splice(to, 0, rule); });
  return true;
}

// ----------------------------------------------------------------------- cues

/** A new cue for a combined rule. */
export function newTerm(draft, name, template) {
  if (name === 'blocks.cue') return { name, beta: 1, parameters: { title: template?.title || 'My cue', program: programFor(draft, template), values: { ...template?.values }, ranges: structuredClone(template?.ranges || {}) } };
  const entry = { ...describeName(name) }, { beta = 1, ...start } = entry.start || {};
  entry.start = start;
  entry.parameters = entry.parameters.filter((parameter) => ![...DECISION, ...TERM].includes(parameter.name));
  for (const need of requirements(name, draft)) if (need.fix) need.fix(draft);
  return { name, beta, parameters: startParameters(draft, entry).parameters };
}

/** Turn a single-cue rule into a decision that weighs it with a second cue. */
export function combineWith(rule, name, template) {
  const wasMuted = rule._muted;
  editRule(rule._id, 'Combine with another cue', (_, whole) => {
    const second = newTerm(whole, name, template), draft = inDraft(whole, rule);
    const { beta = 1, trait, sensed_species: sensed, sweeps, channels, species, ...own } = draft.parameters || {};
    const term = { name: draft.name, beta, parameters: own, ...(isUnset(trait) ? {} : { trait }), ...(isUnset(sensed) ? {} : { sensed_species: sensed }) };
    const parameters = Object.fromEntries(Object.entries({ sweeps, channels, species }).filter(([key, value]) => !isUnset(value) && !(key === 'channels' && value === 'all') && !(key === 'sweeps' && value === 10)));
    delete draft.name;
    Object.assign(draft, { type: 'reorientation', sampler: 'boltzmann', parameters, terms: [term, second] });
    if (wasMuted) draft._muted = true;
  });
  fresh.value = rule._id;
  if (name === 'blocks.cue') openBuilder(rule._id, 1);
}
export function addTerm(rule, name, template) {
  const index = rule.terms.length;
  editRule(rule._id, 'Add a cue', (_, whole) => { const term = newTerm(whole, name, template); inDraft(whole, rule).terms.push(term); });
  if (name === 'blocks.cue') openBuilder(rule._id, index);
}
export function removeTerm(rule, index) {
  editRule(rule._id, 'Remove a cue', (draft) => {
    draft.terms.splice(index, 1);
    if (draft.terms.length !== 1 || draft.terms[0].name === 'blocks.cue') return;
    // one cue left: an ordinary rule again, unless it holds what only a term can
    const [term] = draft.terms;
    if (!isUnset(term.species)) return;
    const { trait, sensed_species: sensed } = term;
    draft.parameters = { beta: term.beta ?? 1, ...term.parameters, ...draft.parameters, ...(isUnset(trait) ? {} : { trait }), ...(isUnset(sensed) ? {} : { sensed_species: sensed }) };
    draft.name = term.name;
    delete draft.type; delete draft.terms; delete draft.sampler;
  });
}

// ------------------------------------------------------------ does the rule fit?

const familyOf = (state) => (state.identity_based ? (state.volume_exclusion ? 'ib' : 'nove_ib') : state.volume_exclusion ? 'classical' : 'nove');

/** `go_or_grow.switch` tells its types apart by their channels: the first type moves, the second rests. */
const PLACES = ['velocity', 'rest'];
function placeByType(draft) {
  const regions = (startOf(draft.model).regions || []).map((region) => {
    const channels = PLACES[region.species];
    return { ...region, channels, density: Math.min(region.density, cellLimit(draft.model, channels)) };
  });
  writeStart(draft, regions);
}

/**
 * What the model lacks for a rule: `[{message, action, fix(draft)}]`; without `fix` the user has to decide.
 */
export function requirements(name, draft = doc.value) {
  const entry = describeName(name), state = draft.model.state, found = [], needs = entry.needs || [];
  const add = (message, action, fix) => found.push({ message, action, fix: fix || null });
  const families = entry.families || [];
  if (families.length && !families.includes(familyOf(state))) {
    const every = (test) => families.every(test);
    if (every((item) => item.includes('ib')) && !state.identity_based) {
      if (state.n_species > 1) add('This rule needs cells with an identity, which works with one cell type only.');
      else add('This rule needs cells with an identity: each cell is followed and carries traits of its own.', 'Give cells an identity', (d) => { d.model.state.identity_based = true; });
    } else if (every((item) => !item.includes('ib')) && state.identity_based) {
      add('This rule needs cells without an identity.', 'Remove the identity', (d) => { d.model.state.identity_based = false; });
    }
    if (every((item) => !item.startsWith('nove')) && !state.volume_exclusion) {
      add('This rule needs channels that hold one cell each (volume exclusion).', 'One cell per channel', (d) => { Object.assign(d.model.state, { volume_exclusion: true }); });
    }
    if (!found.length) add('This rule does not work with this kind of cells.');
  }
  const [least, most] = { several: [2, 99], two: [2, 2], 'one or two': [1, 2], one: [1, 1] }[entry.species] || [1, 99];
  if (state.n_species < least) add(`This rule needs ${least === most ? 'two' : 'several'} cell types${state.identity_based ? ', which cells with an identity do not have' : ''}.`, 'Use two cell types', !state.identity_based && ((d) => { resizeSpecies(d, null, 2); }));
  else if (state.n_species > most) add(`This rule works with ${most === 1 ? 'one cell type' : 'at most two cell types'}.`);
  if (needs.includes('rest_channels') && state.restchannels < 1) {
    add('This rule needs a rest channel, a place at the node where cells do not move.', 'Add a rest channel', (d) => { d.model.state.restchannels = 1; });
  }
  if (name === 'go_or_grow.switch' && !(startOf(draft.model).regions || []).every((region) => region.channels === PLACES[region.species])) {
    add('The first cell type has to start in moving channels and the second in rest channels.', 'Start them so', placeByType);
  }
  if (needs.includes('trait') && (state.identity_based || found.some((need) => need.action === 'Give cells an identity')) && !Object.keys(state.traits || {}).length) {
    add('This rule changes a trait, and the cells have none.', 'Add a trait', (d) => { d.model.state.traits = { activity: 0 }; });
  }
  return found;
}

/** What keeps a rule of the document from working, with its fixes, also for its cues. */
export function misfits(rule) {
  if (isBlocks(rule)) return requirements(rule.name);
  if (rule.type === 'reorientation') return rule.terms.flatMap((term, index) => (term.name === 'blocks.cue' ? [] : [...requirements(term.name), ...missingFields(term.name, term.parameters, (target) => (target.terms[index].parameters ||= {}))])).filter((need, i, all) => all.findIndex((other) => other.message === need.message) === i);
  return [...requirements(rule.name), ...missingFields(rule.name, rule.parameters, (target) => (target.parameters ||= {}))];
}
/** Fields that a rule or a cue reads and the model does not have. */
export function missingFields(name, parameters, into) {
  const { scalar, vector } = fieldNames.value, found = [];
  for (const parameter of describeName(name).parameters.filter(isField)) {
    const isVector = parameter.type === 'vector_field', wanted = parameters?.[parameter.name] ?? parameter.default;
    if ((!wanted && !parameter.required) || (isVector ? vector : scalar).includes(wanted)) continue;
    found.push({ message: wanted ? `The model has no ${isVector ? 'direction field' : 'field'} “${wanted}”.` : 'Choose the field that this rule reads.', action: wanted ? `Add “${wanted}”` : 'Add a field',
      fix: (draft, target) => { into(target)[parameter.name] = addField(draft, { ...fieldStart(name, isVector), ...(wanted ? { name: wanted } : {}) }); } });
  }
  return found;
}
export const applyFix = (rule, need) => changeModel(need.action, (draft) => { need.fix(draft, inDraft(draft, rule)); });
