// Everything the panel does to the document: add, move, combine, repair rules. One undo step each.
import { effect, signal } from '../lib.js';
import { catalogue, doc, status, edit, editRule, sealEdit, newId, setUi, undo, undoLabel, isVectorField, fieldNames } from '../store.js';
import { toast } from '../ui.js';
import { change as changeModel, cellLimit, resizeSpecies, startOf, writeStart } from '../setup/model.js';  // keeps the start of the cells and other rules consistent
import { also, fit, giveTypes, misfit, showTypes } from '../blocks/needs.js';
import { isPython, pythonRule } from './python.js';
import { describeName, describeRule, ruleTitle, dimensions, isUnset, isBlocks, DECISION, TERM } from './facts.js';

/** The rule that was just added: its card scrolls into view and lights up. */
export const fresh = signal(null);
/** `{id, step}` of a rule that was added or switched on, until it is seen at work: its card says what to do. */
export const untried = signal(null);
const LATE = 60;                                  // steps after which a run may be past what the rule changes
export const isLate = (step) => step >= LATE;
effect(() => { const { playing, step } = status.value, now = untried.value; if (now && ((playing && !isLate(now.step)) || step < now.step)) untried.value = null; });
const try_ = (id) => { untried.value = { id, step: status.peek().step }; };
effect(() => { if (fresh.value) try_(fresh.value); });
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

/** The types that a built-in rule about two types is easiest to see with, where the model has only one. */
const TYPES = {
  phenotype_switch: [{ name: 'undifferentiated', color: '#3ddc84' }, { name: 'differentiated', color: '#d07bff', start: [] }],
  'go_or_grow.switch': [{ name: 'moving cells', color: '#3ddc84' }, { name: 'resting cells', color: '#ff5d73', start: [{ shape: 'everywhere', filling: 0.1, channels: 'rest' }] }],
};
const twoTypes = (name) => (draft) => { if (TYPES[name]) giveTypes(draft, TYPES[name]); else resizeSpecies(draft, null, 2); };

/** The parameters a new rule starts with: `start` of the catalogue, and fields, tables and events that fit the model. */
function startParameters(draft, entry, before = draft.model.state.n_species, substance = null) {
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
      if (!name) { name = addField(draft, { ...fieldStart(entry.name, vector), ...(substance && !vector ? { name: substance } : parameter.default ? { name: parameter.default } : {}) }); created.push(name); }
      parameters[parameter.name] = name;
    } else if (parameter.type === 'rates' && parameter.required) {
      parameters[parameter.name] = Array.from({ length: n }, (_, a) => Array.from({ length: n }, (__, b) => ((n > before ? b === a + 1 : Math.abs(a - b) === 1) ? 0.05 : 0)));
    } else if (parameter.type === 'mutation' && parameter.required) {
      const trait = Object.keys(state.traits || {})[0];
      parameters[parameter.name] = { probability: 0.02, traits: { [trait]: { value: 1, operation: 'set' } } };
    } else if (parameter.required && !isUnset(parameter.default)) parameters[parameter.name] = structuredClone(parameter.default);
  }
  return { parameters, created };
}

/** Add a built-in rule at the end of the time step, with what it needs (`requirements`). */
export function addRule(name, { at = null, substance = null } = {}) {
  const entry = describeName(name), id = newId();
  let created = [];
  const write = requirements(name).length ? changeModel : edit;
  const types = doc.value.model.state.n_species;
  write(`Add “${entry.title}”`, (draft) => {
    for (const need of requirements(name, draft)) if (need.fix) need.fix(draft);
    const start = startParameters(draft, entry, types, substance), rule = entry.template ? structuredClone(entry.template) : { name, parameters: start.parameters };
    created = start.created;
    list(draft).splice(at ?? list(draft).length, 0, { ...rule, _id: id });
    for (const need of strays(inDraft(draft, { _id: id }), draft)) if (need.fix) need.fix(draft, inDraft(draft, { _id: id }));
  });
  if (doc.value.model.state.n_species > types) showTypes();
  fresh.value = id;
  if (created.length) toast(`Added the field “${created[0]}” . Shape it in Setup.`, { duration: 6000 });
  return id;
}

export const openBuilder = (id, term) => setUi({ screen: 'builder', builder: term === undefined ? id : { id, term } });

// The page was loaded again while the builder was open: go back to it once the model is there.
const back = JSON.parse(sessionStorage.getItem('studio.builder.open') ?? 'null');
if (back) {
  const stop = effect(() => {
    if (!doc.value || !catalogue.value) return;
    const id = typeof back.builder === 'object' ? back.builder?.id : back.builder;
    if (doc.value.model.description.title === back.title && doc.value.model.dynamics.operators.some((rule) => rule._id === id)) setTimeout(() => setUi({ screen: 'builder', builder: back.builder }));
    queueMicrotask(() => stop());
  });
}

/** A rule of one's own; opens the block builder unless `open` is false. `template`: one of the catalogue. */
export function addOwnRule(template = null, { open = true } = {}) {
  const id = newId();
  (template ? changeModel : edit)(template ? `Add “${template.title}”` : 'Create your own rule', (draft) => {
    const program = programFor(draft, template);  // first: with more cell types it renews the list of rules
    list(draft).push({ name: 'blocks.birth_death', _id: id,  // the widest kind; the builder narrows it
      parameters: { title: template?.title || 'My rule', program, values: { ...template?.values }, ranges: structuredClone(template?.ranges || {}) } });
  });
  if ((template?.needs?.n_species ?? 1) > 1) showTypes();
  fresh.value = id;
  if (open) openBuilder(id);
  return id;
}

/** A rule written in Python, with the code of one of the catalogue's examples; opens its editor. */
export function addPythonRule(template) {
  const rule = pythonRule(template);
  edit(`Add “${template.title}”`, (draft) => { list(draft).push(rule); });
  fresh.value = rule._id;
  openBuilder(rule._id);
}
/** A rule made of blocks becomes the same rule in Python, to go on with what blocks cannot say. */
export function continueInPython(rule, source) {
  editRule(rule._id, 'Continue in Python', (draft) => { const { title, values } = draft.parameters; Object.assign(draft, pythonRule({ title, source, values: { ...values } }), { _id: rule._id }); });
  openBuilder(rule._id);
}

/** The program of a template; the model gets what it needs (js/blocks/needs.js). */
const programFor = (draft, template) => (template ? fit(draft, template) : []);
/** Why a template cannot be used in this model, or null; what adding it changes besides, in words. */
export const templateMisfit = (template) => misfit(template, doc.value.model);
export const templateAlso = (template) => also(template, doc.value.model, doc.value.studio.species);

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
  if (isBlocks(rule) || isPython(rule)) return editRule(rule._id, 'Rename rule', (draft) => { draft.parameters.title = text || 'My rule'; delete draft._label; });
  return editRule(rule._id, 'Rename rule', (draft) => { if (text && text !== describeRule(rule).title) draft._label = text; else delete draft._label; });
}
export function mute(rule, on) {
  editRule(rule._id, on ? 'Switch rule off' : 'Switch rule on', (draft) => { if (on) draft._muted = true; else delete draft._muted; });
  if (!on) try_(rule._id); else if (untried.value?.id === rule._id) untried.value = null;
}

export function duplicate(rule) {
  const id = newId();
  edit(`Duplicate “${ruleTitle(rule)}”`, (draft) => {
    const rules = list(draft), at = rules.findIndex((item) => item._id === rule._id), copy = { ...structuredClone(rule), _id: id };
    if (isBlocks(rule) || isPython(rule)) copy.parameters.title = `${copy.parameters.title} (copy)`; else if (copy._label) copy._label = `${copy._label} (copy)`;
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
export function requirements(name, draft = doc.value, entry = describeName(name)) {
  const state = draft.model.state, found = [], needs = entry.needs || [];
  const add = (message, action, fix) => found.push({ message, action, fix: fix || null });
  const families = entry.families || [];
  if (families.length && !families.includes(familyOf(state))) {
    const every = (test) => families.every(test);
    if (every((item) => item.includes('ib')) && !state.identity_based) {
      if (state.n_species > 1) add('This rule needs individual cells, which works with one cell type only.');
      else add('This rule needs individual cells with traits.', 'Use individual cells', (d) => { d.model.state.identity_based = true; });
    } else if (every((item) => !item.includes('ib')) && state.identity_based) {
      add('This rule needs cells that are all alike.', 'Remove the identity', (d) => { d.model.state.identity_based = false; });
    }
    if (every((item) => !item.startsWith('nove')) && !state.volume_exclusion) {
      add('This rule needs one cell per channel (volume exclusion).', 'One cell per channel', (d) => { Object.assign(d.model.state, { volume_exclusion: true }); });
    }
    if (!found.length) add('This rule does not work with this kind of cells.');
  }
  const [least, most] = { several: [2, 99], two: [2, 2], 'one or two': [1, 2], one: [1, 1] }[entry.species] || [1, 99];
  if (state.n_species < least) add(`This rule needs ${least === most ? 'two' : 'several'} cell types${state.identity_based ? ', which individual cells do not have' : ''}.`, 'Use two cell types', !state.identity_based && twoTypes(name));
  else if (state.n_species > most) add(`This rule works with ${most === 1 ? 'one cell type' : 'at most two cell types'}.`);
  if (needs.includes('rest_channels') && state.restchannels < 1) {
    add('This rule needs a rest channel.', 'Add a rest channel', (d) => { d.model.state.restchannels = 1; });
  }
  if (name === 'go_or_grow.switch' && !(startOf(draft.model).regions || []).every((region) => region.channels === PLACES[region.species])) {
    add('The first cell type has to start in moving channels and the second in rest channels.', 'Start them so', placeByType);
  }
  if (needs.includes('trait') && (state.identity_based || found.some((need) => need.action === 'Use individual cells')) && !Object.keys(state.traits || {}).length) {
    add('This rule changes a trait, and the cells have none.', 'Add a trait', (d) => { d.model.state.traits = { activity: 0 }; });
  }
  return found;
}

/**
 * A rule that would put cells where the two types of "Switch between moving and resting type" must not be: the run
 * would stop at the first such cell. `go_or_grow.growth` keeps to the places of the types by itself.
 */
function strays(rule, draft = doc.value) {
  const keeper = list(draft).find((other) => other._id !== rule._id && !other._muted && other.name?.startsWith('go_or_grow.'));
  const kind = rule.type || describeName(rule.name)?.kind, { channels, species } = rule.parameters || {};
  if (!keeper || draft.model.state.n_species !== 2 || (!isUnset(channels) && channels !== 'all')) return [];
  if (kind !== 'birth_death' && kind !== 'reorientation' || !(rule.terms || describeName(rule.name).parameters.some((item) => item.name === 'channels'))) return [];
  const divides = kind === 'birth_death', type = !isUnset(species) && species.length === 1 ? species[0] : divides ? 1 : 0;
  return [{
    message: `${divides ? 'Daughter cells' : 'Cells'} go to any channel here, but “${ruleTitle(keeper)}” keeps the first cell type in moving channels and the second in rest channels.`,
    action: type ? 'Only cells in rest channels' : 'Only cells in moving channels',
    fix: (_, target) => { Object.assign(target.parameters ||= {}, { channels: PLACES[type], species: [type] }); },
  }];
}

/** What keeps a rule of the document from working, with its fixes, also for its cues. */
export function misfits(rule) { return [...lacks(rule), ...strays(rule)]; }
function lacks(rule) {
  if (isBlocks(rule)) return requirements(rule.name);
  if (isPython(rule)) return requirements(rule.name, doc.value, describeRule(rule));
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
