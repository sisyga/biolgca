// What the panel knows about rules: their entry in the catalogue, title, colour, parameters, and the cues
// that point a cell somewhere. Reads the store, changes nothing.
import { catalogue, doc, family, info, GEOMETRY } from '../store.js';
import { detailsOf, isPython } from './python.js';

export const isBlocks = (rule) => !!rule?.name?.startsWith('blocks.');
export const isCombined = (rule) => rule?.type === 'reorientation';

/** The colours of the groups of rules (css/tokens.css). */
export const GROUPS = {
  movement: { title: 'Movement', color: 'var(--movement)', icon: 'move', help: 'Where cells go' },
  growth: { title: 'Growth and death', color: 'var(--growth)', icon: 'sprout', help: 'Division and death' },
  switching: { title: 'Switching', color: 'var(--switching)', icon: 'shuffle', help: 'Changes of type, behaviour or traits' },
  fields: { title: 'Fields', color: 'var(--fields)', icon: 'droplets', help: 'Signals, nutrients, matrix' },
  custom: { title: 'Your own', color: 'var(--custom)', icon: 'blocks', help: 'Built from blocks or written in Python' },
};
const GROUP_OF_KIND = { reorientation: 'movement', birth_death: 'growth', phenotype_switch: 'switching', field: 'fields' };

export function groupOf(name) {
  const own = GROUPS[name] || {};
  const given = catalogue.value?.groups?.find((group) => group.name === name) || {};
  return { name, title: name, color: 'var(--ink-3)', icon: 'puzzle', help: '', ...own, ...given };
}

const words = (name) => { const text = String(name).replace(/[._]/g, ' '); return text[0].toUpperCase() + text.slice(1); };

/** The catalogue's entry of a rule or cue; a plain stand-in for one it does not know. */
export function describeName(name) {
  const known = catalogue.value?.rules?.find((rule) => rule.name === name);
  const group = known?.group || GROUP_OF_KIND[known?.kind] || 'other';
  // `usual`: what a rule starts with, and a double click on a slider's name goes back to
  const parameters = (known?.parameters || []).map((parameter) => (typeof known.start?.[parameter.name] === 'number' ? { ...parameter, usual: known.start[parameter.name] } : parameter));
  return { name, title: words(name), summary: '', families: null, species: 'any', known: !!known, ...known, parameters, group, icon: known?.icon || groupOf(group).icon };
}

/** Title, colour, icon and parameters of a rule of the document. */
export function describeRule(rule) {
  if (isBlocks(rule)) {
    const entry = describeName(rule.name);
    return { ...entry, title: rule.parameters?.title || 'Your own rule', color: 'var(--custom)', icon: 'blocks', group: 'custom', parameters: [], families: entry.known ? entry.families : null,
      summary: rule.parameters?.program?.length ? 'Built from blocks.' : 'Empty. Build it from blocks.' };
  }
  if (isPython(rule)) {
    const { name = 'python rule', parameters = [], families = null, summary = '', error } = detailsOf(rule) || {};
    return { name, title: rule.parameters?.title || 'My rule', color: 'var(--custom)', icon: 'file-code', group: 'custom', parameters, families, species: 'any', known: true,
      summary: error ? 'This code does not run yet.' : summary || 'Written in Python.' };
  }
  if (isCombined(rule)) {
    const names = (rule.terms || []).map((term) => cueTitle(term).toLowerCase());
    return { name: 'reorientation', title: describeName('reorientation').known ? describeName('reorientation').title : 'Combine several cues', color: 'var(--movement)', icon: 'compass', group: 'movement', parameters: [], families: null, species: 'any', known: true,
      summary: names.length ? `Cells weigh all cues at once: ${names.join(', ')}.` : 'Without cues, cells choose a random direction.',
      formula: 'P(direction) ∝ exp(β₁ · cue₁ + β₂ · cue₂ + …)',
      help: 'One decision. In two cards, the second would undo the first.' };
  }
  const entry = describeName(rule.name);
  return { ...entry, color: groupOf(entry.group).color };
}

export const ruleTitle = (rule) => rule._label || describeRule(rule).title;
export const cueTitle = (term) => (term.name === 'blocks.cue' ? term.parameters?.title || 'Your own cue' : describeName(term.name).title);

/** Whether a rule also works as one cue among several. */
export const isCue = (name) => !!describeName(name).cue;
/** Parameters of a single-cue rule that belong to the whole decision, or to the term beside its own parameters. */
export const DECISION = ['sweeps', 'channels', 'species'];
export const TERM = ['beta', 'trait', 'sensed_species'];
export const cueParameters = (name) => describeName(name).parameters.filter((parameter) => !DECISION.includes(parameter.name));
export const decisionParameters = () => describeName('polar_alignment').parameters.filter((parameter) => DECISION.includes(parameter.name));

/** How a cue acts on the choice of a direction: `direction`, `axis` (both ways alike), `rest` or null. */
export function cueShape(name) {
  if (['polar_alignment', 'persistent_walk', 'aggregation', 'chemotaxis', 'directed_motion', 'steric_repulsion'].includes(name)) return 'direction';
  if (['nematic_alignment', 'contact_guidance'].includes(name)) return 'axis';
  return name === 'resting_bias' ? 'rest' : null;
}
/** How strong a cue the plot of β assumes, in words and as the number that β multiplies. */
export const CUE_UNITS = {
  polar_alignment: ['one neighbour', 1], persistent_walk: ['its own last step', 1], aggregation: ['one cell more per node', 1], chemotaxis: ['a field that rises by 0.1 per node', 0.1],
  directed_motion: ['a field of length 1', 1], steric_repulsion: ['one cell more per node', 1], nematic_alignment: ['one neighbour', 1], contact_guidance: ['fibres', 1], resting_bias: ['none', 1],
};
/** What the arrow of the plot of β stands for. */
export const CUE_POINTS = {
  polar_alignment: 'where the neighbours move', persistent_walk: 'where the cell was heading', aggregation: 'towards more cells', chemotaxis: 'up the gradient',
  directed_motion: 'along the field', steric_repulsion: 'away from crowded nodes', nematic_alignment: 'the axis of the neighbours', contact_guidance: 'the axis of the fibres',
};

// ------------------------------------------------------------------ parameters

export const nSpecies = () => doc.value?.model.state.n_species ?? 1;
export const speciesList = () => (doc.value?.studio.species ?? []).slice(0, nSpecies());
export const hasIdentity = () => !!doc.value?.model.state.identity_based;
export const dimensions = () => GEOMETRY[doc.value?.model.space.geometry]?.d ?? 2;

/** Whether a parameter means anything in the present model. */
export function applies(parameter, values) {
  const value = values?.[parameter.name];
  const { when = {}, type, name } = parameter;
  if (value !== undefined && value !== null) return true;  // set: it must stay visible to be changed
  if (when?.family && !when.family.includes(family.value)) return false;
  if (when?.species === 'several' && nSpecies() < 2) return false;
  if ([].concat(parameter.unless || []).some((other) => !isUnset(values?.[other]))) return false;
  if (['species', 'species_list', 'rates'].includes(type) && nSpecies() < 2) return false;
  if (type === 'trait' && !hasIdentity()) return false;
  if ((type === 'mutation' || name === 'new_family') && !hasIdentity()) return false;
  if (name === 'mutation_matrix' && nSpecies() < 2) return false;
  if (name === 'sweeps' && !(hasIdentity() && doc.value.model.state.volume_exclusion)) return false;
  return true;
}

export const isUnset = (value) => value === undefined || value === null;

/** A name for a parameter where the catalogue gives none. */
export const labelOf = (parameter) => parameter.label || words(parameter.name);

/** The velocity vectors of the lattice, also before the server has answered. */
export function velocities() {
  const geometry = doc.value?.model.space.geometry;
  if (info.value?.c?.length && info.value.geometry === geometry) return info.value.c;
  const { d = 2, v = 6 } = GEOMETRY[geometry] || {};
  if (d === 1) return [[1], [-1]];
  if (geometry === 'cubic') return [[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
  if (d === 3) return [-1, 0, 1].flatMap((x) => [-1, 0, 1].flatMap((y) => [-1, 0, 1].map((z) => [x, y, z]))).filter((c) => c.some(Boolean));
  return Array.from({ length: v }, (_, i) => [Math.cos((2 * Math.PI * i) / v), Math.sin((2 * Math.PI * i) / v)]);
}
