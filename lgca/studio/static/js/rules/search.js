// Finding a rule by the words of a biologist: what a rule is also called, and other forms of a word.

/** Other words for the built-in rules, beyond their titles and summaries. */
const ALSO = {
  random_walk: 'diffusion brownian motility migration wander noise',
  polar_alignment: 'flocking swarming collective migration vicsek polar polarity',
  nematic_alignment: 'nematic rods fibroblasts elongated',
  persistent_walk: 'persistence inertia memory straight motility',
  aggregation: 'adhesion cohesion clustering attraction sorting cadherin',
  steric_repulsion: 'contact inhibition of locomotion repulsion exclusion avoidance pressure dispersal',
  chemotaxis: 'chemotaxis haptotaxis gradient oxygen attractant field nutrient follow taxis repellent',
  directed_motion: 'wind flow force bias advection',
  contact_guidance: 'contact guidance collagen matrix ecm nematic',
  resting_bias: 'stop pause arrest quarantine stationary immobile stay stick',
  resting: 'stop pause arrest quarantine stationary probability',
  birth_death: 'die dies dying proliferation proliferate apoptosis death growth birth logistic mitosis kill starvation hypoxia oxygen fitness competition',
  'go_or_grow.growth': 'proliferation proliferate mitosis apoptosis go or grow',
  go_or_rest: 'stop pause go or grow jamming contact inhibition arrest motility switch',
  'go_or_grow.switch': 'go or grow migration proliferation dichotomy phenotype glioma',
  phenotype_switch: 'infection differentiation transition mutation emt recovery hypoxia die convert become necrosis',
  trait_switch: 'mutation plasticity adaptation evolution',
  pde: 'diffusion oxygen nutrient consumption consume uptake secretion secrete morphogen reaction chemical glucose drug decay turing',
  go_or_grow_glioblastoma: 'glioma glioblastoma',
  go_and_grow_mutations: 'fitness lineage competition',
};

/** Whether a text has the word, also in another form: "divides" finds "division", "secreting" finds "secretion". */
function says(text, word) {
  if (text.includes(word)) return true;
  const stem = word.replace(/(?:ations?|ions?|ing|ed|es|s|e)$/, '');
  return stem.length >= 4 && text.includes(stem);
}
const FILLER = new Set(['the', 'a', 'an', 'of', 'and', 'or', 'to', 'in', 'cells', 'cell', 'with', 'by', 'their', 'that', 'is', 'are', 'it', 'do', 'without', 'when', 'where', 'if', 'not', 'no', 'them', 'they', 'has', 'have', 'on', 'from', 'more', 'less']);
/** A substance that the search names: a field that the chosen rule needs gets this name. */
const SUBSTANCES = ['oxygen', 'nutrient', 'glucose', 'drug', 'toxin', 'matrix', 'collagen', 'cytokine', 'morphogen', 'food'];
export const substanceIn = (words) => SUBSTANCES.find((name) => words.some((word) => word === name || word === `${name}s`)) ?? null;
export function wordsOf(query) {
  const all = query.toLowerCase().split(/[^\p{L}\p{N}-]+/u).filter(Boolean), said = all.filter((word) => !FILLER.has(word));
  return said.length ? said : all;
}
/** How well an entry (a rule or a template) fits: 0 not at all, higher for words in its title. */
export function score(entry, words, group = '') {
  if (!words.length) return 1;
  const title = entry.title.toLowerCase(), all = `${title} ${entry.summary ?? ''} ${group} ${entry.name ?? ''} ${entry.keywords ?? ''} ${ALSO[entry.name] ?? ''}`.toLowerCase();
  if (words.every((word) => says(title, word))) return 3;
  return words.every((word) => says(all, word)) ? 2 : 0;
}
