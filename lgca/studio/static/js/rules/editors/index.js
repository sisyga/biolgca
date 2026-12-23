// The editor of a parameter by its type in the catalogue, and a list of them with "More settings".
//
//   <${ParameterEditor} parameter=${parameter} value=${value} onChange=${(value, live) => ...} rule=${rule} />
//
// `onChange(value, live)`: `live` is true while a slider still moves; `undefined` unsets the parameter.
import { html, useState, useRef, useErrorBoundary } from '../../lib.js';
import { doc } from '../../store.js';
import { Icon } from '../../icons.js';
import { applies, labelOf, isUnset } from '../facts.js';
import { NumberEditor, BooleanEditor, ChoiceEditor, SpeciesEditor, SpeciesListEditor, ChannelsEditor, FieldEditor, TraitEditor, JsonEditor } from './basic.js';
import { ProbabilityEditor } from './probability.js';
import { RatesEditor, MatrixEditor } from './rates.js';
import { MutationEditor } from './mutation.js';
import { PdeCellsEditor, PdeBoundaryEditor, AdvectionEditor, ReactionsEditor } from './pde.js';

const EDITORS = {
  number: NumberEditor, integer: NumberEditor, boolean: BooleanEditor, choice: ChoiceEditor, probability: ProbabilityEditor,
  species: SpeciesEditor, species_list: SpeciesListEditor, channels: ChannelsEditor, field: FieldEditor, vector_field: FieldEditor, trait: TraitEditor,
  rates: RatesEditor, mutation: MutationEditor, pde_cells: PdeCellsEditor, pde_boundary: PdeBoundaryEditor, advection: AdvectionEditor, reactions: ReactionsEditor, json: JsonEditor,
};

export function ParameterEditor(props) {
  const { parameter, value } = props;
  const [failed, retry] = useErrorBoundary((error) => console.error(`parameter ${parameter.name}`, error));  // a value no editor expects
  let Editor = EDITORS[parameter.type] || JsonEditor;
  if (parameter.name === 'mutation_matrix') Editor = MatrixEditor;
  if (failed) Editor = JsonEditor;
  if (parameter.type === 'number' || parameter.type === 'integer') { if (value !== null && typeof value === 'object' && !Array.isArray(value)) Editor = JsonEditor; }
  void retry;
  return html`<${Editor} ...${props} />`;
}

/** The parameters of a rule: the main ones, and the others behind "More settings". */
export function Parameters({ parameters, values, onChange, rule, aside, most = 3 }) {
  const [more, setMore] = useState(false);
  const shown = parameters.filter((parameter) => applies(parameter, values)), isSet = (parameter) => !isUnset(values?.[parameter.name]) && JSON.stringify(values[parameter.name]) !== JSON.stringify(parameter.default ?? null);
  // which parameters are on the card is decided once, so that none jumps while it is changed
  const first = useRef(null), types = doc.value?.model.state.n_species ?? 1;
  if (first.current?.types !== types) first.current = null;
  // with several types of cells, whom a rule is about is among the first questions
  const asked = (parameter) => types > 1 && parameter.name === 'species';
  first.current ||= Object.assign(new Set(shown.filter((parameter, index, all) => !parameter.advanced && (parameter.required || isSet(parameter) || asked(parameter) || all.slice(0, index).filter((item) => !item.advanced).length < most)).map((parameter) => parameter.name)), { types });
  const main = shown.filter((parameter) => first.current.has(parameter.name) || (parameter.required && isUnset(values?.[parameter.name]))), rest = shown.filter((parameter) => !main.includes(parameter));
  const changed = rest.filter(isSet);
  const editor = (parameter) => html`<${ParameterEditor} key=${parameter.name} parameter=${parameter} value=${values?.[parameter.name]} rule=${rule} onChange=${(value, live) => onChange(parameter, value, live)} />`;
  return html`${main.map((parameter) => (aside && parameter.name === aside.name ? html`<div class="with-aside" key=${parameter.name}>${editor(parameter)}${aside.element}</div>` : editor(parameter)))}
    ${rest.length > 0 && html`<div class="more"><button type="button" class="more-toggle" aria-expanded=${more} onClick=${() => setMore(!more)}><${Icon} name="chevron-right" size=${13} />More settings
      ${!more && changed.length > 0 && html`<span class="hint">${changed.map((parameter) => labelOf(parameter)).join(', ')}</span>`}</button>
      ${more && html`<div class="more-body">${rest.map(editor)}</div>`}</div>`}`;
}
