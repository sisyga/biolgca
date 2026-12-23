// A table of switching probabilities: row = type of a cell now, column = type it becomes.
import { html } from '../../lib.js';
import { doc } from '../../store.js';
import { Popover, Note } from '../../ui.js';
import { nSpecies, speciesList } from '../facts.js';
import { Heading, SpeciesName } from './basic.js';
import { ProbabilityEditor, probabilityText, kindOf } from './probability.js';

const largest = (entry) => (typeof entry === 'number' ? entry : typeof entry?.max === 'number' ? entry.max : entry?.cues || entry?.hill ? 'rate' in entry ? 0 : 1 : 0);

export function RatesEditor({ parameter, value, onChange, rule }) {
  const n = nSpecies(), matrix = Array.from({ length: n }, (_, a) => Array.from({ length: n }, (__, b) => value?.[a]?.[b] ?? 0));
  const set = (a, b, next, live) => onChange(matrix.map((row, i) => row.map((entry, j) => (i === a && j === b ? next ?? 0 : entry))), live);
  const names = speciesList(), over = matrix.findIndex((row, a) => row.reduce((sum, entry, b) => sum + (a === b ? 0 : largest(entry)), 0) > 1.0000001);
  return html`<div class="field"><${Heading} parameter=${parameter} />
    <div class="table-scroll scroll"><table class="rates"><thead><tr><th scope="col"><span class="hint">from ↓ to →</span></th>${names.map((_, b) => html`<th scope="col"><${SpeciesName} index=${b} /></th>`)}</tr></thead>
      <tbody>${matrix.map((row, a) => html`<tr><th scope="row"><${SpeciesName} index=${a} /></th>${row.map((entry, b) => html`<td>${a === b ? html`<span class="rates-same" data-tip="Cells that do not switch stay as they are">stays</span>`
        : html`<${Popover} class="editor-popover" align="end" button=${({ toggle, open }) => html`<button type="button" class=${`rates-entry num ${kindOf(entry) === 'responds' ? 'responds' : ''} ${largest(entry) === 0 && kindOf(entry) === 'constant' ? 'zero' : ''}`} aria-expanded=${open}
            aria-label=${`${names[a]?.name} becomes ${names[b]?.name}: ${probabilityText(entry)}`} onClick=${toggle}>${probabilityText(entry)}</button>`}>
            <${RateForm} a=${a} b=${b} entry=${entry} rule=${rule} parameter=${parameter} set=${set} /><//>`}</td>`)}</tr>`)}</tbody></table></div>
    ${over >= 0 && html`<${Note} level="warning">The probabilities of ${names[over]?.name} add up to more than 1. A cell can switch only once in a step.<//>`}</div>`;
}

function RateForm({ a, b, entry, rule, parameter, set }) {
  void doc.value;
  return html`<div class="editor-form"><h4><${SpeciesName} index=${a} /> becomes <${SpeciesName} index=${b} /></h4>
    <${ProbabilityEditor} parameter=${{ name: `${parameter.name}.${a}.${b}`, label: 'Probability per step', type: 'probability', default: 0, max: 1 }} value=${entry} rule=${rule}
      onChange=${(next, live) => set(a, b, next, live)} /></div>`;
}

/** The mutation matrix of `birth_death`: rows sum to 1, the diagonal follows. */
export function MatrixEditor({ parameter, value, onChange, rule }) {
  const n = nSpecies(), on = Array.isArray(value), matrix = Array.from({ length: n }, (_, a) => Array.from({ length: n }, (__, b) => value?.[a]?.[b] ?? (a === b ? 1 : 0)));
  const inner = { ...parameter, label: parameter.label, help: parameter.help };
  if (!on) return html`<div class="field"><${Heading} parameter=${parameter} /><button type="button" class="link-button" onClick=${() => onChange(matrix)}>Daughters may have another type…</button></div>`;
  const shown = matrix.map((row, a) => row.map((p, b) => (a === b ? 0 : p)));
  return html`<div class="field"><${RatesEditor} parameter=${inner} value=${shown} rule=${rule} onChange=${(next, live) => onChange(next.map((row, a) => {
    const others = row.map((p, b) => (a === b ? 0 : typeof p === 'number' ? p : 0)), sum = others.reduce((x, y) => x + y, 0), scale = sum > 1 ? 1 / sum : 1;
    return others.map((p, b) => (a === b ? Math.max(0, 1 - sum * scale) : p * scale));
  }), live)} /><div><button type="button" class="link-button" onClick=${() => onChange(undefined)}>Remove the table: daughters are like their mother</button></div></div>`;
}
