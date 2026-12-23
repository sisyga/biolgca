// The body of a rule that weighs several cues in one decision (ReorientationSpec): one row per cue.
import { html } from '../lib.js';
import { Icon } from '../icons.js';
import { Button, Slider, Field } from '../ui.js';
import { describeName, cueParameters, cueShape, cueTitle, decisionParameters, isUnset, nSpecies, TERM } from './facts.js';
import { change, openBuilder, removeTerm } from './actions.js';
import { Parameters } from './editors/index.js';
import { Rose } from './rose.js';
import { openLibrary } from './library.js';

/** Sliders for the parameters that the author of a block rule gave it. */
export function OwnValues({ values = {}, ranges = {}, onChange }) {
  return Object.entries(values).map(([name, value]) => {
    if (typeof value !== 'number') return html`<${Field} key=${name} label=${name} inline><code>${JSON.stringify(value)}</code><//>`;
    const [low, high] = ranges[name] || [Math.min(0, 2 * value), Math.max(1, 2 * value)];
    return html`<${Slider} key=${name} label=${name} value=${value} min=${low} max=${high} onInput=${(next) => onChange(name, next, true)} onChange=${(next) => onChange(name, next, false)} />`;
  });
}

function changeTerm(rule, index, name, label, how, live) {
  change(rule, `terms.${index}.${name}`, label, (draft) => { how(draft.terms[index]); }, live);
}

function Term({ rule, term, index }) {
  const own = term.name === 'blocks.cue', entry = describeName(term.name);
  const set = (parameter, value, live) => changeTerm(rule, index, parameter.name, `Change ${parameter.label || parameter.name}`, (draft) => {
    const target = parameter.level === 'term' || TERM.includes(parameter.name) || parameter.name === 'species' ? draft : (draft.parameters ||= {});
    if (value === undefined) delete target[parameter.name]; else target[parameter.name] = value;
  }, live);
  const { beta = 1, trait, sensed_species: sensed, species } = term;
  const parameters = [...cueParameters(term.name).map((parameter) => (parameter.name === 'beta' ? { ...parameter, advanced: false } : { ...parameter, advanced: !parameter.required && !['field', 'vector_field', 'probability'].includes(parameter.type) })),
    ...(nSpecies() > 1 ? [{ name: 'species', type: 'species', label: 'Only for', advanced: true, help: 'The cells that follow this cue. The others ignore it.' }] : [])];
  return html`<li class="cue"><div class="cue-head"><span class="cue-icon"><${Icon} name=${own ? 'blocks' : entry.icon} size=${14} /></span><span class="cue-title" data-tip=${entry.summary || undefined}>${cueTitle(term)}</span>
      <${Button} size="small" kind="ghost" icon="x" tip="Remove this cue" onClick=${() => removeTerm(rule, index)} /></div>
    <div class=${`cue-body ${own ? "from-blocks" : ""}`}>${own ? html`<${Slider} label="Strength β" value=${beta} min=${-2} max=${6} step=${0.1} help="How much this cue counts against the others." onInput=${(value) => set({ name: 'beta' }, value, true)} onChange=${(value) => set({ name: 'beta' }, value, false)} />
        <${OwnValues} values=${term.parameters?.values} ranges=${term.parameters?.ranges} onChange=${(name, value, live) => changeTerm(rule, index, `values.${name}`, `Change ${name}`, (draft) => { draft.parameters.values[name] = value; }, live)} />
        <div><${Button} size="small" icon="blocks" onClick=${() => openBuilder(rule._id, index)}>${term.parameters?.program?.length ? 'Edit blocks' : 'Build this cue'}<//></div>`
      : html`<${Parameters} parameters=${parameters} rule=${rule} most=${1} values=${{ ...term.parameters, beta, ...(isUnset(trait) ? {} : { trait }), ...(isUnset(sensed) ? {} : { sensed_species: sensed }), ...(isUnset(species) ? {} : { species }) }}
          onChange=${set} aside=${cueShape(term.name) && { name: 'beta', element: html`<${Rose} beta=${beta} name=${term.name} shape=${cueShape(term.name)} size=${56} />` }} />`}</div></li>`;
}

export function CombinedBody({ rule, onParameter }) {
  const extra = decisionParameters().map((parameter) => ({ ...parameter, advanced: true }));
  return html`<ul class="cues">${rule.terms.map((term, index) => html`<${Term} key=${`${index}.${term.name}`} rule=${rule} term=${term} index=${index} />`)}</ul>
    <div><${Button} size="small" icon="plus" onClick=${() => openLibrary({ mode: 'cue', rule: rule._id })}>Add a cue<//></div>
    <${Parameters} parameters=${extra} values=${rule.parameters} rule=${rule} most=${0} onChange=${onParameter} />`;
}
