// Setup: traits - numbers that every individual cell carries and passes on to its daughters.
import { html, useState } from '../lib.js';
import { edit } from '../store.js';
import { Section, Field, NumberField, Button, Note, confirm, formatNumber } from '../ui.js';
import { Icon } from '../icons.js';
import { NameField, freeName } from './controls.js';
import { Problems } from './problems.js';
import { usesOf, renameUses, ruleTitle, missingTraits } from './model.js';

const names = (rules) => rules.map((rule) => `“${ruleTitle(rule)}”`).join(', ');
const describe = (value) => (value?.$array ? 'a value for each starting cell' : 'at the start, for all cells');

function TraitItem({ model, name, value, open, onToggle, onRename }) {
  const uses = usesOf(model, 'trait', name), given = !!value?.$array, mean = typeof value === 'number' ? value : value?.value;
  const put = (label, next) => edit(label, (draft) => { draft.model.state.traits[name] = next; });
  const rename = (next) => { edit(`Rename “${name}”`, (draft) => {
    draft.model.state.traits = Object.fromEntries(Object.entries(draft.model.state.traits).map(([key, item]) => [key === name ? next : key, item]));
    renameUses(draft, 'trait', name, next);
    const { view } = draft.studio; if (view?.trait === name) view.trait = next;
  }); onRename(next); };
  const remove = async () => {
    if (uses.length && !await confirm({ title: `Delete the trait “${name}”?`, text: `${names(uses)} ${uses.length === 1 ? 'uses it and is' : 'use it and are'} switched off until you choose another value there.`, action: 'Delete trait', danger: true })) return;
    edit(`Delete trait “${name}”`, (draft) => { delete draft.model.state.traits[name]; for (const rule of draft.model.dynamics.operators) if (uses.some((item) => item._id === rule._id)) rule._muted = true; });
  };
  return html`<div class=${`su-item ${open ? 'open' : ''}`}>
    <button type="button" class="su-item-head" aria-expanded=${open} onClick=${onToggle}><span class="su-trait-value num">${mean === undefined ? html`<${Icon} name="table" size=${14} />` : formatNumber(mean, 3)}</span>
      <span class="grow"><strong class="mono">${name}</strong><small>${describe(value)}</small></span><${Icon} name="chevron-right" size=${14} class="chevron" /></button>
    ${open && html`<div class="su-item-body">
      <${Field} label="Name" help="Rules use the trait by this name. Renaming it here changes the rules too."><${NameField} label="Name of the trait" what="trait" value=${name} taken=${[...Object.keys(model.state.traits), ...Object.keys(model.state.fields)].filter((other) => other !== name)} onChange=${rename} /><//>
      ${given ? html`<div class="su-given"><${Icon} name="table" size=${16} /><div class="grow hint">The example or file gives a value for each starting cell.</div><${Button} size="small" onClick=${() => put(`Value of ${name}`, 1)}>Use one value<//></div>` : html`
        <${Field} label="At the start" inline help="The value of all cells that the model starts with. Daughters inherit the value of their mother; mutations, which make cells differ, are set in the rule for division."><${NumberField} class="su-short" value=${mean} aria-label=${`Value of ${name}`} onChange=${(next) => put(`Value of ${name}`, next)} /><//>`}
      <div class="row su-used"><span class="hint grow">${uses.length ? `Used by ${names(uses)}.` : 'No rule reads it yet. In a rule, choose it in place of a number.'}</span><${Button} kind="ghost danger" size="small" onClick=${remove}>Delete trait<//></div></div>`}</div>`;
}

export function TraitsSection({ model }) {
  const { state } = model, list = Object.keys(state.traits), missing = missingTraits(model), [open, setOpen] = useState(null);
  if (!state.identity_based) return null;
  const add = (base, value = 1) => { const name = base ?? freeName('trait', [...list, ...Object.keys(state.fields)]); edit(`Add trait “${name}”`, (draft) => { draft.model.state.traits[name] = value; }); setOpen(name); };
  return html`<${Section} id="setup.traits" title="Traits" open=${list.length > 0} summary=${list.length ? list.join(', ') : 'none'}>
    <${Problems} at=${/^(model\.)?state\.traits/} />
    ${missing.map((name) => html`<${Note} level="warning">A rule reads the trait <strong class="mono">${name}</strong>, but the cells start without it. <button type="button" class="link" onClick=${() => add(name, 0.1)}>Add it</button><//>`)}
    ${list.length ? html`<div class="su-items">${list.map((name) => html`<${TraitItem} key=${name} model=${model} name=${name} value=${state.traits[name]} open=${open === name} onToggle=${() => setOpen(open === name ? null : name)} onRename=${setOpen} />`)}</div>`
      : html`<span class="hint">Numbers that every cell carries, such as its division rate. Daughters inherit them, with small changes if the rule for division has mutations.</span>`}
    <div><${Button} size="small" icon="plus" onClick=${() => add()}>Add a trait<//></div>
  <//>`;
}
