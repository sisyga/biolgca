// The panel "Each time step": the rules of the model from top to bottom, then the move to the next node.
import { html, useRef, useState } from '../lib.js';
import { doc, edit, rules } from '../store.js';
import { Icon } from '../icons.js';
import { Button, Field, Help, Select } from '../ui.js';
import { RuleCard, allFolded, foldAll } from './card.js';
import { Library, openLibrary } from './library.js';
import { addOwnRule, addRule } from './actions.js';
import { describeName } from './facts.js';
import { Picture } from './pictures.js';
import './sentences.js';

const moves = (value) => ![false, null, 'none', 'disabled'].includes(value);

/** The last thing in every step: cells in direction channels move one node on. */
function Propagation() {
  const { propagation, field_updates: updates, operators } = doc.value.model.dynamics, on = moves(propagation);
  const equations = operators.filter((rule) => rule.name === 'pde' && !rule._muted).length;
  return html`<div class=${`rule fixed ${on ? '' : 'muted'}`} style=${{ '--group': 'var(--ink-3)' }}>
    <div class="rule-head"><span class="rule-icon"><${Icon} name="footprints" size=${16} /></span><h3 class="rule-title">Cells move to the next node</h3>
      <label class="switch" data-tip=${on ? 'On' : 'Off: cells stay in place'}><input type="checkbox" role="switch" checked=${on} aria-label="Cells move to the next node: on or off" onChange=${(event) => { const { checked } = event.target; edit(checked ? 'Let cells move' : 'Keep cells in place', (draft) => { draft.model.dynamics.propagation = checked ? 'default' : false; }); }} /></label></div>
    <div class="rule-sentence"><p>${on ? 'One node along their channels.' : 'Off: cells stay in place.'}</p></div>
    ${equations > 1 && html`<div class="rule-body"><${Field} label="Field equations read each other" help="Together: each equation reads the fields as they were before the step. In turn: each reads what the one above has changed.">
      <${Select} aria-label="Field equations read each other" value=${updates || 'simultaneous'} options=${[{ value: 'simultaneous', label: 'together, as before the step' }, { value: 'sequential', label: 'in turn, from top to bottom' }]}
        onChange=${(next) => edit('Change field updates', (draft) => { draft.model.dynamics.field_updates = next; })} /><//></div>`}</div>`;
}

function NoRules() {
  return html`<div class="no-rules"><h3>No rules yet</h3><p>Without rules, cells move straight on.</p>
    <${Button} kind="primary" size="large" icon="blocks" data-tour="own-rule" onClick=${() => addOwnRule()}>Create your own interaction<//>
    <p class="hint">or begin with a ready-made one</p>
    <div class="starters">${['random_walk', 'polar_alignment', 'birth_death'].map((name) => { const entry = describeName(name); return html`<button type="button" class="starter" style=${{ '--group': `var(--${entry.group === 'growth' ? 'growth' : 'movement'})` }} onClick=${() => addRule(name)}><${Picture} entry=${entry} width=${56} /><span>${entry.title}</span></button>`; })}</div>
    <button type="button" class="link-button" onClick=${() => openLibrary()}>See all rules</button></div>`;
}

export function RulesPanel() {
  const list = useRef(null), [said, say] = useState('');
  if (!doc.value) return null;
  const all = rules.value, folded = allFolded();
  return html`<div class="rules">
    <header class="rules-head"><h2>Each time step</h2><${Help} text="Rules act in order, on all nodes. Then the cells move." />
      <span class="grow"></span>
      ${all.length > 1 && html`<${Button} size="small" kind="ghost" icon=${folded ? 'maximize' : 'minimize'} tip=${folded ? 'Show all settings' : 'Fold all cards'} onClick=${() => foldAll(!folded)} />`}
      <${Button} size="small" icon="plus" kind=${all.length ? undefined : 'ghost'} data-tour="add-rule" onClick=${() => openLibrary()}>Add a rule<//></header>
    ${all.length ? html`<ol class="rule-list" ref=${list}>${all.map((rule, index) => html`<${RuleCard} key=${`${rule._id}.${rule.name}`} rule=${rule} index=${index} count=${all.length} listRef=${list} say=${say} />`)}</ol>` : html`<${NoRules} />`}
    <${Propagation} />
    <p class="again"><${Icon} name="repeat" size=${13} />Then the next step begins.</p>
    <div class="unseen" role="status" aria-live="polite">${said}</div><${Library} /></div>`;
}
