// "Add a rule": the library. First the way to a rule of one's own, then templates, then the built-in rules.
// The same dialog offers cues for a rule that weighs several (`mode: 'cue'`).
import { html, signal, useState, useMemo } from '../lib.js';
import { catalogue, doc, family, ruleById } from '../store.js';
import { Dialog, Button } from '../ui.js';
import { Icon } from '../icons.js';
import { groupOf, isCombined, describeName } from './facts.js';
import { requirements, missingFields, addRule, addOwnRule, addPythonRule, addTerm, combineWith, templateMisfit, templateAlso } from './actions.js';
import { Picture, BlocksPicture } from './pictures.js';
import { pythonRules } from './python.js';
import { score, substanceIn, wordsOf } from './search.js';

/** `{mode: 'rule' | 'cue', rule: id}` while the library is open. */
export const library = signal(null);
export const openLibrary = (options = { mode: 'rule' }) => { library.value = options; };

/** What stands in the way of a rule, and what adding it changes besides. */
function condition(entry) {
  const needs = requirements(entry.name), wrong = needs.filter((need) => !need.fix);
  if (wrong.length) return { blocked: wrong.map((need) => need.message).join(' ') };
  const fields = missingFields(entry.name, entry.start, () => ({})).length;
  const also = [...needs.map((need) => need.action), ...(fields ? ['Add a field'] : [])];
  return { also: also.map((text, i) => (i ? text[0].toLowerCase() + text.slice(1) : text)).join(', ') };
}

function Item({ entry, onPick }) {
  const { blocked, also } = condition(entry), group = groupOf(entry.group);
  return html`<button type="button" class="library-item" aria-disabled=${!!blocked} style=${{ '--group': group.color }} onClick=${() => { if (!blocked) onPick(entry.name); }}>
    <${Picture} entry=${entry} /><span class="library-words"><strong>${entry.title}</strong><span>${entry.summary}</span>
      ${blocked && html`<span class="library-why"><${Icon} name="lock" size=${12} />${blocked.replace(/^This rule needs/, 'Needs').replace(/^This rule works/, 'Works')}</span>`}
      ${!blocked && also && html`<span class="library-also"><${Icon} name="plus" size=${12} />Will also: ${also[0].toLowerCase() + also.slice(1)}</span>`}</span></button>`;
}

function Own({ cue, words, onPick, onPython }) {
  const [all, showAll] = useState(false);
  const templates = (catalogue.value?.blocks?.templates || []).filter((template) => (template.kind === 'cue') === cue && score(template, words) > 0).sort((a, b) => score(b, words) - score(a, words));
  const shown = all || words.length ? templates : templates.slice(0, 6);
  const searching = words.length > 0, code = (!cue && pythonRules()?.templates || []).filter((template) => score(template, words) > 0);
  return html`${!searching && html`<section class="own"><div class="own-words"><h3>${cue ? 'Create your own cue' : 'Create your own interaction'}</h3>
      <p>${cue ? 'Build from blocks what attracts a cell.' : 'Build from blocks who acts, on what, and how likely.'}</p>
      <${Button} kind="primary" icon="blocks" onClick=${() => onPick(null)}>${cue ? 'Build a cue' : 'Start with an empty rule'}<//>
      ${code.length > 0 && html`<${Button} icon="file-code" onClick=${() => onPython(code[0])}>Write it in Python<//>`}</div><${BlocksPicture} cue=${cue} /></section>`}
    ${templates.length > 0 && html`<section class="library-group" style=${{ '--group': 'var(--custom)' }}><h3><span class="group-dot"></span>Start from a template<small>${cue ? 'Cues' : 'Rules'} built from blocks, to change as you like</small></h3>
      <div class="templates">${shown.map((template) => { const why = templateMisfit(template), also = !why && templateAlso(template);
        return html`<button type="button" class="template" aria-disabled=${!!why} onClick=${() => { if (!why) onPick(template); }}><strong>${template.title}</strong><span>${template.summary}</span>
          ${why && html`<span class="library-why"><${Icon} name="lock" size=${12} />${why}</span>`}${also && html`<span class="library-also"><${Icon} name="plus" size=${12} />Will also: ${also}</span>`}</button>`; })}</div>
      ${templates.length > shown.length && html`<button type="button" class="link-button" onClick=${() => showAll(true)}>Show all ${templates.length} templates</button>`}</section>`}
    ${code.length > 0 && html`<section class="library-group" style=${{ '--group': 'var(--custom)' }}><h3><span class="group-dot"></span>Start from Python code<small>For what blocks cannot say</small></h3>
      <div class="templates">${code.map((template) => html`<button type="button" class="template" onClick=${() => onPython(template)}><strong>${template.title}</strong><span>${template.summary}</span></button>`)}</div></section>`}`;
}

export function Library() {
  const open = library.value;
  return open ? html`<${LibraryDialog} key=${open.mode} ...${open} />` : null;
}

function LibraryDialog({ mode, rule: id }) {
  const [query, setQuery] = useState(''), [only, setOnly] = useState(null);
  const cue = mode === 'cue', words = wordsOf(query), close = () => { library.value = null; };
  void family.value; void doc.value;
  const groups = useMemo(() => {
    const rules = (catalogue.value?.rules || []).filter((entry) => (cue ? entry.cue : !entry.cue_only)).map((entry) => describeName(entry.name));
    const order = (catalogue.value?.groups || []).map((group) => group.name), names = [...new Set([...order, ...rules.map((entry) => entry.group)])];
    return names.map((name) => ({ ...groupOf(name), rules: rules.filter((entry) => entry.group === name).sort((a, b) => !!condition(a).blocked - !!condition(b).blocked) })).filter((group) => group.rules.length);
  }, [catalogue.value, doc.value, cue]);
  const pickOwn = (template) => {
    close();
    if (!cue) { addOwnRule(template); return; }
    const rule = ruleById(id);
    if (isCombined(rule)) addTerm(rule, 'blocks.cue', template); else combineWith(rule, 'blocks.cue', template);
  };
  const pick = (name) => {
    close();
    if (!cue) { addRule(name, { substance: substanceIn(words) }); return; }
    const rule = ruleById(id);
    if (isCombined(rule)) addTerm(rule, name); else combineWith(rule, name);
  };
  const shown = groups.filter((group) => !only || group.name === only).map((group) => ({ ...group, rules: group.rules.filter((entry) => score(entry, words, group.title) > 0).sort((a, b) => score(b, words, group.title) - score(a, words, group.title)) })).filter((group) => group.rules.length);
  return html`<${Dialog} title=${cue ? 'Add a cue' : 'Add a rule'} width=${940} class="library" onClose=${close}>
    <div class="library-find"><label class="search"><${Icon} name="search" size=${15} /><input type="search" class="input" autofocus placeholder=${cue ? 'Search cues' : 'What should the cells do?'} aria-label="Search" value=${query} onInput=${(event) => setQuery(event.target.value)} /></label>
      ${groups.length > 1 && html`<div class="rx-chips" role="group" aria-label="Groups"><button type="button" class="rx-chip" aria-pressed=${!only} onClick=${() => setOnly(null)}>All</button>
        ${groups.map((group) => html`<button type="button" class="rx-chip" aria-pressed=${only === group.name} data-tip=${group.help} onClick=${() => setOnly(only === group.name ? null : group.name)}><span class="group-dot" style=${{ '--group': group.color }}></span>${group.title}</button>`)}</div>`}</div>
    ${!only && html`<${Own} cue=${cue} words=${words} onPick=${pickOwn} onPython=${(template) => { close(); addPythonRule(template); }} />`}
    ${shown.map((group) => html`<section class="library-group" key=${group.name} style=${{ '--group': group.color }}><h3><span class="group-dot"></span>${group.title}<small>${group.help}</small></h3>
      <div class="library-grid">${group.rules.map((entry) => html`<${Item} key=${entry.name} entry=${entry} onPick=${pick} />`)}</div></section>`)}
    ${!shown.length && html`<div class="empty"><strong>No ready-made ${cue ? 'cue' : 'rule'} matches “${query}”</strong><p class="hint">Try another word, or build it from blocks.</p><${Button} icon="blocks" onClick=${() => pickOwn(null)}>Create your own<//></div>`}
  <//>`;
}
