// One rule of the time step as a card.
import { html, useEffect, useLayoutEffect, useRef, useState } from '../lib.js';
import { info, problems, rules, status, ui } from '../store.js';
import { play, reset } from '../connection.js';
import { Icon } from '../icons.js';
import { Button, Menu, Note, toast } from '../ui.js';
import { describeRule, isBlocks, isCombined, isCue, cueShape, isUnset, ruleTitle } from './facts.js';
import { applyFix, change, collapsed, continueInPython, duplicate, fresh, misfits, move, mute, openBuilder, remove, rename, setParameter, toggleCollapsed, untried, isLate } from './actions.js';
import { isPython, pythonRules, sourceOfBlocks } from './python.js';
import { sentences } from './sentences.js';
import { Parameters } from './editors/index.js';
import { ResponseCurve } from './editors/probability.js';
import { Rose } from './rose.js';
import { CombinedBody, OwnValues } from './cues.js';
import { openLibrary } from './library.js';
import { PythonValues } from '../blocks/pythoneditor.js';
import { grab } from './drag.js';

/** The name of the rule: click to change it; empty brings back the usual name. */
function Title({ rule, entry, editing, setEditing }) {
  if (editing) return html`<${TitleInput} rule=${rule} entry=${entry} onEnd=${() => setEditing(false)} />`;
  return html`<h3 class="rule-title"><button type="button" onClick=${() => setEditing(true)} data-tip="Click to rename">${ruleTitle(rule)}</button></h3>`;
}
function TitleInput({ rule, entry, onEnd }) {
  const input = useRef(null), done = useRef(false);
  useLayoutEffect(() => { input.current.focus(); input.current.select(); }, []);
  const end = (event, keep) => {
    if (done.current) return;  // leaving the field, which Enter and Escape do as well
    done.current = true;
    const text = event.target.value.trim();
    onEnd();
    if (keep && text !== ruleTitle(rule)) rename(rule, text);
  };
  return html`<input ref=${input} class="input rule-title" aria-label="Name of the rule" placeholder=${entry.title} defaultValue=${ruleTitle(rule)} onBlur=${(event) => end(event, true)}
    onKeyDown=${(event) => { if (event.key === 'Enter') end(event, true); if (event.key === 'Escape') { event.stopPropagation(); end(event, false); } }} />`;
}

/** The switch between resting and moving as a curve, for the rules that give it as κ and θ. */
function RestCurve({ rule, set }) {
  const { kappa = 5, theta = 0.75, density = 'node', probability } = rule.parameters || {};
  if (!isUnset(probability) || typeof (kappa ?? 5) !== 'number' || typeof (theta ?? 0.75) !== 'number') return null;
  const value = { max: 1, cues: [{ name: 'density', scope: density, kappa: kappa ?? 5, theta: theta ?? 0.75 }] };
  return html`<${ResponseCurve} value=${value} index=${0} fixed label="probability to rest" onChange=${(next, live) => set({ name: 'theta', label: 'threshold θ' }, next.cues[0].theta, live)} />`;
}

/** `go_or_rest` takes a crowding switch (κ, θ) or any other response, one at a time. */
function OtherResponse({ rule }) {
  const { probability, kappa = 5, theta = 0.75, density } = rule.parameters || {}, simple = isUnset(probability);
  const swap = () => change(rule, 'probability', simple ? 'Other cues' : 'Respond to crowding', (draft) => {
    const p = draft.parameters;
    for (const name of ['probability', 'kappa', 'theta', 'density']) delete p[name];
    if (simple) p.probability = { max: 1, cues: [{ name: 'density', ...(density === 'neighbourhood' ? { scope: density } : {}), kappa: typeof kappa === 'number' ? kappa : 5, theta: typeof theta === 'number' ? theta : 0.75 }] };
    else Object.assign(p, { kappa: 5, theta: 0.75 });
  });
  return html`<div><button type="button" class="link-button" onClick=${swap}>${simple ? 'Respond to something else, such as a field…' : 'Back to the simple response to crowding'}</button></div>`;
}

function Body({ rule, entry }) {
  const set = (parameter, value, live) => setParameter(rule, parameter, value, live);
  if (isCombined(rule)) return html`<${CombinedBody} rule=${rule} onParameter=${set} />`;
  if (isBlocks(rule)) {
    const { values, ranges, program } = rule.parameters || {};
    return html`<${OwnValues} values=${values} ranges=${ranges} onChange=${(name, value, live) => change(rule, `values.${name}`, `Change ${name}`, (draft) => { draft.parameters.values[name] = value; }, live)} />
      <${Button} icon="blocks" kind=${program?.length ? undefined : 'primary'} class="wide" onClick=${() => openBuilder(rule._id)}>${program?.length ? 'Edit blocks' : 'Build it from blocks'}<//>`;
  }
  if (isPython(rule)) {
    return html`${entry.parameters.length > 0 && html`<${PythonValues} rule=${rule} details=${entry} />`}
      <${Button} icon="file-code" class="wide" onClick=${() => openBuilder(rule._id)}>Edit the code<//>`;
  }
  const shape = isCue(rule.name) && cueShape(rule.name), { beta = 1 } = rule.parameters || {};
  const switches = ['go_or_rest', 'go_or_grow.switch'].includes(rule.name);
  return html`${switches && html`<${RestCurve} rule=${rule} set=${set} />`}
    <${Parameters} parameters=${entry.parameters} values=${rule.parameters} rule=${rule} onChange=${set} most=${rule.name === 'pde' ? 4 : 3}
      aside=${shape && { name: 'beta', element: html`<${Rose} beta=${beta ?? 1} name=${rule.name} shape=${shape} />` }} />
    ${rule.name === 'go_or_rest' && html`<${OtherResponse} rule=${rule} />`}`;
}

/** What the rule does now. A rule from many blocks has a long text: its beginning, and the rest on demand. */
function Sentence({ text }) {
  const [whole, setWhole] = useState(false), long = text.length > 190;
  return html`<div class="rule-sentence"><p class=${long && !whole ? 'clamp' : ''}>${text.replace(/ = /g, "\u00a0=\u00a0")}</p>
    ${long && html`<button type="button" class="link-button" aria-expanded=${whole} onClick=${() => setWhole(!whole)}>${whole ? 'Show less' : 'Read all'}</button>`}</div>`;
}

function Troubles({ rule }) {
  const lacking = rule._muted ? [] : misfits(rule), reported = problems.value.filter((problem) => problem.operator === rule._id);
  if (!lacking.length && !reported.length) return null;
  if (lacking.length) return lacking.map((need) => html`<${Note} level="warning" key=${need.message}>${need.message}${need.fix ? html` <button type="button" class="link-button" onClick=${() => applyFix(rule, need)}>${need.action}</button>` : need.action ? ' Change this in Setup.' : ''}<//>`);
  return reported.map((problem) => html`<${Note} level=${problem.level || 'error'} key=${problem.message}>${problem.message}<//>`);
}

/** A rule that the compiled core cannot run slows the whole model: the card says so, and why. Of a model that NumPy
 *  runs as a whole, the transport says it once. */
function Slow({ rule }) {
  const { backend, operators = [] } = info.value ?? {}, engine = operators.find((item) => item.id === rule._id);
  if (!backend?.fast || backend.reason || rule._muted || !engine || engine.compiled) return null;
  return html`<button type="button" class="engine tap-tip" data-tip=${`Slower: NumPy runs this rule, not the compiled core. Reason: ${engine.reason}`}>NumPy</button>`;
}

async function toPython(rule) {
  try { continueInPython(rule, await sourceOfBlocks(rule)); } catch (error) { toast(error.message); }
}

/** Why nothing is to be seen of a rule, and what to do about it. */
function Next({ rule }) {
  if (rule._muted || untried.value?.id !== rule._id || (isBlocks(rule) && !rule.parameters?.program?.length)) return null;
  const { step } = untried.value, again = async () => { await reset(); play(); };
  if (isLate(step)) return html`<p class="rule-next"><${Icon} name="info" size=${14} /><span>At work since step ${step}.</span><${Button} size="small" icon="rotate-ccw" onClick=${again}>Restart<//></p>`;
  if (status.value.playing) return null;
  return html`<p class="rule-next"><${Icon} name="info" size=${14} /><span>Press play to see it at work.</span><${Button} size="small" icon="play" onClick=${play}>Play<//></p>`;
}

export function RuleCard({ rule, index, count, listRef, say }) {
  const entry = describeRule(rule), folded = collapsed.value.has(rule._id), muted = !!rule._muted;
  const [editing, setEditing] = useState(false), [about, setAbout] = useState(false), card = useRef(null);
  const sentence = (isBlocks(rule) && !rule.parameters?.program?.length ? null : sentences.value[rule._id]) || entry.summary, broken = problems.value.some((problem) => problem.operator === rule._id && problem.level === 'error');
  const isFresh = fresh.value === rule._id;
  useEffect(() => {
    if (!isFresh || ui.value.screen !== 'model') return undefined;
    card.current?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
    const timer = setTimeout(() => { if (fresh.value === rule._id) fresh.value = null; }, 1600);
    return () => clearTimeout(timer);
  }, [isFresh, ui.value.screen]);
  const shift = (by) => {
    if (!move(rule._id, index + by)) return;
    say(`${ruleTitle(rule)}: now ${index + by + 1} of ${count}`);
    requestAnimationFrame(() => requestAnimationFrame(() => { const grip = listRef.current?.querySelector(`[data-rule="${rule._id}"] .grip`); grip?.focus(); grip?.scrollIntoView({ block: 'nearest' }); }));
  };
  const onGripKey = (event) => { const by = { ArrowUp: -1, ArrowDown: 1 }[event.key]; if (by) { event.preventDefault(); shift(by); } };
  const own = isBlocks(rule) || isPython(rule), canCombine = !own && !isCombined(rule) && isCue(rule.name);
  return html`<li ref=${card} data-rule=${rule._id} class=${`rule ${folded ? 'folded' : ''} ${muted ? 'muted' : ''} ${broken ? 'broken' : ''} ${isFresh ? 'fresh' : ''}`} style=${{ '--group': entry.color }}>
    <div class="rule-head"><button type="button" class="grip" aria-label=${`Move “${ruleTitle(rule)}”, ${index + 1} of ${count}. Use the arrow keys.`} data-tip="Drag to reorder" onPointerDown=${(event) => grab(event, rule._id, listRef.current)} onKeyDown=${onGripKey}><${Icon} name="grip-vertical" size=${15} /></button>
      <button type="button" class="rule-icon" aria-expanded=${!folded} aria-label=${folded ? 'Show settings' : 'Hide settings'} data-tip=${folded ? 'Show settings' : 'Hide settings'} onClick=${() => toggleCollapsed(rule._id)}><${Icon} name=${entry.icon} size=${16} /></button>
      <${Title} rule=${rule} entry=${entry} editing=${editing} setEditing=${setEditing} />
      <${Slow} rule=${rule} />
      <label class="switch" data-tip=${muted ? 'Off' : 'On'}><input type="checkbox" role="switch" checked=${!muted} aria-label=${`${ruleTitle(rule)}: on or off`} onChange=${(event) => mute(rule, !event.target.checked)} /></label>
      <${Menu} align="end" button=${({ toggle, open }) => html`<${Button} size="small" kind="ghost" icon="ellipsis-vertical" tip="More" aria-expanded=${open} onClick=${toggle} />`} items=${[
        isBlocks(rule) && { label: 'Edit blocks', icon: 'blocks', onClick: () => openBuilder(rule._id) },
        isBlocks(rule) && pythonRules() && !!rule.parameters?.program?.length && { label: 'Continue in Python', icon: 'file-code', onClick: () => toPython(rule) },
        isPython(rule) && { label: 'Edit the code', icon: 'file-code', onClick: () => openBuilder(rule._id) },
        own && '-',
        { label: 'Rename', icon: 'pencil', onClick: () => setEditing(true) },
        { label: 'Duplicate', icon: 'copy', onClick: () => duplicate(rule) },
        { label: 'Move up', icon: 'arrow-up', disabled: index === 0, onClick: () => shift(-1) },
        { label: 'Move down', icon: 'arrow-down', disabled: index === count - 1, onClick: () => shift(1) },
        !own && (entry.formula || entry.help || entry.summary) && { label: about ? 'Hide the explanation' : 'Explain this rule', icon: 'book-open', onClick: () => setAbout(!about) },
        '-', { label: 'Delete', icon: 'trash-2', danger: true, onClick: () => remove(rule) }]} /></div>
    ${(folded || own) && html`<${Sentence} text=${sentence} />`}<${Next} rule=${rule} />
    <div class="rule-body"><${Troubles} rule=${rule} />
      ${about && html`<div class="about"><div class="row"><strong class="grow">What it does</strong><${Button} size="small" kind="ghost" icon="x" tip="Close" onClick=${() => setAbout(false)} /></div>
        <p>${sentence}</p>${entry.help && html`<p>${entry.help}</p>`}${entry.formula && html`<p class="formula">${entry.formula}</p>`}${entry.known && !isCombined(rule) && html`<p class="hint">In Python: <code>${rule.name}</code></p>`}</div>`}
      <${Body} rule=${rule} entry=${entry} />
      ${canCombine && html`<div><button type="button" class="link-button" data-tip="Both cues act in one decision, each with its own strength" onClick=${() => openLibrary({ mode: 'cue', rule: rule._id })}><${Icon} name="plus" size=${12} />Combine with another cue</button></div>`}</div></li>`;
}
export const allFolded = () => rules.value.length > 0 && rules.value.every((rule) => collapsed.value.has(rule._id));
export const foldAll = (fold) => { collapsed.value = fold ? new Set(rules.value.map((rule) => rule._id)) : new Set(); };
