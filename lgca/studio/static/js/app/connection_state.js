// What the window says about the server and the model: the state in the top bar, the list of problems,
// and a calm explanation when the server is gone.
import { html, signal, computed, useEffect } from '../lib.js';
import { status, problems, info, dirty, rules } from '../store.js';
import { Popover } from '../ui.js';
import { Icon } from '../icons.js';
import { showRule, showSide } from './actions.js';

const connected = computed(() => status.value.connected);
const busy = computed(() => status.value.busy);
/** False during the first moments of an interruption, which nobody needs to hear about. */
export const lost = signal(false);
/** True once a connection has been there, so that the start is not called an interruption. */
const met = signal(false);
/** Building a model that takes longer than a moment. */
const slow = signal(false);

export function StateChip() {
  const here = connected.value, working = busy.value;
  useEffect(() => {
    if (here) { met.value = true; lost.value = false; return undefined; }
    const timer = setTimeout(() => { lost.value = true; }, met.value ? 2500 : 6000);
    return () => clearTimeout(timer);
  }, [here]);
  useEffect(() => {
    if (!working) { slow.value = false; return undefined; }
    const timer = setTimeout(() => { slow.value = true; }, 300);
    return () => clearTimeout(timer);
  }, [working]);
  if (!here && status.value.refused) return html`<span class="server-state off" role="status" data-tip="biolgca Studio was started again and has a new address. Open the one that it printed in the terminal; your model is kept in this browser."><span class="dot"></span><span class="words">Open the new address</span></span>`;
  if (lost.value) return html`<span class="server-state off" role="status" data-tip="The server does not answer. The window tries again every few seconds."><span class="dot"></span><span class="words">Not connected</span></span>`;
  if (!here) return html`<span class="server-state wait" role="status"><span class="dot"></span><span class="words">${met.value ? 'Reconnecting…' : 'Connecting…'}</span></span>`;
  if (slow.value) return html`<span class="server-state wait" role="status" data-tip="The model on the stage is being brought up to date"><span class="dot"></span><span class="words">Updating…</span></span>`;
  const list = problems.value;
  if (list.length) return html`<${Problems} list=${list} />`;
  return html`<span class="server-state ok" role="status" data-tip=${`The model runs as shown on the left. ${dirty.value ? 'Changes are kept in this browser until you save them.' : ''}`}><span class="dot"></span><span class="words">Ready</span></span>`;
}

/** What the card of the rule says; the module of the rules comes on its own time. */
const titleOf = signal((rule) => rule._label || rule.name);
import('../rules/facts.js').then((facts) => { if (facts.ruleTitle) titleOf.value = facts.ruleTitle; }).catch(() => {});

function Problems({ list }) {
  const errors = list.filter((item) => item.level === 'error').length;
  const label = errors ? `${errors} ${errors === 1 ? 'problem' : 'problems'}` : `${list.length} ${list.length === 1 ? 'hint' : 'hints'}`;
  return html`<${Popover} align="end" class="problems" button=${({ toggle, open }) => html`
      <button type="button" class=${`server-state ${errors ? 'bad' : 'warn'}`} aria-expanded=${open} onClick=${toggle} data-tip="Show what is wrong">
        <${Icon} name=${errors ? 'circle-x' : 'triangle-alert'} size=${14} /><span class="words">${label}</span></button>`}>
    ${(close) => html`<div class="problem-list">
      ${errors > 0 && html`<p class="hint">The view shows the last model that worked. Correct this and it follows again.</p>`}
      ${list.map((item) => { const rule = rules.value.find((one) => one._id === item.operator); return html`
        <div class=${`problem ${item.level}`}><${Icon} name=${item.level === 'error' ? 'circle-x' : 'triangle-alert'} size=${15} />
          <div class="grow">${rule && html`<strong>${titleOf.value(rule)}</strong>`}<p>${item.message}</p>
            <button type="button" class="text-link" onClick=${() => { close(); if (rule) showRule(rule._id); else showSide('left', { tab: 'setup' }); }}>
              ${rule ? 'Go to this rule' : 'Go to Setup'}</button></div></div>`; })}
    </div>`}<//>`;
}

/** Over the stage when the server is gone for more than a moment. */
export function Lost() {
  if (!lost.value) return null;
  return html`<div class="lost" role="alert"><${Icon} name="unplug" size=${26} stroke=${1.5} />
    <strong>${met.value ? 'The server stopped' : 'The server does not answer'}</strong>
    <p>Start <code>biolgca studio</code> again in your terminal and open the address that it prints. Your model is kept in this browser${info.value ? ', and you can go on editing it here' : ''}.</p>
    <p class="quiet">On another machine? Check that the SSH tunnel is still open. This window reconnects by itself.</p></div>`;
}
