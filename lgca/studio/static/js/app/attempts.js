// Suggestions in the notes that name a number of the model, "Strength β = 0.3: too weak", can be pressed:
// the value goes into the running model, and a second press takes it back.
import { html } from '../lib.js';
import { doc, catalogue, status } from '../store.js';
import { play } from '../connection.js';
import { formatNumber } from '../ui.js';
import { variables } from '../plots/sweep.js';
import { useValues } from '../plots/sweepjob.js';

const before = new Map();   // path -> the value that a press replaced
const plain = (text) => text.toLowerCase().replace(/[“”"*]/g, '').replace(/−/g, '-').trim();

/** `{variable, value, words, rest}` of a suggestion that begins with `name = number` or `Rule > name = number`; else null. */
export function attempt(text) {
  const match = /^(?:Set )?(?:([^:=>]+?) > )?([^:=>]+?) = ([-−]?\d+(?:\.\d+)?)(?=[\s:,.]|$)/.exec(text);
  if (!match || !catalogue.value) return null;
  const [words, rule, name] = match, wanted = plain(name);
  const found = variables(doc.value.model, catalogue.value.rules, doc.value.studio.species).filter(({ label }) => {
    const cut = label.lastIndexOf(': '), own = plain(label.slice(cut + 2));
    return (own === wanted || own.endsWith(` ${wanted}`) || own.replace(/ \S+$/, '') === wanted) && (!rule || plain(label.slice(0, Math.max(0, cut))) === plain(rule));
  });
  return found.length === 1 ? { variable: found[0], value: Number(match[3].replace('−', '-')), words, rest: text.slice(words.length) } : null;
}

/** The part of the suggestion that can be pressed. */
export function Attempt({ variable, value, words }) {
  const on = variable.value === value, back = before.get(variable.path);
  const press = () => {
    const axis = [{ path: variable.path, label: variable.label }];
    const use = (number) => useValues(axis, [number], `Set ${variable.label} = ${formatNumber(number)}`);
    if (on) { if (back !== undefined) use(back); return; }
    before.set(variable.path, variable.value); use(value);
    if (!status.value.playing) play();
  };
  return html`<button type="button" class="attempt" aria-pressed=${on} onClick=${press}
    data-tip=${on ? (back === undefined ? 'The model has this value' : `Back to ${formatNumber(back)}`) : `Try it: now ${formatNumber(variable.value)}`}>${words}</button>`;
}
