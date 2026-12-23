// "Do it for me": what a step of a lesson changes, as a list of small actions from the lesson file. Those that
// change the document can also be applied to a copy of it, to bring a model to the state of a later step.
import { catalogue, doc, edit, newId, rules, setUi, setView, status, ui } from '../store.js';
import { play, pause, reset, setSpeed, step as makeSteps } from '../connection.js';
import { isOwn, isRule } from './checks.js';

const list = (draft) => draft.model.dynamics.operators;
const own = (draft) => list(draft).findLast(isOwn);
function put(root, path, value) {
  const keys = path.split('.'), last = keys.pop();
  keys.reduce((part, key) => (part[key] ??= {}), root)[last] = structuredClone(value);
}

/** Actions that change the document: `(draft, action)`. */
const CHANGES = {
  add_rule(draft, { add_rule: name, parameters }) {
    if (list(draft).some((rule) => isRule(rule, name) && !rule._muted)) return;
    const start = catalogue.value?.rules.find((rule) => rule.name === name)?.start;
    list(draft).push({ name, parameters: structuredClone({ ...start, ...parameters }), _id: newId() });
  },
  remove_rule(draft, { remove_rule: name }) { draft.model.dynamics.operators = list(draft).filter((rule) => !isRule(rule, name)); },
  own_rule(draft, { own_rule: title }) {
    if (!own(draft)) list(draft).push({ name: 'blocks.birth_death', _id: newId(), parameters: { title, program: [], values: {}, ranges: {} } });
  },
  program(draft, { program, kind, values = {}, ranges = {} }) {
    CHANGES.own_rule(draft, { own_rule: 'My rule' });
    const rule = own(draft), { parameters } = rule;
    if (kind) rule.name = `blocks.${kind}`;
    // the student's own numbers stay
    Object.assign(parameters, { program: structuredClone(program), values: { ...values, ...Object.fromEntries(Object.entries(parameters.values || {}).filter(([name]) => name in values)) }, ranges: { ...parameters.ranges, ...ranges } });
  },
  parameter(draft, { parameter, rule: name, value }) {
    for (const { parameters } of list(draft).filter((rule) => !name || isRule(rule, name))) {
      if (parameters.values && parameter in parameters.values) parameters.values[parameter] = value;
      else if (parameter in parameters) parameters[parameter] = value;
    }
  },
  set(draft, { set, value }) { put(draft, set, value); },
};

/** A control that may appear only after the action before it; null after four seconds. */
async function appears(selector, text = '') {
  for (let tries = 0; tries < 40; tries += 1) {
    const element = [...document.querySelectorAll(selector)].find((item) => item.getClientRects().length && !item.disabled && new RegExp(text, 'i').test(item.textContent));
    if (element) return element;
    await new Promise((done) => { setTimeout(done, 100); });
  }
  return null;
}

/** Actions on the window and the run. */
const ACTS = {
  view: ({ view }) => setView(view),
  screen: ({ screen }) => (screen === 'builder' ? openOwnRule() : setUi({ screen, builder: null })),
  tab: ({ tab }) => setUi({ screen: 'model', builder: null, tab }),
  dialog: ({ dialog }) => setUi({ dialog }),
  play: () => { if (!status.value.playing) play(); },
  pause: () => { if (status.value.playing) pause(); },
  steps: ({ steps }) => makeSteps(steps),
  restart: () => reset('same'),
  speed: ({ speed }) => setSpeed(speed),
  wait: ({ wait }) => new Promise((done) => { setTimeout(done, wait); }),
  click: async ({ click, text }) => (await appears(click, text))?.click(),
  async choose({ choose, text }) {   // in a list
    const list = await appears(choose), option = [...(list?.options ?? [])].find((item) => new RegExp(text, 'i').test(item.textContent));
    if (option) { list.value = option.value; list.dispatchEvent(new Event('change', { bubbles: true })); }
  },
  async fill({ fill, value }) {
    const field = await appears(fill);
    if (!field) return;
    const settle = () => new Promise((done) => { setTimeout(done, 60); });   // the field draws itself between the events
    field.focus(); await settle();
    field.value = value; field.dispatchEvent(new Event('input', { bubbles: true })); await settle();
    field.dispatchEvent(new Event('change', { bubbles: true })); field.blur(); await settle();
  },
};
export function openOwnRule() {
  const rule = rules.value.findLast(isOwn);
  if (rule && (ui.value.screen !== 'builder')) setUi({ screen: 'builder', builder: rule._id, dialog: null });
}

const kindIn = (table, action) => Object.keys(table).find((name) => name in action);

/** The document with the changes of some steps, without touching the window. */
export function applied(document, steps) {
  const draft = structuredClone(document);
  for (const action of steps.flatMap((step) => step.do || [])) { const kind = kindIn(CHANGES, action); if (kind) CHANGES[kind](draft, action); }
  return draft;
}

/** Carry out the actions of one step in the window; its changes of the document are one step of undo. */
export async function perform(step) {
  const actions = step.do || [], changes = actions.filter((action) => kindIn(CHANGES, action));
  if (changes.length) edit(`Lesson: ${step.title}`, (draft) => { for (const action of changes) CHANGES[kindIn(CHANGES, action)](draft, action); });
  for (const action of actions) { const kind = kindIn(CHANGES, action) ? null : kindIn(ACTS, action); if (kind) await ACTS[kind](action); }
}
