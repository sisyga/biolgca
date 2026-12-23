// The conditions of the lessons: small objects from the lesson files, evaluated against what the window shows.
// docs/development/studio.md ("Lessons") lists them. A condition looks and never changes anything.
import { doc, rules, series, status, ui, view } from '../store.js';

const isObject = (value) => value !== null && typeof value === 'object';
const near = (a, b) => a === b || (typeof a === 'number' && typeof b === 'number' && Math.abs(a - b) <= 1e-9 * Math.max(1, Math.abs(a), Math.abs(b)));

/** `{is, not, above, below, between}`: does a value fit? Without any of them it only has to be there. */
function fits(value, wanted) {
  if ('is' in wanted && !near(value ?? null, wanted.is)) return false;
  if ('not' in wanted && near(value ?? null, wanted.not)) return false;
  if ('above' in wanted && !(value > wanted.above)) return false;
  if ('below' in wanted && !(value < wanted.below)) return false;
  if ('between' in wanted && !(value >= wanted.between[0] && value <= wanted.between[1])) return false;
  return value !== undefined;
}
const at = (root, path) => path.split('.').reduce((value, key) => value?.[key], root);

// ------------------------------------------------------------------ rules and blocks

const active = () => rules.value.filter((rule) => !rule._muted);
export const isOwn = (rule) => rule.name?.startsWith('blocks.') && rule.name !== 'blocks.cue';
/** `"random_walk"`, `"blocks"` (a rule of one's own); several names with | between them. */
export const isRule = (rule, name) => name.split('|').some((one) => (one === 'blocks' ? isOwn(rule) : rule.name === one || rule.terms?.some((term) => term.name === one)));

/** Every block of a program from the outside in, as `visit(block)`. */
function everyBlock(value, visit) {
  if (Array.isArray(value)) return value.some((item) => everyBlock(item, visit));
  if (!isObject(value)) return false;
  return (typeof value.block === 'string' && visit(value)) || Object.values(value).some((item) => everyBlock(item, visit));
}

/** Does a part of a program look like the pattern? Keys that the pattern leaves out do not matter. */
export function matches(value, pattern, values = {}) {
  if (!isObject(pattern)) return near(value ?? null, pattern);
  if (Array.isArray(pattern)) return Array.isArray(value) && pattern.every((item) => value.some((one) => matches(one, item, values)));
  const { has = [], any, ...parts } = pattern;
  if (![].concat(has).every((part) => everyBlock(value, (block) => matches(block, typeof part === 'string' ? { block: part } : part, values)))) return false;
  if (any && !any.some((one) => matches(value, one, values))) return false;
  if ('number' in pattern) {   // a number typed in, or a parameter with such a value
    const number = value?.block === 'parameter' ? values[value.name] : value;
    return typeof number === 'number' && fits(number, pattern.number);
  }
  return !Object.keys(parts).length || (isObject(value) && Object.entries(parts).every(([key, part]) => matches(value[key], part, values)));
}

// --------------------------------------------------------------------------- the run

/** Where the steps begin that count: when the lesson step was opened, or the last change of the model since. */
function since(begin) {
  if (series.run !== begin.run) return Math.max(0, ...series.changes);
  return Math.max(begin.step, ...series.changes);
}
const lastStep = () => (series.steps.length ? series.steps.at(-1) : 0);
/** Steps made with the model as it is now, since the lesson step was opened. */
export const stepsMade = (begin) => Math.max(0, lastStep() - since(begin));
/** The values of a measurement from a step on. */
export function measured(name, from) {
  const values = series.values[name];
  if (!values) return [];
  let first = series.steps.length;
  while (first && series.steps[first - 1] >= from) first -= 1;
  return values.slice(first).filter((value) => value !== null && Number.isFinite(value));
}
export const mean = (values) => values.reduce((sum, value) => sum + value, 0) / values.length;

function measure(condition, begin) {
  const values = measured(condition.measure, series.run === begin.run ? begin.step : 0);
  if (!values.length) return false;
  const now = values.at(-1);
  if ('falls_by' in condition) return now <= (1 - condition.falls_by) * Math.max(...values);
  if ('rises_by' in condition) return now >= (1 + condition.rises_by) * Math.min(...values) && now > values[0];
  return fits(now, condition);
}

// ---------------------------------------------------------------------- conditions

const shown = (selector) => [...document.querySelectorAll(selector)].some((element) => element.getClientRects().length);

const KINDS = {
  all: ({ all }, begin) => all.every((one) => holds(one, begin)),
  any: ({ any }, begin) => any.some((one) => holds(one, begin)),
  no: ({ no }, begin) => !holds(no, begin),
  rule: ({ rule }) => active().some((one) => isRule(one, rule)),
  block: ({ block, ...rest }) => active().filter(isOwn).some(({ parameters }) => everyBlock(parameters.program,
    (one) => matches(one, { ...(typeof block === 'string' ? { block } : block), ...rest }, parameters.values))),
  parameter: ({ parameter, rule, ...wanted }) => active().filter((one) => !rule || isRule(one, rule))
    .some(({ parameters = {} }) => [parameters.values?.[parameter], parameters[parameter]].some((value) => value !== undefined && fits(value, wanted))),
  document: ({ document: path, ...wanted }) => fits(at(doc.value, path), wanted),
  changed: ({ changed }, begin) => JSON.stringify(at(doc.value, changed)) !== JSON.stringify(at(begin.doc, changed)),
  view: ({ view: name, ...wanted }) => fits(view.value[name], wanted),
  screen: ({ screen }) => ui.value.screen === screen,
  tab: ({ tab }) => ui.value.screen === 'model' && ui.value.tab === tab,
  dialog: ({ dialog }) => ui.value.dialog === dialog,
  playing: ({ playing }) => status.value.playing === playing,
  steps: ({ steps }, begin) => stepsMade(begin) >= steps,
  restarted: ({ restarted }, begin) => (series.run !== begin.run) === restarted,
  measure,
  clicked: (condition, begin) => begin.clicked.includes(JSON.stringify(condition)),
  shown: ({ shown: selector }) => shown(selector),
};
/** Whether a condition of a lesson holds; `begin`: what the window was like when the step was opened. */
export function holds(condition, begin) {
  const kind = Object.keys(KINDS).find((name) => name in condition);
  if (!kind) throw new Error(`A lesson has the unknown condition ${JSON.stringify(condition)}`);
  return !!KINDS[kind](condition, begin);
}
export const beginning = () => ({ doc: doc.value, run: series.run, step: lastStep(), clicked: [] });

/** Note a click for the conditions that wait for one, at once: a button may be another one a moment later. */
export function noteClick(condition, begin, path) {
  for (const one of [...(condition.all ?? []), ...(condition.any ?? [])]) noteClick(one, begin, path);
  if ('clicked' in condition && path.some((element) => element.matches?.(condition.clicked) && new RegExp(condition.text ?? '', 'i').test(element.textContent))) begin.clicked.push(JSON.stringify(condition));
}
