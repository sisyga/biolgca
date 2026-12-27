// Rules that are written in Python inside the document (`python.rule`): what the code defines, asked for once per
// version of the code (`python/check`). There only where the server allows them, see python_rules.py.
import { signal } from '../lib.js';
import { catalogue, doc, editRule, newId } from '../store.js';
import { api } from '../connection.js';

export const isPython = (rule) => rule?.name === 'python.rule';
export const pythonRules = () => catalogue.value?.python || null;

const known = signal({});       // source -> the answer
const asking = new Map();       // source -> promise
/** `{ok, error, line, name, kind, parameters, summary}` of a source. */
export function checkSource(source) {
  if (known.peek()[source]) return Promise.resolve(known.peek()[source]);
  if (!asking.has(source)) asking.set(source, api('python/check', { body: { source } }).then((answer) => { known.value = { ...known.value, [source]: answer }; return answer; }).finally(() => asking.delete(source)));
  return asking.get(source);
}
/** The same, if it is there already; else null, and whoever asked is drawn again when it comes. */
export function detailsOf(rule) {
  const source = rule.parameters?.source || '', found = known.value[source];
  if (!found && source) checkSource(source).catch(() => {});
  return found || null;
}

/** A name in words. */
const words = (name) => { const text = String(name).replace(/_/g, ' '); return text[0].toUpperCase() + text.slice(1); };
/** A title that nobody chose: none, or that of an example. */
const given = (title) => !title || pythonRules().templates.some((template) => template.title === title);
/** New code for a rule. The title follows the name of the function when that changes, unless the user chose one. */
export async function writeSource(rule, source) {
  const answer = await checkSource(source);
  if (!answer.ok) return answer;
  const before = detailsOf(rule);
  editRule(rule._id, 'Change the Python code', (draft) => {
    const { title, values = {} } = draft.parameters, names = new Set(answer.parameters.map((parameter) => parameter.name));
    draft.parameters = { title: answer.name !== before?.name && (given(title) || title === words(before?.name || 'x')) ? words(answer.name) : title, source, values: Object.fromEntries(Object.entries(values).filter(([name]) => names.has(name))) };
  });
  return answer;
}

export const pythonRule = ({ title = 'My rule', source, values = {} }) => ({ name: 'python.rule', _id: newId(), parameters: { title, source, values } });

/** The code of a rule made of blocks, as the source of a rule in Python. */
export async function sourceOfBlocks(rule) {
  const { program, values } = rule.parameters;
  const answer = await api('blocks/check', { body: { kind: 'rule', program, values, document: doc.value } });
  if (!answer.python) throw new Error('These blocks are not a complete rule yet.');
  return answer.python;
}
