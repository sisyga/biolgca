// The rule (or cue) of the document that the builder edits, and loose blocks kept for this browser session.
import { doc, editRule, ruleById } from '../store.js';
import { mergeKey } from './choices.js';

/** `ui.builder` is a rule id or `{id, term}`: a cue inside a reorientation rule. */
export function targetOf(builder) {
  if (!builder) return null;
  const { id, term = null } = typeof builder === 'object' ? builder : { id: builder };
  return { id, term, key: term === null ? id : `${id}/${term}` };
}

const partOf = (rule, term) => (term === null ? rule : (rule?.terms ?? rule?.parameters?.terms)?.[term]);

/** `{key, id, term, kind, name, title, program, values, ranges}`, or null if the document has no such rule. */
export function readRule(target) {
  const part = target && partOf(ruleById(target.id), target.term);
  if (!part) return null;
  const kind = target.term !== null || part.name === 'blocks.cue' ? 'cue' : 'rule';
  const { title, program = [], values = {}, ranges = {} } = part.parameters ?? {};
  return { ...target, kind, name: part.name, title: title ?? (kind === 'cue' ? 'My cue' : 'My rule'), program, values, ranges };
}

/** Write `{title, program, values, ranges, name}` (those given) into the document, as part of one undo step. */
export function writeRule(target, changes, label = 'Edit rule in the builder') {
  editRule(target.id, label, (rule) => {
    const part = partOf(rule, target.term);
    if (!part) return;
    const { name, ...parameters } = changes;
    if (name && target.term === null) part.name = name;
    part.parameters = { ...part.parameters, ...structuredClone(parameters) };
  }, { merge: mergeKey() });
}

/** What the builder has to notice when something else changes the rule (undo of the document, say). */
export const fingerprint = (rule) => JSON.stringify(rule && [rule.title, rule.program, rule.values, rule.ranges]);

// ------------------------------------------------------------------ loose blocks

const LOOSE = 'studio.loose';
const read = () => { try { return JSON.parse(sessionStorage.getItem(LOOSE)) || {}; } catch { return {}; } };
/** Blocks that are not part of the rule stay in the browser session, per document title and rule. */
const slot = (key) => `${doc.value?.model.description.title}|${key}`;
export const looseOf = (key) => read()[slot(key)] ?? [];
export function keepLoose(key, blocks) {
  const all = read();
  if (blocks.length) all[slot(key)] = blocks; else delete all[slot(key)];
  try { sessionStorage.setItem(LOOSE, JSON.stringify(all)); } catch { /* full: they last until the builder closes */ }
}
