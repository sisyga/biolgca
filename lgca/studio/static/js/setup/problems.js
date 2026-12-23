// What the server says about a part of the set-up, shown where it can be put right.
import { html } from '../lib.js';
import { problems } from '../store.js';
import { Note } from '../ui.js';

/** `at`: a pattern for the path of the problem, e.g. /^state\.fields/. */
export function Problems({ at }) {
  const found = problems.value.filter((problem) => problem.path && at.test(Array.isArray(problem.path) ? problem.path.join('.') : problem.path));
  return found.map((problem) => html`<${Note} level=${problem.level === 'warning' ? 'warning' : 'error'}>${problem.message}<//>`);
}
