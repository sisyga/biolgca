// "Explain": goes through the rule statement by statement, points at the block and says in words what it
// does and why one would use it.
import { html, useEffect, useState } from '../lib.js';
import { doc } from '../store.js';
import { api } from '../connection.js';
import { Button } from '../ui.js';
import { rule } from './choices.js';

export function Explain({ editor, onClose }) {
  const { program, board } = editor, [at, setAt] = useState(0), [texts, setTexts] = useState({});
  const index = Math.min(at, program.length - 1), statement = program[index], definition = board.table[statement?.block];
  useEffect(() => {
    if (!statement) { onClose(); return undefined; }
    board.point(['program', index]);
    let gone = false;
    // The sentence of one statement is the sentence of a rule that has only this statement.
    api('blocks/check', { body: { kind: rule.value.kind, program: [statement], values: rule.value.values, document: doc.value } })
      .then((answer) => { if (!gone) setTexts((now) => ({ ...now, [index]: answer.text || '' })); }, () => {});
    return () => { gone = true; };
  }, [index, JSON.stringify(statement)]);
  useEffect(() => {
    const onKey = (event) => { if (event.key === 'Escape' && !event.defaultPrevented && !document.querySelector('.popover, .backdrop')) onClose(); };
    window.addEventListener('keydown', onKey); return () => window.removeEventListener('keydown', onKey);
  }, []);
  if (!statement) return null;
  const last = index === program.length - 1;
  return html`<div class="blk-explain" role="region" aria-label="Explanation" aria-live="polite">
    <div class="row"><span class="badge num">Block ${index + 1} of ${program.length}</span><span class="grow"></span><${Button} size="small" kind="ghost" icon="x" tip="Close" onClick=${onClose} /></div>
    <p class="what">${texts[index] || definition?.help || 'A block this version does not know.'}</p>
    ${texts[index] && definition?.help && html`<p class="hint">${definition.help}</p>`}
    ${definition?.example && html`<p class="hint">Example: ${definition.example}</p>`}
    ${last && html`<p class="hint">${rule.value.kind === 'cue' ? 'Then every cell picks its direction, the preferred ones more often.' : 'Then the next rule follows; at the end of the time step the moving cells go one node further.'}</p>`}
    <div class="row"><${Button} size="small" disabled=${!index} onClick=${() => setAt(index - 1)}>Back<//><span class="grow"></span>
      ${last ? html`<${Button} size="small" kind="primary" onClick=${onClose}>Finish<//>` : html`<${Button} size="small" kind="primary" onClick=${() => setAt(index + 1)}>Next block<//>`}</div></div>`;
}
