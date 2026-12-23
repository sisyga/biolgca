// The notes of a model beside the stage: what it shows and what to try. Examples bring them along
// (`studio.notes`); the user can write their own.
import { html, signal, computed, useState } from '../lib.js';
import { doc, edit } from '../store.js';
import { Button } from '../ui.js';
import { Icon } from '../icons.js';
import { showSide } from './actions.js';
import { attempt, Attempt } from './attempts.js';

const notes = computed(() => (doc.value?.studio.notes || '').trim());
const title = computed(() => doc.value?.model.description.title);
const details = computed(() => doc.value?.model.description.details || '');
export const notesOpen = signal(localStorage.getItem('studio.notes') !== '0');
export const showNotes = (open) => { notesOpen.value = open; localStorage.setItem('studio.notes', open ? '1' : '0'); if (open) showSide('right'); };

/** `**bold**`, `*italic*`, `` `code` `` and addresses within a line; nothing is taken as HTML. */
function inline(text) {
  return text.split(/(\*\*[^*]+\*\*|\*[^*\s][^*]*\*|`[^`]+`|https:\/\/[^\s)]+[^\s).,;])/).map((part) => {
    if (part.startsWith('https://')) return html`<a href=${part} target="_blank" rel="noopener noreferrer">${part.replace(/^https:\/\/(www\.)?/, '')}</a>`;
    if (part.startsWith('**') && part.length > 4) return html`<strong>${part.slice(2, -2)}</strong>`;
    if (part.startsWith('`') && part.length > 2) return html`<code>${part.slice(1, -1)}</code>`;
    if (part.startsWith('*') && part.length > 2) return html`<em>${part.slice(1, -1)}</em>`;
    return part;
  });
}

/** Paragraphs, lists (`- `, `1. `) and headings (`# `, or a line that ends with a colon before a list). */
export function parseNotes(text) {
  const blocks = [];
  for (const raw of text.split('\n')) {
    const line = raw.trim(), item = /^(?:[-*•]|\d+[.)])\s+(.*)$/.exec(line), head = /^#+\s+(.*)$/.exec(line), attempt = /^try(?: this)?:\s*(.*)$/i.exec(line);
    const last = blocks.at(-1);
    if (!line) blocks.push({ kind: 'gap' });
    else if (head) blocks.push({ kind: 'head', text: head[1] });
    else if (attempt) { blocks.push({ kind: 'head', text: 'Try' }); if (attempt[1]) blocks.push({ kind: 'list', items: [attempt[1]] }); }
    else if (item) { if (last?.kind === 'list') last.items.push(item[1]); else blocks.push({ kind: 'list', items: [item[1]] }); }
    else if (last?.kind === 'text') last.text += ` ${line}`;
    else if (last?.kind === 'list' && /^\s/.test(raw)) last.items[last.items.length - 1] += ` ${line}`;
    else blocks.push({ kind: 'text', text: line });
  }
  return blocks.filter((block) => block.kind !== 'gap');
}

const Suggestion = ({ text }) => { const found = attempt(text); return html`<li>${found && html`<${Attempt} ...${found} />`}${inline(found ? found.rest : text)}</li>`; };
const Block = ({ block, attempts }) => (block.kind === 'list' ? html`<ul>${block.items.map((item) => (attempts ? html`<${Suggestion} text=${item} />` : html`<li>${inline(item)}</li>`))}</ul>` : html`<p>${inline(block.text)}</p>`);

/** The text with its suggestions; further parts with a heading (reference, symbols) are folded away. */
export function NotesText({ text }) {
  const parts = [{ title: null, blocks: [] }];
  for (const block of parseNotes(text)) { if (block.kind === 'head') parts.push({ title: block.text.replace(/:$/, ''), blocks: [] }); else parts.at(-1).blocks.push(block); }
  return html`<div class="notes-text">${parts.filter((part) => part.title || part.blocks.length).map(({ title: heading, blocks }) => {
    const body = blocks.map((block) => html`<${Block} block=${block} attempts=${heading === 'Try'} />`);
    if (!heading) return body;
    return heading === 'Try' ? html`<h4>Try</h4>${body}` : html`<details key=${heading}><summary>${inline(heading)}</summary><div class="notes-more">${body}</div></details>`;
  })}</div>`;
}

export function ModelNotes() {
  const [editing, setEditing] = useState(null);
  const text = notes.value;
  if (!notesOpen.value || (!text && editing === null && !details.value)) return null;
  const keep = () => { if (editing.trim() !== text) edit('Change the notes', (draft) => { draft.studio.notes = editing.trim(); }); setEditing(null); };
  return html`<section class="model-notes" data-tour="notes" aria-label="About this model">
    <header><${Icon} name="lightbulb" size=${15} /><h3>${title.value}</h3>
      ${editing === null && html`<${Button} size="small" kind="ghost" icon="square-pen" tip="Write notes about this model" onClick=${() => setEditing(text)} />`}
      <${Button} size="small" kind="ghost" icon="x" tip="Hide the notes. The button next to the name of the model brings them back." onClick=${() => showNotes(false)} /></header>
    ${editing !== null ? html`<div class="stack"><textarea class="input" rows="8" aria-label="Notes" value=${editing} onInput=${(event) => setEditing(event.target.value)}></textarea>
        <div class="row"><${Button} size="small" kind="primary" onClick=${keep}>Keep<//><${Button} size="small" onClick=${() => setEditing(null)}>Cancel<//>
          <span class="hint grow">A line that starts with “- ” becomes a list.</span></div></div>`
      : html`<${NotesText} text=${text || details.value} />`}
  </section>`;
}
