// The examples: large, in groups, with a picture of each, to search and to open.
import { html, signal, computed, useEffect, useMemo, useRef, useState } from '../lib.js';
import { LessonsHint } from '../lessons/list.js';
import { api } from '../connection.js';
import { Button, Dialog, Empty, Note } from '../ui.js';
import { Icon } from '../icons.js';
import { exampleId, openExample, setDialog } from './actions.js';

const examples = signal(null);
/** The first example whose id fits one of the patterns, tried in turn. */
export const firstOf = (list, ...patterns) => patterns.map((pattern) => list.find((item) => pattern.test(item.id))).find(Boolean) ?? list[0];
const LEVELS = { beginner: 'Good first model', intermediate: 'Intermediate', advanced: 'Advanced' };
const LATTICES = { lin: '1D', square: 'Square', hex: 'Hexagonal', cubic: '3D', moore: '3D' };
export const thumbnail = (id) => `/static/thumbs/${id.replace(/[^\w.-]+/g, '-')}.webp`;

/** Asked once per window; a failure can be tried again. */
export const loadExamples = () => (examples.value ? Promise.resolve(examples.value) : api('gallery').then((list) => { examples.value = list; return list; }));

const words = (item) => [item.title, item.question, item.summary, item.group, item.authors, item.paper, item.year, ...(item.tags || [])].filter(Boolean).join(' ').toLowerCase();
const groups = computed(() => [...new Set((examples.value || []).map((item) => item.group || 'Examples'))]);
const label = (text) => text.charAt(0).toUpperCase() + text.slice(1).replace(/[_-]/g, ' ');

/** "Böttger et al. 2015" */
const source = ({ authors, year }) => { const names = authors.split(/,\s*/).map((name) => name.replace(/\s+[A-Z]{1,4}$/, '')); return `${names.length > 2 ? `${names[0]} et al.` : names.join(' and ')}${year ? ` ${year}` : ''}`; };

/** The picture of an example; a quiet lattice where there is none. */
export function Thumb({ id }) {
  const [missing, setMissing] = useState(false);
  return html`<span class="example-thumb">${missing ? html`<${Icon} name="hexagon" size=${30} stroke=${1.2} />` : html`<img src=${thumbnail(id)} alt="" loading="lazy" decoding="async" onError=${() => setMissing(true)} />`}</span>`;
}

function Card({ item, busy, onOpen }) {
  const here = exampleId.value === item.id, level = LEVELS[item.level] || (item.level ? label(String(item.level)) : null);
  return html`<button type="button" class=${`example-card ${here ? 'here' : ''}`} disabled=${busy} onClick=${() => onOpen(item.id)} aria-label=${item.title}>
    <${Thumb} id=${item.id} />
    <span class="example-text"><strong>${item.title}</strong><span class="question">${item.question || item.summary}</span>${item.authors && html`<span class="example-source">${source(item)}</span>`}
      <span class="example-meta">${here && html`<span class="badge here">Open now</span>`}${level && html`<span class="badge">${level}</span>`}${LATTICES[item.geometry] && html`<span class="badge">${LATTICES[item.geometry]}</span>`}</span></span></button>`;
}

export function GalleryDialog() {
  const [search, setSearch] = useState(''), [group, setGroup] = useState(null), [error, setError] = useState(null), [busy, setBusy] = useState(false);
  const body = useRef(null);
  const load = () => { setError(null); loadExamples().catch(setError); };
  useEffect(load, []);
  const list = examples.value || [];
  const terms = search.toLowerCase().split(/\s+/).filter(Boolean);
  const found = useMemo(() => list.filter((item) => (!group || (item.group || 'Examples') === group) && terms.every((term) => words(item).includes(term))), [search, group, list]);
  const close = () => setDialog(null);
  const open = async (id) => { setBusy(true); const opened = await openExample(id); setBusy(false); if (opened) close(); };
  return html`<${Dialog} title="Examples" width=${1120} class="gallery" onClose=${close}>
    <div class="gallery-tools">
      <label class="gallery-search"><${Icon} name="search" size=${15} /><input class="input" type="search" autofocus placeholder="Search, for example invasion or chemotaxis" aria-label="Search the examples" value=${search} onInput=${(event) => { setSearch(event.target.value); body.current?.scrollTo?.(0, 0); }}
        onKeyDown=${(event) => { if (event.key === 'Enter' && found.length === 1) open(found[0].id); }} /></label>
      <div class="topics" role="group" aria-label="Topics"><button type="button" aria-pressed=${!group} onClick=${() => setGroup(null)}>All <span class="num">${list.length || ''}</span></button>
        ${groups.value.map((name) => html`<button type="button" aria-pressed=${group === name} onClick=${() => setGroup(group === name ? null : name)}>${label(name)}</button>`)}</div></div>
    ${!search && !group && html`<${LessonsHint} />`}
    ${error && html`<${Note} level="error">The examples could not be loaded: ${error.message} <button type="button" class="text-link" onClick=${load}>Try again</button><//>`}
    ${!examples.value && !error && html`<div class="example-grid">${Array.from({ length: 6 }, () => html`<div class="example-card skeleton"></div>`)}</div>`}
    <div ref=${body}>${groups.value.filter((name) => found.some((item) => (item.group || 'Examples') === name)).map((name) => html`<section class="example-group" key=${name}><h3>${label(name)}</h3>
      <div class="example-grid">${found.filter((item) => (item.group || 'Examples') === name).map((item) => html`<${Card} key=${item.id} item=${item} busy=${busy} onOpen=${open} />`)}</div></section>`)}</div>
    ${examples.value && !found.length && html`<${Empty} icon="search" title="No example matches"><p class="hint">Try another word, or start a new model.</p>
      <div class="row"><${Button} size="small" onClick=${() => { setSearch(''); setGroup(null); }}>Show all examples<//><${Button} size="small" icon="plus" onClick=${() => setDialog('new')}>New model<//></div><//>`}
  <//>`;
}
