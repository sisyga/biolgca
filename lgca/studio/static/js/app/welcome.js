// The first visit: three ways to start, and the tour. The example behind it is already running.
import { html, useEffect, useState } from '../lib.js';
import { Button, Dialog } from '../ui.js';
import { Icon } from '../icons.js';
import { openDocumentation, setDialog } from './actions.js';
import { newInteraction } from './shortcuts.js';
import { startTour } from './tour.js';
import { Thumb, firstOf, loadExamples } from './gallery.js';
import { LessonsLine } from '../lessons/list.js';
import { startLesson } from '../lessons/state.js';

const SEEN = 'studio.welcome';
export const welcomeSeen = () => localStorage.getItem(SEEN) !== null;
const close = () => { localStorage.setItem(SEEN, '1'); setDialog(null); };

/** The blocks of a rule in miniature. */
const BlocksPicture = () => html`<svg viewBox="0 0 220 110" aria-hidden="true" class="way-picture"><g font-size="10.5" font-weight="600" fill="#fff" font-family="var(--font)">
  <rect x="20" y="12" width="182" height="27" rx="5" fill="var(--way-1)" /><text x="30" y="29">each cell divides if</text><rect x="132" y="17.500" width="62" height="16" rx="8" fill="var(--way-2)" /><text x="140" y="29" font-size="9.500">crowding</text>
  <rect x="20" y="41" width="162" height="27" rx="5" fill="var(--way-3)" /><text x="30" y="58">turn towards</text><rect x="102" y="46.500" width="72" height="16" rx="8" fill="var(--way-2)" /><text x="110" y="58" font-size="9.500">neighbours</text>
  <rect x="20" y="70" width="176" height="27" rx="5" fill="var(--way-1)" /><text x="30" y="87">each cell dies with p =</text><rect x="150" y="75.500" width="38" height="16" rx="8" fill="var(--way-4)" /><text x="158" y="87" font-size="9.500">0.02</text></g></svg>`;
/** Three steps: lattice, cells, rules. */
const PLACES = [[0, 0], [1, 0], [2, 0], [0.5, 1], [1.5, 1], [0, 2], [1, 2], [2, 2]].map(([x, y]) => [x * 16, 35 + y * 19]);
const StepsPicture = () => html`<svg viewBox="0 0 220 110" aria-hidden="true" class="way-picture">
  <g fill="none" stroke="currentColor" stroke-width="1.300" opacity=".5">${[18, 94, 170].map((left) => PLACES.map(([x, y]) => html`<circle cx=${left + x} cy=${y} r="5.600" />`))}</g>
  ${[94, 170].map((left) => [0, 4, 5].map((index) => html`<circle cx=${left + PLACES[index][0]} cy=${PLACES[index][1]} r="5.600" fill=${index === 4 ? 'var(--cell-2)' : 'var(--cell-1)'} />`))}
  <g stroke="currentColor" stroke-width="1.500" fill="none" stroke-linecap="round" stroke-linejoin="round" opacity=".75"><path d="M60 54h22m-5-4.500 5 4.500-5 4.500M136 54h22m-5-4.500 5 4.500-5 4.500" /></g>
  <g stroke="var(--accent)" stroke-width="2" fill="none" stroke-linecap="round" stroke-linejoin="round"><path d="M178 35h15m-3.500-3.500 3.500 3.500-3.500 3.500M190 60l-6 8.500m0-4.800v4.800l4.600-1.700M173 80l5.500-9m-4.700 1.800 4.700-1.800.4 5" /></g></svg>`;

export function WelcomeDialog() {
  const [shown, setShown] = useState([]);
  useEffect(() => {   // three pictures that differ
    loadExamples().then((list) => setShown([...new Set([firstOf(list, /^start:.*(flock|align|swarm)/, /align/), firstOf(list, /^start:.*(predator|prey|sort|spheroid|compet)/, /tumour_spheroid/), firstOf(list, /^start:.*(wave|spiral|turing|pattern)/, /excitable/)].map((item) => item.id))]), () => {});
  }, []);
  const go = (action) => () => { close(); action(); };
  const ways = [
    { title: 'Watch an example', text: 'Flocks, tumours, waves, patterns.', action: 'Browse examples', run: go(() => setDialog('gallery')), picture: html`<span class="way-thumbs">${shown.map((id) => html`<${Thumb} key=${id} id=${id} />`)}</span>` },
    { title: 'Build a model', text: 'Pick a lattice, then add rules.', action: 'Start a new model', run: go(() => setDialog('new')), picture: html`<${StepsPicture} />` },
    { title: 'Create your own interaction', text: 'Snap blocks together. No code.', action: 'Open the builder', run: go(newInteraction), picture: html`<${BlocksPicture} />` }];
  return html`<${Dialog} title="Welcome to biolgca Studio" width=${960} class="welcome" onClose=${close} footer=${html`
      <${Button} kind="ghost" icon="external-link" onClick=${openDocumentation}>Documentation<//>
      <span class="grow"></span><${Button} onClick=${close}>Skip<//>
      <${Button} icon="graduation-cap" onClick=${go(startTour)}>Two-minute tour<//>`}>
    <p class="lead">Cells on a lattice follow simple rules, and patterns emerge.</p>
    <${LessonsLine} onOpen=${go(() => setDialog('lessons'))} onStart=${(id) => { close(); startLesson(id); }} />
    <div class="ways">${ways.map((way) => html`<button type="button" class="way" onClick=${way.run}>${way.picture}<strong>${way.title}</strong><span>${way.text}</span>
      <span class="way-action">${way.action}<${Icon} name="arrow-right" size=${14} /></span></button>`)}</div><//>`;
}
