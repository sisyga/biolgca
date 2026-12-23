// "How a time step works": the few ideas that everything in the window is about, with drawings.
import { html, useEffect, useState } from '../lib.js';
import { Button, Dialog } from '../ui.js';
import { setDialog } from './actions.js';
import { startTour } from './tour.js';

const HEX = Array.from({ length: 6 }, (_, i) => [Math.cos((Math.PI * i) / 3), Math.sin((Math.PI * i) / 3)]);

export function ConceptsDialog() {
  const [pictures, setPictures] = useState({});
  useEffect(() => { import('../setup/pictures.js').then(setPictures, () => {}); }, []);
  const { NodePicture } = pictures;
  const node = (occupied) => NodePicture && html`<${NodePicture} geometry="hex" size=${132} rest=${1} occupied=${occupied} titles=${false} label=" " />`;
  const moved = html`<svg viewBox="-50 -50 100 100" width="132" height="132" aria-hidden="true"><g fill="none" stroke="currentColor" stroke-width="1" opacity=".4">
      ${[[0, 0], ...HEX.map(([x, y]) => [31 * x, 31 * y])].map(([x, y]) => html`<circle cx=${x} cy=${-y} r="9" />`)}</g>
    ${[1, 3, 4].map((i) => html`<g><path d=${`M${8 * HEX[i][0]} ${-8 * HEX[i][1]}L${19 * HEX[i][0]} ${-19 * HEX[i][1]}`} stroke="var(--cell-1)" stroke-width="1.600" stroke-dasharray="2.500 2" /><circle cx=${31 * HEX[i][0]} cy=${-31 * HEX[i][1]} r="4.600" fill="var(--cell-1)" /></g>`)}
    <circle r="4.600" fill="var(--cell-1)" /></svg>`;
  const steps = [
    { title: 'Cells sit in channels', picture: node([1, 0, 1, 1, 0, 0, 1]), text: 'A node has one channel per direction, and rest channels for cells that stay.' },
    { title: 'Rules change them', picture: node([0, 1, 0, 1, 1, 0, 1]), text: 'From top to bottom: cells turn, divide, die, or change type or traits.' },
    { title: 'Then all cells move', picture: moved, text: 'Each cell moves one node along its channel. Then the next step begins.' }];
  return html`<${Dialog} title="How a time step works" width=${860} onClose=${() => setDialog(null)} footer=${html`<${Button} icon="graduation-cap" onClick=${() => { setDialog(null); startTour(); }}>Take the tour<//><${Button} kind="primary" autofocus onClick=${() => setDialog(null)}>Got it<//>`}>
    <ol class="concepts">${steps.map((item) => html`<li><span class="concept-picture">${item.picture}</span><h3>${item.title}</h3><p>${item.text}</p></li>`)}</ol>
    <div class="concept-words"><p><strong>Cues and strength.</strong> β is the strength of a cue: at 0 cells ignore it, at 5 nearly all follow it.</p>
      <p><strong>Chance.</strong> Cells decide at random. The same seed repeats the same run.</p></div><//>`;
}
