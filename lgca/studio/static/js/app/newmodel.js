// "New model": lattice, cells and room in the channels, chosen from drawings; the rest is changed in Setup.
import { html, useEffect, useState } from '../lib.js';
import { GEOMETRY, defaultSpecies, dirty } from '../store.js';
import { Button, Dialog, Field, NumberField, Segmented } from '../ui.js';
import { exampleId, playSoon, replaceDocument, setDialog } from './actions.js';
import { startTour } from './tour.js';

const LATTICES = [
  { value: 'hex', label: 'Hexagonal', text: 'Six directions. The usual choice for cells on a surface.' },
  { value: 'square', label: 'Square', text: 'Four directions. Simple and fast; patterns can follow the grid.' },
  { value: 'lin', label: 'Line', text: 'Left and right only. Good for fronts and for theory.' },
  { value: 'cubic', label: 'Cube, 6 directions', text: '3D. Slower to compute and harder to see.' },
  { value: 'moore', label: 'Cube, 26 directions', text: '3D with diagonal steps. The slowest.' }];
const SIZES = { 1: { small: [60], medium: [150], large: [400] }, 2: { small: [30, 30], medium: [60, 60], large: [120, 120] }, 3: { small: [10, 10, 10], medium: [18, 18, 18], large: [30, 30, 30] } };
const CELLS = [
  { value: 'same', label: 'Identical cells', text: 'All cells follow the same rules with the same numbers.' },
  { value: 'types', label: 'Several types', text: 'Two or more kinds of cells, such as tumour and immune cells.' },
  { value: 'individual', label: 'Individuals with traits', text: 'Every cell has values of its own, which daughters inherit and mutations change.' }];
const ROOM = [
  { value: true, label: 'One cell per channel', text: 'Cells take up space: a node holds a limited number.' },
  { value: false, label: 'Many cells per channel', text: 'Cells can pile up: for dense tissue or large populations.' }];

/** The document of the choices. */
export function newDocument({ title, geometry, size, cells, types, exclusion, start, wander }) {
  const d = GEOMETRY[geometry].d, n = cells === 'types' ? types : 1, colony = start === 'colony';
  const region = (species) => (colony
    ? { shape: 'disc', species, density: (exclusion ? 3 : 4) / n, channels: 'all', center: Array(d).fill(0.5), radius: 0.15 }
    : { shape: 'everywhere', species, density: (exclusion ? 1.2 : 1.5) / n, channels: 'all' });
  return { format: 'biolgca-studio', version: 1,
    model: {
      description: { title: title.trim() || 'My model', details: '', tags: [] },
      space: { geometry, dims: SIZES[d][size], boundary: 'periodic' },
      state: { density: null, nodes: { $pattern: 'cells', seedless: false, regions: Array.from({ length: n }, (_, index) => region(index)) },
        restchannels: 1, volume_exclusion: exclusion, identity_based: cells === 'individual', n_species: n, capacity: null, initializer: null, parameters: {}, fields: {}, traits: {} },
      time: { steps: 200, seed: 1 },
      dynamics: { operators: wander ? [{ name: 'random_walk', parameters: {} }] : [], propagation: 'default', field_updates: 'simultaneous' } },
    studio: { species: Array.from({ length: n }, (_, index) => defaultSpecies(index, n)), view: {}, notes: NOTES({ wander, cells }) } };
}
const NOTES = ({ wander, cells }) => [
  wander ? 'A model of your own. So far the cells only wander: at every step each one picks a new direction at random.' : 'A model of your own. It has no rules yet, so every cell flies straight on, one node per step.',
  'Try:',
  '- Stop and go on with the space bar; change the speed on the right of it.',
  '- Under Rules, choose “Add a rule”: let cells align, attract each other, divide or die.',
  '- Under Setup, change where the cells start.',
  cells === 'individual' ? '- Give the cells a trait in Setup, then let a rule use it.' : null,
  '- Nothing fits? Build your own rule from blocks.'].filter(Boolean).join('\n');

/** Drawings from the Setup panel; the dialog also works without them. */
function usePictures() {
  const [pictures, setPictures] = useState({});
  useEffect(() => { import('../setup/pictures.js').then(setPictures, () => {}); }, []);
  return pictures;
}

function Choice({ name, value, options, onChange, picture, label, columns }) {
  return html`<fieldset class="pick"><legend>${label}</legend><div class="pick-grid" style=${{ '--columns': columns }}>${options.map((option) => html`
    <label class=${`pick-card ${option.value === value ? 'chosen' : ''}`}><input type="radio" name=${name} checked=${option.value === value} onChange=${() => onChange(option.value)} />
      <span class="pick-picture">${picture?.(option.value)}</span><strong>${option.label}</strong><small>${option.text}</small></label>`)}</div></fieldset>`;
}

export function NewModelDialog() {
  const [choice, setChoice] = useState({ title: 'My model', geometry: 'hex', size: 'medium', cells: 'same', types: 2, exclusion: true, start: 'everywhere', wander: true });
  const { NodePicture, LatticePicture } = usePictures();
  const set = (changes) => setChoice((now) => ({ ...now, ...changes }));
  const { geometry, cells, types, exclusion } = choice, d = GEOMETRY[geometry].d;
  const species = Array.from({ length: 3 }, (_, index) => defaultSpecies(index, 3));
  const shown = d === 1 ? 'lin' : geometry;
  const cellPicture = (kind) => NodePicture && html`<${NodePicture} geometry="hex" size=${74} rest=${1} titles=${false} label=" "
    species=${kind === 'individual' ? ['#3ddc84', '#1f9e8f', '#b6e34b'].map((color) => ({ color })) : species}
    occupied=${kind === 'same' ? [1, 0, 1, 0, 0, 1, 0] : [[1, 0, 0, 0, 0, 1, 0], [0, 0, 1, 0, 0, 0, 0], [0, 0, 0, kind === 'types' ? 0 : 1, 0, 0, 0]]} />`;
  const roomPicture = (one) => NodePicture && html`<${NodePicture} geometry=${shown === 'moore' ? 'cubic' : shown} size=${74} rest=${1} titles=${false} label=" " numbers=${!one}
    occupied=${one ? Array.from({ length: GEOMETRY[shown === 'moore' ? 'cubic' : shown].v + 1 }, (_, i) => (i % 2 ? 0 : 1)) : [3, 0, 2, 0, 0, 5, 4]} />`;
  const create = async () => {
    const made = await replaceDocument(newDocument(choice));
    if (made) { exampleId.value = null; dirty.value = true; playSoon(); }
  };
  return html`<${Dialog} title="New model" width=${880} class="new-model" onClose=${() => setDialog(null)} footer=${html`
      <button type="button" class="text-link" onClick=${() => { setDialog(null); startTour(); }}>New here? Take the tour first</button><span class="grow"></span>
      <${Button} onClick=${() => setDialog(null)}>Cancel<//><${Button} kind="primary" onClick=${create}>Create the model<//>`}>
    <div class="new-model-body">
      <div class="row wide"><${Field} label="Name" class="grow"><input class="input" type="text" value=${choice.title} autofocus maxlength="120" aria-label="Name of the model" onFocus=${(event) => event.target.select()}
        onInput=${(event) => set({ title: event.target.value })} onKeyDown=${(event) => { if (event.key === 'Enter') create(); }} /><//></div>
      <${Choice} name="lattice" label="Where do the cells live?" columns=${5} value=${geometry} options=${LATTICES} onChange=${(value) => set({ geometry: value })} picture=${(value) => LatticePicture && html`<${LatticePicture} geometry=${value} size=${74} label=" " />`} />
      <${Choice} name="cells" label="What are the cells like?" columns=${3} value=${cells} options=${CELLS} onChange=${(value) => set({ cells: value })} picture=${cellPicture} />
      <${Choice} name="room" label="How many fit?" columns=${2} value=${exclusion} options=${ROOM} onChange=${(value) => set({ exclusion: value })} picture=${roomPicture} />
      <div class="new-model-row">
        ${cells === 'types' && html`<${Field} label="Number of types"><${NumberField} integer min=${2} max=${8} value=${types} aria-label="Number of types" onChange=${(value) => set({ types: value })} /><//>`}
        <${Field} label="Size"><${Segmented} label="Size" value=${choice.size} onChange=${(size) => set({ size })} options=${Object.entries(SIZES[d]).map(([value, dims]) => ({ value, label: dims.join(' × ') }))} /><//>
        <${Field} label="Cells at the start"><${Segmented} label="Cells at the start" value=${choice.start} onChange=${(start) => set({ start })} options=${[{ value: 'everywhere', label: 'Everywhere' }, { value: 'colony', label: 'A colony in the middle' }]} /><//>
        <${Field} label="First rule"><${Segmented} label="First rule" value=${choice.wander} onChange=${(wander) => set({ wander })} options=${[{ value: true, label: 'Cells wander' }, { value: false, label: 'None' }]} /><//>
      </div>
      <p class="hint">A <strong>channel</strong> is a place for a cell at a node: one for each direction of movement, and one for cells that rest. You can change all of this later under Setup.</p>
    </div><//>`;
}
