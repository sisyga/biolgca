// Setup: randomness and length of runs, and what the model is: title, description, tags, notes.
import { html } from '../lib.js';
import { edit, info } from '../store.js';
import { Section, Field, Segmented, NumberField, Button, TextField } from '../ui.js';
import { count } from './model.js';

const draw = () => crypto.getRandomValues(new Uint32Array(1))[0] % 100000;

export function RunSection({ model }) {
  const { steps, seed } = model.time, fixed = seed !== null && seed !== undefined;
  const set = (label, make) => edit(label, (draft) => make(draft.model.time));
  return html`<${Section} id="setup.run" title="Seed and length" open=${false} summary=${`${fixed ? `seed ${seed}` : 'a new seed each time'}, ${count(steps)} steps`}>
    <${Field} label="Random numbers" help="The same seed repeats the same run.">
      <${Segmented} label="Random numbers" value=${fixed} options=${[{ value: true, label: 'Same every time' }, { value: false, label: 'New each time' }]} onChange=${(next) => set(next ? 'Fixed seed' : 'New seed for each run', (time) => { time.seed = next ? info.value?.seed ?? draw() : null; })} /><//>
    ${fixed ? html`<${Field} label="Seed" inline><div class="row"><${NumberField} integer class="su-short" value=${seed} min=${0} max=${4294967295} aria-label="Seed" onChange=${(value) => set('Seed', (time) => { time.seed = value; })} /><${Button} icon="dices" size="small" tip="Draw another seed" onClick=${() => set('Seed', (time) => { time.seed = draw(); })} /></div><//>`
      : html`<div class="hint">Every start draws a new seed. ${info.value?.seed !== undefined && info.value?.seed !== null ? html`This run has the seed <span class="num">${info.value.seed}</span>. ` : ''}Compare several runs to separate chance from effect.</div>`}
    <${Field} label="Steps of a saved run" inline help="For a saved model file or script. In this window, a model runs until you stop it."><${NumberField} integer class="su-short" value=${steps} min=${0} max=${10000000} step=${10} aria-label="Steps of a saved run" onChange=${(value) => set('Steps', (time) => { time.steps = value; })} /><//>
  <//>`;
}

export function AboutSection({ document }) {
  const { description } = document.model, { notes } = document.studio;
  const set = (label, key, value) => edit(label, (draft) => { draft.model.description[key] = value; });
  return html`<${Section} id="setup.about" title="About this model" open=${false} summary=${description.title}>
    <${Field} label="Title"><${TextField} value=${description.title} aria-label="Title" maxlength="200" onChange=${(value) => { if (value.trim()) set('Title', 'title', value.trim()); }} /><//>
    <${Field} label="Description" help="Saved in the model file."><${TextField} multiline rows="4" value=${description.details} aria-label="Description" placeholder="Which question does the model answer?" onChange=${(value) => set('Description', 'details', value)} /><//>
    <${Field} label="Tags" help="Separated by commas."><${TextField} value=${(description.tags ?? []).join(', ')} aria-label="Tags" placeholder="e.g. wound healing, thesis" onChange=${(value) => set('Tags', 'tags', value.split(',').map((tag) => tag.trim()).filter(Boolean))} /><//>
    <${Field} label="Notes" help="Saved in project files, not in model files."><${TextField} multiline rows="6" value=${notes} aria-label="Notes" placeholder="" onChange=${(value) => edit('Notes', (draft) => { draft.studio.notes = value; })} /><//>
  <//>`;
}
