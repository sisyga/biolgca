// Keep the channels of every step on the server and save them as arrays for Python.
import { html, signal } from '../../lib.js';
import { info, status } from '../../store.js';
import { Button, Field, NumberField, Popover, formatNumber } from '../../ui.js';
import { record, saveData } from '../../app/actions.js';

const wish = signal({ every: 1, limit_mb: 500 });

/** Bytes that one recorded step takes at least. */
const perStep = (lattice) => lattice.dims.reduce((n, m) => n * m, 1) * lattice.n_species * lattice.K;

function Panel({ close }) {
  const { recording, recorded = 0, recorded_mb: size = 0, playing } = status.value, lattice = info.value, { every, limit_mb: limit } = wish.value;
  const steps = lattice ? Math.floor((limit * 1e6) / perStep(lattice)) : 0;
  return html`<div class="pad stack record-panel"><strong>Record the data</strong>
    ${recording ? html`<p class="hint">Every ${every > 1 ? `${every}th` : ''} step is kept with all its channels.${playing ? '' : ' Press play to go on.'}</p>
        <p><b class="num">${recorded}</b> ${recorded === 1 ? 'step' : 'steps'}, <b class="num">${formatNumber(size, 3)}</b> MB</p>
        <${Button} kind="primary" icon="square" onClick=${async () => { if (await record(false)) { saveData('recording.npz'); close(); } }}>Stop and save<//>`
    : html`<p class="hint">Keeps the cells of every step in all their channels, to analyse them in Python: <code>numpy.load("….npz")</code>. The curves on the right can be saved without this.</p>
        <div class="cols-2"><${Field} label="Every … steps"><${NumberField} integer min=${1} max=${100000} value=${every} aria-label="Record every so many steps" onChange=${(value) => { wish.value = { ...wish.value, every: value }; }} /><//>
          <${Field} label="At most (MB)" hint=${steps ? `about ${steps.toLocaleString('en').replace(/,/g, '\u202f')} steps` : null}><${NumberField} integer min=${1} max=${16000} value=${limit} aria-label="Memory for the recording in MB" onChange=${(value) => { wish.value = { ...wish.value, limit_mb: value }; }} /><//></div>
        <div class="row"><${Button} kind="primary" icon="circle-dot" disabled=${!lattice} onClick=${() => record(true, wish.value)}>Start recording<//>
          ${recorded > 0 && html`<${Button} icon="download" onClick=${() => saveData('recording.npz')}>Save the last one (${recorded} steps)<//>`}</div>`}</div>`;
}

export function RecordButton() {
  return html`<${Popover} button=${({ toggle, open }) => html`<${Button} kind="ghost" icon="database" iconSize=${17} class=${status.value.recording ? 'recording' : ''} aria-expanded=${open}
    tip=${status.value.recording ? 'Recording the data; click to stop and save' : 'Record the cells of every step for Python'} onClick=${toggle} />`}>${(close) => html`<${Panel} close=${close} />`}<//>`;
}
