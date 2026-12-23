// The Save menu: the model, the view and the data of the run as files; preview of the Python script; recording.
import { html, computed, useEffect, useState } from '../lib.js';
import { status } from '../store.js';
import { Button, Dialog, Field, Menu, Note, NumberField, Switch, toast } from '../ui.js';
import { reset, play, saveBlob } from '../connection.js';
import { saveProject, saveModel, saveData, pythonScript, loadMedia, record, setDialog } from './actions.js';
import { PythonCode } from './python.js';
import { MOD } from './shortcuts.js';

const recording = computed(() => status.value.recording);

export function SaveMenu() {
  const [media, setMedia] = useState({});
  useEffect(() => { loadMedia().then(setMedia); }, []);
  const picture = () => Promise.resolve(media.savePicture()).catch((error) => toast(`Could not save the picture: ${error.message}`, { level: 'error' }));
  const items = [
    { label: 'Project', description: 'Everything, to go on later in Studio', icon: 'save', hint: `${MOD}S`, onClick: saveProject },
    { label: 'Model file', description: 'For Python and the command line (JSON)', icon: 'file-json', onClick: saveModel },
    { label: 'Python script…', description: 'The same model as code, to read or copy', icon: 'file-code', onClick: () => setDialog('python') },
    (media.savePicture || media.openVideoDialog) && '-',
    media.savePicture && { label: 'Picture', description: 'The view with its colour bar (PNG)', icon: 'image', onClick: picture },
    media.openVideoDialog && { label: 'Video…', description: 'Film the run', icon: 'video', onClick: () => media.openVideoDialog() },
    '-',
    { label: 'Measurements', description: 'The curves of this run (CSV, for Excel or R)', icon: 'file-spreadsheet', onClick: () => saveData('timeseries.csv') },
    { label: 'Cells of this step', description: 'Arrays for Python (NPZ)', icon: 'database', onClick: () => saveData('state.npz') },
    recording.value ? { label: 'Stop recording and save', description: 'The run as arrays for Python (NPZ)', icon: 'circle-stop', onClick: async () => { if (await record(false)) saveData('recording.npz'); } }
      : { label: 'Record the run…', description: 'Every step as arrays for Python (NPZ)', icon: 'circle-dot', onClick: () => setDialog('record') },
  ];
  return html`<${Menu} button=${({ toggle, open }) => html`<${Button} kind="ghost" icon="save" class="labelled" data-tour="save" aria-haspopup="menu" aria-expanded=${open}
    tip="Save the model, a picture, a video or data" onClick=${toggle}>Save<//>`} items=${items} />`;
}

/** The model as a Python script, with colours, to copy or save. */
export function PythonDialog() {
  const [script, setScript] = useState(null), [error, setError] = useState(null), [copied, setCopied] = useState(false);
  useEffect(() => { pythonScript().then(setScript, setError); }, []);
  const copy = async () => {
    try { await navigator.clipboard.writeText(script.text); } catch {   // no clipboard without https on another host name
      const area = Object.assign(document.createElement('textarea'), { value: script.text }); document.querySelector('.dialog').append(area); area.select(); document.execCommand('copy'); area.remove();
    }
    setCopied(true); setTimeout(() => setCopied(false), 2000);
  };
  const close = () => setDialog(null);
  return html`<${Dialog} title="The model as a Python script" width=${860} class="python-dialog" onClose=${close} footer=${html`
      <span class="hint grow">Save it, then run it with <code>python ${script?.name || 'model.py'}</code></span>
      <${Button} icon=${copied ? 'check' : 'copy'} disabled=${!script} onClick=${copy}>${copied ? 'Copied' : 'Copy'}<//>
      <${Button} kind="primary" icon="download" disabled=${!script} onClick=${() => { saveBlob(new Blob([script.text], { type: 'text/x-python' }), script.name); close(); toast('Python script saved to your downloads'); }}>Save script<//>`}>
    <p class="lead">This code builds and runs what you see, with the rules, values and seed of the window.</p>
    ${error ? html`<${Note} level="error">The script could not be written: ${error.message}<//>` : script ? html`<${PythonCode} text=${script.text} />` : html`<div class="python-code skeleton" style="height:320px"></div>`}
  <//>`;
}

export function RecordDialog() {
  const [every, setEvery] = useState(1), [fresh, setFresh] = useState(true);
  const close = () => setDialog(null);
  const start = async () => {
    if (fresh) await reset();
    if (await record(true, { every, limit_mb: 500 })) { toast('Recording. The red button beside the step counter stops it and saves the file.', { duration: 7000 }); play(); }
    close();
  };
  return html`<${Dialog} title="Record the run" width=${460} onClose=${close} footer=${html`<${Button} onClick=${close}>Cancel<//><${Button} kind="primary" icon="circle-dot" autofocus onClick=${start}>Start recording<//>`}>
    <div class="stack"><p>Studio keeps the number of cells in every channel of every node while the model runs. You get one file (NPZ) that <code>numpy.load</code> opens.</p>
      <${Field} inline label="Keep one step out of every" help="1 keeps every step. A larger number makes the file smaller."><${NumberField} integer min=${1} max=${10000} value=${every} onChange=${setEvery} aria-label="Keep one step out of every" style="width:72px" /><//>
      <${Switch} checked=${fresh} onChange=${setFresh} label="Start again from the first step" />
      <p class="hint">Recording ends by itself at 500 MB.</p></div><//>`;
}
