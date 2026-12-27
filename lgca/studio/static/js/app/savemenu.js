// The Save menu: the model, the view and the data of the run as files; preview of the Python script; recording.
import { html, computed, useEffect, useState } from '../lib.js';
import { status } from '../store.js';
import { Button, Dialog, Field, Menu, Note, NumberField, Segmented, Switch, toast } from '../ui.js';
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
    { label: 'Project', description: 'To go on later in Studio', icon: 'save', hint: `${MOD}S`, onClick: saveProject },
    { label: 'Model file', description: 'For Python and the terminal (JSON)', icon: 'file-json', onClick: saveModel },
    { label: 'Python script…', description: 'The model as code', icon: 'file-code', onClick: () => setDialog('python') },
    (media.savePicture || media.openVideoDialog) && '-',
    media.savePicture && { label: 'Picture', description: 'PNG', icon: 'image', onClick: picture },
    media.openVideoDialog && { label: 'Video…', description: 'Film the run', icon: 'video', onClick: () => media.openVideoDialog() },
    '-',
    { label: 'Measurements', description: 'CSV, for Excel or R', icon: 'file-spreadsheet', onClick: () => saveData('timeseries.csv') },
    { label: 'Cells of this step', description: 'NPZ, for Python', icon: 'database', onClick: () => saveData('state.npz') },
    recording.value ? { label: 'Stop recording and save', description: 'NPZ, for Python', icon: 'circle-stop', onClick: async () => { if (await record(false)) saveData('recording.npz'); } }
      : { label: 'Record the run…', description: 'NPZ, for Python', icon: 'circle-dot', onClick: () => setDialog('record') },
  ];
  return html`<${Menu} button=${({ toggle, open }) => html`<${Button} kind="ghost" icon="save" class="labelled" data-tour="save" aria-haspopup="menu" aria-expanded=${open}
    tip="Save" onClick=${toggle}>Save<//>`} items=${items} />`;
}

/** The run in the window, or the model from its start, as a Python script, with colours, to copy or save. */
export function PythonDialog() {
  const [script, setScript] = useState(null), [error, setError] = useState(null), [copied, setCopied] = useState(false);
  const [started] = useState(status.value.step > 0), [repeat, setRepeat] = useState(started);
  useEffect(() => {
    let asked = true;
    setScript(null); setError(null);
    pythonScript(repeat).then((text) => asked && setScript(text), (problem) => asked && setError(problem));
    return () => { asked = false; };
  }, [repeat]);
  const copy = async () => {
    try { await navigator.clipboard.writeText(script.text); } catch {   // no clipboard without https on another host name
      const area = Object.assign(document.createElement('textarea'), { value: script.text }); document.querySelector('.dialog').append(area); area.select(); document.execCommand('copy'); area.remove();
    }
    setCopied(true); setTimeout(() => setCopied(false), 2000);
  };
  const close = () => setDialog(null);
  return html`<${Dialog} title="Python script" width=${860} class="python-dialog" onClose=${close} footer=${html`
      <span class="hint grow">Run it with <code>python ${script?.name || 'model.py'}</code></span>
      <${Button} icon=${copied ? 'check' : 'copy'} disabled=${!script} onClick=${copy}>${copied ? 'Copied' : 'Copy'}<//>
      <${Button} kind="primary" icon="download" disabled=${!script} onClick=${() => { saveBlob(new Blob([script.text], { type: 'text/x-python' }), script.name); close(); toast('Python script saved to Downloads'); }}>Save script<//>`}>
    <div class="python-what">${started && html`<${Segmented} label="What to write" value=${repeat} onChange=${setRepeat} options=${[{ value: true, label: 'This run' }, { value: false, label: 'The model' }]} />`}
      <p class="lead">${repeat ? 'Repeats the run in the window, cell by cell, with what you changed on the way.' : 'Runs the model as it is now, from its start.'}</p></div>
    ${error ? html`<${Note} level="error">The script could not be written: ${error.message}<//>` : script ? html`<${PythonCode} text=${script.text} />` : html`<div class="python-code skeleton" style="height:320px"></div>`}
  <//>`;
}

export function RecordDialog() {
  const [every, setEvery] = useState(1), [fresh, setFresh] = useState(true);
  const close = () => setDialog(null);
  const start = async () => {
    if (fresh) await reset();
    if (await record(true, { every, limit_mb: 500 })) { toast('Recording. Press the red button to stop and save.', { duration: 7000 }); play(); }
    close();
  };
  return html`<${Dialog} title="Record the run" width=${460} onClose=${close} footer=${html`<${Button} onClick=${close}>Cancel<//><${Button} kind="primary" icon="circle-dot" autofocus onClick=${start}>Start recording<//>`}>
    <div class="stack"><p>Studio keeps the number of cells in every channel of every node while the model runs. You get one file (NPZ) that <code>numpy.load</code> opens.</p>
      <${Field} inline label="Keep one step out of every" help="1 keeps every step."><${NumberField} integer min=${1} max=${10000} value=${every} onChange=${setEvery} aria-label="Keep one step out of every" style="width:72px" /><//>
      <${Switch} checked=${fresh} onChange=${setFresh} label="Restart from step 0" />
      <p class="hint">Stops at 500 MB.</p></div><//>`;
}
