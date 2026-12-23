// The dialogs of the window, one at a time (`ui.dialog`), the question about unsaved changes, and the drop target.
import { html, useEffect, useState } from '../lib.js';
import { ui } from '../store.js';
import { Button, Dialog } from '../ui.js';
import { Icon } from '../icons.js';
import { leaving, modelTitle, openFile, saveProject } from './actions.js';
import { GalleryDialog } from './gallery.js';
import { NewModelDialog } from './newmodel.js';
import { PythonDialog, RecordDialog } from './savemenu.js';
import { ShortcutsDialog } from './shortcuts.js';
import { WelcomeDialog } from './welcome.js';
import { ConceptsDialog } from './concepts.js';
import { LessonsDialog } from '../lessons/list.js';

const DIALOGS = { gallery: GalleryDialog, new: NewModelDialog, python: PythonDialog, record: RecordDialog, shortcuts: ShortcutsDialog, welcome: WelcomeDialog, concepts: ConceptsDialog, lessons: LessonsDialog };

export function Dialogs() {
  const Current = DIALOGS[ui.value.dialog];
  return html`${Current && html`<${Current} key=${ui.value.dialog} />`}<${LeaveDialog} /><${DropTarget} />`;
}

function LeaveDialog() {
  if (!leaving.value) return null;
  const answer = (go) => { const { resolve } = leaving.value; leaving.value = null; resolve(go); };
  const save = async () => { if (await saveProject()) answer(true); };
  return html`<${Dialog} title="Save your changes first?" width=${440} onClose=${() => answer(false)} footer=${html`
      <${Button} kind="ghost" onClick=${() => answer(false)}>Cancel<//><span class="grow"></span>
      <${Button} kind="danger" onClick=${() => answer(true)}>Do not save<//><${Button} kind="primary" icon="save" autofocus onClick=${save}>Save and go on<//>`}>
    <p>“${modelTitle()}” has changes that are not in a file yet. They are lost when another model is opened.</p><//>`;
}

/** Files dropped anywhere on the window are opened. */
function DropTarget() {
  const [over, setOver] = useState(false);
  useEffect(() => {
    let inside = 0;
    const hasFiles = (event) => [...(event.dataTransfer?.types || [])].includes('Files');
    const enter = (event) => { if (hasFiles(event)) { inside += 1; setOver(true); } };
    const leave = (event) => { if (hasFiles(event)) { inside -= 1; if (inside <= 0) { inside = 0; setOver(false); } } };
    const drag = (event) => { if (hasFiles(event)) { event.preventDefault(); event.dataTransfer.dropEffect = 'copy'; } };
    const drop = (event) => { if (!hasFiles(event)) return; event.preventDefault(); inside = 0; setOver(false); const file = event.dataTransfer.files[0]; if (file) openFile(file); };
    addEventListener('dragenter', enter); addEventListener('dragleave', leave); addEventListener('dragover', drag); addEventListener('drop', drop);
    return () => { removeEventListener('dragenter', enter); removeEventListener('dragleave', leave); removeEventListener('dragover', drag); removeEventListener('drop', drop); };
  }, []);
  return over ? html`<div class="drop-target"><div><${Icon} name="folder-open" size=${34} stroke=${1.4} /><strong>Drop the file to open it</strong><span>A project (.biolgca.json) or a model file (.json, .yaml)</span></div></div>` : null;
}
