// "Draw the start": the model waits at step 0, and every stroke of the brush becomes a part of the document at once.
// So the drawing is saved with the model, exported with it, and taken back stroke by stroke with undo.
import { html, batch, effect, untracked } from '../../lib.js';
import { canUndo, doc, frame, info, past, setUi, setView, status, ui, undo } from '../../store.js';
import { pause, reset, settle } from '../../connection.js';
import { Button, formatNumber, toast } from '../../ui.js';
import { keepAsStart } from '../../setup/stage-start.js';
import { active, canvasField, keeper, medium, painting } from './state.js';
import { fillAll } from './brush.js';
import { back } from './past.js';

/** The stroke that becomes a part of the document just now: the next one waits for it, as the model is built anew. */
let keeping = Promise.resolve();

async function keep({ field, erased }) {
  if (!ui.peek().drawing) return;
  if (field) await keepAsStart(`Draw ${field}`, { cells: false, fields: [field] });
  else await keepAsStart(erased ? 'Erase cells' : 'Draw cells');
  await settle();
}
const theKeeper = {
  ready: () => keeping,
  /** `sent`: the stroke is with the server. */
  after(sent, what) {
    keeping = sent.then(() => keep(what)).catch((error) => { if (error.status !== 0) toast(`The drawing was not kept: ${error.message}`, { level: 'error' }); });
    return keeping;
  },
  keep(what) { return this.after(Promise.resolve(), what); },
};

/** Begin to draw. `field`: draw this field instead of cells; `empty`: without the cells that are there now. */
export async function startDrawing({ field = null, empty = false } = {}) {
  if (status.peek().playing) await pause();
  await settle(); back();
  if (status.peek().step > 0 && !await reset('same')) return;
  batch(() => {
    keeper.value = theKeeper;
    if (field) setView({ mode: 'field', field }); else if (['field', 'trait'].includes(medium.peek())) setView({ mode: 'density' });
    active.value = 'draw';
    setUi({ screen: 'model', drawer: null, network: false, drawing: { since: past.peek().length } });
  });
  if (empty) await fillAll('empty');
}
export function endDrawing() {
  if (!ui.peek().drawing) return;
  batch(() => { keeper.value = null; active.value = 'pointer'; setUi({ drawing: null }); });
}
// the first step ends the drawing: from there on the brush changes the run, not its start
effect(() => { const { playing, step } = status.value; if (playing || step > 0) untracked(endDrawing); });
effect(() => { if (!ui.value.drawing && keeper.peek()) keeper.value = null; });   // another model was opened

export function DrawingBar() {
  const { drawing } = ui.value;
  if (!drawing || !info.value) return null;
  const field = canvasField.value?.name, cells = frame.value?.counts?.reduce((sum, n) => sum + n, 0) ?? 0, strokes = past.value.length > drawing.since && canUndo.value;
  return html`<section class="tool-panel drawing-bar over" aria-label="Drawing the start">
    <span class="told" role="status"><strong>Start</strong><small>${field ?? `${formatNumber(cells)} ${cells === 1 ? 'cell' : 'cells'}`}</small></span>
    <${Button} size="small" disabled=${!painting.value || active.value === 'erase'} tip="Draw on every node" onClick=${() => fillAll('fill')}>Fill<//>
    <${Button} size="small" tip=${field ? `Set ${field} to 0` : 'Remove all cells'} onClick=${() => fillAll('empty')}>Clear<//>
    <${Button} size="small" disabled=${!strokes} tip="Undo (Ctrl+Z)" onClick=${undo}>Undo<//>
    <${Button} kind="primary" size="small" onClick=${endDrawing}>Done<//></section>`;
}
/** The model has a document that can be drawn on. */
export const canDraw = () => !!doc.value && status.value.connected;
