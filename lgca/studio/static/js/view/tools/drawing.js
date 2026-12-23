// "Draw the start": the model waits at step 0, and every stroke of the brush becomes a part of the document at once.
// So the drawing is saved with the model, exported with it, and taken back stroke by stroke with undo.
import { html, batch, effect, untracked, useEffect } from '../../lib.js';
import { canUndo, doc, frame, info, past, setUi, status, ui, undo } from '../../store.js';
import { pause, reset, settle } from '../../connection.js';
import { Button, formatNumber, toast } from '../../ui.js';
import { Icon } from '../../icons.js';
import { keepAsStart } from '../../setup/stage-start.js';
import { stage } from '../stage.js';
import { active, brush, keeper, setBrush } from './state.js';
import { fillAll } from './brush.js';
import { back } from './past.js';

/** The stroke that becomes a part of the document just now: the next one waits for it, as the model is built anew. */
let keeping = Promise.resolve();

async function keep({ tool, field }) {
  if (!ui.peek().drawing) return;
  if (tool === 'field') await keepAsStart(`Draw the field “${field}”`, { cells: false, fields: [field] });
  else await keepAsStart(tool === 'erase' ? 'Erase cells of the start' : 'Draw starting cells');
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
    if (field) setBrush({ field });
    active.value = field ? 'field' : 'cells';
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

/** The strip of the brush gets a place of its own above the lattice, so that one can draw up to the edge. */
function useRoom(drawing, tool) {
  useEffect(() => {
    const strip = stage.element?.querySelector('.tool-panel.brush'); if (!drawing || !strip) return undefined;
    const observer = new ResizeObserver(() => stage.element.style.setProperty('--strip', `${strip.offsetHeight + 12}px`));
    observer.observe(strip); return () => observer.disconnect();
  }, [!!drawing, tool]);
}

export function DrawingBar() {
  const { drawing } = ui.value; useRoom(drawing, active.value);
  if (!drawing || !info.value) return null;
  const what = active.value, { field } = brush.value, painting = what === 'field', cells = frame.value?.counts?.reduce((sum, n) => sum + n, 0) ?? 0;
  const strokes = past.value.length > drawing.since && canUndo.value;
  return html`<section class="tool-panel drawing-bar over" aria-label="Drawing the start">
    <${Icon} name="pencil" size=${16} /><span class="told" role="status"><strong>Drawing the start</strong><small>${painting ? `the field “${field}”` : `${formatNumber(cells)} ${cells === 1 ? 'cell' : 'cells'}`}</small></span>
    <${Button} size="small" icon="maximize" disabled=${!['cells', 'field'].includes(what)} tip=${painting ? 'Give every node the value of the brush' : 'Put cells on every node, as many as the brush says'} onClick=${() => fillAll('fill')}>Fill all<//>
    <${Button} size="small" icon="trash-2" tip=${painting ? `Set “${field}” to 0 everywhere` : 'Take all cells away'} onClick=${() => fillAll('empty')}>Empty<//>
    <${Button} size="small" icon="undo-2" disabled=${!strokes} tip="Take the last stroke back (Ctrl+Z)" onClick=${undo}>Undo<//>
    <${Button} kind="primary" size="small" icon="check" tip="Put the brush away. The model starts with what you see." onClick=${endDrawing}>Done<//></section>`;
}
/** The model has a document that can be drawn on. */
export const canDraw = () => !!doc.value && status.value.connected;
