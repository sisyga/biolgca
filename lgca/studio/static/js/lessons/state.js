// The open lesson: which one, which step, what is done. Kept in the browser, so that a reload goes on in the
// same place; finished lessons are kept too.
import { signal, computed } from '../lib.js';
import { api, pause, sessionUrl } from '../connection.js';
import { doc, series, status, setUi, setView, ui, normalizeDocument, edit, DEFAULT_VIEW } from '../store.js';
import { toast } from '../ui.js';
import { exampleId, replaceDocument } from '../app/actions.js';
import { beginning } from './checks.js';
import { applied, perform } from './apply.js';

const PLACE = 'studio.lesson', FINISHED = 'studio.lessons';
const read = (key, otherwise) => { try { return JSON.parse(localStorage.getItem(key)) ?? otherwise; } catch { return otherwise; } };
const keep = (key, value) => { try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* full or forbidden: the lesson works without */ } };

/** The list of lessons, `[{id, title, minutes, summary, ...}]`, or null before it is loaded. */
export const lessons = signal(null);
/** The open lesson with its steps, or null. */
export const lesson = signal(null);
/** `{index, done: [steps that are done], begin, round}`: where the student is, what the step began with, how often it was started afresh. */
export const place = signal(null);
/** `{id: time}` of finished lessons, and `{id: step}` of those that were left. */
export const finished = signal(read(FINISHED, {}));
const started = signal(read(`${PLACE}.left`, {}));
export const startedAt = (id) => started.value[id] ?? 0;
export const step = computed(() => (lesson.value && place.value ? lesson.value.steps[place.value.index] ?? null : null));
/** The model on the screen is the one of the lesson; another one was opened otherwise. */
export const atHome = computed(() => !!lesson.value && doc.value?.studio.lesson === lesson.value.id);
/** Whether the light shows where to go (where.js). */
export const pointing = signal(false);

export const loadLessons = async () => { lessons.value ??= await api('lessons'); return lessons.value; };

function remember() {
  if (!lesson.value) { localStorage.removeItem(PLACE); return; }
  const { index, done, begin } = place.value, { id } = lesson.value;
  keep(PLACE, { id, index, done, session: sessionUrl(''), run: begin.run, step: begin.step });
  started.value = { ...started.value, [id]: index }; keep(`${PLACE}.left`, started.value);
}
function show(index, begin = beginning()) {
  place.value = { ...place.value, index, begin };
  pointing.value = false;
  remember();
}
export const goTo = (index) => {
  const { steps } = lesson.value, now = place.value.index;
  if (index > now && !steps[now].check) markDone(now);   // read, and that is all there was to do
  if (index >= steps.length) { finish(); return; }
  show(Math.max(0, index));
};
export function markDone(index) {
  if (!place.value || place.value.done.includes(index)) return;
  place.value = { ...place.value, done: [...place.value.done, index] };
  if (pointing.value) closeBlocks();
  pointing.value = false;
  remember();
}

/** The model of the lesson as it should be at the beginning of a step. */
function modelAt(loaded, index) {
  const next = applied(normalizeDocument(loaded.document), loaded.steps.slice(0, index));
  next.studio = { ...next.studio, lesson: loaded.id };
  for (const { do: actions = [] } of loaded.steps.slice(0, index)) for (const { view } of actions) if (view) next.studio.view = { ...next.studio.view, ...view };
  return next;
}

/** Open a lesson from its beginning, or at a step. */
export async function startLesson(id, { at = 0 } = {}) {
  let loaded;
  try { loaded = await api(`lessons/${encodeURIComponent(id)}`); } catch (error) { toast(`Could not open the lesson: ${error.message}`, { level: 'error' }); return false; }
  const index = Math.min(at, loaded.steps.length - 1);
  if (!(await replaceDocument(modelAt(loaded, index)))) return false;
  if (status.value.playing) pause();   // most lessons begin by looking, and the student presses play
  exampleId.value = null;
  place.value = { index, done: Array.from({ length: index }, (_, i) => i), begin: beginning() };
  lesson.value = loaded; folded.value = false;
  setUi({ dialog: null, right: true, tab: 'rules' });
  show(index);
  return true;
}
/** The panel shows its title line only. */
export const folded = signal(false);

export function leaveLesson() { lesson.value = null; place.value = null; pointing.value = false; remember(); }
function finish() {
  finished.value = { ...finished.value, [lesson.value.id]: Date.now() }; keep(FINISHED, finished.value);
  started.value = { ...started.value, [lesson.value.id]: 0 }; keep(`${PLACE}.left`, started.value);
  leaveLesson(); setUi({ dialog: 'lessons' });
}

/** The list of blocks that where.js opened lies over the workspace: away with it. */
export function closeBlocks() {
  const toolbox = ui.value.screen === 'builder' ? window.Blockly?.getMainWorkspace?.()?.getToolbox?.() : null;
  if (toolbox) { toolbox.clearSelection(); toolbox.getFlyout()?.hide(); }
}

/** Put the model into the state in which the step begins; the student's own is one undo away. */
export function resetStep() {
  const next = modelAt(lesson.value, place.value.index);
  if (atHome.value) edit('Lesson: start this step afresh', () => next, { restart: true }); else replaceDocument(next);
  if (status.value.playing) pause();
  setView({ ...DEFAULT_VIEW, ...next.studio.view });
  place.value = { ...place.value, done: place.value.done.filter((index) => index !== place.value.index), round: (place.value.round ?? 0) + 1 };
  show(place.value.index);
}
export async function doStep() {
  const current = step.value;
  pointing.value = false;
  closeBlocks();
  try {
    await perform(current);
    // the new blocks may lie outside the part of the workspace that is on the screen
    if (current.do?.some((action) => 'program' in action)) setTimeout(() => document.querySelector('.blk-zoom button:last-child')?.click(), 400);
  } catch (error) { console.error(error); toast(`This step could not be done for you: ${error.message}`, { level: 'error' }); }
}

/** After a reload: the lesson that was open, in its place. */
export async function resumeLesson() {
  const kept = read(PLACE, null);
  if (!kept?.id || lesson.value) return;
  let loaded;
  try { loaded = await api(`lessons/${encodeURIComponent(kept.id)}`); } catch { localStorage.removeItem(PLACE); return; }
  if (lesson.value) return;
  const same = kept.session === sessionUrl('');   // the model still runs: its steps go on counting
  place.value = { index: Math.min(kept.index, loaded.steps.length - 1), done: kept.done || [], begin: { ...beginning(), ...(same ? { run: kept.run, step: kept.step } : { run: series.run, step: 0 }) } };
  lesson.value = loaded;
}
