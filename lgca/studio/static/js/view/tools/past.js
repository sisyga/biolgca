// The history of the run: recent frames in memory (framestore.js) and a few states kept by the server, from
// which the run can go on again.
import { signal, effect, untracked } from '../../lib.js';
import { canUndo, frame, info, series, status, undoLabel } from '../../store.js';
import { onEveryFrame, pause, send } from '../../connection.js';
import { toast } from '../../ui.js';
import { stage } from '../stage.js';
import { FrameStore } from './framestore.js';
import { lookingBack } from './lookback.js';

export const store = new FrameStore();
export { lookingBack };
/** States that the server keeps: `[{snapshot, step, kept, turn}]`, by step. `kept`: by the user; `turn`: taken
 *  where something was changed by hand, so that computing the steps again from there gives the same run. */
export const states = signal([]);
/** Counts up when the past changed other than by one more frame. */
export const rewritten = signal(0);
/** Counts the models built, unlike `info.run`, which also grows when the run goes back to a kept state. */
export const built = signal(0);

const FEW = 7;               // automatic states
const HOLD = 500;            // ms in which frames that were under way when the run was paused may still come
/** What was changed at a step of the run, in the words of the undo list: step -> label. */
export const changeLabels = new Map();
let every = 20, asking = null, refused = false, pausedAt = 0, returning = null;

// ------------------------------------------------------------- collect frames

function take(next) {
  const { last } = store;
  if (next.run !== store.run) {
    if (returning) {   // back to a kept state: what lies before it is still the past of this run
      store.run = next.run; store.cut(next.step);
      series.changes = returning.changes.filter((step) => step < next.step); returning = null;
      states.value = states.value.filter((item) => item.step <= next.step);
    } else { states.value = []; every = 20; refused = false; changeLabels.clear(); built.value += 1; }
    back(); rewritten.value += 1;
  } else if (next.step < last) { states.value = states.value.filter((item) => item.step <= next.step); rewritten.value += 1; }
  else if (next.step > last && lookingBack.peek() !== null && performance.now() - pausedAt > HOLD) back();   // a step taken meanwhile shows itself
  store.add(next);
  const latest = states.peek().at(-1);
  if (!latest || next.step - latest.step >= every) keepAutomatically();
}
if (frame.peek()) take(frame.peek());
onEveryFrame(take);

// rules that changed: a state from there on lets the steps after it be computed again as they were
let known = 0;
effect(() => {
  void series.version.value; const { length } = series.changes, step = series.changes.at(-1);
  if (length && !changeLabels.has(step)) untracked(() => changeLabels.set(step, canUndo.value ? undoLabel.value : 'Changes undone'));
  if (length > known) untracked(() => keepAutomatically(true));
  known = length;
});

// --------------------------------------------------------------- keep states

async function snapshot(forget = [], keep = false) {
  while (asking) await asking;
  const run = built.peek();
  asking = send('snapshot', { ...(forget.length ? { forget } : {}), ...(keep ? { keep } : {}) }).finally(() => { asking = null; });
  const answer = await asking;
  if (run !== built.peek()) return null;
  // the server keeps a limited number and says which
  if (answer.snapshots) { const still = new Set(answer.snapshots.map((item) => item.snapshot)); states.value = states.value.filter((item) => still.has(item.snapshot)); }
  return { snapshot: answer.snapshot, step: answer.step ?? status.peek().step };
}
const include = (item) => { states.value = [...states.peek().filter((other) => other.step !== item.step || other.kept || item.kept), item].sort((a, b) => a.step - b.step); };

/** A state now and then without being asked, and wherever something was changed by hand (`turn`). */
export async function keepAutomatically(turn = false) {
  if (refused || (asking && !turn)) return;
  let extra = null;
  const automatic = states.peek().filter((item) => !item.kept);
  if (automatic.length >= FEW) {   // the one that is missed least goes; the first one stays
    let least = Infinity;
    automatic.slice(1).forEach((item, i) => { const gap = ((automatic[i + 2]?.step ?? store.last) - automatic[i].step) * (item.turn ? 4 : 1); if (gap < least) { least = gap; extra = item; } });
    every = Math.max(every, Math.ceil((store.last - store.first) / (FEW - 1)));
    states.value = states.peek().filter((item) => item !== extra);
  }
  try { const made = await snapshot(extra ? [extra.snapshot] : []); if (made) include({ ...made, kept: false, turn }); } catch { refused = true; }
}

/** Keep the present state because the user asks for it. */
export async function keepState() {
  try {
    const made = await snapshot([], true); if (!made) return;
    const now = frame.peek();                       // its picture, to compare it with what comes later
    include({ ...made, kept: true, frame: now?.step === made.step ? now : store.at(store.nearest(made.step)) });
    toast('This state is kept: the bookmark on the time line leads back to it');
  } catch (error) { if (error.status !== 0) toast(`This state cannot be kept: ${error.message}`, { level: 'error' }); }
}
/** A kept state is not needed any more. */
export async function dropState(item) {
  states.value = states.peek().filter((other) => other !== item);
  try { await send('snapshot', { forget: [item.snapshot], take: false }); } catch { /* gone with the connection */ }
}
/** The kept state that is compared with the present one, or null. */
export const compared = signal(null);
effect(() => { if (compared.value && !states.value.includes(compared.value)) compared.value = null; });

/** The state before a stroke of the brush; null if the server does not keep it. */
export const keepForUndo = () => snapshot().catch(() => null);
/** Cells or fields were painted: a state from before the stroke no longer leads to what follows. */
export function painted() {
  const now = store.last;
  states.value = states.peek().filter((item) => item.kept || item.step < now || item.step === 0);
  return keepAutomatically(true);
}

/** The server takes a kept state up again; the frames before it stay in memory. */
export async function restore(name) {
  returning = { changes: [...series.changes] };
  try { const answer = await send('restore', { snapshot: name }); if (answer.info) info.value = answer.info; return answer; } catch (error) { returning = null; throw error; }
}

// ------------------------------------------------------------------ look back

let drawing = 0;
const beforeLooking = new Set();
/** `callback` runs before the past is shown, e.g. to close what else holds the stage. */
export const onLookBack = (callback) => { beforeLooking.add(callback); };

/** Show the frame nearest to a step; the run pauses. */
export function lookAt(step) {
  if (!store.length) return;
  if (status.value.playing) { pausedAt = performance.now(); pause(); }
  for (const callback of beforeLooking) callback();
  lookingBack.value = store.entries[store.nearest(step)].step;
  if (!drawing) drawing = requestAnimationFrame(() => { drawing = 0; if (lookingBack.value !== null) stage.show(store.at(store.nearest(lookingBack.value))); });
}
/** So many pictures back or forth. */
export function lookFurther(direction) {
  const now = lookingBack.value === null ? store.length - 1 : store.nearest(lookingBack.value), next = Math.max(0, Math.min(store.length - 1, now + direction));
  if (next === store.length - 1 && direction > 0) back(); else if (store.length) lookAt(store.entries[next].step);
}
/** Back to the live view. */
export function back() { if (lookingBack.peek() === null) return; lookingBack.value = null; stage.show(null); }
effect(() => { if (status.value.playing) untracked(() => { if (performance.now() - pausedAt > HOLD) back(); }); });

/** The kept state from which a step can be reached again: the last one before it. */
export const stateBefore = (step) => states.value.filter((item) => item.step <= step).at(-1);
/** Whether rules or parameters changed between two steps. */
export const changedSince = (step) => series.changes.some((at) => at >= step);

/** Go on from a past step: the state kept before it returns and the steps up to it are computed again. */
export async function continueFrom(step) {
  const state = stateBefore(step);
  if (!state) { toast('No state was kept before this step. Start again to repeat the run from the beginning.', { level: 'warning' }); return; }
  const again = step - state.step, changed = changedSince(state.step);
  try {
    await restore(state.snapshot);
    if (again > 0) await send('step', { n: again });
    back();
    toast(`Back at step ${step}.${changed && again > 0 ? ' The last steps before it were computed with the present rules, so they may differ from the picture.' : ' Change something, or press play to go on from here.'}`, { duration: 6000 });
  } catch (error) {
    if (error.status === 0) return;
    toast(`The run cannot go on from there: ${error.message}`, { level: 'error' });
    states.value = states.value.filter((item) => item !== state);
  }
}
