// The time line under the lattice: drag it to look back at the run, return to the live view, or go on from
// a past step. Drawn by hand with every frame; Preact renders only when something else changes.
import { html, useEffect, useRef, useState } from '../../lib.js';
import { series, info } from '../../store.js';
import { onEveryFrame } from '../../connection.js';
import { Button } from '../../ui.js';
import { Icon } from '../../icons.js';
import { store, states, rewritten, lookingBack, lookAt, lookFurther, back, keepState, stateBefore, changedSince, continueFrom, changeLabels, dropState, compared } from './past.js';

const spaced = (n) => Math.round(n).toLocaleString('en').replace(/,/g, '\u202f');

/** Steps at which rules or parameters changed, without repeats. */
const changesOf = () => [...new Set(series.changes)].filter((step) => step >= store.first).slice(-60);

export function HistoryBar() {
  const root = useRef(null), track = useRef(null), dragging = useRef(false);
  const [, redraw] = useState(0);
  const at = lookingBack.value, kept = states.value;
  void rewritten.value;
  const step = store.length ? store.first : 0;   // more than 0 after the page was loaded again

  // ------------------------------------------------ positions, once per picture
  useEffect(() => {
    let planned = 0, marks = '';
    const place = () => {
      planned = 0;
      if (!track.current) return;
      const first = store.first, last = store.last, span = Math.max(1, last - first), left = (step) => `${(100 * (step - first)) / span}%`;
      const now = lookingBack.peek() ?? last, empty = last === first;
      root.current.classList.toggle('empty-run', empty);
      track.current.style.setProperty('--now', empty ? '0%' : left(now));
      track.current.setAttribute('aria-valuemin', first); track.current.setAttribute('aria-valuemax', last); track.current.setAttribute('aria-valuenow', now);
      track.current.setAttribute('aria-valuetext', `step ${now}${lookingBack.peek() === null ? ', live' : ` of ${last}`}`);
      for (const mark of track.current.querySelectorAll('[data-step]')) mark.style.left = left(Number(mark.dataset.step));
      root.current.querySelector('.from').textContent = spaced(first);
      root.current.querySelector('.to').textContent = spaced(last);
      const changes = changesOf().join(); if (changes !== marks) { marks = changes; redraw((n) => n + 1); }
    };
    const plan = () => { planned ||= requestAnimationFrame(place); };
    place();
    const ends = [onEveryFrame(plan), lookingBack.subscribe(plan), states.subscribe(plan), series.version.subscribe(plan), rewritten.subscribe(plan)];
    return () => { ends.forEach((end) => end()); cancelAnimationFrame(planned); };
  }, []);
  useEffect(() => { for (const mark of track.current?.querySelectorAll('[data-step]') ?? []) mark.style.left = `${(100 * (Number(mark.dataset.step) - store.first)) / Math.max(1, store.last - store.first)}%`; });

  const stepAt = (event) => { const box = track.current.getBoundingClientRect(); return store.first + Math.max(0, Math.min(1, (event.clientX - box.left) / box.width)) * (store.last - store.first); };
  const look = (event) => { const step = stepAt(event), box = track.current.getBoundingClientRect(); if (box.right - event.clientX < 3) back(); else lookAt(step); };
  const down = (event) => { if (event.button || store.length < 2) return; event.preventDefault(); track.current.focus({ preventScroll: true }); track.current.setPointerCapture(event.pointerId); dragging.current = true; look(event); };
  const move = (event) => {
    if (dragging.current) look(event);
    const box = track.current.getBoundingClientRect();
    track.current.classList.toggle('aimed', !event.target.closest?.('[data-tip]')); track.current.style.setProperty('--at', `${event.clientX - box.left}px`);
    track.current.querySelector('.peek').textContent = `step ${spaced(store.entries[store.nearest(stepAt(event))]?.step ?? 0)}`;
  };
  const up = () => { dragging.current = false; };
  const key = (event) => {
    const action = { ArrowLeft: () => lookFurther(-1), ArrowRight: () => lookFurther(1), PageUp: () => lookFurther(-10), PageDown: () => lookFurther(10), Home: () => lookAt(store.first), End: () => back(), Escape: () => back() }[event.key];
    if (!action || (event.key === 'Escape' && at === null)) return;
    event.preventDefault(); event.stopPropagation(); action();
  };
  const state = at === null ? null : stateBefore(at), again = state ? at - state.step : 0;
  const mine = at === null ? null : kept.find((item) => item.kept && item.step === at);
  const goOn = !state ? 'No state was kept before this step, so the run cannot go on from here'
    : again === 0 ? 'The model returns to exactly this state; the steps after it are dropped'
      : `The model returns to the state kept at step ${spaced(state.step)} and computes ${again === 1 ? 'one step' : `${spaced(again)} steps`} again${changedSince(state.step) ? ', with the present rules' : ''}; the steps after this one are dropped`;
  return html`<div class=${`history-bar ${at === null ? '' : 'past'}`} ref=${root} role="group" aria-label="History of the run" data-tour="history">
    <span class="end num from">0</span>
    <div class="track" ref=${track} role="slider" tabindex="0" aria-label="Look back at the run" onPointerDown=${down} onPointerMove=${move} onPointerUp=${up} onPointerCancel=${up} onPointerLeave=${() => track.current.classList.remove('aimed')} onKeyDown=${key}>
      <div class="rail"></div><div class="done"></div>
      ${changesOf().map((step) => html`<button type="button" key=${`c${step}`} class="change" data-step=${step} tabindex="-1" aria-label=${`${changeLabels.get(step) ?? 'Rules changed'}, step ${step}`} data-tip=${`${changeLabels.get(step) ?? 'Rules changed'}, after step ${spaced(step)}. Click to look at it`}
        onPointerDown=${(event) => { event.stopPropagation(); lookAt(step); }}></button>`)}
      ${kept.filter((item) => item.kept).map((item) => html`<button key=${item.snapshot} type="button" class="kept" data-step=${item.step} tabindex="-1" aria-label=${`Kept state, step ${item.step}`} data-tip=${`Kept state: step ${item.step}`}
        onPointerDown=${(event) => { event.stopPropagation(); lookAt(item.step); }}><${Icon} name="bookmark" size=${12} /></button>`)}
      <div class="thumb"></div><span class="peek num" aria-hidden="true"></span>
      <span class="invite">${step ? `Pictures are kept from step ${spaced(step)} on. Run the model, then drag here to look back.` : 'The run appears here as a time line. Drag it to look back.'}</span>
    </div>
    <span class="end num to">0</span>
    ${at === null
      ? html`<span class="live on" data-tip="The lattice shows the present step"><i></i>Live</span>
        <${Button} kind="ghost" size="small" icon="bookmark-plus" tip="Keep this state, to come back to it later and try something else from here" disabled=${!info.value} onClick=${() => keepState()} />`
      : html`<span class="where">Step <b class="num">${spaced(at)}</b></span>
        <${Button} size="small" kind="primary" icon="git-branch" disabled=${!state} tip=${goOn} onClick=${() => continueFrom(at)}>Continue from here<//>
        ${mine && html`<${Button} kind="ghost" size="small" icon="columns-2" tip="Compare this kept state with the present one" disabled=${!mine.frame} onClick=${() => { compared.value = mine; back(); }} />
          <${Button} kind="ghost" size="small" icon="bookmark-x" tip="Remove this bookmark" onClick=${() => dropState(mine)} />`}
        <${Button} size="small" tip="Show the present step again" onClick=${() => back()}>Back to live<//>`}
  </div>`;
}
