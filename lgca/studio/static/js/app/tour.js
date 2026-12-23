// The guided tour: a light on one real control at a time, and the student does the thing. Nothing is blocked;
// the tour watches the state of the window to see that a step is done.
import { html, signal, computed, effect, useEffect, useRef, useState } from '../lib.js';
import { ui, setUi, doc, status, rules } from '../store.js';
import { pause } from '../connection.js';
import { Button } from '../ui.js';
import { Icon } from '../icons.js';
import { openExample, setDialog, showSide, isNarrow } from './actions.js';
import { firstOf, loadExamples } from './gallery.js';

const tour = signal(null);   // {index, start}: the step, and what the window was like when it began
export const touring = computed(() => tour.value !== null);

const find = (...selectors) => { for (const selector of selectors) { const element = [...document.querySelectorAll(selector)].find((item) => item.offsetParent || item.getClientRects().length); if (element) return element; } return null; };
const byText = (root, pattern) => [...document.querySelectorAll(`${root} button`)].find((button) => pattern.test(button.textContent) && button.getClientRects().length) || null;
const dynamics = () => JSON.stringify(doc.value.model.dynamics);
const now = () => ({ dynamics: dynamics(), rules: rules.value.length, title: doc.value.model.description.title });
const builderRule = () => ui.value.builder && JSON.stringify(rules.value.find((rule) => rule._id === (ui.value.builder.id ?? ui.value.builder))?.parameters);

const toModel = (tab = 'rules') => () => { if (ui.value.screen !== 'model' || ui.value.tab !== tab || isNarrow()) showSide('left', { tab }); };
// `clear`: the window stays bright, because the step is about watching; `beside`: the card stands next to this
// panel; `inDialog`: the control to point at while a dialog is open.
const STEPS = [
  { title: 'Let the cells move', text: 'Press play. Every cell looks at its neighbours, turns, and moves on by one node.', target: () => find('[data-tour="play"]'), side: 'top', clear: true,
    enter: () => setUi({ screen: 'model', drawer: null }), done: () => status.value.playing, auto: true },
  { title: 'Look closely', text: 'Every hexagon is a node with room for several cells; its colour is the direction in which they move together. Turn the mouse wheel over the view to come closer, and drag to move around. “Cells”, above the lattice, shows the single cells.', target: () => find('.stage-box'), inside: true },
  { title: 'Change a number while it runs', text: 'This rule makes cells align with their neighbours. Drag its strength to 0: the order falls apart. Drag it up again: the cells find a common direction.', clear: true, beside: '.side.left', enter: toModel(),
    target: () => find('#panel-rules input[type=range]')?.closest('.slider-field') || find('#panel-rules'), done: (start) => dynamics() !== start.dynamics },
  { title: 'Stop', text: 'Pause whenever you like. You can change the model while it stands still, and then go on from the same cells.', target: () => find('[data-tour="play"]'), side: 'top', clear: true,
    enter: () => { if (isNarrow()) setUi({ drawer: null }); }, done: () => !status.value.playing, auto: true },
  { title: 'Read the curves', text: 'Measurements are drawn for every step. A dashed line marks where you changed the model, so that you see what the change did.', enter: () => showSide('right'), target: () => find('.side.right'), inside: true, side: 'left' },
  { title: 'Add a rule', text: 'Rules act one after the other in every step. Open the library and add a second one, for example a rule that lets cells divide and die.', enter: toModel(), clear: true, beside: '.side.left',
    target: () => find('[data-tour="add-rule"]') || byText('#panel-rules', /add a rule/i) || find('.side.left'), done: (start) => rules.value.length > start.rules },
  { title: 'Make a rule of your own', text: 'If nothing in the library fits, build the rule from blocks. Open the library again and begin with an empty rule, at the top.', enter: toModel(), clear: true, beside: '.side.left',
    target: () => find('[data-tour="own-rule"]') || byText('#panel-rules', /own interaction/i) || byText('#panel-rules', /add a rule/i) || find('.side.left'), inDialog: () => byText('.library', /empty rule|own/i), done: () => ui.value.screen === 'builder', auto: true },
  { title: 'Put blocks together', text: 'Drag blocks from the left and plug them into each other. The view on the right follows at once: press play there to see what your rule does.', target: () => find('.builder-area'), inside: true, clear: true, corner: 'bottom',
    enter: () => { if (ui.value.screen !== 'builder') goTo(tour.value.index + 1); }, done: (start) => builderRule() !== start.builder },
  { title: 'Keep your work', text: 'Save a project to go on later. The same menu has pictures, videos, data for Excel or R, and the model as a Python script.', target: () => find('[data-tour="save"]'), clear: true, done: () => !!find('.popover [role=menu]') },
];

export async function startTour() {
  setDialog(null);
  if (status.value.playing) pause();   // the first step is to press play
  let id = 'example:alignment';
  try { id = firstOf(await loadExamples(), /^start:.*(flock|align|swarm)/, /align/).id; } catch { /* the usual one, then */ }
  if (!(await openExample(id, { start: false }))) return;
  setUi({ dialog: null, right: true });
  goTo(0);
}
export function endTour() { tour.value = null; }
function goTo(index) {
  if (index >= STEPS.length) { endTour(); return; }
  tour.value = { index, start: { ...now(), builder: builderRule() } };
  STEPS[index].enter?.();
  tour.value = { index: tour.value?.index ?? index, start: { ...now(), builder: builderRule() } };
}

const PAD = 6, GAP = 14, WIDTH = 330;
/** Where the card goes: beside the light, on the side with room for it. */
function place(box, height, step) {
  const fit = (left, top) => ({ left: Math.max(12, Math.min(innerWidth - WIDTH - 12, left)), top: Math.max(12, Math.min(innerHeight - height - 12, top)) });
  if (!box) return fit((innerWidth - WIDTH) / 2, innerHeight - height - 90);
  if (step.inside && !step.side) return step.corner === 'bottom' ? fit(box.right - WIDTH - 20, box.bottom - height - 20) : fit(box.left + 20, box.bottom - height - 20);
  const middle = box.top + box.height / 2 - height / 2, across = box.left + box.width / 2 - WIDTH / 2;
  const panel = step.beside && document.querySelector(step.beside)?.getBoundingClientRect();
  if (panel?.width) return panel.right + GAP + WIDTH < innerWidth ? fit(panel.right + GAP + 46, Math.max(100, box.top - 20)) : fit(across, box.bottom + GAP);
  if (step.side === 'top' && box.top - GAP - height > 12) return fit(across, box.top - GAP - height);
  if (box.right + GAP + WIDTH < innerWidth - 12 && step.side !== 'left') return fit(box.right + GAP, middle);
  if (box.left - GAP - WIDTH > 12) return fit(box.left - GAP - WIDTH, middle);
  if (box.bottom + GAP + height < innerHeight) return fit(across, box.bottom + GAP);
  return fit(across, box.top - GAP - height);
}

export function Tour() {
  const current = tour.value;
  return current ? html`<${TourStep} key=${current.index} index=${current.index} start=${current.start} />` : null;
}

function TourStep({ index, start }) {
  const step = STEPS[index], card = useRef(null), light = useRef(null);
  const [done, setDone] = useState(false);
  useEffect(() => {   // the light follows its control: panels load, fold and move
    let last = '', shown = false;
    const follow = () => {
      if (!card.current) return;
      const dialog = document.querySelector('.backdrop'), element = dialog ? step.inDialog?.() : step.target(), pad = step.inside ? 0 : PAD;
      if (element && !shown) { shown = true; const box = element.getBoundingClientRect(); if (box.top < 0 || box.bottom > innerHeight) element.scrollIntoView({ block: 'center' }); }
      const box = element?.getBoundingClientRect();
      const key = box ? [box.left, box.top, box.width, box.height, card.current.offsetHeight, innerWidth, innerHeight].map(Math.round).join() : `none${!!dialog}${innerWidth}x${innerHeight}${card.current.offsetHeight}`;
      if (key === last) return;
      last = key;
      light.current.style.display = box ? '' : 'none';
      if (box) Object.assign(light.current.style, { left: `${box.left - pad}px`, top: `${box.top - pad}px`, width: `${box.width + 2 * pad}px`, height: `${box.height + 2 * pad}px`, zIndex: dialog ? 130 : '' });
      const { left, top } = dialog ? { left: 12, top: innerHeight - card.current.offsetHeight - 12 } : place(box, card.current.offsetHeight, step);
      Object.assign(card.current.style, { left: `${left}px`, top: `${top}px`, visibility: 'visible' });
    };
    follow();
    const timer = setInterval(follow, 100);
    return () => clearInterval(timer);
  }, []);
  useEffect(() => {
    if (!step.done) return undefined;
    let advance = 0;
    const stop = effect(() => { if (step.done(start)) { setDone(true); if (step.auto && !advance) advance = setTimeout(() => goTo(index + 1), 1100); } });
    const poll = setInterval(() => { if (step.done(start)) setDone(true); }, 250);   // what is not a signal: an open menu
    return () => { stop(); clearInterval(poll); clearTimeout(advance); };
  }, []);
  const last = index === STEPS.length - 1;
  return html`<div class=${`tour-light ${step.inside ? 'inside' : ''} ${step.clear ? 'clear' : ''}`} ref=${light} aria-hidden="true"></div>
    <div class="tour-card" ref=${card} role="dialog" aria-label="Tour" aria-live="polite" style=${{ width: `${WIDTH}px`, visibility: 'hidden' }}>
      <div class="tour-head"><span class="num">${index + 1} of ${STEPS.length}</span><${Button} kind="ghost" size="small" icon="x" tip="End the tour" onClick=${endTour} /></div>
      <h3>${step.title}</h3><p>${step.text}</p>
      <div class="tour-foot">${step.done && html`<span class=${`tour-done ${done ? 'yes' : ''}`}>${done ? html`<${Icon} name="check" size=${14} />Done` : 'Your turn'}</span>`}<span class="grow"></span>
        ${index > 0 && html`<${Button} size="small" kind="ghost" onClick=${() => goTo(index - 1)}>Back<//>`}
        <${Button} size="small" kind=${done || !step.done ? 'primary' : undefined} onClick=${() => goTo(index + 1)}>${last ? 'Finish' : done || !step.done ? 'Next' : 'Skip'}<//></div>
      <div class="tour-bar" aria-hidden="true">${STEPS.map((_, i) => html`<i class=${i <= index ? 'on' : ''}></i>`)}</div></div>`;
}
