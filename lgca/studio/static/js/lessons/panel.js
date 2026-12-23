// The panel of the open lesson: one step at a time, beside the thing that it talks about. It stands above the
// measurements, and above the lattice while the block builder is open; its state lives in state.js, so it may move.
import { html, signal, computed, useEffect, useRef } from '../lib.js';
import { doc, series, status, ui, rules } from '../store.js';
import { Button, formatNumber, toast } from '../ui.js';
import { Icon } from '../icons.js';
import { NotesText } from '../app/notes.js';
import { holds, mean, measured, noteClick, stepsMade } from './checks.js';
import { atHome, doStep, folded, goTo, leaveLesson, lesson, markDone, place, pointing, resetStep, resumeLesson, step } from './state.js';
import { Where, pointOut } from './where.js';

const SLOW = 75_000;   // after this time without success the hint shows by itself
const hinting = signal(false), answering = signal(false), working = signal(false);

/** Watches the window while a lesson is open; it is one part of the window and stays when the panel moves. */
export function LessonWatch() {
  useEffect(() => { resumeLesson(); }, []);
  const id = lesson.value?.id, { index, round } = place.value ?? {};
  useEffect(() => {
    if (id === undefined || index === undefined) return undefined;
    hinting.value = false; answering.value = false;
    const { check } = lesson.value.steps[index];
    if (!check || place.value.done.includes(index)) return undefined;
    const opened = Date.now();
    const look = () => { if (status.value.busy || Date.now() - opened < 500) return;   // the run on the screen may still be the last model's
      if (atHome.value && place.value?.index === index && !place.value.done.includes(index) && holds(check, place.value.begin)) markDone(index); };
    const click = (event) => noteClick(check, place.value.begin, event.composedPath());
    document.addEventListener('click', click, true);
    const slow = setTimeout(() => { hinting.value = true; }, SLOW), timer = setInterval(look, 300);
    return () => { clearTimeout(slow); clearInterval(timer); document.removeEventListener('click', click, true); };
  }, [id, index, round]);
  const open = ui.value.dialog !== 'lessons' && lesson.value && atHome.value;
  return html`<${Where} />${open && html`<${DialogStrip} />`}`;
}

/** A dialog hides the panel: one line keeps the task in sight. */
function DialogStrip() {
  const line = useRef(null);
  useEffect(() => {
    const timer = setInterval(() => { if (line.current) line.current.hidden = !document.querySelector('.backdrop'); }, 150);
    return () => clearInterval(timer);
  }, []);
  const { index, done } = place.value;
  return html`<div class="lesson-strip" ref=${line} hidden role="status"><${Icon} name=${done.includes(index) ? 'circle-check' : 'graduation-cap'} size=${15} />
    <span>Step ${index + 1}</span><strong>${step.value.brief ?? step.value.title}</strong></div>`;
}

/** Where the panel stands: `right` above the measurements, `stage` above the lattice. */
const narrow = signal(innerWidth < 1000);
addEventListener('resize', () => { narrow.value = innerWidth < 1000; });
const side = computed(() => (ui.value.screen === 'builder' || !ui.value.right || narrow.value ? 'stage' : 'right'));

export function LessonPanel({ at }) {
  if (!lesson.value || !place.value || side.value !== at) return null;
  return html`<section class=${`lesson at-${at} ${folded.value ? 'folded' : ''}`} data-theme=${ui.value.theme} aria-label=${`Lesson: ${lesson.value.title}`}>
    <${Head} />${!folded.value && (atHome.value ? html`<${Step} key=${place.value.index} />` : html`<${Away} />`)}</section>`;
}

function Head() {
  const { steps, title } = lesson.value, { index, done } = place.value;
  return html`<header><div class="lesson-head"><${Icon} name="graduation-cap" size=${15} /><span class="lesson-title" title=${title}>${title}</span>
      <span class="num">${index + 1} of ${steps.length}</span>
      <${Button} size="small" kind="ghost" icon=${folded.value ? 'chevron-down' : 'chevron-up'} aria-expanded=${!folded.value} tip=${folded.value ? 'Show the lesson' : 'Fold the lesson'} onClick=${() => { folded.value = !folded.value; }} />
      <${Button} size="small" kind="ghost" icon="x" tip="Leave the lesson. Help > Lessons brings you back to this step." onClick=${leaveLesson} /></div>
    <ol class="lesson-steps">${steps.map((one, i) => html`<li><button type="button" class=${`${i === index ? 'now' : ''} ${done.includes(i) ? 'done' : ''}`} aria-current=${i === index ? 'step' : undefined}
      aria-label=${`Step ${i + 1}: ${one.title}${done.includes(i) ? ', done' : ''}`} data-tip=${one.title} onClick=${() => goTo(i)}></button></li>`)}</ol></header>`;
}

/** Another model was opened meanwhile. */
const Away = () => html`<div class="lesson-body"><h3>This is another model</h3><p>The lesson goes on with its own model. Your place is kept.</p>
  <div class="lesson-actions"><${Button} kind="primary" size="small" onClick=${resetStep}>Back to the lesson<//><${Button} size="small" onClick=${leaveLesson}>Leave the lesson<//></div></div>`;

function Step() {
  const { index, done } = place.value, now = step.value, isDone = done.includes(index) || !now.check, last = index === lesson.value.steps.length - 1;
  const work = async () => { working.value = true; try { await doStep(); } finally { working.value = false; } };
  return html`<div class="lesson-body scroll"><h3>${now.title}</h3><${NotesText} text=${now.text} />
      ${now.code && html`<div class="lesson-code"><pre class="scroll" tabindex="0"><code>${now.code}</code></pre>
        <${Button} size="small" kind="ghost" icon="copy" tip="Copy the code" aria-label="Copy the code" onClick=${() => copy(now.code)} /></div>`}
      ${now.numbers && html`<${Numbers} rows=${now.numbers} />`}
      ${!isDone && hinting.value && now.hint && html`<div class="lesson-hint"><${NotesText} text=${now.hint} /></div>`}
      ${now.question && html`<div class="lesson-question"><p><strong>Think about it.</strong> ${now.question}</p>
        ${answering.value ? html`<${NotesText} text=${now.answer} />` : html`<button type="button" class="text-link" onClick=${() => { answering.value = true; }}>Show the answer</button>`}</div>`}
    </div>
    <footer class="lesson-foot">
      ${!isDone && html`<div class="lesson-help">
        ${now.where && html`<${Button} size="small" icon="target" active=${pointing.value} aria-pressed=${pointing.value} onClick=${pointOut}>Show me where<//>`}
        ${now.do && html`<${Button} size="small" icon="wand-sparkles" disabled=${working.value} onClick=${work}>Do it for me<//>`}
        ${now.hint && !hinting.value && html`<button type="button" class="text-link" onClick=${() => { hinting.value = true; }}>Hint</button>`}</div>`}
      <div class="lesson-nav"><span class=${`lesson-state ${isDone && now.check ? 'done' : ''}`} role="status">${now.check && (isDone ? html`<${Icon} name="circle-check" size=${15} />Done` : html`<i></i>${waiting(now.check)}`)}</span><span class="grow"></span>
        <${Button} size="small" kind="ghost" icon="rotate-ccw" tip="Start this step afresh: puts the model into the state that the step expects" aria-label="Start this step afresh" onClick=${resetStep} />
        ${index > 0 && html`<${Button} size="small" kind="ghost" onClick=${() => goTo(index - 1)}>Back<//>`}
        <${Button} size="small" kind=${isDone ? 'primary' : 'ghost'} onClick=${() => goTo(index + 1)}>${last ? 'Finish' : isDone ? 'Next' : 'Skip'}<//></div></footer>`;
}

async function copy(text) {
  try { await navigator.clipboard.writeText(text); toast('Copied'); } catch { toast('The browser does not allow copying here. Select the code and press Ctrl+C.', { level: 'warning' }); }
}

/** What the lesson waits for: the steps still to go if that is all, or the student. */
function waiting(check) {
  void series.version.value;
  const parts = check.all ?? [check], counting = parts.find((part) => 'steps' in part), begin = place.value.begin;
  if (!counting || parts.some((part) => part !== counting && !('measure' in part) && !holds(part, begin))) return 'Your turn';
  const done = stepsMade(begin);
  if (counting.steps === 1 && done < 1) return 'Your turn';
  return done >= counting.steps ? 'Nearly there' : `${done} of ${counting.steps} steps${status.value.playing ? '' : ', press play'}`;
}

/** Small calculations beside the measured value: `["-", 1, ["/", "r_d", "r_b"]]` with the parameters of the model. */
const OPERATIONS = { '+': (a, b) => a + b, '-': (a, b) => a - b, '*': (a, b) => a * b, '/': (a, b) => a / b };
function calculate(expression) {
  if (typeof expression === 'number') return expression;
  if (Array.isArray(expression)) return expression.slice(1).map(calculate).reduce(OPERATIONS[expression[0]]);
  for (const { parameters = {} } of rules.value.filter((rule) => !rule._muted)) {
    const value = parameters.values?.[expression] ?? parameters[expression];
    if (typeof value === 'number') return value;
  }
  return NaN;
}
function Numbers({ rows }) {
  void series.version.value; void doc.value;
  const text = ({ value, measure, last = 40, per = 1, least = 0, percent }) => {
    let number = NaN;
    if (measure) { const values = measured(measure, 0).slice(-last); if (values.length >= last) number = mean(values) / per; } else number = calculate(value);
    if (!Number.isFinite(number)) return measure ? 'run some more steps' : 'not yet';
    number = Math.max(least, number);
    return percent ? `${Math.round(100 * number)} %` : formatNumber(number, 3);
  };
  return html`<table class="lesson-numbers"><tbody>${rows.map((row) => html`<tr><th scope="row">${row.label}${row.formula && html`<span>${row.formula}</span>`}</th><td class="num">${text(row)}</td></tr>`)}</tbody></table>`;
}
