// Below the workspace: the rule in words, its own parameters with sliders, its Python, and its problems.
import { html, useEffect, useRef, useState } from '../lib.js';
import { Button, NumberField, Slider, TextField, confirm, toast, niceStep } from '../ui.js';
import { Icon } from '../icons.js';
import { PythonCode } from '../app/python.js';
import { rule, create } from './choices.js';
import { board, report } from './editor.js';
import { nameProblem } from './questions.js';
import { suggestions } from './templates.js';

const TABS = [['words', 'In words'], ['parameters', 'Parameters'], ['python', 'Python']];
const HEIGHT = 'studio.builder.inspector';

export function Inspector({ editor, templates }) {
  const [tab, setTab] = useState('words'), [wide, setWide] = useState(false), root = useRef(null);
  const [height, setHeight] = useState(() => Math.min(Number(localStorage.getItem(HEIGHT)) || 216, Math.max(116, Math.round(innerHeight * (innerWidth > 700 ? 0.3 : 0.2)))));
  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => setWide(entry.contentRect.width >= 760));
    observer.observe(root.current);
    return () => observer.disconnect();
  }, []);
  const resize = (value) => { const next = Math.round(Math.max(120, Math.min(innerHeight * 0.6, value))); setHeight(next); localStorage.setItem(HEIGHT, next); };
  const drag = (event) => {
    const handle = event.currentTarget, from = event.clientY + height; handle.setPointerCapture(event.pointerId); event.preventDefault();
    const move = (moved) => resize(from - moved.clientY), up = () => { handle.removeEventListener('pointermove', move); handle.removeEventListener('pointerup', up); };
    handle.addEventListener('pointermove', move); handle.addEventListener('pointerup', up);
  };
  // With room for two columns the parameters stay in sight next to the words.
  const starting = board.value.empty && templates.length > 0;
  const shown = wide && tab === 'parameters' ? 'words' : tab, count = Object.keys(rule.value?.values ?? {}).length;
  return html`<section class=${`blk-inspector ${wide ? 'wide' : ''}`} ref=${root} style=${{ height: `${height}px` }}>
    <div class="blk-grip" role="separator" aria-orientation="horizontal" tabindex="0" aria-label="Height of the lower panel" aria-valuenow=${height} aria-valuemin=${120} aria-valuemax=${600}
      onPointerDown=${drag} onKeyDown=${(event) => { const by = { ArrowUp: 16, ArrowDown: -16 }[event.key]; if (by) { event.preventDefault(); resize(height + by); } }}></div>
    ${starting ? html`<${Suggestions} editor=${editor} templates=${templates} />` : html`<div class="blk-pane">
      <div class="blk-tabs" role="tablist">${TABS.filter(([name]) => !wide || name !== 'parameters').map(([name, label]) => html`<button type="button" role="tab" aria-selected=${shown === name} onClick=${() => setTab(name)}>${label}${name === 'parameters' && count ? html` <span class="num">${count}</span>` : ''}</button>`)}
        <${State} /></div>
      <${Problems} editor=${editor} />
      <div class="blk-body scroll" role="tabpanel">${shown === 'words' ? html`<${Words} editor=${editor} />` : shown === 'python' ? html`<${Python} />` : html`<${Parameters} editor=${editor} />`}</div>
    </div>`}
    ${wide && !starting && html`<div class="blk-pane"><div class="blk-tabs"><h3>Parameters</h3></div><div class="blk-body scroll"><${Parameters} editor=${editor} /></div></div>`}
  </section>`;
}

/** Three worked examples to start from, while the rule is empty. */
function Suggestions({ editor, templates }) {
  return html`<div class="blk-start scroll"><h3>${rule.value?.kind === 'cue' ? 'What should guide the cells?' : 'What should the cells do?'}</h3><p>Drag a block into the frame, or start from an example:</p>
    <div class="blk-examples">${suggestions(templates).map((template) => html`<button type="button" disabled=${!editor} onClick=${() => editor.start(template)}><strong>${template.title}</strong><small>${template.summary}</small></button>`)}</div></div>`;
}

/** Whether the running model follows the blocks. */
function State() {
  const { state, ok } = report.value;
  if (board.value.empty) return null;
  if (state === 'offline') return html`<span class="blk-state warning">Not checked: no connection</span>`;
  if (state === 'waiting') return null;
  return ok ? html`<span class="blk-state ok" data-tip="The model on the right runs with these blocks."><${Icon} name="circle-check" size=${13} />In the model</span>`
    : html`<span class="blk-state warning" data-tip="The blocks are not a complete rule yet. Until then the model on the right goes on with the last rule that worked."><${Icon} name="triangle-alert" size=${13} />Last working rule goes on</span>`;
}

function Problems({ editor }) {
  // That a parameter is not used is said next to it.
  const issues = board.value.empty ? [] : (report.value.issues ?? []).filter((issue) => !(issue.level === 'warning' && issue.path?.[0] === 'values'));
  if (!issues.length) return null;
  return html`<ul class="blk-problems">${issues.map((issue) => html`<li class=${issue.level}><button type="button" onClick=${() => editor?.board.point(issue.path)} data-tip="Show the block"><${Icon} name=${issue.level === 'error' ? 'circle-x' : 'triangle-alert'} size=${14} /><span>${issue.message}</span><${Icon} name="crosshair" size=${13} /></button></li>`)}</ul>`;
}

function Words({ editor }) {
  const { text, ok, sentences = [] } = report.value;
  if (board.value.empty) return html`<p class="hint">Here you will read, in one or two sentences, what your blocks do.</p>`;
  if (!text) return ok ? html`<p class="hint">Reading the blocks…</p>` : html`<p class="hint">The sentence appears when the rule is complete.</p>`;
  // Pointing at a sentence shows its block, a click goes there.
  const mark = (index, on) => () => editor?.board.mark(['program', index], on);
  if (sentences.length > 1 && sentences.filter(Boolean).join(' ') === text) {
    return html`<div class="blk-words"><p>${sentences.map((sentence, index) => sentence && html`<span key=${index} onMouseEnter=${mark(index, true)} onMouseLeave=${mark(index, false)} onClick=${() => editor?.board.point(['program', index])}>${sentence}</span> `)}</p></div>`;
  }
  return html`<div class="blk-words">${text.split(/\n+/).map((line) => html`<p>${line}</p>`)}</div>`;
}

function Python() {
  const { python } = report.value;
  if (!python) return html`<p class="hint">The Python appears when the rule is complete.</p>`;
  const copy = async () => { try { await navigator.clipboard.writeText(python); toast('Python copied'); } catch { toast('Select the text and press Ctrl+C.', { level: 'warning' }); } };
  return html`<div class="blk-python"><p class="hint">This is what runs for these blocks. Use it as a start for a rule written in Python.</p><${Button} size="small" icon="copy" onClick=${copy}>Copy<//><${PythonCode} text=${python} follow /></div>`;
}

// ---------------------------------------------------------------- parameters

function Parameters({ editor }) {
  const { values = {}, ranges = {} } = rule.value ?? {}, names = Object.keys(values), { uses } = board.value;
  const add = html`<${Button} size="small" icon="plus" disabled=${!editor} onClick=${() => create('parameter', {})}>New parameter<//>`;
  if (!names.length) return html`<div class="blk-none"><p class="hint">A parameter is a number with a name, such as a division rate. Click on a number in a block and type a name, such as “division rate”: then you change it here with a slider while the model runs.</p>${add}</div>`;
  return html`<div class="blk-parameters">${names.map((name) => html`<${Parameter} key=${name} editor=${editor} name=${name} value=${values[name]} range=${ranges[name]} uses=${uses[name] || 0} />`)}${add}</div>`;
}

export const rangeFor = (value) => (value > 0 && value <= 1 ? [0, 1] : value === 0 ? [0, 1] : value > 0 ? [0, niceStep(3 * value)] : [-niceStep(-3 * value), 0]);

function Parameter({ editor, name, value, range, uses }) {
  const [open, setOpen] = useState(false), all = rule.value;
  if (typeof value !== 'number') return html`<div class="blk-parameter"><strong>${name}</strong> <code>${JSON.stringify(value)}</code></div>`;
  const [low, high] = range ?? rangeFor(value);
  const values = (next) => ({ values: { ...all.values, [name]: next } }), limits = (next) => editor.settings({ ranges: { ...all.ranges, [name]: next } });
  const remove = async () => {
    if (uses && !(await confirm({ title: `Delete “${name}”?`, text: `${uses === 1 ? 'One block uses' : `${uses} blocks use`} it. The number ${value} takes its place there.`, action: 'Delete' }))) return;
    editor.removeParameter(name);
  };
  const rename = (next) => {
    const problem = nameProblem(next, Object.keys(all.values).filter((other) => other !== name));
    if (problem) toast(problem, { level: 'warning' }); else editor.renameParameter(name, next.trim());
  };
  return html`<div class="blk-parameter">
    <${Slider} name=${name} label=${html`${name}${!uses && html`<em data-tip="No block uses it yet. Find it in the toolbox.">not used</em>`}`} value=${value} min=${low} max=${high} onInput=${(next) => editor.live(values(next))} onChange=${(next) => editor.settings(values(next))} />
    <${Button} size="small" kind="ghost" icon="settings" active=${open} aria-expanded=${open} aria-label=${`Settings of ${name}`} tip="Name, range, delete" onClick=${() => setOpen(!open)} />
    ${open && html`<div class="blk-parameter-more"><label>Name<${TextField} value=${name} onChange=${rename} /></label>
      <label>From<${NumberField} value=${low} max=${high} onChange=${(next) => limits([next, high])} /></label><label>To<${NumberField} value=${high} min=${low} onChange=${(next) => limits([low, next])} /></label>
      <${Button} size="small" kind="danger" icon="trash-2" onClick=${remove}>Delete<//></div>`}
  </div>`;
}
