// The editor of a rule written in Python, in the place of the block builder: the code, what it can use, its
// parameters, and whether the running model has it. The model takes the code at "Run", not while it is typed.
import { html, useEffect, useMemo, useRef, useState } from '../lib.js';
import { info, problems, ruleById, setUi, status } from '../store.js';
import { settle } from '../connection.js';
import { Button, Menu, TextField } from '../ui.js';
import { Icon } from '../icons.js';
import { tokenize } from '../app/python.js';
import { change, rename } from '../rules/actions.js';
import { Parameters } from '../rules/editors/index.js';
import { detailsOf, pythonRules, writeSource } from '../rules/python.js';

const close = () => setUi({ screen: 'model', builder: null });
const LINE = /^Line (\d+): /;

export function PythonBuilder({ id }) {
  const rule = ruleById(id), saved = rule.parameters.source;
  const [text, setText] = useState(saved), [error, setError] = useState(null), [words, setWords] = useState(() => innerWidth > 1300), [busy, setBusy] = useState(false);
  const area = useRef(null), before = useRef(saved);
  // the document changed elsewhere, e.g. by undo: the editor follows, unless it holds something newer
  useEffect(() => { if (text === before.current) { setText(saved); setError(null); } before.current = saved; }, [saved]);
  const changed = text !== saved, details = detailsOf(rule);
  const reported = problems.value.find((problem) => problem.operator === id && problem.level === 'error');
  const wrong = error || (!changed && reported ? { message: reported.message.replace(LINE, ''), line: Number(LINE.exec(reported.message)?.[1]) || null } : null);
  const run = async () => {
    if (!changed && !wrong) return true;
    setBusy(true);
    try {
      const answer = await writeSource(rule, text);
      setError(answer.ok ? null : { message: answer.error, line: answer.line });
      if (answer.ok) await settle();
      return answer.ok;
    } catch (failed) { setError({ message: failed.message, line: null }); return false; } finally { setBusy(false); }
  };
  const done = async () => { if (await run()) close(); };
  const insert = (part) => {
    const field = area.current; field.focus();
    if (!document.execCommand('insertText', false, part)) setText(`${text.slice(0, field.selectionStart)}${part}${text.slice(field.selectionEnd)}`);
  };
  const start = (template) => { area.current.focus(); area.current.select(); insert(template.source); };
  const { templates, words: groups } = pythonRules();
  return html`<div class="blk py">
    <header class="blk-head"><${Icon} name="file-code" size=${18} />
      <${TextField} class="blk-title" aria-label="Name of the rule" value=${rule.parameters.title || ''} onChange=${(title) => { if (title.trim()) rename(rule, title); }} />
      <span class="grow"></span>
      <${Menu} align="end" button=${({ open, toggle }) => html`<${Button} kind="ghost" icon="wand-sparkles" aria-expanded=${open} onClick=${toggle} tip="Start from an example">Start from…<//>`}
        items=${templates.map((template) => ({ label: template.title, description: template.summary, onClick: () => start(template) }))} />
      <${Button} kind="ghost" icon="book-open" active=${words} onClick=${() => setWords(!words)} tip="What a rule can use">Reference<//>
      <${Button} icon="play" disabled=${busy || (!changed && !wrong)} onClick=${run} tip="Use this code in the running model (Ctrl+Enter)">Run<//>
      <${Button} kind="primary" icon="check" onClick=${done} tip="Back to the model">Done<//></header>
    <div class="py-space"><${CodeArea} areaRef=${area} text=${text} onText=${(next) => { setText(next); if (error) setError(null); }} line=${wrong?.line} onRun=${run} />
      ${words && html`<aside class="py-words scroll">${groups.map((group) => html`<section key=${group.title}><h3>${group.title}</h3>
        ${group.words.map(([code, meaning]) => html`<button type="button" key=${code} onClick=${() => insert(code)} data-tip="Click to insert"><code>${code}</code><span>${meaning}</span></button>`)}</section>`)}</aside>`}</div>
    <section class="blk-inspector py-below"><div class="blk-pane"><${State} wrong=${wrong} changed=${changed} busy=${busy || status.value.busy} id=${id} />
      <div class="blk-body scroll">${details?.ok && html`<${PythonValues} rule=${rule} details=${details} />`}</div></div></section>
  </div>`;
}

/** The parameters of the function: its arguments with their defaults. */
export function PythonValues({ rule, details }) {
  if (!details.parameters.length) return html`<p class="hint">Arguments of the function, such as <code>rate=0.1</code>, become sliders here.</p>`;
  return html`<${Parameters} key=${details.parameters.map((parameter) => parameter.name).join()} parameters=${details.parameters} values=${rule.parameters.values} rule=${rule} most=${6}
    onChange=${(parameter, value, live) => change(rule, `values.${parameter.name}`, `Change ${parameter.label || parameter.name}`, (draft) => {
      const values = draft.parameters.values ||= {};
      if (value === undefined) delete values[parameter.name]; else values[parameter.name] = value;
    }, live)} />`;
}

function State({ wrong, changed, busy, id }) {
  const engine = info.value?.operators.find((item) => item.id === id), fast = info.value?.backend?.fast;
  if (wrong) return html`<div class="py-state error" role="alert"><${Icon} name="circle-x" size=${15} /><p>${wrong.line && html`<strong>Line ${wrong.line}. </strong>`}${wrong.message}</p></div>`;
  if (busy) return html`<div class="py-state"><p>Trying it…</p></div>`;
  if (changed) return html`<div class="py-state changed"><${Icon} name="info" size=${15} /><p>Changed. Press Run (Ctrl+Enter) to use it in the model.</p></div>`;
  if (!engine) return html`<div class="py-state"></div>`;
  return html`<div class=${`py-state ${engine.compiled ? 'ok' : ''}`}><${Icon} name=${engine.compiled ? 'zap' : 'circle-check'} size=${15} />
    <p>${engine.compiled ? 'In the model, in fast compiled form.' : fast && engine.reason ? html`In the model. It runs in NumPy, slower than compiled code, because the compiled core cannot take this: <em>${engine.reason}</em>` : 'In the model.'}</p></div>`;
}

/** A text field with colours: the text lies over the coloured one, both as large as the code. */
function CodeArea({ areaRef, text, onText, line, onRun }) {
  const tokens = useMemo(() => tokenize(`${text}\n`), [text]), lines = text.split('\n').length, marked = useRef(null);
  useEffect(() => {   // only up and down: the start of the line stays in sight
    const row = marked.current, frame = row?.closest('.py-code');
    if (frame && (row.offsetTop < frame.scrollTop || row.offsetTop > frame.scrollTop + frame.clientHeight - 60)) frame.scrollTo({ top: row.offsetTop - frame.clientHeight / 2 });
  }, [line]);
  const onKeyDown = (event) => {
    const field = event.target, { selectionStart: from, selectionEnd: to } = field, row = text.lastIndexOf('\n', from - 1) + 1;
    const type = (part) => { event.preventDefault(); document.execCommand('insertText', false, part); };
    if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) { event.preventDefault(); onRun(); }
    else if (event.key === 'Enter') { const now = text.slice(row, from), indent = /^\s*/.exec(now)[0]; type(`\n${indent}${/:\s*(#.*)?$/.test(now) ? '    ' : ''}`); }
    else if (event.key === 'Tab' && !event.shiftKey && !event.altKey && !event.ctrlKey) {
      if (!text.slice(from, to).includes('\n')) { type(' '.repeat(4 - ((from - row) % 4))); return; }
      event.preventDefault(); shift(field, row, to, (one) => (one ? `    ${one}` : one));
    } else if (event.key === 'Tab' && event.shiftKey) { event.preventDefault(); shift(field, row, to, (one) => one.replace(/^ {1,4}/, '')); }
    else if (event.key === 'Backspace' && from === to && from > row && /^ +$/.test(text.slice(row, from)) && (from - row) % 4 === 0) { event.preventDefault(); field.setSelectionRange(from - 4, from); document.execCommand('delete'); }
    else if (event.key === 'Escape') field.blur();   // the way out for the keyboard, as Tab indents
  };
  return html`<div class="py-code scroll"><pre class="line-numbers" aria-hidden="true">${Array.from({ length: lines }, (_, index) => html`<span key=${index} class=${index + 1 === line ? 'wrong' : ''}>${index + 1}</span>`)}</pre>
    <div class="py-text">${line && html`<i class="py-line" ref=${marked} style=${{ '--line': line - 1 }}></i>`}<pre aria-hidden="true">${tokens.map(([kind, part]) => (kind ? html`<span class=${`tok-${kind}`}>${part}</span>` : part))}</pre>
      <textarea ref=${areaRef} aria-label="Python code of the rule" spellcheck=${false} autocapitalize="off" autocomplete="off" autocorrect="off" wrap="off" value=${text} onInput=${(event) => onText(event.target.value)} onKeyDown=${onKeyDown}></textarea></div></div>`;
}

function shift(field, from, to, how) {
  const end = field.value.indexOf('\n', to), last = end < 0 ? field.value.length : end;
  const next = field.value.slice(from, last).split('\n').map(how).join('\n');
  field.setSelectionRange(from, last); document.execCommand('insertText', false, next); field.setSelectionRange(from, from + next.length);
}

