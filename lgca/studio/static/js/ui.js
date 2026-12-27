// Shared controls. Components read plain props; pass `signal.value`, not the signal.
import { html, signal, useState, useEffect, useLayoutEffect, useRef, useId, createPortal } from './lib.js';
import { Icon } from './icons.js';

const cx = (...names) => names.filter(Boolean).join(' ');

/** Text for a number: short, without noise digits. */
export function formatNumber(value, digits = 4) {
  if (value === null || value === undefined || value === '') return '';
  if (typeof value !== 'number') return String(value);
  if (!Number.isFinite(value)) return '–';
  if (value === 0) return '0';
  const size = Math.abs(value);
  if (size >= 1e6 || size < 1e-4) return value.toExponential(2).replace(/\.?0+e/, 'e').replace('e+', 'e');
  return String(Number(value.toPrecision(Math.max(digits, Number.isInteger(value) ? 7 : digits))));
}

/** <${Button} icon="save" kind="primary|ghost|danger" size="small|large" active tip="..." onClick>Save</${Button}> */
export function Button({ icon, kind, size, active, tip, children, class: cls, iconSize, ...rest }) {
  const only = icon && (children === undefined || children === null || children === false);
  return html`<button type="button" class=${cx('btn', kind, size, only && 'icon-only', active && 'active', cls)}
    data-tip=${tip} aria-label=${only ? tip : undefined} aria-pressed=${active === undefined ? undefined : !!active} ...${rest}>
    ${icon && html`<${Icon} name=${icon} size=${iconSize || (size === 'small' ? 14 : 16)} />`}${children}</button>`;
}

/** A small question mark that explains something on hover and focus. */
export function Help({ text }) {
  return text ? html`<button type="button" class="help" data-tip=${text} aria-label=${text}><${Icon} name="circle-help" size=${13} /></button>` : null;
}

export function Field({ label, help, inline, children, hint, class: cls }) {
  return html`<div class=${cx('field', inline && 'inline', cls)}>
    ${label && html`<div class="label"><span>${label}</span><${Help} text=${help} /></div>`}
    ${children}${hint && html`<div class="hint">${hint}</div>`}</div>`;
}

/** Text input that reports on Enter and blur (`onChange`), or on every key with `live`. */
export function TextField({ value, onChange, live, multiline, class: cls, ...rest }) {
  const [draft, setDraft] = useState(null);
  const commit = () => { if (draft !== null && draft !== value) onChange(draft); setDraft(null); };
  const props = {
    class: cx('input', cls), value: draft ?? value ?? '', spellcheck: false, ...rest,
    onInput: (event) => { setDraft(event.target.value); if (live) onChange(event.target.value); },
    onBlur: commit,
    onKeyDown: (event) => {
      if (event.key === 'Enter' && !multiline) event.target.blur();
      if (event.key === 'Escape') { setDraft(null); event.target.blur(); event.stopPropagation(); }
    },
  };
  return multiline ? html`<textarea ...${props}></textarea>` : html`<input type="text" ...${props} />`;
}

/** Number input: Enter, blur and the arrow keys (Shift: x10, Alt: /10) call `onChange` with a number.
 *  `nullable`: an empty field gives null. */
export function NumberField({ value, onChange, min = -Infinity, max = Infinity, step, integer, nullable, class: cls, ...rest }) {
  const [draft, setDraft] = useState(null);
  const parse = (text) => {
    if (text.trim() === '') return nullable ? null : undefined;
    const number = Number(text.replace(',', '.'));
    if (!Number.isFinite(number) || number < min || number > max || (integer && !Number.isInteger(number))) return undefined;
    return number;
  };
  const invalid = draft !== null && parse(draft) === undefined;
  const commit = () => {
    if (draft !== null) { const number = parse(draft); if (number !== undefined && number !== value) onChange(number); }
    setDraft(null);
  };
  const nudge = (direction, event) => {
    const now = (draft !== null ? parse(draft) : value) ?? 0;
    const base = step || (integer ? 1 : 10 ** Math.floor(Math.log10(Math.abs(now) || 0.1) - 0.5));
    const size = integer ? Math.max(1, base * (event.shiftKey ? 10 : 1)) : base * (event.shiftKey ? 10 : event.altKey ? 0.1 : 1);
    const next = Math.min(max, Math.max(min, Number((now + direction * size).toPrecision(12))));
    setDraft(null); if (next !== value) onChange(next);
  };
  return html`<input type="text" inputmode="decimal" class=${cx('input number', cls)} aria-invalid=${invalid}
    value=${draft ?? formatNumber(value, 6)} ...${rest}
    onInput=${(event) => setDraft(event.target.value)} onBlur=${commit}
    onFocus=${(event) => event.target.select()}
    onKeyDown=${(event) => {
      if (event.key === 'Enter') commit();
      else if (event.key === 'Escape') { setDraft(null); event.target.blur(); event.stopPropagation(); }
      else if (event.key === 'ArrowUp') { event.preventDefault(); nudge(1, event); }
      else if (event.key === 'ArrowDown') { event.preventDefault(); nudge(-1, event); }
    }} />`;
}

/** Slider with a number field. `onInput(value)` while dragging, `onChange(value)` at the end (both get
 *  called; give one). A number typed beyond the range is accepted within `hardMin`..`hardMax`.
 *  `onReset`: a double click on the label, announced by `resetTip`; `name`: for screen readers, if the label is not a string. */
export function Slider({ label, help, value, min = 0, max = 1, step, log, integer, onInput, onChange, hardMin = -Infinity, hardMax = Infinity, hideNumber, disabled, onReset, resetTip, name }) {
  const id = useId();
  const held = useRef(null);   // a value beyond the ends widens the scale; it stays as wide while the knob is dragged back
  const { low, high } = held.current ?? { low: Math.min(min, value ?? min), high: Math.max(max, value ?? max) };
  const to = (v) => (log ? Math.log10(Math.max(v, 1e-12)) : v), from = (v) => (log ? 10 ** v : v);
  const fine = integer ? 1 : log ? 0.01 : step || niceStep((high - low) / 200);
  const read = (event) => {
    const v = from(Number(event.target.value));
    return integer ? Math.round(v) : Number(v.toPrecision(log ? 3 : 10));
  };
  const fill = high > low ? (100 * (to(value ?? low) - to(low || (log ? 1e-6 : 0)))) / (to(high) - to(low || (log ? 1e-6 : 0))) : 0;
  return html`<div class="slider-field">
    <label class="label" for=${id}><span onDblClick=${onReset} data-tip=${onReset && resetTip}>${label}</span><${Help} text=${help} /></label>
    <input id=${id} type="range" min=${to(low || (log ? 1e-6 : 0))} max=${to(high)} step=${fine} value=${to(value ?? low)} disabled=${disabled}
      style=${{ '--fill': `${Math.max(0, Math.min(100, fill))}%` }}
      onPointerDown=${() => { held.current = { low, high }; }} onPointerUp=${() => { held.current = null; }} onPointerCancel=${() => { held.current = null; }}
      onInput=${(event) => onInput?.(read(event))} onChange=${(event) => onChange?.(read(event))} />
    ${!hideNumber && html`<${NumberField} value=${value} min=${hardMin} max=${hardMax} integer=${integer} disabled=${disabled}
      aria-label=${name ?? (typeof label === 'string' ? label : undefined)}
      onChange=${(v) => { onInput?.(v); onChange?.(v); }} />`}
  </div>`;
}

export function niceStep(size) {
  const power = 10 ** Math.floor(Math.log10(size || 0.01));
  return Number(([1, 2, 5, 10].find((factor) => factor * power >= size) * power).toPrecision(1));
}

/** `options`: strings or `{value, label, disabled}`; values keep their type. */
export function Select({ value, options, onChange, class: cls, ...rest }) {
  const list = options.map((option) => (option !== null && typeof option === 'object' ? option : { value: option, label: String(option) }));
  const index = list.findIndex((option) => option.value === value);
  return html`<select class=${cx('input', cls)} value=${String(index)} ...${rest}
    onChange=${(event) => onChange(list[Number(event.target.value)].value)}>
    ${index < 0 && html`<option value="-1" disabled>${value === undefined || value === null ? 'Choose…' : String(value)}</option>`}
    ${list.map((option, i) => html`<option value=${String(i)} disabled=${option.disabled} selected=${i === index}>${option.label}</option>`)}</select>`;
}

export function Segmented({ value, options, onChange, label }) {
  return html`<div class="segmented" role="group" aria-label=${label}>${options.map((option) => html`
    <button type="button" aria-pressed=${option.value === value} disabled=${option.disabled} data-tip=${option.tip} aria-label=${option.label ? undefined : option.tip}
      onClick=${() => onChange(option.value)}>${option.icon && html`<${Icon} name=${option.icon} size=${14} />`}${option.label}</button>`)}</div>`;
}

export function Switch({ checked, onChange, label, disabled, help }) {
  return html`<label class="switch"><input type="checkbox" role="switch" checked=${checked} disabled=${disabled}
    onChange=${(event) => onChange(event.target.checked)} />${label && html`<span>${label}</span>`}<${Help} text=${help} /></label>`;
}

/** Collapsible part of a panel; remembers whether it was open under `id`. */
export function Section({ id, title, summary, open = true, actions, children }) {
  const key = id && `studio.section.${id}`;
  const [shown, setShown] = useState(() => (key && localStorage.getItem(key) !== null ? localStorage.getItem(key) === '1' : open));
  useEffect(() => { if (open && !(key && localStorage.getItem(key) !== null)) setShown(true); }, [open]);   // a model with fields after one without
  const toggle = () => { if (key) localStorage.setItem(key, shown ? '0' : '1'); setShown(!shown); };
  return html`<section class="section"><button type="button" class="section-head" aria-expanded=${shown} onClick=${toggle}>
    <${Icon} name="chevron-right" size=${14} class="chevron" /><span>${title}</span>${!shown && summary && html`<span class="summary">${summary}</span>`}</button>
    ${shown && html`<div class="section-body">${children}</div>`}</section>`;
}

export function Note({ level = 'info', children }) {
  const icon = { info: 'info', warning: 'triangle-alert', error: 'circle-x' }[level];
  return html`<div class=${cx('note', level)} role=${level === 'error' ? 'alert' : undefined}><${Icon} name=${icon} size=${14} /><div class="grow">${children}</div></div>`;
}

/** Modal dialog; closes on Escape and on a click beside it. */
export function Dialog({ title, onClose, children, footer, width = 520, class: cls }) {
  const ref = useRef(null);
  useEffect(() => {
    const before = document.activeElement;
    (ref.current.querySelector('[autofocus]') || ref.current).focus();
    const onKey = (event) => {
      if (event.key === 'Escape' && !event.defaultPrevented) { event.stopPropagation(); onClose(); }
      if (event.key === 'Tab') trapFocus(event, ref.current);
    };
    document.addEventListener('keydown', onKey);
    return () => { document.removeEventListener('keydown', onKey); before?.focus?.(); };
  }, []);
  return createPortal(html`<div class="backdrop" onMouseDown=${(event) => { if (event.target === event.currentTarget) onClose(); }}>
    <div class=${cx('dialog', cls)} role="dialog" aria-modal="true" aria-label=${title} tabindex="-1" ref=${ref} style=${{ '--width': `${width}px` }}>
      <header><h2>${title}</h2><${Button} kind="ghost" icon="x" tip="Close" onClick=${onClose} /></header>
      <div class="dialog-body scroll">${children}</div>${footer && html`<footer>${footer}</footer>`}</div></div>`, document.body);
}

function trapFocus(event, root) {
  const items = [...root.querySelectorAll('button, input, select, textarea, a[href], [tabindex="0"]')].filter((item) => !item.disabled && item.offsetParent);
  if (!items.length) return;
  const first = items[0], last = items[items.length - 1];
  if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last.focus(); }
  else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first.focus(); }
}

/** A panel next to its button. `children` may be a function that gets `close`. */
export function Popover({ button, children, align = 'start', class: cls, onToggle }) {
  const [open, setOpen] = useState(false);
  const anchor = useRef(null), panel = useRef(null);
  const close = () => { setOpen(false); onToggle?.(false); };
  useLayoutEffect(() => {
    if (!open) return undefined;
    const place = () => {
      const a = anchor.current.getBoundingClientRect(), p = panel.current.getBoundingClientRect();
      const left = align === 'end' ? a.right - p.width : a.left;
      const below = a.bottom + 4 + p.height <= innerHeight || a.top < innerHeight / 2;
      panel.current.style.left = `${Math.max(8, Math.min(innerWidth - p.width - 8, left))}px`;
      panel.current.style.top = `${below ? Math.min(a.bottom + 4, innerHeight - p.height - 8) : Math.max(8, a.top - p.height - 4)}px`;
    };
    place();
    const outside = (event) => { if (!panel.current?.contains(event.target) && !anchor.current?.contains(event.target) && !event.target.closest?.('.popover, .backdrop')) close(); };
    const onKey = (event) => { if (event.key === 'Escape') { event.preventDefault(); event.stopPropagation(); close(); anchor.current?.querySelector('button')?.focus(); } };
    document.addEventListener('mousedown', outside, true); document.addEventListener('keydown', onKey, true); addEventListener('resize', place);
    const grown = new ResizeObserver(place); grown.observe(panel.current);  // what it shows may change
    return () => { grown.disconnect(); document.removeEventListener('mousedown', outside, true); document.removeEventListener('keydown', onKey, true); removeEventListener('resize', place); };
  }, [open]);
  const toggle = () => { setOpen(!open); onToggle?.(!open); };
  return html`<span ref=${anchor} style="display:inline-flex">${button({ open, toggle })}</span>
    ${open && createPortal(html`<div class=${cx('popover', 'scroll', cls)} ref=${panel}>${typeof children === 'function' ? children(close) : children}</div>`, document.body)}`;
}

/** Menu of actions: `items` of `{label, icon, hint, onClick, disabled, danger}` or `'-'`. */
export function Menu({ button, items, align }) {
  return html`<${Popover} button=${button} align=${align}>${(close) => html`<div role="menu">${items.filter(Boolean).map((item) => (item === '-'
    ? html`<div class="menu-sep"></div>`
    : html`<button type="button" role="menuitem" class=${cx('menu-item', item.danger && 'danger')} disabled=${item.disabled}
        onClick=${() => { close(); item.onClick(); }}>${item.icon && html`<${Icon} name=${item.icon} size=${15} />`}
        <span class="grow">${item.label}${item.description && html`<small>${item.description}</small>`}</span>${item.hint && html`<kbd>${item.hint}</kbd>`}</button>`))}</div>`}<//>`;
}

export function Empty({ icon, title, children }) {
  return html`<div class="empty">${icon && html`<${Icon} name=${icon} size=${26} stroke=${1.4} />`}<strong>${title}</strong>${children}</div>`;
}

// ------------------------------------------------------------------ toasts

const toasts = signal([]);
let toastId = 0;

/** `toast('Saved', {level: 'info' | 'warning' | 'error', action: {label, onClick}, duration})` */
export function toast(message, { level = 'info', action, duration = level === 'error' ? 9000 : 4000 } = {}) {
  const id = (toastId += 1);
  toasts.value = [...toasts.value.filter((item) => item.message !== message).slice(-3), { id, message, level, action }];
  setTimeout(() => dismiss(id), duration);
}
const dismiss = (id) => { toasts.value = toasts.value.filter((item) => item.id !== id); };

export function Toasts() {
  return html`<div class="toasts" role="status" aria-live="polite">${toasts.value.map((item) => html`
    <div class=${cx('toast', item.level)} key=${item.id}><${Icon} name=${{ info: 'circle-check', warning: 'triangle-alert', error: 'circle-x' }[item.level]} size=${16} />
      <span class="grow">${item.message}</span>
      ${item.action && html`<button type="button" onClick=${() => { dismiss(item.id); item.action.onClick(); }}>${item.action.label}</button>`}
      <button type="button" class="close" aria-label="Dismiss" onClick=${() => dismiss(item.id)}><${Icon} name="x" size=${14} /></button></div>`)}</div>`;
}

// ---------------------------------------------------------------- dialogs

const asked = signal(null);
/** `if (await confirm({title, text, action: 'Delete', danger: true}))` */
export function confirm({ title, text, action = 'OK', danger }) {
  return new Promise((resolve) => { asked.value = { title, text, action, danger, resolve }; });
}
export function Confirm() {
  const ask = asked.value;
  if (!ask) return null;
  const close = (answer) => { asked.value = null; ask.resolve(answer); };
  return html`<${Dialog} title=${ask.title} width=${420} onClose=${() => close(false)} footer=${html`
    <${Button} onClick=${() => close(false)}>Cancel<//><${Button} kind="primary" autofocus onClick=${() => close(true)}>${ask.action}<//>`}><p>${ask.text}</p><//>`;
}

// ---------------------------------------------------------------- tooltips

/** One tooltip for every element with `data-tip`; mount once. */
export function Tooltips() {
  const [tip, setTip] = useState(null);
  const ref = useRef(null);
  useEffect(() => {
    let timer = 0, current = null, tapped = 0;
    const show = (event) => {
      const target = event.target.closest?.('[data-tip]');
      if (target === current || performance.now() - tapped < 600) return;   // browsers let the pointer jump away after a tap
      clearTimeout(timer); current = target; setTip(null);
      if (target?.dataset.tip) timer = setTimeout(() => { if (target.isConnected) setTip({ text: target.dataset.tip, box: target.getBoundingClientRect() }); }, event.type === 'focusin' ? 0 : 350);
    };
    const hide = () => { clearTimeout(timer); current = null; setTip(null); };
    // a finger has no way to hover: a tap on what only explains shows it
    const tap = (event) => { const target = event.target.closest?.('.help, .tap-tip'); if (target?.dataset.tip) { clearTimeout(timer); current = target; tapped = performance.now(); setTip({ text: target.dataset.tip, box: target.getBoundingClientRect() }); } };
    const focus = (event) => { if (event.target.matches?.(':focus-visible')) show(event); };
    document.addEventListener('mouseover', show); document.addEventListener('focusin', focus);
    document.addEventListener('click', tap); document.addEventListener('focusout', hide); document.addEventListener('mousedown', hide, true); document.addEventListener('scroll', hide, true);
    return () => { document.removeEventListener('click', tap); document.removeEventListener('mouseover', show); document.removeEventListener('focusin', focus); document.removeEventListener('focusout', hide); document.removeEventListener('mousedown', hide, true); document.removeEventListener('scroll', hide, true); };
  }, []);
  useLayoutEffect(() => {
    if (!tip || !ref.current) return;
    const box = ref.current.getBoundingClientRect();
    const above = tip.box.bottom + box.height + 10 > innerHeight;
    ref.current.style.left = `${Math.max(6, Math.min(innerWidth - box.width - 6, tip.box.left + tip.box.width / 2 - box.width / 2))}px`;
    ref.current.style.top = `${above ? tip.box.top - box.height - 6 : tip.box.bottom + 6}px`;
  }, [tip]);
  return tip ? createPortal(html`<div class="tip" role="tooltip" ref=${ref}>${tip.text}</div>`, document.body) : null;
}
