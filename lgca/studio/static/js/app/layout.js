// The window: top bar, left panel, stage, right panel. One CSS grid; the stage keeps its place in the tree
// when the block builder opens, so that the running view is moved and never built again.
import { html, signal, useEffect, useRef } from '../lib.js';
import { ui, setUi } from '../store.js';
import { Button } from '../ui.js';
import { lazy } from './lazy.js';
import { themeOf } from './themes.js';
import { TopBar } from './topbar.js';
import { Transport } from './transport.js';
import { Lost } from './connection_state.js';
import { ModelNotes } from './notes.js';
import { LessonPanel } from '../lessons/panel.js';
import { atHome } from '../lessons/state.js';

const StageView = lazy(() => import('../view/view.js'), 'StageView');
const HistoryBar = lazy(() => import('../view/tools/history.js'), 'HistoryBar', { optional: true });
const RulesPanel = lazy(() => import('../rules/rules.js'), 'RulesPanel');
const SetupPanel = lazy(() => import('../setup/setup.js'), 'SetupPanel');
const PlotsPanel = lazy(() => import('../plots/plots.js'), 'PlotsPanel');
const Builder = lazy(() => import('../blocks/builder.js'), 'Builder');

// ------------------------------------------------------------ widths of the panels

const LIMITS = { left: [300, 560], right: [260, 560], stage: [28, 62] };   // px, px, % of the window
/** The usual widths follow the window: in a small one the panels give way to the lattice. */
const usual = () => ({ left: Math.round(Math.max(300, Math.min(360, innerWidth * 0.25))), right: Math.round(Math.max(272, Math.min(340, innerWidth * 0.22))), stage: 38 });
const saved = (() => { try { return JSON.parse(localStorage.getItem('studio.widths')) || {}; } catch { return {}; } })();
export const widths = signal({ ...usual(), ...saved });   // `saved` holds only what the user has set
addEventListener('resize', () => { widths.value = { ...usual(), ...saved }; });
function setWidth(name, value) {
  const [low, high] = LIMITS[name];
  // the stage keeps at least 340 px next to both panels
  const room = name === 'stage' ? high : innerWidth - 340 - (name === 'left' ? (ui.value.right ? widths.value.right : 0) : widths.value.left);
  saved[name] = Math.round(Math.max(low, Math.min(high, Math.max(low, room), value)) * 10) / 10;
  widths.value = { ...usual(), ...saved };
  localStorage.setItem('studio.widths', JSON.stringify(saved));
}

/** The line between two panels: drag it, or use the arrow keys; double click for the usual width. */
function Divider({ name, side, label }) {
  const value = widths.value[name], percent = name === 'stage';
  const toValue = (x) => (name === 'left' ? x : percent ? (100 * (innerWidth - x)) / innerWidth : innerWidth - x);
  const down = (event) => {
    if (event.button) return;
    event.preventDefault();
    const target = event.currentTarget; target.setPointerCapture(event.pointerId); target.classList.add('dragging');
    const move = (moved) => setWidth(name, toValue(moved.clientX));
    const up = () => { target.classList.remove('dragging'); target.removeEventListener('pointermove', move); target.removeEventListener('pointerup', up); target.removeEventListener('pointercancel', up); };
    target.addEventListener('pointermove', move); target.addEventListener('pointerup', up); target.addEventListener('pointercancel', up);
  };
  const key = (event) => {
    const direction = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
    if (!direction) return;
    event.preventDefault();
    setWidth(name, value + direction * (name === 'left' ? 1 : -1) * (percent ? 1 : 16));
  };
  return html`<div class=${`divider ${side}`} role="separator" aria-orientation="vertical" tabindex="0" aria-label=${label}
    aria-valuenow=${Math.round(value)} aria-valuemin=${LIMITS[name][0]} aria-valuemax=${LIMITS[name][1]}
    onPointerDown=${down} onKeyDown=${key} onDblClick=${() => setWidth(name, usual()[name])}></div>`;
}

// ------------------------------------------------------------------- panels

function LeftPanel({ hidden }) {
  const { tab, drawer } = ui.value;
  const tabs = [['rules', 'Rules', 'What the cells do in every time step'], ['setup', 'Setup', 'Lattice, cells at the start, fields']];
  const seen = useRef({}); seen.current[tab] = true;   // a tab is built when it is first opened, and then kept
  const move = (event) => {
    if (!['ArrowLeft', 'ArrowRight'].includes(event.key)) return;
    const next = tab === 'rules' ? 'setup' : 'rules';
    setUi({ tab: next }); event.currentTarget.querySelector(`#tab-${next}`)?.focus();
  };
  return html`<aside class=${`side left ${drawer === 'left' ? 'open' : ''}`} hidden=${hidden} aria-label="Model">
    <div class="side-tabs" role="tablist" onKeyDown=${move}>${tabs.map(([name, label, tip]) => html`
      <button type="button" role="tab" id=${`tab-${name}`} aria-selected=${tab === name} aria-controls=${`panel-${name}`} tabindex=${tab === name ? 0 : -1}
        data-tip=${tip} onClick=${() => setUi({ tab: name })}>${label}</button>`)}
      <${Button} class="drawer-close" kind="ghost" icon="x" tip="Close" onClick=${() => setUi({ drawer: null })} /></div>
    ${tabs.map(([name]) => html`<div key=${name} class="side-body scroll" role="tabpanel" id=${`panel-${name}`} aria-labelledby=${`tab-${name}`} hidden=${tab !== name}>
      ${seen.current[name] && html`<${name === 'rules' ? RulesPanel : SetupPanel} />`}</div>`)}
  </aside>`;
}

function RightPanel({ hidden }) {
  return html`<aside class=${`side right ${ui.value.drawer === 'right' ? 'open' : ''}`} hidden=${hidden} aria-label="Measurements">
    <${Button} class="drawer-close" kind="ghost" icon="x" tip="Close" onClick=${() => setUi({ drawer: null })} />
    <${LessonPanel} at="right" />
    <div class="side-body scroll">${!atHome.value && html`<${ModelNotes} />`}<${PlotsPanel} /></div></aside>`;
}

function BuilderArea() {
  return html`<section class="builder-area" aria-label="Block builder"><${Builder} /></section>`;
}

/** The stage never leaves the tree; the class of the window decides where it is shown. */
export function Window() {
  const { screen, right, drawer } = ui.value, building = screen === 'builder', size = widths.value, theme = themeOf(ui.value.theme);
  const root = useRef(null);
  useEffect(() => {   // drawers close with Escape and are gone when the window is wide again
    const onKey = (event) => { if (event.key === 'Escape' && ui.value.drawer && !document.querySelector('.backdrop, .popover')) setUi({ drawer: null }); };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, []);
  return html`<div class=${`window ${building ? 'building' : ''} ${right ? '' : 'no-right'}`} ref=${root}
    style=${{ '--left': `${size.left}px`, '--right': `${size.right}px`, '--stage-share': `${size.stage}%` }}>
    <${TopBar} key="top" />
    <${LeftPanel} key="left" hidden=${building} />
    ${building && html`<${BuilderArea} key="builder" />`}
    <main class="centre" key="stage" data-theme=${theme.centre ?? theme.name}>
      <${LessonPanel} at="stage" />
      <div class="stage-box"><${StageView} /><${Lost} /></div>
      <div class="deck"><div class="deck-row"><${HistoryBar} /><${Transport} /></div></div>
    </main>
    <${RightPanel} key="right" hidden=${building || (!right && drawer !== 'right')} />
    ${!building && html`<${Divider} key="d-left" name="left" side="at-left" label="Width of the left panel" />`}
    ${!building && right && html`<${Divider} key="d-right" name="right" side="at-right" label="Width of the measurements" />`}
    ${building && html`<${Divider} key="d-stage" name="stage" side="at-stage" label="Width of the view" />`}
    ${drawer && html`<div class="drawer-shade" key="shade" onClick=${() => setUi({ drawer: null })}></div>`}
  </div>`;
}
