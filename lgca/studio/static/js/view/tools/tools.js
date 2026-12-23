// The tools on the lattice (docs/development/studio.md, "The stage"): `ToolBar` stands at the left edge of the
// stage, `ToolPanels` holds what a tool shows - the settings of the brush, the node inspector, the film strip
// of one step, and the dialogs for pictures and videos.
import { html, effect, useEffect, useRef } from '../../lib.js';
import { info } from '../../store.js';
import { Button } from '../../ui.js';
import { stage } from '../stage.js';
import { active, anatomy, brush, inspected, pick, setBrush } from './state.js';
import { brushTool } from './brush.js';
import { BrushPanel, BIGGEST } from './brushpanel.js';
import { Inspector, inspectTool } from './inspector.js';
import { Anatomy, onFilmKey, openAnatomy, closeAnatomy } from './anatomy.js';
import { FilmingChip, MakingChip, MediaDialogs, openPictureDialog, openVideoDialog } from './media.js';
import { RecordButton } from './recording.js';
import './sight.js';
import { onCursorKey, takeUp } from './cursor.js';
import { Compare } from './compare.js';
import { DrawingBar } from './drawing.js';

const TOOLS = [
  { name: 'pointer', key: 'V', icon: 'mouse-pointer-2', tip: 'Move and zoom: drag the lattice, turn the wheel' },
  { name: 'inspect', key: 'I', icon: 'scan-eye', tip: 'Look at a node: click one to see its channels and cells' },
  null,
  { name: 'cells', key: 'P', icon: 'spray-can', tip: 'Paint cells into the model, also while it runs' },
  { name: 'erase', key: 'E', icon: 'eraser', tip: 'Erase cells, for example to make a wound' },
  { name: 'field', key: 'F', icon: 'paintbrush', tip: 'Paint a field, for example more oxygen in one place' },
];
/** Keys of the tools, for the list of shortcuts: `[{keys, label}]`. */
export const TOOL_KEYS = [
  { keys: ['V'], label: 'Move and zoom' }, { keys: ['I'], label: 'Look at a node' }, { keys: ['P'], label: 'Paint cells' }, { keys: ['E'], label: 'Erase cells' },
  { keys: ['F'], label: 'Paint a field' }, { keys: ['S'], label: 'One step, slowly' }, { keys: ['[', ']'], label: 'Smaller, larger brush' }, { keys: ['Arrows', 'Enter'], label: 'Use the tool in hand without a mouse' }];

const noField = () => !info.value?.fields.length;
const choose = (name) => { if (name !== 'field' || !noField()) pick(name); };
const toggleAnatomy = () => (anatomy.value ? closeAnatomy() : openAnatomy());

effect(() => { stage.tool.value = active.value === 'pointer' ? null : active.value === 'inspect' ? inspectTool : brushTool; });
// side by side they would hide a small lattice
effect(() => { if (['cells', 'erase', 'field'].includes(active.value) && stage.canvas?.clientWidth < 760) inspected.value = null; });
effect(() => { if (active.value === 'field' && info.value && noField()) active.value = 'pointer'; });

const TYPING = 'input:not([type=range]):not([type=checkbox]), textarea, select, [contenteditable=""], [contenteditable=true], .injectionDiv *, .blocklyWidgetDiv *, .popover *, .dialog *';
const onEarlyKey = (event) => { if (!event.target.matches?.(TYPING) && !document.querySelector('.backdrop')) onFilmKey(event); if (!event.defaultPrevented) onCursorKey(event); };
function onKey(event) {
  if (event.defaultPrevented || event.ctrlKey || event.metaKey || event.altKey || !info.value || event.target.matches?.(TYPING) || document.querySelector('.backdrop')) return;
  const tool = TOOLS.find((item) => item && item.key === event.key.toUpperCase() && !event.shiftKey);
  if (tool) { choose(tool.name); takeUp(); }
  else if (event.key === 's') toggleAnatomy();
  else if (event.key === '[' || event.key === ']') setBrush({ radius: Math.max(0, Math.min(BIGGEST, brush.value.radius + (event.key === ']' ? 0.5 : -0.5))) });
  else if (event.key === 'Escape' && !document.querySelector('.popover')) {
    if (anatomy.value) closeAnatomy(); else if (active.value !== 'pointer') active.value = 'pointer'; else if (inspected.value !== null) inspected.value = null; else return;
  } else return;
  event.preventDefault();
}

/** Up and down go from button to button, as in every tool bar. */
function walk(event) {
  const step = { ArrowDown: 1, ArrowUp: -1 }[event.key]; if (!step) return;
  const buttons = [...event.currentTarget.querySelectorAll('button:not(:disabled)')], at = buttons.indexOf(document.activeElement);
  event.preventDefault(); event.stopPropagation(); buttons[(at + step + buttons.length) % buttons.length]?.focus();
}

export function ToolBar() {
  const root = useRef(null), now = active.value, ready = !!info.value;
  useEffect(() => {
    document.addEventListener('keydown', onKey); document.addEventListener('keydown', onEarlyKey, true);
    return () => { document.removeEventListener('keydown', onKey); document.removeEventListener('keydown', onEarlyKey, true); };
  }, []);
  return html`<div class=${`tool-bar over ${now === 'pointer' ? '' : 'holding'}`} role="toolbar" aria-orientation="vertical" aria-label="Tools on the lattice" ref=${root} onKeyDown=${walk} data-tour="tools">
    ${TOOLS.map((tool) => (tool === null ? html`<hr />` : html`<${Button} key=${tool.name} kind="ghost" icon=${tool.icon} iconSize=${17} active=${now === tool.name} disabled=${!ready || (tool.name === 'field' && noField())}
      tip=${tool.name === 'field' && ready && noField() ? 'Paint a field: this model has none. Add one under Setup.' : `${tool.tip} (${tool.key})`} onClick=${() => choose(tool.name)} />`))}
    <hr />
    <${Button} kind="ghost" icon="footprints" iconSize=${17} active=${!!anatomy.value} disabled=${!ready} tip="One step, slowly: see what every rule does, one after the other (S)" onClick=${toggleAnatomy} />
    <hr />
    <${Button} kind="ghost" icon="camera" iconSize=${17} disabled=${!ready} tip="Picture of the lattice, to save or copy" onClick=${openPictureDialog} />
    <${Button} kind="ghost" icon="video" iconSize=${17} disabled=${!ready} tip="Video or animated GIF of the run" onClick=${openVideoDialog} />
    <${RecordButton} />
  </div>`;
}

export function ToolPanels() {
  return html`<div class="tool-panels"><${BrushPanel} /><${DrawingBar} /><${InspectHint} /><${Inspector} /><${Compare} /><${Anatomy} /><div class="chips"><${FilmingChip} /><${MakingChip} /></div></div><${MediaDialogs} />`;
}

/** What to do with the tool in hand, until a node is chosen. */
function InspectHint() {
  return active.value === 'inspect' && inspected.value === null ? html`<div class="tool-hint over" role="status">Click a node to look at it, or walk with the arrow keys</div>` : null;
}
