// Keyboard shortcuts of the window, and the sheet that lists them.
import { html, useState, useEffect } from '../lib.js';
import { ui, setUi, undo, redo, setView, view, info, status, fieldNames, traitNames, doc, rules } from '../store.js';
import { togglePlay, step, reset } from '../connection.js';
import { Dialog } from '../ui.js';
import { chooseFile, saveProject, newSeed, setDialog, toggleTheme } from './actions.js';
import { changeSpeed } from './transport.js';

const MAC = /Mac|iPhone|iPad/.test(navigator.platform);
/** How the main modifier key is written: "Ctrl+" or "⌘". */
export const MOD = MAC ? '⌘' : 'Ctrl+';

const runs = () => status.value.connected && !!info.value;
/** Back to the model, or into the builder with the rule that was edited last. */
export function toggleBuilder() {
  if (ui.value.screen === 'builder') { setUi({ screen: 'model' }); return; }
  const own = rules.value.filter((rule) => rule.name?.startsWith('blocks.')), last = own.find((rule) => rule._id === ui.value.builder);
  if (own.length) setUi({ screen: 'builder', builder: (last || own.at(-1))._id }); else newInteraction();
}
/** A new rule from blocks, opened in the builder. */
export const newInteraction = () => import('../rules/actions.js').then((module) => module.addOwnRule());

/** Choose what the view shows; a mode that this model has nothing for is passed over. */
function showMode(mode) {
  setUi({ network: false });
  const fields = [...fieldNames.value.scalar, ...fieldNames.value.vector], traits = traitNames.value, now = view.value;
  if (mode === 'species' && doc.value.model.state.n_species < 2) return;
  if (mode === 'field') { if (fields.length) setView({ mode, field: fields.includes(now.field) ? now.field : fields[0] }); return; }
  if (mode === 'trait') { if (traits.length) setView({ mode, trait: traits.includes(now.trait) ? now.trait : traits[0] }); return; }
  setView({ mode });
}

const MODES = [['cells', 'Cells'], ['density', 'Density'], ['flux', 'Flux'], ['species', 'Mixture'], ['field', 'Field'], ['trait', 'Trait']];
/** `keys` as shown; `when(event)` decides; `mod` shortcuts also work while a field has the focus. */
export const SHORTCUTS = [
  { group: 'Run', items: [
    { keys: ['Space'], label: 'Play or pause', when: (e) => e.code === 'Space', run: () => runs() && togglePlay() },
    { keys: ['→', '.'], label: 'One step', when: (e) => e.key === 'ArrowRight' || e.key === '.', run: () => runs() && step(1), repeat: true },
    { keys: ['R'], label: 'Start again, same seed', when: (e) => e.key === 'r', run: () => runs() && reset() },
    { keys: ['Shift', 'R'], label: 'Start again, new seed', when: (e) => e.key === 'R', run: () => runs() && newSeed() },
    { keys: ['−', '+'], label: 'Slower, faster', when: (e) => ['-', '+'].includes(e.key), run: (e) => changeSpeed(e.key === '+' ? 1 : -1), repeat: true }] },
  { group: 'View', items: [
    ...MODES.map(([mode, label], index) => ({ keys: [String(index + 1)], label, when: (e) => e.key === String(index + 1), run: () => showMode(mode) })),
    { keys: ['N'], label: 'Network of cell types and fields', when: (e) => e.key === 'n', run: () => runs() && setUi({ network: !ui.value.network }) },
    { keys: ['T'], label: 'Light or dark design', when: (e) => e.key === 't', run: toggleTheme }] },
  { group: 'Model', items: [
    { keys: ['B'], label: 'Block builder, and back', when: (e) => e.key === 'b', run: toggleBuilder },
    { keys: [MOD.replace('+', ''), 'Z'], label: 'Undo', mod: true, when: (e) => e.key.toLowerCase() === 'z' && !e.shiftKey, run: undo, native: true, repeat: true },
    { keys: [MOD.replace('+', ''), 'Shift', 'Z'], label: 'Redo', mod: true, when: (e) => (e.key.toLowerCase() === 'z' && e.shiftKey) || e.key.toLowerCase() === 'y', run: redo, native: true, repeat: true },
    { keys: [MOD.replace('+', ''), 'S'], label: 'Save the project', mod: true, when: (e) => e.key.toLowerCase() === 's' && !e.shiftKey, run: saveProject },
    { keys: [MOD.replace('+', ''), 'O'], label: 'Open a file', mod: true, when: (e) => e.key.toLowerCase() === 'o' && !e.shiftKey, run: chooseFile },
    { keys: ['?'], label: 'This list', when: (e) => e.key === '?', run: () => setDialog('shortcuts') }] },
];
const ALL = SHORTCUTS.flatMap((group) => group.items);

const TYPING = 'input:not([type=range]):not([type=checkbox]):not([type=radio]), textarea, select, [contenteditable=""], [contenteditable=true]';
/** Whoever uses the mouse means "play" with Space, also when a button they clicked still has the focus (or got it
    back from a dialog). Whoever goes through the controls with Tab presses them with Space. */
let mouse = false, played = false;
document.addEventListener('pointerdown', () => { mouse = true; }, true);
document.addEventListener('keydown', (event) => { if (event.key === 'Tab') mouse = false; }, true);

function onKey(event) {
  if (event.defaultPrevented || event.altKey || !doc.value) return;
  const mod = MAC ? event.metaKey : event.ctrlKey;
  if (!mod && (event.ctrlKey || event.metaKey)) return;
  const item = ALL.find((one) => !!one.mod === mod && one.when(event));
  if (!item) return;
  if (document.querySelector('.backdrop')) { if (mod && !item.native) event.preventDefault(); return; }   // a dialog is open
  const target = event.target, element = target?.closest ? target : document.body;
  const typing = element.matches(TYPING), blocks = !!element.closest('.injectionDiv, .blocklyWidgetDiv, .blocklyDropDownDiv');
  if (item.mod) { if (item.native && (typing || blocks)) return; }                         // the field has its own undo
  else {
    if (typing || blocks || element.closest('.popover')) return;
    if (element.matches('input[type=range], [role=separator], [role=tab], [role=slider]') && event.key.startsWith('Arrow')) return;
    if (event.code === 'Space' && element.matches('button, a, summary, input[type=checkbox], input[type=radio], [role=button], [role=tab]') && !mouse) return;
  }
  event.preventDefault();
  if (event.code === 'Space') played = true;
  if (!event.repeat || item.repeat) item.run(event);
}
/** Start listening; returns a function that ends it. */
export function listenForShortcuts() {
  // the keyup would press the button that has the focus after Space has played (Firefox)
  const up = (event) => { if (event.code === 'Space' && played) { played = false; event.preventDefault(); } };
  document.addEventListener('keydown', onKey); document.addEventListener('keyup', up);
  return () => { document.removeEventListener('keydown', onKey); document.removeEventListener('keyup', up); };
}

export function ShortcutsDialog() {
  const [tools, setTools] = useState([]);   // asked for here, so that the window also works without the tools
  useEffect(() => { import('../view/tools/tools.js').then(({ TOOL_KEYS }) => setTools([{ group: 'Tools of the view', items: TOOL_KEYS }]), () => {}); }, []);
  return html`<${Dialog} title="Keyboard shortcuts" width=${720} onClose=${() => setDialog(null)}>
    <div class="shortcut-groups">${[...SHORTCUTS, ...tools].map(({ group, items }) => html`<section><h3>${group}</h3><dl>
      ${items.map((item) => html`<div><dt>${item.label}</dt><dd>${item.keys.map((key) => html`<kbd>${key}</kbd>`)}</dd></div>`)}</dl></section>`)}</div>
    <p class="hint">In the view: turn the wheel to zoom, drag to move. In number fields the arrow keys change the value, with Shift ten times as fast.</p><//>`;
}
