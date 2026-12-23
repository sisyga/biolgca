// "Values": the number that every value block gives right now at one node of the running model, written on
// the block. The server computes them (lgca/studio/values.py); the numbers follow the run a few times a
// second. The labels are drawn into the SVG of the blocks, so that no component renders again.
import { html, effect, signal, useEffect, useState } from '../lib.js';
import { info } from '../store.js';
import { send } from '../connection.js';
import { Button, formatNumber } from '../ui.js';
import { Icon } from '../icons.js';
import { stage } from '../view/stage.js';
import { active, inspected } from '../view/tools/state.js';
import { mark } from '../view/tools/marks.js';
import { nodeName } from '../view/tools/geometry.js';
import { report } from './editor.js';
import { rule } from './choices.js';

const EVERY = 300;                    // ms between two questions
const SVG = 'http://www.w3.org/2000/svg';
/** `{node, step}` of the numbers on the blocks, or null. */
const shown = signal(null);

const WHY = { cells: 'one per cell', random: 'random' };
const round = (number, digits) => formatNumber(Math.abs(number) < 1e-9 ? 0 : number, digits);     // 1e-17 is a rounding error
const textOf = ({ value, why }) => (value === true ? 'yes' : value === false ? 'no' : Array.isArray(value) ? `length ${round(value[0], 2)}` : value === null ? WHY[why] ?? null : round(value, 3));

/** Writes `text` on the upper right corner of a block; null takes it away. */
function label(block, text) {
  const root = block.getSvgRoot();
  let tag = root.querySelector(':scope > .studio-value');
  if (!text) { tag?.remove(); return; }
  if (!tag) {
    tag = document.createElementNS(SVG, 'g'); tag.classList.add('studio-value');
    tag.append(document.createElementNS(SVG, 'rect'), document.createElementNS(SVG, 'text'));
  }
  if (root.lastElementChild !== tag) root.append(tag);          // above what is inside the block
  const words = tag.lastElementChild;
  if (words.textContent !== text) { words.textContent = text; tag.width = words.getComputedTextLength() + 12; }
  const [box] = [tag.firstElementChild], { width = 24 } = tag;
  for (const [name, value] of Object.entries({ width, height: 16, rx: 8 })) box.setAttribute(name, value);
  words.setAttribute('x', width / 2); words.setAttribute('y', 11.5);
  // values inside one another often end at the same place: their labels take turns above, below and on the left
  let turn = 0;
  for (let own = block, around = own.getSurroundParent(); own.outputConnection && around?.outputConnection; own = around, around = own.getSurroundParent()) {
    if (around.getRelativeToSurfaceXY().x + around.width - own.getRelativeToSurfaceXY().x - own.width > 40) break;
    turn += 1;
  }
  tag.setAttribute('transform', `translate(${turn % 4 < 2 ? block.width - width - 6 : 6}, ${turn % 2 ? block.height - 7 : -9})`);
}

export function Live({ editor, onClose }) {
  const [node, setNode] = useState(() => inspected.value), [problem, setProblem] = useState(false);
  useEffect(() => inspected.subscribe((next) => { if (next !== null) setNode(next); }), []);
  useEffect(() => {
    const { board } = editor;
    let busy = false, timer = 0, last = 0, gone = false, own = node;
    const clear = () => { for (const block of board.workspace.getAllBlocks(false)) label(block, null); };
    const ask = async () => {
      timer = 0;
      if (busy || gone) return;
      busy = true; last = performance.now();
      const { program } = editor;
      try {
        const answer = await send('values', { program, values: rule.value?.values ?? {}, node: own });
        if (gone || editor.disposed || program !== editor.program) return;      // the blocks have changed meanwhile
        own = answer.node; shown.value = { node: answer.node, step: answer.step }; setProblem(false);
        mark('values', [answer.node], '#ffffff', 2.5);
        const texts = new Map();
        for (const entry of answer.values) { const block = board.blockFor(entry.path); if (block && !['lgca_parameter', 'studio_number', 'studio_boolean'].includes(block.type) && !texts.has(block)) texts.set(block, textOf(entry)); }
        for (const block of board.workspace.getAllBlocks(false)) label(block, texts.get(block) ?? null);
      } catch { if (!gone) setProblem(true); } finally { busy = false; }
    };
    const soon = () => { if (!timer) timer = setTimeout(ask, Math.max(0, EVERY - (performance.now() - last))); };
    const ends = [stage.shown.subscribe(soon), report.subscribe(soon), effect(() => { void info.value; soon(); })];
    soon();
    return () => { gone = true; clearTimeout(timer); ends.forEach((end) => end()); mark('values', null); shown.value = null; if (!editor.disposed) clear(); };
  }, [editor, node]);
  const now = shown.value, choosing = active.value === 'inspect';
  return html`<div class="blk-live" role="status"><${Icon} name="crosshair" size=${14} /><span>${problem ? 'The values cannot be read now.' : now && info.value ? html`Values at the node <b class="num">${nodeName(now.node, info.value.dims)}</b>, before the rule acts` : 'Reading the values…'}</span>
    <${Button} size="small" active=${choosing} onClick=${() => { active.value = choosing ? 'pointer' : 'inspect'; }}>${choosing ? 'Click a node in the view' : 'Choose a node'}<//>
    <${Button} size="small" kind="ghost" icon="x" tip="Hide the values" onClick=${onClose} /></div>`;
}
