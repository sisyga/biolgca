// "Show me where": a light around the control that comes next. It follows the student: when the first place
// opens a dialog or a list, the light moves on to the thing in it. Nothing is blocked.
import { html, useEffect, useRef } from '../lib.js';
import { catalogue, setUi, ui } from '../store.js';
import { PREFIX } from '../blocks/program.js';
import { isNarrow, showSide } from '../app/actions.js';
import { openOwnRule } from './apply.js';
import { holds } from './checks.js';
import { closeBlocks, place, pointing, step } from './state.js';

const visible = (element) => element.getClientRects().length > 0;
/** The first place of the list that is on the screen: `"selector"` or `{selector, text}`. While a dialog is open, only what is in it counts. */
function find(places) {
  const dialog = [...document.querySelectorAll('.dialog')].at(-1);
  for (const one of [].concat(places)) {
    const { selector, text } = typeof one === 'string' ? { selector: one } : one, pattern = text && new RegExp(text, 'i');
    const element = [...document.querySelectorAll(selector)].find((item) => visible(item) && (!dialog || dialog.contains(item)) && (!pattern || pattern.test(item.textContent)));
    if (element) return element;
  }
  return null;
}

/** Bring the place onto the screen: the right screen and tab, and blocks by their name in the toolbox. */
export function pointOut() {
  const where = step.value?.where;
  if (!where || pointing.value) { pointing.value = false; closeBlocks(); return; }
  if (where.screen === 'builder') openOwnRule();
  else if (where.tab) { if (ui.value.screen !== 'model' || ui.value.tab !== where.tab || isNarrow()) showSide('left', { tab: where.tab }); }
  else if (where.screen === 'model' && ui.value.screen !== 'model') setUi({ screen: 'model', builder: null });
  pointing.value = true;
}
/** The block that is needed next: `block` is a type, or a list of `{block, until}` of which the first unmet one counts. */
function nextBlock({ block }) {
  if (!Array.isArray(block)) return block ? { index: 0, block } : null;
  const index = block.findIndex(({ until }) => !until || !holds(until, place.value.begin));
  return index < 0 ? null : { index, block: block[index].block };
}
/** Opens the category of a block in the toolbox and answers its element there, scrolled into view. */
function inToolbox(type) {
  const board = window.Blockly?.getMainWorkspace?.(), toolbox = board?.getToolbox?.();
  if (!toolbox || document.querySelector('.dialog')) return null;
  const { blocks, categories } = catalogue.value.blocks, category = categories.find(({ name }) => name === blocks.find((block) => block.type === type)?.category);
  const items = toolbox.getToolboxItems(), item = items.find((one) => one.getName?.().trim() === category?.title.trim());
  if (!item) return null;
  if (toolbox.getSelectedItem() !== item || !toolbox.getFlyout().isVisible()) {
    toolbox.clearSelection(); toolbox.setSelectedItem(item);
    const list = toolbox.getFlyout().getWorkspace(), found = list.getTopBlocks(true).find((block) => block.type === `${PREFIX}${type}`);
    const { y = 0 } = found?.getRelativeToSurfaceXY() ?? {};
    list.scrollbar?.setY?.(Math.max(0, (y - 60) * list.scale));
  }
  const found = toolbox.getFlyout().getWorkspace().getTopBlocks(false).find((block) => block.type === `${PREFIX}${type}`);
  // a parameter that does not exist yet is made with the button in its place
  return found?.getSvgRoot() ?? (type === 'parameter' ? [...document.querySelectorAll('.blocklyFlyoutButton')].find(visible) : null) ?? item.getDiv?.() ?? null;
}

const PAD = 5;
export function Where() {
  const light = useRef(null), on = pointing.value && !!step.value?.where;
  useEffect(() => {
    if (!on) return undefined;
    let last = null, frame = 0, searched = null;
    const follow = () => {
      frame = requestAnimationFrame(follow);
      const where = step.value?.where || {}, wanted = nextBlock(where);
      if (wanted?.index !== searched?.index) searched = wanted && { ...wanted, element: null, tries: 0 };
      // the toolbox opens once for every block: a student who closes the list or drags the block out is left alone
      if (searched && !searched.element && searched.tries < 200) { searched.tries += 1; searched.element = inToolbox(searched.block); }
      const taken = searched?.element && !(searched.element.isConnected && visible(searched.element));
      const element = searched ? (taken || document.querySelector('.dialog') ? null : searched.element) : find(where.at ?? []);
      if (!light.current) return;
      if (!element) { light.current.style.display = 'none'; last = null; return; }
      if (element !== last) { last = element; if (!searched) element.scrollIntoView({ block: 'nearest', behavior: 'smooth' }); }
      const box = element.getBoundingClientRect(), left = Math.max(2, box.left - PAD), top = Math.max(2, box.top - PAD);
      Object.assign(light.current.style, { display: '', left: `${left}px`, top: `${top}px`, width: `${Math.min(innerWidth - 2, box.right + PAD) - left}px`, height: `${Math.min(innerHeight - 2, box.bottom + PAD) - top}px` });
    };
    follow();
    return () => cancelAnimationFrame(frame);
  }, [on]);
  return on ? html`<div class="lesson-light" ref=${light} aria-hidden="true"></div>` : null;
}
