// The tools without a mouse: with a tool in hand and the lattice in focus, the arrow keys move from node to
// node (with Shift five at once, in 3D PageUp and PageDown along z) and Enter uses the tool there.
import { info } from '../../store.js';
import { stage, hovered } from '../stage.js';
import { inspectTool } from './inspector.js';
import { inspected } from './state.js';
import { beside, indexOf, nodeCount } from './geometry.js';

let last = null;

/** Where the keyboard is: the node under the magnifier or the pointer, the last one, else the middle of the lattice. */
function here() {
  const { dims } = info.value, node = (stage.tool.value === inspectTool ? inspected.value : null) ?? hovered.value ?? last;
  return node !== null && node < nodeCount(dims) ? node : indexOf(dims.map((n) => Math.floor(n / 2)), dims);
}
/** Go to a node, as if the pointer were there: the brush shows its outline and the line below the lattice its values. */
function go(node) { last = node; hovered.value = node; stage.tool.value.hover(node); stage.refresh(); }

/** A tool was chosen with a key: the lattice takes the focus. */
export function takeUp() {
  if (!stage.tool.value || !info.value || !stage.canvas) return;
  stage.canvas.focus({ preventScroll: true }); go(here());
}

/** For the capture phase, before the stage moves the view and the app makes a step. */
export function onCursorKey(event) {
  const tool = stage.tool.value;
  if (!tool || event.target !== stage.canvas || !info.value || event.ctrlKey || event.metaKey || event.altKey) return;
  if (event.key === 'Enter') { if (!event.repeat) { const node = here(); go(node); tool.down(node, {}); tool.up(); } } else {
    const next = beside(here(), event.key, info.value.dims, event.shiftKey ? 5 : 1);
    if (next === null) return;
    go(next); if (tool === inspectTool) inspected.value = next;
  }
  event.preventDefault(); event.stopPropagation();
}
