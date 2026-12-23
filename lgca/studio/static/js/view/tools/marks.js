// Outlined nodes of the tools. A model that is built again, or goes back to a kept state, clears the marks of
// the stage; those that still hold are put back.
import { effect, untracked } from '../../lib.js';
import { info } from '../../store.js';
import { stage } from '../stage.js';
import { nodeCount } from './geometry.js';

const wishes = new Map();

/** `mark('brush', nodes, '#ffffff')` outlines nodes, `mark('brush', null)` takes the outline away. `channel`: only this channel of the first node. */
export function mark(who, nodes, colour = null, width = 1.75, channel = null) {
  if (nodes?.length) wishes.set(who, { nodes, colour, width, channel }); else if (!wishes.delete(who)) return;
  stage.highlight(nodes?.length ? nodes : null, colour, { key: who, width, channel });
}

effect(() => {
  const model = info.value;
  if (model) untracked(() => queueMicrotask(() => {
    const size = nodeCount(model.dims);
    for (const [who, { nodes, colour, width, channel }] of wishes) if (nodes.every((node) => node < size)) stage.highlight(nodes, colour, { key: who, width, channel }); else wishes.delete(who);
  }));
});
