// Which blocks fit where, and how far the workspace scrolls. Values are matched by type (number, boolean,
// vector) as in every Blockly workspace, statements by context: rules, cues inside "choose direction",
// changes of a daughter's traits. An "if" fits anywhere and passes on the context of its place.
import { HATS } from './program.js';

const EVERY = ['rule', 'cue', 'daughter'];
const kindOfHat = (type) => Object.keys(HATS).find((kind) => HATS[kind] === type) ?? null;
const meet = (a, b) => a.filter((item) => b.includes(item));

/** The contexts in which a stack of statements can stand, starting at `block`. */
export function contextsOf(block) {
  let allowed = EVERY;
  for (let own = block; own; own = own.getNextBlock()) {
    const { context = 'any' } = own.studioDefinition ?? {};
    if (context !== 'any') { allowed = meet(allowed, [context]); continue; }
    for (const [name, argument] of Object.entries(own.studioArguments ?? {})) {
      const first = argument.type === 'statements' && !argument.context ? own.getInputTargetBlock(name) : null;
      if (first) allowed = meet(allowed, contextsOf(first));
    }
  }
  return allowed;
}

/** The contexts that a place (an input for statements, or the end of a block) accepts. */
export function contextsAt(connection) {
  let block = connection.getSourceBlock(), name = connection.getParentInput()?.name;
  for (;;) {
    const hat = kindOfHat(block.type);
    if (hat) return [hat];
    const own = name ? block.studioArguments?.[name]?.context : null;
    if (own) return [own];
    let first = block, up = block.previousConnection?.targetConnection;
    while (up && !up.getParentInput()) { first = up.getSourceBlock(); up = first.previousConnection?.targetConnection; }
    if (!up) return contextsOf(first);       // a loose stack: whatever suits all of it
    block = up.getSourceBlock(); name = up.getParentInput().name;
  }
}

/**
 * Lets a value also snap to the value under the pointer. Blockly compares only the left ends of the two,
 * and those can be far apart when a long block is dropped on the middle of another.
 */
function snapUnderPointer(Blockly) {
  const strategy = Blockly.dragging.BlockDragStrategy.prototype, closest = strategy.getClosestCandidate;
  let pointer = null;
  window.addEventListener('pointermove', (event) => { pointer = event; }, { capture: true, passive: true });
  strategy.getClosestCandidate = function candidate(dragged, delta) {
    const found = closest.call(this, dragged, delta), local = dragged.outputConnection;
    if (found || !local || !pointer) return found;
    const inside = (block) => {
      const { left, right, top, bottom } = block.getSvgRoot().querySelector(':scope > .blocklyPath').getBoundingClientRect();
      return pointer.clientX >= left && pointer.clientX <= right && pointer.clientY >= top && pointer.clientY <= bottom;
    };
    const places = dragged.workspace.getAllBlocks(false).filter((block) => block.outputConnection?.targetConnection && !block.isInsertionMarker() && block.getRootBlock() !== dragged && inside(block))
      .map((block) => block.outputConnection.targetConnection).filter((place) => dragged.workspace.connectionChecker.canConnect(local, place, false));
    const depth = (block) => { let count = 0; for (let up = block; up; up = up.getSurroundParent()) count += 1; return count; };
    const [place] = places.sort((a, b) => depth(b.getSourceBlock()) - depth(a.getSourceBlock()));
    return place ? { local, neighbour: place, distance: this.getSearchRadius() } : null;
  };
}

export function registerConnections(Blockly) {
  Object.assign(Blockly.config, { snapRadius: 44, connectingSnapRadius: 52 });   // a forgiving drop; Blockly has 28
  snapUnderPointer(Blockly);
  class StudioChecker extends Blockly.ConnectionChecker {
    doTypeChecks(a, b) {
      if (this.lenient) return true;         // a program is loaded as it is; the check of the server explains it
      if (!super.doTypeChecks(a, b)) return false;
      const [place, end] = a.isSuperior() ? [a, b] : [b, a];
      if (place.type === Blockly.ConnectionType.INPUT_VALUE) return true;
      return meet(contextsAt(place), contextsOf(end.getSourceBlock())).length > 0;
    }
  }
  Blockly.registry.register(Blockly.registry.Type.CONNECTION_CHECKER, 'studio', StudioChecker, true);

  class StudioMetrics extends Blockly.MetricsManager {
    /** Room of one view around the blocks: a long block that is dragged in does not push the rule aside. */
    getPaddedContent_(view, content) {
      return { top: content.top - view.height, bottom: content.top + content.height + view.height, left: content.left - view.width, right: content.left + content.width + view.width };
    }
  }
  Blockly.registry.register(Blockly.registry.Type.METRICS_MANAGER, 'studio', StudioMetrics, true);
}
