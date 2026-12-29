// "Start from what the view shows now": the cells of the picture on view (and the fields that rules have
// changed) become the starting state of the model. The server keeps the arrays and gives references to them.
import { doc, info, edit } from '../store.js';
import { send } from '../connection.js';
import { touched } from '../view/tools/brush.js';
import { toast } from '../ui.js';
import { pdeOf } from './model.js';

function begin(label, nodes, fields = [], traits = {}) {
  edit(label, (draft) => {
    const next = draft.model.state;
    if (nodes) Object.assign(next, { nodes: nodes[0], density: null, initializer: null });
    for (const [name, [reference]] of fields) next.fields[name] = reference;
    if (nodes) for (const [name, value] of Object.entries(next.traits)) if (value?.$array) next.traits[name] = 1;
    if (nodes) for (const [name, value] of Object.entries(traits)) if (name in next.traits) next.traits[name] = value;
  });
}

/** What the running model holds now becomes its start: the cells, and these fields. Answers `{count, step}`. */
export async function keepAsStart(label, { cells = true, fields = [] } = {}) {
  const now = await send('capture', { cells, fields });
  begin(label, now.nodes && [now.nodes], Object.entries(now.fields).map(([name, reference]) => [name, [reference]]), now.traits);
  return now;
}

export async function startFromStage() {
  const { model } = doc.peek(), { state } = model, known = info.peek()?.fields ?? [];
  const changed = Object.keys(state.fields).filter((name) => known.some((item) => item.name === name && ((!item.vector && pdeOf(model, name)) || touched.has(name))));
  const { count, step } = await keepAsStart('Start from the view', { fields: changed });
  toast(`Start: the ${count} cells of step ${step}`);
}
