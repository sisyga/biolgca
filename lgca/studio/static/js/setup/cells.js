// Setup: the cells - how many fit into a channel, rest channels, individuals, and the types of cells.
import { html, signal } from '../lib.js';
import { doc, edit } from '../store.js';
import { Section, Field, Segmented, NumberField, Button, TextField, Dialog, Note, confirm } from '../ui.js';
import { Icon } from '../icons.js';
import { LiveSlider, ColorPicker } from './controls.js';
import { NodePicture } from './pictures.js';
import { GEOMETRIES, change, channelCount, restOf, familyOf, unsupported, ruleTitle, resizeSpecies, plural, capacityOf } from './model.js';

const FAMILY_WORDS = {
  classical: 'at most one cell per channel, all cells alike', nove: 'any number of cells per channel, all cells alike',
  ib: 'individual cells, at most one per channel', nove_ib: 'individual cells, any number per channel',
};

/** An open question of the panel: `{rules, target, apply}` - rules that would stop working. */
const question = signal(null);

/** Applies a change of the kind of cells; asks first if rules of the model do not work with it. */
function changeKind(label, make) {
  const next = structuredClone(doc.value.model);
  make(next.state);
  if (next.state.identity_based) next.state.n_species = 1;
  const affected = unsupported(next, familyOf(next.state), next.state.n_species);
  const already = new Set(unsupported(doc.value.model, familyOf(doc.value.model.state)).map((rule) => rule._id));
  const added = affected.filter((rule) => !already.has(rule._id));
  const apply = (off) => change(label, (draft) => {
    make(draft.model.state);
    const notes = draft.model.state.identity_based && draft.model.state.n_species > 1 ? resizeSpecies(draft, null, 1) : [];
    if (off) for (const rule of draft.model.dynamics.operators) if (affected.some((item) => item._id === rule._id)) rule._muted = true;
    return notes;
  });
  if (added.length) question.value = { rules: added, target: FAMILY_WORDS[familyOf(next.state)], apply };
  else apply(false);
}

export function KindQuestion() {
  const ask = question.value;
  if (!ask) return null;
  const close = () => { question.value = null; }, answer = (off) => { close(); ask.apply(off); };
  const one = ask.rules.length === 1;
  return html`<${Dialog} title=${one ? 'One rule does not work with these cells' : `${ask.rules.length} rules do not work with these cells`} width=${460} onClose=${close} footer=${html`
      <${Button} onClick=${close}>Cancel<//><span class="grow"></span><${Button} onClick=${() => answer(false)}>Change anyway<//>
      <${Button} kind="primary" autofocus onClick=${() => answer(true)}>Change and switch ${one ? 'it' : 'them'} off<//>`}>
    <p>You are changing to: ${ask.target}. ${one ? 'This rule was' : 'These rules were'} not written for that:</p>
    <ul class="su-affected">${ask.rules.map((rule) => html`<li><${Icon} name="triangle-alert" size=${14} />${ruleTitle(rule)}</li>`)}</ul>
    <p class="hint">Switched off, ${one ? 'it stays' : 'they stay'} in the list of rules and the model keeps running. You can also undo this change later.</p><//>`;
}

/** Cells in the drawing of the node, spread over its channels: an example, not a measurement. */
function example(model) {
  const { state, space } = model, v = GEOMETRIES[space.geometry].v, K = channelCount(model);
  const any = !state.volume_exclusion;
  return Array.from({ length: state.n_species }, (_, species) => Array.from({ length: K }, (__, channel) => {
    const seed = (channel * 5 + species * 3 + (channel >= v ? 1 : 0)) % 7;
    return any ? [2, 0, 1, 0, 3, 0, 1][seed] : Number(seed === 0 || seed === 3 || seed === 6);
  }));
}

export function CellsSection({ model, species }) {
  const { state, space } = model, family = familyOf(state), v = GEOMETRIES[space.geometry].v, rest = restOf(state), K = v + rest, any = !state.volume_exclusion;
  const cells = example(model), many = state.n_species;
  const most = K * many;
  const summary = [many > 1 ? `${many} types` : null, any ? 'any number per channel' : 'one per channel', rest ? `${rest} rest` : null, state.identity_based ? 'individuals' : null].filter(Boolean).join(', ');
  const setSpecies = (index, label, values, merge) => edit(label, (draft) => { Object.assign(draft.studio.species[index], values); }, { merge });
  const remove = async (index) => {
    if (await confirm({ title: `Remove “${species[index].name}”?`, text: 'Its cells and its regions of the start go too. Rules that are only about this type are switched off.', action: 'Remove type', danger: true })) change(`Remove ${species[index].name}`, (draft) => resizeSpecies(draft, index, many - 1));
  };
  return html`<${Section} id="setup.cells" title="Cells" summary=${summary}>
    <div class="su-node-card">
      <div class="su-node-window"><${NodePicture} geometry=${space.geometry} rest=${rest} occupied=${cells} species=${species} size=${space.geometry === 'lin' ? 118 : 124} /></div>
      <div class="su-node-words"><strong class="num">${K} channels per node</strong>
        <span>${v} ${v === 2 ? 'directions' : 'directions'}: cells there move to that neighbour in every step.</span>
        <span>${rest ? `${rest} rest ${rest === 1 ? 'channel' : 'channels'}: cells there stay.` : 'No rest channel: every cell moves in every step.'}</span>
        <span>${any ? 'A channel holds any number of cells.' : `At most ${plural(most, 'cell')} per node${many > 1 ? `, ${K} of each type` : ''}.`}</span></div>
    </div>
    <${Field} label="Cells per channel" help="One: a channel holds at most one cell of each type, so a node can be full (volume exclusion). Any number: cells never block each other, and crowding acts only through the rules.">
      <${Segmented} label="Cells per channel" value=${state.volume_exclusion} onChange=${(value) => changeKind(value ? 'One cell per channel' : 'Any number of cells per channel', (next) => { next.volume_exclusion = value; })}
        options=${[{ value: true, label: 'At most one' }, { value: false, label: 'Any number' }]} /><//>
    ${family === 'nove_ib' ? html`<div class="hint">Individual cells without a limit per channel always have one rest channel.</div>` : html`
      <${LiveSlider} label="Rest channels" value=${state.restchannels} min=${0} max=${12} hardMin=${0} hardMax=${500} integer
        help="Places for cells that do not move. More rest channels: more room at a node. Rules for growth and for switching between moving and resting need at least one."
        onCommit=${(value) => change('Rest channels', ({ model: next }) => { next.state.restchannels = value; }, { merge: 'setup.rest' })} />`}
    <${Field} label="Crowding scale" inline help=${`The number of cells per node at which rules that respond to crowding stop cell division (called capacity, K, in formulas). It is a scale, not a wall: ${any ? 'nodes may hold more cells.' : 'only the number of channels is a hard limit.'} Empty: the number of channels, ${K}.`}>
      <div class="row su-capacity"><${NumberField} integer nullable value=${state.capacity} min=${1} max=${100000} placeholder=${String(K)} aria-label="Crowding scale, cells per node" onChange=${(value) => change('Crowding scale', ({ model: next }) => { next.state.capacity = value; })} /><span class="hint">cells per node</span></div><//>
    ${!any && state.capacity > K && html`<${Note} level="info">A node has only ${plural(K, 'channel')}, so it never holds ${capacityOf(model)} cells: division slows down but does not stop by crowding.<//>`}
    <${Field} label="Cells are" help="All alike: the model counts cells; fast. Individuals: every cell has a number and traits of its own, e.g. a division rate, which daughters inherit and mutations change. Needed for evolution.">
      <${Segmented} label="Cells are" value=${state.identity_based} onChange=${(value) => changeKind(value ? 'Individual cells' : 'Cells all alike', (next) => { next.identity_based = value; })}
        options=${[{ value: false, label: 'All alike' }, { value: true, label: 'Individuals with traits' }]} /><//>
    <div class="field"><div class="label"><span>${many > 1 ? 'Types of cells' : 'Type of cells'}</span></div>
      <div class="su-species-list">${species.map((item, index) => html`<div class="su-species-row" key=${index}>
        <${ColorPicker} value=${item.color} label=${item.name} onChange=${(color) => setSpecies(index, `Colour of ${item.name}`, { color })} />
        <${TextField} value=${item.name} aria-label=${`Name of type ${index + 1}`} maxlength="40" onChange=${(name) => { if (name.trim()) setSpecies(index, 'Rename type', { name: name.trim() }); }} />
        ${many > 1 && html`<${Button} kind="ghost" size="small" icon="x" tip=${`Remove ${item.name}`} onClick=${() => remove(index)} />`}</div>`)}</div>
      ${state.identity_based ? html`<div class="hint">Individual cells are all of one type. Differences between them are traits.</div>` : many < 8 && html`<div>
        <${Button} size="small" icon="plus" onClick=${() => change('Add a type of cells', (draft) => resizeSpecies(draft, null, many + 1))}>Add a type<//></div>`}
    </div>
  <//>`;
}
