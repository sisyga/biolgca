// Setup: fields - signals, oxygen, matrix, directions - with their pattern at the start and what changes them.
import { html, useState, useEffect, useMemo } from '../lib.js';
import { edit, sealEdit, frame, info, status, ui, newId, isVectorField } from '../store.js';
import { want } from '../connection.js';
import { startDrawing } from '../view/tools/drawing.js';
import { Section, Field, Select, Segmented, NumberField, Button, Menu, Help, confirm } from '../ui.js';
import { Icon } from '../icons.js';
import { LiveSlider, NameField, freeName, useThrottle } from './controls.js';
import { Problems } from './problems.js';
import { FieldPreview, fullPattern, newPattern, patternInfo, patternsOf } from './patterns.js';
import { GEOMETRIES, dimsOf, usesOf, renameUses, ruleTitle, pdeOf } from './model.js';

const list = (rules) => rules.map((rule) => `“${ruleTitle(rule)}”`).join(', ').replace(/, ([^,]*)$/, ' and $1');

/** Fields that students often need: `value(d)` at the start, `pde` if they change over time. */
const KINDS = [
  { name: 'signal', label: 'Signal', icon: 'waves', description: 'A spot that spreads and decays; cells can follow it', value: (d) => newPattern('spot', d), pde: { diffusion: 1, decay: 0.01 } },
  { name: 'oxygen', label: 'Oxygen or nutrient', icon: 'droplets', description: 'The same everywhere at first; spreads, and cells can use it up', value: () => 1, pde: { diffusion: 10, decay: 0 } },
  { name: 'matrix', label: 'Matrix or tissue', icon: 'layers', description: 'Uneven and fixed: density of fibres, stiffness', value: (d) => newPattern('noise', d) },
  { name: 'director', label: 'Fibre direction', icon: 'navigation', description: 'A direction at every node; cells can move along it', value: (d) => newPattern('direction', d) },
];

function addField(kind, { space, state }) {
  const { d } = GEOMETRIES[space.geometry], name = freeName(kind.name, [...Object.keys(state.fields), ...Object.keys(state.traits)]);
  edit(`Add field “${name}”`, ({ model }) => {
    model.state.fields[name] = kind.value(d);
    if (kind.pde) model.dynamics.operators.unshift({ _id: newId(), name: 'pde', parameters: { field: name, ...kind.pde } });
  });
  return name;
}
const addPde = (name) => edit(`“${name}” changes over time`, ({ model }) => { model.dynamics.operators.unshift({ _id: newId(), name: 'pde', parameters: { field: name, diffusion: 1, decay: 0.01 } }); });

/** The values of a field on the stage, looked at twice a second; only for fields that are given node by node. */
function useRunning(name, wanted) {
  const [array, setArray] = useState(null);
  useEffect(() => {
    if (!wanted) return undefined;
    let timer = 0;
    const look = () => { timer = 0; const next = frame.peek()?.fields?.[name]; if (next) setArray(next); };
    const stop = frame.subscribe(() => { timer ||= setTimeout(look, 500); });
    return () => { stop(); clearTimeout(timer); };
  }, [name, wanted]);
  return wanted ? array : null;
}

/** The picture of a pattern with a centre: click or drag in it to put the centre there. */
function PlaceCentre({ pattern, onPlace, children }) {
  const [draft, setDraft] = useState(null), later = useThrottle(250), center = draft ?? pattern.center;
  const at = (event) => { const box = event.currentTarget.getBoundingClientRect(), inside = (v) => Number(Math.max(0, Math.min(1, v)).toFixed(2)); return [inside((event.clientX - box.left) / box.width), ...(pattern.center.length > 1 ? [inside(1 - (event.clientY - box.top) / box.height)] : []), ...pattern.center.slice(2)]; };
  const put = (event) => { const next = at(event); setDraft(next); later(() => onPlace(next)); };
  return html`<div class="su-place" data-tip="Click or drag to move the centre" onPointerDown=${(event) => { if (event.button) return; event.currentTarget.setPointerCapture(event.pointerId); put(event); }}
      onPointerMove=${(event) => { if (event.currentTarget.hasPointerCapture(event.pointerId)) put(event); }} onPointerUp=${() => { later.now(); setDraft(null); sealEdit(); }}>
    ${children(draft ? { ...pattern, center: draft } : pattern)}<i style=${{ left: `${100 * center[0]}%`, top: center.length > 1 ? `${100 - 100 * center[1]}%` : '50%' }}></i></div>`;
}

function PatternForm({ name, value, d, put }) {
  const pattern = typeof value === 'number' ? { $pattern: 'constant', value } : value, info_ = patternInfo(pattern.$pattern);
  const set = (parameter, next, merge) => put(`${parameter.label} of ${name}`, pattern.$pattern === 'constant' ? next : { ...pattern, [parameter.name]: next }, merge ? `setup.field.${name}.${parameter.name}` : null);
  return html`<div class="su-pattern-form">${info_.parameters.map((parameter) => {
    const now = pattern[parameter.name] ?? parameter.default;
    if (parameter.type === 'position') return html`<div class="su-numbers">${Array.from({ length: d }, (_, axis) => html`
        <label><span>${d > 1 ? `${parameter.label} ${['x', 'y', 'z'][axis]}` : parameter.label}${axis === d - 1 && html` <${Help} text=${parameter.help ?? 'From 0 (left, bottom) to 1 (right, top).'} />`}</span><${NumberField} value=${now[axis] ?? 0.5} min=${0} max=${1} step=${0.05} aria-label=${`${parameter.label}, ${['x', 'y', 'z'][axis]}`} onChange=${(next) => set(parameter, now.map((v, i) => (i === axis ? next : v)))} /></label>`)}</div>`;
    if (parameter.name === 'axis') return d > 1 && html`<${Field} label=${parameter.label ?? 'Along'} inline><${Segmented} label="Axis" value=${now} options=${Array.from({ length: d }, (_, axis) => ({ value: axis, label: ['x', 'y', 'z'][axis] }))} onChange=${(next) => set(parameter, next)} /><//>`;
    return html`<${LiveSlider} label=${parameter.label} help=${parameter.help} value=${now} min=${parameter.min} max=${parameter.max} step=${parameter.step} hardMin=${['sd', 'width', 'period'].includes(parameter.name) ? 0 : -Infinity} onCommit=${(next) => set(parameter, next, true)} />`;
  })}</div>`;
}

function FieldItem({ model, name, value: written, open, onToggle, onRename }) {
  const { space, state } = model, d = GEOMETRIES[space.geometry].d, value = useMemo(() => fullPattern(written, d), [written, d]), vector = isVectorField(value, d), given = !!value?.$array;
  const running = useRunning(name, given), pde = pdeOf(model, name), uses = usesOf(model, 'field', name), known = typeof value === 'number' || !!value?.$pattern || given;
  const pattern = typeof value === 'number' ? 'constant' : value?.$pattern ?? null, choices = patternsOf(vector ? 'vector' : 'scalar');
  const put = (label, next, merge) => edit(label, (draft) => { draft.model.state.fields[name] = next; }, { merge });
  const choose = (next) => put(`Pattern of ${name}`, next === 'constant' ? (value?.value ?? value?.high ?? value?.height ?? value?.to ?? value?.mean ?? 1) : newPattern(next, d, value?.$pattern ? value : {}));
  const rename = (next) => { edit(`Rename “${name}”`, (draft) => {
    draft.model.state.fields = Object.fromEntries(Object.entries(draft.model.state.fields).map(([key, item]) => [key === name ? next : key, item]));
    renameUses(draft, 'field', name, next);
    const { view } = draft.studio; if (view?.field === name) view.field = next;
  }); onRename(next); };
  const remove = async () => {
    const others = uses.filter((rule) => rule !== pde);
    if (others.length && !await confirm({ title: `Delete the field “${name}”?`, text: `${list(others)} ${others.length === 1 ? 'uses it and is' : 'use it and are'} switched off until you choose another field.`, action: 'Delete field', danger: true })) return;
    edit(`Delete field “${name}”`, (draft) => {
      delete draft.model.state.fields[name];
      draft.model.dynamics.operators = draft.model.dynamics.operators.filter((rule) => rule._id !== pde?._id);
      for (const rule of draft.model.dynamics.operators) if (others.some((item) => item._id === rule._id)) rule._muted = true;
    });
  };
  const picture = (shown) => html`<${FieldPreview} value=${shown} array=${running} space=${space} vector=${vector} width=${300} height=${130} label=${`${name} at the start`} />`;
  const draw = html`<div><${Button} size="small" icon="paintbrush" disabled=${!status.value.connected} tip="Paint its starting values on the lattice, over those that are there" onClick=${() => startDrawing({ field: name })}>Draw this field<//></div>`;
  const kind = vector ? 'Direction and strength at every node' : 'A number at every node';
  return html`<div class=${`su-item ${open ? 'open' : ''}`}>
    <button type="button" class="su-item-head" aria-expanded=${open} onClick=${onToggle}>
      <${FieldPreview} value=${value} array=${running} space=${space} vector=${vector} width=${44} height=${32} label=${`Preview of ${name}`} />
      <span class="grow"><strong class="mono">${name}</strong><small>${given ? 'given node by node' : patternInfo(pattern).label.toLowerCase()}${pde ? (pde._muted ? ', rule for change is off' : ', changes over time') : ', stays as it is'}</small></span>
      <${Icon} name="chevron-right" size=${14} class="chevron" /></button>
    ${open && html`<div class="su-item-body">
      <${Field} label="Name" help="Rules use the field by this name. Renaming it here changes the rules too."><${NameField} label="Name of the field" what="field" value=${name} taken=${[...Object.keys(state.fields), ...Object.keys(state.traits)].filter((other) => other !== name)} onChange=${rename} /><//>
      <div class="su-big-preview">${value?.center ? html`<${PlaceCentre} pattern=${value} onPlace=${(center) => put(`Centre of ${name}`, { ...value, center }, `setup.field.${name}.center`)}>${(shown) => picture(shown)}<//>` : picture(value)}<span class="hint">${kind}${given && !running ? '' : given ? ', now' : ', at the start'}</span></div>
      ${given ? html`<div class="su-given"><${Icon} name="table" size=${16} /><div class="grow hint">Drawn or read from a file: each of the ${dimsOf(space).join(' × ')} nodes has a value of its own.</div>
          <${Menu} align="end" button=${({ toggle }) => html`<${Button} size="small" onClick=${toggle}>Replace<//>`} items=${choices.map((item) => ({ label: item.label, icon: item.icon, onClick: () => choose(item.value) }))} /></div>${draw}`
        : known && html`<${Field} label="At the start"><${Select} value=${pattern} options=${choices} aria-label="Pattern at the start" onChange=${choose} /><//>
          <${PatternForm} name=${name} value=${value} d=${d} put=${put} />${draw}`}
      ${!vector && html`<div class="su-over-time"><div class="row"><span class="label grow">Over time</span>${pde ? html`<span class="badge">${pde._muted ? 'rule switched off' : 'changes'}</span>` : html`<${Button} size="small" icon="plus" onClick=${() => addPde(name)}>Let it change<//>`}</div>
        <span class="hint">${pde ? html`The rule “${ruleTitle(pde)}” spreads it (diffusion ${pde.parameters.diffusion ?? 0}) and lets it decay (${pde.parameters.decay ?? 0} per step). Production and uptake by cells are set there, under Rules.` : 'Stays as it is. “Let it change” adds a rule for diffusion, decay, and production and uptake by cells.'}</span></div>`}
      <div class="row su-used"><span class="hint grow">${uses.filter((rule) => rule !== pde).length ? `Used by ${list(uses.filter((rule) => rule !== pde))}.` : 'No rule names it yet.'}</span>
        <${Button} kind="ghost danger" size="small" onClick=${remove}>Delete field<//></div>
    </div>`}</div>`;
}

export function FieldsSection({ model }) {
  const { fields } = model.state, names = Object.keys(fields), [open, setOpen] = useState(null);
  // Fields that are given node by node are drawn from the running model.
  const arrays = names.filter((name) => fields[name]?.$array).join();
  useEffect(() => { want('setup', arrays && info.value && ui.value.tab === 'setup' ? { fields: arrays.split(',') } : null); return () => want('setup', null); }, [arrays, info.value?.run, ui.value.tab]);
  const add = html`<${Menu} button=${({ toggle }) => html`<${Button} size="small" icon="plus" onClick=${toggle}>Add a field<//>`} items=${KINDS.map((kind) => ({ label: kind.label, description: kind.description, icon: kind.icon, onClick: () => setOpen(addField(kind, model)) }))} />`;
  return html`<${Section} id="setup.fields" title="Fields" open=${names.length > 0} summary=${names.length ? names.join(', ') : 'none'}>
    <${Problems} at=${/^(model\.)?state\.fields/} />
    ${names.length ? html`<div class="su-items">${names.map((name) => html`<${FieldItem} key=${name} model=${model} name=${name} value=${fields[name]} open=${open === name} onToggle=${() => setOpen(open === name ? null : name)} onRename=${setOpen} />`)}</div><div>${add}</div>`
      : html`<div class="su-none"><span class="hint">Something with a value at every node that cells can sense, make or use: a signal, oxygen, the density or direction of fibres.</span>${add}</div>`}
  <//>`;
}
