// Setup: the starting cells - presets, the map, and the list of regions with their settings.
import { html, useState, useMemo } from '../lib.js';
import { sealEdit, status } from '../store.js';
import { Section, Field, Segmented, Select, NumberField, Button, Note, Menu, toast } from '../ui.js';
import { Icon } from '../icons.js';
import { LiveSlider } from './controls.js';
import { StartMap, PLANES } from './map.js';
import { GEOMETRIES, change, nodeRange, startOf, writeStart, expectedCells, measuredStart, cellLimit, channelCount, capacityOf, dimsOf, extents, radiusUnit, restOf, plural } from './model.js';
import { startFromStage, startWithOneCell } from './stage-start.js';
import { startDrawing } from '../view/tools/drawing.js';
import { Problems } from './problems.js';

const tidy = (value, digits = 5) => Number(value.toFixed(digits));

/** A density that shows something: part of the channels, or of the crowding scale. */
function usual(model, part, channels = 'all') {
  const limit = Math.min(cellLimit(model, channels), model.state.volume_exclusion ? Infinity : capacityOf(model));
  return Number((part * limit).toPrecision(2));
}

/** Ways to start: `regions(model)` gives them; `types`: how many types of cells they need; `exact`: the way
 *  without volume exclusion, where the number of cells in a region is random. */
const PRESETS = [
  { id: 'everywhere', label: 'Everywhere', short: 'All over', picture: [['r', 0, 0, 1, 1, 0]], regions: (model) => Array.from({ length: model.state.n_species }, (_, species) => ({ shape: 'everywhere', species, density: usual(model, 0.3), channels: 'all' })) },
  { id: 'disc', label: 'Disc in the middle', short: 'Disc', picture: [['d', 0.5, 0.5, 0.26, 0, 0]], regions: (model) => [disc(model, 0, 0.18)] },
  { id: 'edge', label: 'Left edge', picture: [['r', 0, 0, 0.22, 1, 0]], regions: (model) => [box(model, 0, 0, 0.15)] },
  { id: 'halves', label: 'Two halves', types: 2, picture: [['r', 0, 0, 0.5, 1, 0], ['r', 0.5, 0, 0.5, 1, 1]], regions: (model) => [box(model, 0, 0, 0.5, 0.4), box(model, 1, 0.5, 1, 0.4)] },
  { id: 'wound', label: 'A wound', picture: [['r', 0, 0, 0.34, 1, 0], ['r', 0.66, 0, 0.34, 1, 0]], regions: (model) => [box(model, 0, 0, 0.35), box(model, 0, 0.65, 1)] },
  { id: 'one', label: 'One cell', picture: [['d', 0.5, 0.5, 0.07, 0, 0]], exact: startWithOneCell, regions: (model) => [{ shape: 'disc', species: 0, density: 1, channels: [restOf(model.state) ? GEOMETRIES[model.space.geometry].v : 0], center: middle(model), radius: tidy(0.5 / radiusUnit(model.space)) }] },
];
const middle = (model) => dimsOf(model.space).map((n) => tidy((Math.floor(n / 2) + 0.5) / n));
const disc = (model, species, radius) => ({ shape: 'disc', species, density: usual(model, 0.7), channels: 'all', center: middle(model), radius: tidy(Math.max(1, Math.round(radius * radiusUnit(model.space))) / radiusUnit(model.space)) });
const box = (model, species, from, to, part = 0.7) => {
  const [n] = dimsOf(model.space), snap = (v) => tidy(Math.round(v * n) / n);
  return { shape: 'rectangle', species, density: usual(model, part), channels: 'all', from: dimsOf(model.space).map((_, axis) => (axis ? 0 : snap(from))), to: dimsOf(model.space).map((_, axis) => (axis ? 1 : Math.max(snap(to), tidy(1 / n)))) };
};

function PresetPicture({ picture, species }) {
  const color = (index) => species[index]?.color ?? 'var(--cell-2)';
  return html`<svg class="su-preset-picture" viewBox="0 0 48 32" aria-hidden="true">${picture.map(([kind, x, y, w, h, s]) => (kind === 'r'
    ? html`<rect x=${x * 48} y=${y * 32} width=${w * 48} height=${h * 32} fill=${color(s)} fill-opacity=${w === 1 ? 0.45 : 0.8} />`
    : html`<circle cx=${x * 48} cy=${y * 32} r=${w * 32} fill=${color(s)} fill-opacity=".85" />`))}</svg>`;
}

const shapeName = (shape, d) => ({ everywhere: 'Everywhere', disc: d === 3 ? 'Ball' : d === 1 ? 'Around a point' : 'Disc', rectangle: d === 3 ? 'Box' : d === 1 ? 'Stretch' : 'Rectangle' })[shape];

/** Changes that a region needs when its shape changes: it stays about where it was. */
function reshape(region, shape, model) {
  const dims = dimsOf(model.space), { species, channels } = region, base = { shape, species, density: region.density ?? usual(model, 0.7), channels };
  if (shape === 'everywhere') return base;
  const size = extents(model.space), unit = radiusUnit(model.space);
  if (shape === 'disc') {
    const center = region.from ? region.from.map((v, axis) => tidy((v + region.to[axis]) / 2)) : middle(model);
    const radius = region.from ? Math.min(...region.from.map((v, axis) => (region.to[axis] - v) * size[axis])) / 2 / unit : 0.18;
    return { ...base, center, radius: tidy(Math.max(radius, 0.5 / unit)) };
  }
  const radius = region.radius ?? 0.18, center = region.center ?? middle(model);
  const edge = (axis, sign) => tidy(Math.max(0, Math.min(1, Math.round((center[axis] + (sign * radius * unit) / size[axis]) * dims[axis]) / dims[axis])));
  return { ...base, from: center.map((_, axis) => edge(axis, -1)), to: center.map((_, axis) => Math.max(edge(axis, 1), edge(axis, -1) + 1 / dims[axis])) };
}

function RegionSettings({ model, region, species, put }) {
  const { space, state } = model, dims = dimsOf(space), d = dims.length, size = extents(space), unit = radiusUnit(space), rest = restOf(state);
  const limit = cellLimit(model, region.channels), any = !state.volume_exclusion;
  const top = any ? Math.max(4, 2 * capacityOf(model), Math.ceil(region.density ?? 0)) : limit, axes = d === 1 ? ['Position'] : ['x', 'y', 'z'];
  const position = (axis, value) => put('Move region', { center: region.center.map((v, i) => (i === axis ? tidy((value + 0.5) / dims[axis]) : v)) });
  return html`<div class="su-region-settings">
    <div class="cols-2">
      <${Field} label="Where"><${Select} value=${region.shape} aria-label="Shape of the region" options=${['everywhere', 'disc', 'rectangle'].map((value) => ({ value, label: shapeName(value, d) }))} onChange=${(shape) => put('Shape of the region', (old) => reshape(old, shape, model))} /><//>
      ${species.length > 1 ? html`<${Field} label="Cell type"><${Select} value=${region.species ?? 0} aria-label="Cell type" options=${species.map((item, value) => ({ value, label: item.name }))} onChange=${(value) => put('Type of cells', { species: value })} /><//>`
        : rest > 0 && html`<${Field} label="In channels" help="All: moving and resting cells. Moving: only the direction channels. Resting: only the rest channels."><${ChannelSelect} value=${region.channels} onChange=${(channels) => put('Channels of the region', (old) => inChannels(old, channels, model))} /><//>`}
    </div>
    ${species.length > 1 && rest > 0 && html`<${Field} label="In channels" help="All: moving and resting cells. Moving: only the direction channels. Resting: only the rest channels."><${ChannelSelect} value=${region.channels} onChange=${(channels) => put('Channels of the region', (old) => inChannels(old, channels, model))} /><//>`}
    <${LiveSlider} label="Cells per node" value=${region.density} min=${0} max=${top} step=${top > 20 ? 0.1 : top > 5 ? 0.05 : 0.01} hardMin=${0} hardMax=${any ? 10000 : limit}
        help=${any ? 'The mean number of cells of this type at every node of the region.' : `The mean number of cells of this type at every node of the region. ${limit} fills every channel${region.channels === 'all' ? '' : ' of this kind'}.`}
        onCommit=${(density) => put('Cells per node', { density }, 'density')} />
    ${region.shape === 'disc' && html`<div class="su-numbers">
      ${region.center.map((v, axis) => html`<label><span>${d === 1 ? 'Centre' : `Centre ${axes[axis]}`}</span><${NumberField} integer value=${Math.round(v * dims[axis] - 0.5)} min=${0} max=${dims[axis] - 1} aria-label=${`Centre, ${axes[axis]}, in nodes`} onChange=${(value) => position(axis, value)} /></label>`)}
      <label><span>Radius</span><${NumberField} value=${tidy(region.radius * unit, 2)} step=${1} min=${0.5} max=${Math.ceil(Math.max(...size))} aria-label="Radius in nodes" onChange=${(value) => put('Size of region', { radius: tidy(value / unit) })} /></label></div>`}
    ${region.shape === 'rectangle' && html`<div class="su-ranges">${dims.map((n, axis) => { const [first, end] = nodeRange(region.from[axis], region.to[axis], n); return html`
      <div class="su-range"><span>${d === 1 ? 'Nodes' : axes[axis]}</span>
        <${NumberField} integer value=${first} min=${0} max=${end - 1} aria-label=${`First node, ${axes[axis]}`} onChange=${(value) => put('Size of region', { from: region.from.map((v, i) => (i === axis ? tidy(value / n) : v)) })} /><span>to</span>
        <${NumberField} integer value=${end - 1} min=${first} max=${n - 1} aria-label=${`Last node, ${axes[axis]}`} onChange=${(value) => put('Size of region', { to: region.to.map((v, i) => (i === axis ? tidy((value + 1) / n) : v)) })} /></div>`; })}</div>`}
  </div>`;
}
const ChannelSelect = ({ value, onChange }) => html`<${Select} value=${Array.isArray(value) ? 'list' : value ?? 'all'} aria-label="Channels" options=${[{ value: 'all', label: 'All' }, { value: 'velocity', label: 'Moving cells' }, { value: 'rest', label: 'Resting cells' }, ...(Array.isArray(value) ? [{ value: 'list', label: `${value.length > 1 ? 'Channels' : 'Channel'} ${value.join(', ')}` }] : [])]} onChange=${onChange} />`;
/** Other channels, the same share of them filled. */
function inChannels(region, channels, model) {
  const share = region.density / channelCount(model, region.channels), next = { ...region, channels };
  if (region.density) next.density = Number(Math.min(cellLimit(model, channels), model.state.volume_exclusion ? share * channelCount(model, channels) : region.density).toPrecision(3));
  return next;
}

const NONE = [];

export function StartSection({ model, species }) {
  const { state, space } = model, d = GEOMETRIES[space.geometry].d, start = useMemo(() => startOf(model), [model]), regions = start.regions ?? NONE;
  const [picked, setPicked] = useState(0), [plane, setPlane] = useState(0), selected = Math.min(picked, regions.length - 1);
  const measured = measuredStart.value, about = start.regions ? expectedCells(regions, model) : measured;
  const write = (label, next, merge) => change(label, (draft) => writeStart(draft, next), { merge });
  const put = (index) => (label, changes, merge) => write(label, startOf(model).regions.map((region, i) => (i === index ? (typeof changes === 'function' ? changes(region) : { ...region, ...changes }) : region)), merge && `setup.region.${index}.${merge}`);
  const remove = (index) => { write('Remove region', regions.filter((_, i) => i !== index)); setPicked(Math.max(0, index - 1)); };
  const add = (shape) => { const type = regions[selected]?.species ?? 0; write(`Add ${shapeName(shape, d).toLowerCase()}`, [...regions, shape === 'everywhere' ? { shape, species: type, density: usual(model, 0.2), channels: 'all' } : shape === 'disc' ? disc(model, type, 0.12) : { ...reshape(disc(model, type, 0.15), 'rectangle', model) }]); setPicked(regions.length); };
  const wait = (work) => { setBusy(true); work.catch((error) => toast(error.message, { level: 'error' })).finally(() => setBusy(false)); };
  const preset = (item) => { if (item.exact && !state.volume_exclusion) { wait(item.exact()); return; } write(`Start: ${item.label.toLowerCase()}`, item.regions(model)); setPicked(0); };
  const [busy, setBusy] = useState(false);
  const fromStage = () => wait(startFromStage());
  const summary = start.regions ? (regions.length ? `about ${plural(about, 'cell')}` : 'no cells') : measured ? plural(measured, 'cell') : 'given';
  const describe = (region) => `${Number(region.density.toPrecision(3))} per node${{ rest: ', resting', velocity: ', moving' }[region.channels] ?? ''}`;
  return html`<${Section} id="setup.start" title="Starting cells" summary=${summary}>
    <${Problems} at=${/^(model\.)?state\.(nodes|density|initializer)/} />
    <div class="su-presets" role="group" aria-label="Ways to start">${PRESETS.map((item) => { const lacking = item.types > state.n_species; return html`
      <button type="button" class="su-preset" disabled=${lacking} data-tip=${lacking ? 'Needs two cell types. Add one under “Cells”.' : `Start with: ${item.label.toLowerCase()}`} onClick=${() => preset(item)}>
        <${PresetPicture} picture=${item.picture} species=${species} /><span>${item.short ?? item.label}</span></button>`; })}</div>
    <div class="row su-wrap su-draw"><${Button} icon="pencil" disabled=${!status.value.connected || busy} tip="Any pattern you like: take the brush and draw it on an empty lattice." onClick=${() => wait(startDrawing({ empty: true }))}>Draw it yourself<//>
      ${!(regions.length === 0 && start.regions) && html`<${Button} kind="ghost" disabled=${!status.value.connected || busy} tip="Add cells to the present start with the brush, or take some away." onClick=${() => wait(startDrawing())}>Draw on this start<//>`}</div>
    ${start.array && html`<div class="su-given"><${Icon} name="table" size=${18} /><div class="grow"><strong>${measured ? `Placed one by one: ${plural(measured, 'cell')}` : 'Cells placed one by one'}</strong>
        <span class="hint">Every cell has its own place. Draw on, or choose a start above to replace them.</span></div></div>`}
    ${start.initializer && html`<div class="su-given"><${Icon} name="file-code" size=${18} /><div class="grow"><strong>Read from ${start.initializer.name === 'from_npz' ? `the file ${start.initializer.parameters?.path}` : start.initializer.name}</strong>
        <span class="hint">The model file names this start. To replace it, choose one above.</span></div></div>`}
    ${start.regions && html`
      ${d === 3 && html`<${Segmented} label="View of the map" value=${plane} onChange=${setPlane} options=${PLANES.map((item) => ({ value: item.value, label: ['Top', 'Front', 'Side'][item.value], tip: item.label }))} />`}
      <div class="su-map-frame"><${StartMap} model=${model} regions=${regions} species=${species} selected=${selected} plane=${plane} onSelect=${setPicked} onRemove=${remove}
        onChange=${(next, done) => { write('Move region', next, 'setup.map'); if (done) sealEdit(); }} /></div>
      ${regions.some((region) => region.shape !== 'everywhere') && html`<span class="hint">Drag a region to move it, or its edge to change its size.</span>`}
      <div class="su-region-list">${regions.map((region, index) => html`<div class=${`su-region-item ${index === selected ? 'selected' : ''}`} key=${index}>
        <div class="su-region-head"><button type="button" aria-expanded=${index === selected} onClick=${() => setPicked(index)}>
          <i class="dot" style=${{ background: species[region.species ?? 0]?.color }}></i><span class="grow">${shapeName(region.shape, d)}${species.length > 1 && html`<small>${species[region.species ?? 0]?.name}</small>`}</span><span class="hint num">${describe(region)}</span></button>
          <${Button} kind="ghost" size="small" icon="x" tip="Remove this region" onClick=${() => remove(index)} /></div>
        ${index === selected && html`<${RegionSettings} model=${model} region=${region} species=${species} put=${put(index)} />`}</div>`)}
        ${!regions.length && html`<${Note}>The lattice starts empty. Add a region, or draw the cells yourself.<//>`}</div>
      <div class="row su-wrap"><${Menu} button=${({ toggle }) => html`<${Button} size="small" icon="plus" onClick=${toggle}>Add a region<//>`} items=${[
          { label: shapeName('disc', d), icon: 'circle', onClick: () => add('disc') }, { label: shapeName('rectangle', d), icon: 'square', onClick: () => add('rectangle') }, { label: 'Everywhere', icon: 'maximize', onClick: () => add('everywhere') }]} />
        <span class="hint num su-total" data-tip="Cells are placed at random with these densities, so the number differs a little from seed to seed.">${regions.length ? `about ${plural(about, 'cell')} in all` : ''}</span></div>`}
    <div><${Button} size="small" icon="pin" disabled=${!status.value.connected || busy} tip="The cells you see now become the start of the model, for example after painting some or after a first run." onClick=${fromStage}>Start from what the view shows now<//></div>
  <//>`;
}
