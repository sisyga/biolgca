// The bar above the lattice: what is shown, how it is coloured, what lies over it.
import { html } from '../lib.js';
import { view, setView, setUi, ui, info } from '../store.js';
import { Button, Popover, Segmented, Select, Switch, Slider } from '../ui.js';
import { Icon } from '../icons.js';
import { stage, fitted } from './stage.js';
import { MODES, fitting, look, speciesList, colormapOf, paper } from './look.js';
import { fresh } from './follow.js';
import { COLORMAPS, SEQUENTIAL, stops, cssGradient, parseColour } from './colormaps.js';

function Modes({ now, model }) {
  return html`<div class="modes" role="group" aria-label="What is shown">${MODES.filter((m) => m.when(model)).map((m) => html`
    <button type="button" key=${m.value} aria-pressed=${!ui.value.network && now.mode === m.value} class=${fresh.value.includes(m.value) ? 'fresh' : ''} aria-label=${fresh.value.includes(m.value) ? `${m.label}, new in this model` : m.label} data-tip=${fresh.value.includes(m.value) ? `New in this model. ${m.tip}` : m.tip} onClick=${() => { setUi({ network: false }); setView({ mode: m.value }); }}><${Icon} name=${m.icon} size=${15} /><span>${m.label}</span></button>`)}
    <button type="button" class="to-network" aria-pressed=${!!ui.value.network} aria-label="Network" data-tip="How cell types and fields act on each other (N)" onClick=${() => setUi({ network: !ui.value.network, drawing: null })}><${Icon} name="waypoints" size=${15} /><span>Network</span></button></div>`;
}

/** The choice that belongs to the mode: colour of the cells, which cell type, which field or trait. */
function Choice({ now, model }) {
  const names = speciesList.value;
  if (now.mode === 'cells') {
    const value = now.colouring === 'trait' ? `trait:${now.trait}` : now.colouring;
    return html`<${Select} class="quiet" aria-label="Colour of the cells" data-tip="What the colour of a cell means" value=${value}
      options=${[{ value: 'species', label: model.n_species > 1 ? 'Colour by type' : 'One colour' }, { value: 'direction', label: 'Colour by direction' }, ...model.traits.map((t) => ({ value: `trait:${t}`, label: `Colour by mean ${t}` }))]}
      onChange=${(v) => { const [kind, name] = v.split(/:(.*)/s); setView(kind === 'trait' ? { colouring: 'trait', trait: name } : { colouring: kind }); }} />`;
  }
  if (['density', 'flux'].includes(now.mode) && model.n_species > 1) {
    return html`<${Select} class="quiet" aria-label="Cell types" value=${now.species} options=${[{ value: null, label: 'All cell types' }, ...names.map((s, i) => ({ value: i, label: s.name }))]} onChange=${(species) => setView({ species })} />`;
  }
  if (now.mode === 'field') return html`<${Select} class="quiet" aria-label="Field" value=${now.field} options=${model.fields.map((f) => ({ value: f.name, label: f.vector ? `${f.name} (arrows)` : f.name }))} onChange=${(field) => setView({ field })} />`;
  if (now.mode === 'trait') return html`<${Select} class="quiet" aria-label="Trait" value=${now.trait} options=${model.traits} onChange=${(trait) => setView({ trait })} />`;
  return null;
}

const OVERLAYS = [
  { value: 'none', label: 'Nothing', icon: 'x' },
  { value: 'arrows', label: 'Arrows of the flux', icon: 'arrow-up-right', description: 'Where the cells of a node head on average' },
  { value: 'field', label: 'Field below the cells', icon: 'waves', field: true, description: 'Dimmed, so that the cells stay visible; directions as arrows or lines' },
  { value: 'contours', label: 'Contour lines of a field', icon: 'layers', field: true, description: 'Lines of equal value' },
];
function Overlay({ now, model }) {
  if (now.d !== 2) return null;
  const chosen = OVERLAYS.find((o) => o.value === now.overlay);
  return html`<${Popover} align="end" class="view-popover" button=${({ open, toggle }) => html`<button type="button" class="tool" aria-expanded=${open} aria-pressed=${now.overlay !== 'none'} aria-label="Overlay" data-tip=${open ? null : 'Draw something over the lattice: arrows, a field, contour lines'} onClick=${toggle}><${Icon} name="layers" size=${15} /><span>${now.overlay === 'none' ? 'Overlay' : { arrows: 'Arrows', field: now.field, contours: now.field }[now.overlay]}</span></button>`}>
    ${() => html`<div role="radiogroup" aria-label="Overlay">${OVERLAYS.map((o) => { const disabled = o.field && (!model.fields.length || (o.value === 'field' && now.mode === 'field')); return html`
      <button type="button" role="radio" class="menu-item" aria-checked=${chosen === o} disabled=${disabled} onClick=${() => setView({ overlay: o.value })}><${Icon} name=${o.icon} size=${15} />
        <span class="grow">${o.label}${o.description && html`<small>${disabled && !model.fields.length ? 'This model has no field' : o.description}</small>`}</span>${chosen === o && html`<${Icon} name="check" size=${15} />`}</button>`; })}</div>
      ${['field', 'contours'].includes(now.overlay) && model.fields.length > 1 && html`<div class="pad"><label class="field"><span class="label">Which field</span><${Select} value=${now.field} options=${model.fields.map((f) => f.name)} onChange=${(field) => setView({ field })} /></label></div>`}`}<//>`;
}

function Colormaps({ now, model }) {
  const mode = now.mode === 'cells' ? (now.colouring === 'trait' ? 'trait' : now.overlay === 'field' ? 'field' : null) : now.mode;
  if (!mode || mode === 'species' || (mode === 'flux' && now.d > 1)) return null;
  const light = paper.value, current = colormapOf(view.value, mode, { d: now.d, species: now.species, S: model.n_species, paper: light });
  const tint = look.value.palette[now.species ?? 0] ?? parseColour('#3ddc84');
  const names = SEQUENTIAL.filter((name) => (name === 'glow' ? mode === 'density' && (model.n_species === 1 || now.species !== null) : name === 'sides' ? mode === 'flux' : name === 'fluorescence' ? mode !== 'density' || model.n_species > 1 || now.species !== null : true));
  return html`<div class="group"><div class="label">Colours</div><div class="maps" role="radiogroup" aria-label="Colours">${names.map((name) => html`
    <button type="button" role="radio" key=${name} aria-checked=${name === current} data-tip=${COLORMAPS[name].help} onClick=${() => setView({ colormaps: { ...view.value.colormaps, [mode]: name } })}>
      <i style=${{ background: cssGradient(stops(name, { tint, paper: light })) }}></i>${COLORMAPS[name].label}</button>`)}</div></div>`;
}

function Settings({ now, model }) {
  const settings = view.value, on = (key) => (value) => setView({ [key]: value });
  return html`<${Popover} align="end" class="view-popover settings" button=${({ open, toggle }) => html`<button type="button" class="tool" aria-expanded=${open} aria-label="View settings" data-tip=${open ? null : 'Colours, background, axes and more'} onClick=${toggle}><${Icon} name="sliders-horizontal" size=${15} /></button>`}>
    <div class="stack pad">
      <${Colormaps} now=${now} model=${model} />
      <div class="group"><div class="label">Background</div><${Segmented} label="Background" value=${settings.background} onChange=${on('background')}
        options=${[{ value: 'dark', label: 'Of the design', icon: 'palette', tip: 'Luminous cells on a dark field, like a fluorescence image; the design Atelier paints them on paper' }, { value: 'bright', label: 'White, for print', icon: 'sun', tip: 'Dark cells on white paper' }]} /></div>
      ${now.d === 3 && html`<${Cut} now=${now} model=${model} />`}
      <div class="group switches">
        <${Switch} label="Axes" checked=${settings.axes !== false} onChange=${on('axes')} />
        ${now.d < 3 && now.mode !== 'cells' && html`<${Switch} label="Smooth between nodes" checked=${!!settings.smooth} onChange=${on('smooth')} help="The model only knows the values at the nodes; in between they are interpolated" />`}
        ${now.d < 3 && now.mode === 'cells' && now.overlay === 'field' && html`<${Switch} label="Smooth field" checked=${!!settings.smooth} onChange=${on('smooth')} help="The model only knows the values at the nodes; in between they are interpolated" />`}
        ${now.d === 3 && now.mode === 'density' && html`<${Switch} label="As a soft cloud" checked=${!!settings.smooth} onChange=${on('smooth')} help="Shows the density as glowing mist that one can look into, instead of one ball per node" />`}
        ${now.d === 2 && now.mode === 'cells' && html`<${Switch} label="Channels when zoomed in" checked=${settings.channels !== false} onChange=${on('channels')} help="A ring for every channel of a node: one per direction, and the rest channels in the middle. A filled ring holds a cell." />`}
        ${now.mode === 'cells' && html`<${Switch} label="Cells glide between steps" checked=${settings.glide !== false} onChange=${on('glide')} help="Shows the movement at the end of a time step: every moving cell goes one node in the direction of its channel" />`}
        ${now.d === 3 && html`<${Switch} label="Turn slowly" checked=${!!settings.rotate} onChange=${on('rotate')} />`}
      </div></div><//>`;
}

function Cut({ now, model }) {
  return html`<div class="group"><div class="label">Cut open</div><${Segmented} label="Cut open" value=${now.cut?.axis ?? 'none'} onChange=${(axis) => setView({ cut: axis === 'none' ? null : { axis, at: Math.floor(model.dims['xyz'.indexOf(axis)] / 2) } })}
    options=${[{ value: 'none', label: 'Whole' }, { value: 'x', label: 'across x' }, { value: 'y', label: 'across y' }, { value: 'z', label: 'across z' }]} /></div>`;
}
/** The slider that moves the cut, on the stage while there is one. */
export function CutSlider() {
  const now = fitting.value; if (!now?.cut) return null;
  const { axis, at } = now.cut;
  return html`<div class="cut over"><${Slider} label=${`Cut at ${axis} =`} integer min=${0} max=${info.value.dims['xyz'.indexOf(axis)] - 1} value=${at} hardMin=${0} hardMax=${info.value.dims['xyz'.indexOf(axis)] - 1} onInput=${(value) => setView({ cut: { axis, at: value } })} />
    <${Button} kind="ghost" size="small" icon="x" tip="Show the whole box" onClick=${() => setView({ cut: null })} /></div>`;
}

export function OptionsBar() {
  const now = fitting.value, model = info.value; if (!now) return html`<div class="stage-bar"></div>`;
  const lattice = !ui.value.network;   // the choices on the right are about the picture of the lattice
  return html`<div class=${`stage-bar ${MODES.filter((m) => m.when(model)).length > 4 ? 'many' : ''}`}><${Modes} now=${now} model=${model} />${lattice && html`<${Choice} now=${now} model=${model} />`}<span class="grow"></span>${lattice && html`
    <${Overlay} now=${now} model=${model} />
    ${now.d === 3 && html`<button type="button" class="tool" aria-pressed=${!!now.cut} data-tip="Cut the box open and look inside" onClick=${() => setView({ cut: now.cut ? null : { axis: 'y', at: Math.floor(model.dims[1] / 2) } })}><${Icon} name="box" size=${15} /><span>Cut</span></button>`}
    <${Settings} now=${now} model=${model} />
    <button type="button" class="tool" aria-label="Fit" disabled=${fitted.value} data-tip="Show the whole lattice (double click)" onClick=${() => stage.fit()}><${Icon} name="maximize" size=${15} /></button>`}</div>`;
}
