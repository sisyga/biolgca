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
  const shown = MODES.filter((m) => m.when(model)), network = !!ui.value.network;
  const go = (mode) => { setUi({ network: false }); setView({ mode }); };
  return html`<div class="modes" role="group" aria-label="View">${shown.map((m) => { const news = fresh.value.includes(m.value); return html`
    <button type="button" key=${m.value} aria-pressed=${!network && now.mode === m.value} class=${news ? 'fresh' : ''} aria-label=${news ? `${m.label}, new` : m.label} data-tip=${m.tip} onClick=${() => go(m.value)}>${m.label}</button>`; })}</div>
    <${Select} class="quiet modes-list" aria-label="View" value=${network ? null : now.mode} options=${[...(network ? [{ value: null, label: 'Network' }] : []), ...shown]} onChange=${(mode) => mode && go(mode)} />
    <button type="button" class="tool to-network" aria-pressed=${network} aria-label="Network" data-tip=${network ? 'Back to the lattice' : 'How cell types and fields interact'} onClick=${() => setUi({ network: !network, drawing: null })}><${Icon} name="waypoints" size=${15} /><span>Network</span></button>`;
}

/** The choice that belongs to the mode: colour of the cells, which cell type, which field or trait. */
function Choice({ now, model }) {
  const names = speciesList.value;
  if (now.mode === 'cells') {
    const value = now.colouring === 'trait' ? `trait:${now.trait}` : now.colouring;
    return html`<${Select} class="quiet" aria-label="Colour of the cells" value=${value}
      options=${[{ value: 'species', label: model.n_species > 1 ? 'By type' : 'One colour' }, { value: 'direction', label: now.d === 3 ? 'Arrows' : 'By direction' }, ...model.traits.map((t) => ({ value: `trait:${t}`, label: `By ${t}` }))]}
      onChange=${(v) => { const [kind, name] = v.split(/:(.*)/s); setView(kind === 'trait' ? { colouring: 'trait', trait: name } : { colouring: kind }); }} />`;
  }
  if (['density', 'flux', 'flow'].includes(now.mode) && model.n_species > 1) {
    return html`<${Select} class="quiet" aria-label="Cell types" value=${now.species} options=${[{ value: null, label: 'All types' }, ...names.map((s, i) => ({ value: i, label: s.name }))]} onChange=${(species) => setView({ species })} />`;
  }
  if (now.mode === 'field') return html`<${Select} class="quiet" aria-label="Field" value=${now.field} options=${model.fields.map((f) => ({ value: f.name, label: f.name }))} onChange=${(field) => setView({ field })} />`;
  if (now.mode === 'trait') return html`<${Select} class="quiet" aria-label="Trait" value=${now.trait} options=${model.traits} onChange=${(trait) => setView({ trait })} />`;
  return null;
}

/** What lies over the picture of a 2D lattice, or below its cells. */
function Overlay({ now, model }) {
  const field = model.fields.length > 0, below = field && now.mode !== 'field';
  const options = [{ value: 'none', label: 'None' }, now.mode !== 'flow' && { value: 'arrows', label: 'Arrows', tip: 'Net flux' }, below && { value: 'field', label: 'Field' }, field && { value: 'contours', label: 'Contours', tip: 'Lines of equal field value' }].filter(Boolean);
  if (now.d !== 2 || options.length < 2) return null;
  return html`<div class="group"><div class="label">Overlay</div><${Segmented} label="Overlay" value=${now.overlay} options=${options} onChange=${(overlay) => setView({ overlay })} />
    ${['field', 'contours'].includes(now.overlay) && model.fields.length > 1 && html`<${Select} aria-label="Field" value=${now.field} options=${model.fields.map((f) => f.name)} onChange=${(name) => setView({ field: name })} />`}</div>`;
}

function Colormaps({ now, model }) {
  const mode = now.mode === 'cells' ? (now.colouring === 'trait' ? 'trait' : now.overlay === 'field' ? 'field' : null) : now.mode;
  if (!mode || mode === 'species' || (mode === 'flux' && now.d === 2)) return null;
  const light = paper.value, current = colormapOf(view.value, mode, { d: now.d, species: now.species, S: model.n_species, paper: light });
  const tint = look.value.palette[now.species ?? 0] ?? parseColour('#3ddc84');
  const names = SEQUENTIAL.filter((name) => (name === 'glow' ? ['density', 'flow'].includes(mode) && (model.n_species === 1 || now.species !== null) : name === 'sides' ? mode === 'flux' && now.d === 1 : name === 'fluorescence' ? !['density', 'flow'].includes(mode) || model.n_species > 1 || now.species !== null : true));
  return html`<div class="group"><div class="label">Colours</div><div class="maps" role="radiogroup" aria-label="Colours">${names.map((name) => html`
    <button type="button" role="radio" key=${name} aria-checked=${name === current} data-tip=${COLORMAPS[name].help} onClick=${() => setView({ colormaps: { ...view.value.colormaps, [mode]: name } })}>
      <i style=${{ background: cssGradient(stops(name, { tint, paper: light })) }}></i>${COLORMAPS[name].label}</button>`)}</div></div>`;
}

function Settings({ now, model }) {
  const settings = view.value, on = (key) => (value) => setView({ [key]: value }), cells = now.mode === 'cells';
  return html`<${Popover} align="end" class="view-popover settings" button=${({ open, toggle }) => html`<button type="button" class="tool" aria-expanded=${open} aria-label="View options" data-tip=${open ? null : 'View options'} onClick=${toggle}><${Icon} name="sliders-horizontal" size=${15} /></button>`}>
    <div class="stack pad">
      <${Overlay} now=${now} model=${model} />
      <${Colormaps} now=${now} model=${model} />
      <div class="group"><div class="label">Background</div><${Segmented} label="Background" value=${settings.background} onChange=${on('background')}
        options=${[{ value: 'dark', label: 'Theme' }, { value: 'bright', label: 'White', tip: 'For print' }]} /></div>
      <div class="group switches">
        <${Switch} label="Axes" checked=${settings.axes !== false} onChange=${on('axes')} />
        ${now.d < 3 && now.mode !== 'flow' && (!cells || now.overlay === 'field') && html`<${Switch} label="Smooth" checked=${!!settings.smooth} onChange=${on('smooth')} help="Interpolated between nodes" />`}
        ${now.d === 3 && now.mode === 'density' && html`<${Switch} label="Cloud" checked=${!!settings.smooth} onChange=${on('smooth')} help="Density as mist" />`}
        ${now.d === 2 && cells && html`<${Switch} label="Empty channels" checked=${settings.channels !== false} onChange=${on('channels')} help="Rings, once you zoom in" />`}
        ${cells && html`<${Switch} label="Animate moves" checked=${settings.glide !== false} onChange=${on('glide')} />`}
        ${now.d === 3 && html`<${Switch} label="Rotate" checked=${!!settings.rotate} onChange=${on('rotate')} />`}
      </div></div><//>`;
}

const middleOf = (model, axis) => Math.floor(model.dims['xyz'.indexOf(axis)] / 2);
/** The slider that moves the cut, on the stage while there is one. */
export function CutSlider() {
  const now = fitting.value; if (!now?.cut) return null;
  const { axis, at } = now.cut, last = info.value.dims['xyz'.indexOf(axis)] - 1;
  return html`<div class="cut over"><${Segmented} label="Cut across" value=${axis} options=${['x', 'y', 'z'].map((value) => ({ value, label: value }))} onChange=${(next) => setView({ cut: { axis: next, at: middleOf(info.value, next) } })} />
    <${Slider} label="" name=${`Cut at ${axis}`} integer min=${0} max=${last} value=${at} hardMin=${0} hardMax=${last} onInput=${(value) => setView({ cut: { axis, at: value } })} />
    <${Button} kind="ghost" size="small" icon="x" tip="Close the cut" onClick=${() => setView({ cut: null })} /></div>`;
}

export function OptionsBar() {
  const now = fitting.value, model = info.value; if (!now) return html`<div class="stage-bar"></div>`;
  const lattice = !ui.value.network;   // the choices on the right are about the picture of the lattice
  return html`<div class="stage-bar"><${Modes} now=${now} model=${model} /><span class="grow"></span>${lattice && html`<${Choice} now=${now} model=${model} />
    ${now.d === 3 && html`<button type="button" class="tool" aria-pressed=${!!now.cut} data-tip="Look inside" onClick=${() => setView({ cut: now.cut ? null : { axis: 'y', at: middleOf(model, 'y') } })}><${Icon} name="box" size=${15} /><span>Cut</span></button>`}
    ${!fitted.value && html`<button type="button" class="tool" aria-label="Fit" data-tip="Show all (double click)" onClick=${() => stage.fit()}><${Icon} name="maximize" size=${15} /></button>`}
    <${Settings} now=${now} model=${model} />`}</div>`;
}
