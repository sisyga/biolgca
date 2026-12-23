// Setup: the lattice - geometry, size and what happens at the edges.
import { html, useState } from '../lib.js';
import { catalogue } from '../store.js';
import { Section, Field, NumberField, Button, Note } from '../ui.js';
import { Icon } from '../icons.js';
import { Choices } from './controls.js';
import { Problems } from './problems.js';
import { NodePicture, BoundaryPicture } from './pictures.js';
import { GEOMETRIES, BOUNDARIES, dimsOf, nodesOf, channelCount, change, count } from './model.js';

const described = (list, value) => catalogue.value?.[list]?.find((item) => item.value === value) ?? {};
export const geometryLabel = (value) => described('geometries', value).label ?? GEOMETRIES[value]?.label ?? value;
export const boundaryLabel = (value) => described('boundaries', value).label ?? BOUNDARIES[value]?.label ?? value;

/** Sizes that suit another geometry: the same number of axes keeps the size. */
function dimsFor(geometry, space) {
  const target = GEOMETRIES[geometry], now = dimsOf(space);
  if (target.d === now.length) return now;
  return described('geometries', geometry).default_dims ?? target.default;
}

export function LatticeSection({ model }) {
  const { space } = model, dims = dimsOf(space), geometry = GEOMETRIES[space.geometry];
  const [linked, setLinked] = useState(() => dims.every((n) => n === dims[0]));
  const nodes = nodesOf(space), channels = nodes * channelCount(model) * model.state.n_species;
  const slow = channels > (model.state.identity_based ? 250000 : 500000);
  const setGeometry = (value) => change(`Lattice: ${geometryLabel(value)}`, ({ model: next }) => { next.space.dims = dimsFor(value, space); next.space.geometry = value; });
  const resize = (axis, size) => change('Lattice size', ({ model: next }) => {
    next.space.dims = dims.map((n, i) => (i === axis ? size : linked ? Math.max(1, Math.min(geometry.max, Math.round((n * size) / dims[axis]))) : n));
  });
  const all = (size) => change('Lattice size', ({ model: next }) => { next.space.dims = dims.map(() => size); });
  const summary = `${geometryLabel(space.geometry)}, ${dims.join(' × ')}, ${boundaryLabel(space.boundary).toLowerCase()}`;
  const link = html`<button type="button" class="su-link-axes" aria-pressed=${linked} aria-label="Keep the proportions" data-tip=${linked ? 'The proportions stay the same. Click to change each side alone.' : 'Each side changes alone. Click to keep the proportions.'} onClick=${() => setLinked(!linked)}><${Icon} name=${linked ? 'link' : 'unlink-2'} size=${13} /></button>`;
  return html`<${Section} id="setup.lattice" title="Lattice" summary=${summary}>
    <${Problems} at=${/^(model\.)?space/} />
    <${Choices} label="Geometry" value=${space.geometry} columns=${5} onChange=${setGeometry} class="su-geometries"
      options=${Object.entries(GEOMETRIES).map(([value, item]) => ({ value, label: value === 'moore' ? 'Diagonals' : geometryLabel(value), help: described('geometries', value).help ?? item.help,
        picture: html`<${NodePicture} geometry=${value} size=${44} titles=${false} />` }))} />
    <p class="hint">${described('geometries', space.geometry).help ?? geometry.help}</p>
    <div class="field"><div class="label"><span>Size in nodes</span></div>
      <div class="su-dims">${dims.map((n, axis) => html`${axis > 0 && (dims.length > 2 || axis > 1 ? html`<span class="su-times">×</span>` : link)}
        <label><span>${geometry.axes[axis]}</span><${NumberField} integer value=${n} min=${2} max=${geometry.max} step=${axis === 1 && space.geometry === 'hex' && space.boundary === 'periodic' ? 2 : 1} aria-label=${geometry.axes[axis]} onChange=${(size) => resize(axis, size)} /></label>`)}
        ${dims.length > 2 && link}
      </div>
      <div class="row su-sizes">${['Small', 'Medium', 'Large'].map((name, index) => { const size = geometry.sizes[index]; return html`
        <${Button} size="small" active=${dims.every((n) => n === size)} tip=${dims.map(() => size).join(' × ')} onClick=${() => all(size)}>${name}<//>`; })}
        <span class="hint num su-nodes">${count(nodes)} nodes</span></div>
    </div>
    ${slow && html`<${Note} level="warning">This is a large lattice: expect about ten steps per second or fewer. Build and test the model on a small one, then enlarge it.<//>`}
    <${Field} label="At the edges" help="What happens to a cell that moves over the edge of the lattice.">
      <${Choices} label="At the edges" value=${space.boundary} columns=${space.boundary === 'inflow' ? 4 : 3} class="su-boundaries"
        onChange=${(value) => change(`Edges: ${boundaryLabel(value).toLowerCase()}`, ({ model: next }) => { next.space.boundary = value; })}
        options=${[...Object.keys(BOUNDARIES), ...(space.boundary === 'inflow' ? ['inflow'] : [])].map((value) => ({ value, label: value === 'inflow' ? 'Inflow' : boundaryLabel(value), help: described('boundaries', value).help ?? BOUNDARIES[value]?.help,
          picture: html`<${BoundaryPicture} boundary=${value} width=${66} />` }))} />
    <//>
  <//>`;
}
