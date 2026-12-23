// "Look at a node": the node under the magnifier, what is in its channels, what a rule can sense there,
// and what a node and a channel are. It stays open and follows the run.
import { html, useState, useEffect, useRef } from '../../lib.js';
import { doc, info } from '../../store.js';
import { send } from '../../connection.js';
import { Button, formatNumber } from '../../ui.js';
import { Icon } from '../../icons.js';
import { stage } from '../stage.js';
import { inspected, active, anatomy } from './state.js';
import { mark } from './marks.js';
import { NodeDrawing, channelText } from './nodedrawing.js';
import { beside, directionName, nodeCount, nodeName } from './geometry.js';
import { senses, speciesOf } from './sensing.js';

const EVERY = 110;           // ms between two drawings while the model runs
const WIDTH = 254;          // px, as in tools.css
const ASK = 260;             // ms between two questions to the server (labels, traits, fields)

/** The frame on view, at most every EVERY ms. */
function useShownFrame() {
  const [frame, setFrame] = useState(stage.shown.value);
  useEffect(() => {
    let timer = 0, last = 0;
    const update = () => { timer = 0; last = performance.now(); setFrame(stage.shown.value); };
    const end = stage.shown.subscribe((value) => { if (value && !timer) timer = setTimeout(update, Math.max(0, EVERY - (performance.now() - last))); });
    return () => { end(); clearTimeout(timer); };
  }, []);
  return frame;
}

/** What the server knows beyond the counts: labels, traits and fields of the node; null for a past frame. */
function useDetails(node, frame, wantsIt) {
  const [details, setDetails] = useState(null);
  const asked = useRef({ at: 0, timer: 0, busy: false });
  useEffect(() => {
    if (!wantsIt || !frame || frame.past) { setDetails(null); return undefined; }
    let alive = true;
    const state = asked.current;
    const ask = async () => {
      state.at = performance.now();
      try { const answer = await send('inspect', { node }); if (alive) setDetails({ ...answer, node }); } catch { if (alive) setDetails(null); }
    };
    clearTimeout(state.timer);
    state.timer = setTimeout(ask, Math.max(0, ASK - (performance.now() - state.at)));
    return () => { alive = false; };
  }, [node, frame, wantsIt]);
  return details?.node === node ? details : null;
}

const Arrow = ({ vector }) => {
  const length = Math.hypot(...vector);
  if (length < 1e-6) return html`<span class="hint">none</span>`;
  if (vector.length > 2) return html`<span class="num">${directionName(vector.map((v) => (Math.abs(v) > 0.38 * length ? v : 0)))}</span>`;
  return html`<svg class="mini-arrow" width="16" height="16" viewBox="-8 -8 16 16" role="img" aria-label=${directionName(vector)}>
    <path d="M -6 0 H 5 M 1.5 -3.5 L 5.5 0 L 1.5 3.5" transform=${`rotate(${(-Math.atan2(vector[1] ?? 0, vector[0]) * 180) / Math.PI})`} /></svg>`;
};

const Row = ({ label, tip, children }) => html`<div class="sense" data-tip=${tip}><span>${label}</span><b class="num">${children}</b></div>`;

/** The cells of an identity-based model, with their traits. `cells`: `[{label, species, channel, traits: {}}]`. */
function Cells({ cells, names, info: lattice }) {
  const traits = [...new Set(cells.flatMap((cell) => Object.keys(cell.traits || {})))];
  const where = (channel) => (channel < lattice.velocitychannels ? directionName(lattice.c[channel]) : 'resting');
  return html`<div class="cells-table scroll"><table><thead><tr><th data-tip="The number of this cell in the run">Cell</th><th>${lattice.n_species > 1 ? 'Type, channel' : 'Channel'}</th>
      ${traits.map((name) => html`<th class="r">${name}</th>`)}</tr></thead>
    <tbody>${cells.slice(0, 60).map((cell) => html`<tr key=${cell.label}><td class="num">${cell.label ?? ''}</td>
      <td>${names[cell.species ?? 0] && lattice.n_species > 1 ? html`<i class="dot" style=${{ background: names[cell.species ?? 0].color }}></i>` : null}${where(cell.channel)}</td>
      ${traits.map((name) => html`<td class="r num">${typeof cell.traits[name] === 'number' ? formatNumber(cell.traits[name], 3) : String(cell.traits[name] ?? '')}</td>`)}</tr>`)}</tbody></table>
    ${cells.length > 60 && html`<p class="hint">and ${cells.length - 60} more</p>`}</div>`;
}

function Explanation({ lattice }) {
  const [open, setOpen] = useState(() => localStorage.getItem('studio.node-help') === '1');
  const toggle = () => { localStorage.setItem('studio.node-help', open ? '0' : '1'); setOpen(!open); };
  const { velocitychannels: V, restchannels: R, volume_exclusion: hard } = lattice;
  return html`<div class="explain"><button type="button" class="explain-head" aria-expanded=${open} onClick=${toggle}><${Icon} name="chevron-right" size=${13} class="chevron" />What am I looking at?</button>
    ${open && html`<div class="explain-body">
      <p><b>A node</b> is one place of the lattice. Cells on the same node are at the same place and can act on each other.</p>
      <p><b>A channel</b> is where a cell sits on its node. ${V} channels point to the ${V} neighbours: a cell in one of them moves that way when the time step ends.
        ${R ? ` ${R === 1 ? 'The rest channel holds' : `The ${R} rest channels hold`} cells that stay.` : ' There is no rest channel here: every cell moves.'}
        ${hard ? ' Each channel has room for one cell of a type.' : ' A channel can hold any number of cells.'}</p>
      <p><b>Rules</b> decide in every step which cells divide, die or change, and into which channels they go.</p></div>`}</div>`;
}

export function Inspector() {
  const node = inspected.value, lattice = info.value, frame = useShownFrame();
  const [hovered, setHovered] = useState(null);
  const S = lattice?.n_species ?? 1, detailed = !!lattice && node !== null && (lattice.identity_based || lattice.fields.length > 0);
  const details = useDetails(node, frame, detailed);
  const fits = frame && lattice && node !== null && frame.counts && frame.counts.length === nodeCount(lattice.dims) * S * lattice.K && node < nodeCount(lattice.dims);
  useEffect(() => { if (lattice && node !== null && node >= nodeCount(lattice.dims)) inspected.value = null; }, [lattice, node]);
  useEffect(() => {   // the node stays marked on the lattice as long as the panel is open
    if (node === null) return undefined;
    mark('inspector', [node]);
    return () => mark('inspector', null);
  }, [node]);
  const [left, setLeft] = useState(false);
  useEffect(() => {   // the panel makes way for the node that it describes
    if (node === null) return undefined;
    const makeWay = () => {
      const at = stage.nodeCenter(node), width = stage.element?.clientWidth; if (!at || !width) return;
      const room = at.size / 2 + 6, onLeft = at.x - room < 54 + WIDTH, onRight = at.x + room > width - WIDTH - 8;
      setLeft((now) => (now ? !onLeft || onRight : onRight && !onLeft));
    };
    makeWay(); const timer = setInterval(makeWay, 250);        // also when the view is moved or zoomed
    return () => clearInterval(timer);
  }, [node]);
  if (node === null || !lattice) return null;
  const close = () => { inspected.value = null; if (active.value === 'inspect') active.value = 'pointer'; };
  const names = speciesOf(doc.value, S), colours = names.map((item) => item.color), size = S * lattice.K;
  const counts = (index) => frame.counts.subarray(index * size, (index + 1) * size);
  const sense = fits ? senses(frame, lattice, node) : null, solid = lattice.dims.length > 2;
  const move = (event) => {   // the arrow keys walk over the lattice
    const next = event.target.matches('input, select') ? null : beside(node, event.key, lattice.dims, event.shiftKey ? 5 : 1);
    if (next === null) return;
    event.preventDefault(); event.stopPropagation(); inspected.value = next;
  };
  const fields = Object.entries(details?.fields ?? Object.fromEntries(Object.entries(frame?.fields ?? {}).map(([name, { data, shape }]) => {
    const per = shape.length > lattice.dims.length ? shape.at(-1) : 1;
    return [name, per === 1 ? data[node] : [...data.slice(node * per, (node + 1) * per)]];
  })));
  const cells = details?.cells;
  return html`<section class=${`tool-panel inspector over ${left ? 'left' : ''}`} aria-label="Node" tabindex="-1" onKeyDown=${move}>
    <header><${Icon} name="scan-eye" size=${16} /><h3>Node <span class="num">${nodeName(node, lattice.dims)}</span></h3>
      <${Button} kind="ghost" size="small" icon="x" tip="Close" onClick=${close} /></header>
    <div class="tool-body scroll">
    ${!fits ? html`<p class="hint">Waiting for the first picture…</p>` : html`
      ${solid ? html`<${ChannelList} lattice=${lattice} counts=${counts(node)} names=${names} />`
        : html`<${NodeDrawing} info=${lattice} index=${node} counts=${counts} colours=${colours} hovered=${hovered} onHover=${setHovered} onPick=${(next) => { inspected.value = next; }} size=${224} />`}
      ${!solid && html`<p class="caption" aria-live="polite">${hovered ? channelText({ info: lattice, index: node, counts, names: names.map((item) => item.name), ...hovered })
        : sense.around ? 'Point at a channel to read it, click a neighbour to go there. Bright cells around arrive here when the cells move next.' : 'Point at a channel to read it, click a neighbour to go there.'}</p>`}
      <div class="tallies"><div><b class="num">${sense.cells}</b><span>${sense.cells === 1 ? 'cell' : 'cells'} here</span></div>
        <div><b class="num">${sense.moving}</b><span>moving</span></div><div><b class="num">${sense.resting}</b><span>resting</span></div></div>
      ${S > 1 && html`<div class="species-row">${names.map((item, i) => html`<span key=${i}><i class="dot" style=${{ background: item.color }}></i>${item.name} <b class="num">${sense.perSpecies[i]}</b></span>`)}</div>`}
      <h4>What a rule can sense here</h4>
      <div class="senses">
        <${Row} label=${lattice.volume_exclusion ? 'Channels taken' : 'Crowding'} tip=${lattice.volume_exclusion ? 'How full the node is. Growth often slows down as the channels fill up.' : 'Cells here compared with the capacity of the model, the number at which it counts as crowded.'}>
          ${lattice.volume_exclusion ? `${sense.occupied} of ${sense.channels}` : `${sense.cells} of ${lattice.capacity}`}<//>
        <${Row} label="Cells on the neighbours" tip="Cells on the neighbouring nodes together. Adhesion and density cues count them.">${sense.around}<//>
        <${Row} label="Neighbours move" tip="The direction in which the cells around move on the whole. Cells that align turn towards it."><${Arrow} vector=${sense.headingAround} /><//>
        <${Row} label="More cells towards" tip="The direction in which the cell density rises. Adhesion follows it; repulsion goes the other way."><${Arrow} vector=${sense.uphill} /><//>
        ${fields.map(([name, value]) => html`<${Row} key=${name} label=${name} tip=${`The value of the field “${name}” at this node`}>${Array.isArray(value) ? html`<${Arrow} vector=${value} />` : formatNumber(value, 3)}<//>`)}
      </div>
      ${lattice.identity_based && (frame.past || anatomy.value ? html`<p class="hint">Labels and traits of the cells are shown for the present step.</p>` : cells?.length ? html`<h4>Cells and their traits</h4><${Cells} cells=${cells} names=${names} info=${lattice} />`
        : cells ? html`<p class="hint">No cells here at the moment.</p>` : null)}
      <${Explanation} lattice=${lattice} />`}</div></section>`;
}

/** 3D: the channels as a list, the occupied ones first. */
function ChannelList({ lattice, counts, names }) {
  const { K, velocitychannels: V, n_species: S, c } = lattice, taken = [];
  for (let s = 0; s < S; s += 1) for (let i = 0; i < K; i += 1) if (counts[s * K + i]) taken.push({ s, i, n: counts[s * K + i] });
  return html`<div class="channel-list">${Array.from({ length: K }, (_, i) => {
    const here = taken.filter((item) => item.i === i);
    return html`<div key=${i} class=${here.length ? 'full' : ''}><span class="num">${i < V ? directionName(c[i]) : 'rest'}</span>
      ${here.map(({ s, n }) => html`<i class="dot" data-tip=${`${n} ${names[s].name}`} style=${{ background: names[s].color }}></i>${n > 1 ? html`<b class="num">${n}</b>` : null}`)}</div>`;
  })}</div>`;
}

/** Look at the node under the pointer; without cells there, still a node worth seeing. */
export const inspectTool = {
  name: 'inspect', cursor: 'crosshair',
  down(node) { if (node !== null) inspected.value = node; },
  move(node) { if (node !== null) inspected.value = node; },
  up() {}, hover() {},
};
