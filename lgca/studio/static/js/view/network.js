// The network view: cell types and fields as nodes, what the rules make them do to each other as links. The server
// reads it from the rules (lgca/studio/network.py); here it is laid out and drawn over the lattice, which goes on below.
import { html, signal, effect, untracked, useEffect, useLayoutEffect, useMemo, useRef, useState } from '../lib.js';
import { doc, info, series, setUi, setView, status, ui } from '../store.js';
import { api } from '../connection.js';
import { Button, Empty, formatNumber } from '../ui.js';
import { showRule } from '../app/actions.js';
import { sentences } from '../rules/sentences.js';
import { active } from './tools/state.js';
import { paper } from './look.js';
import { arrange, links as routes } from './netlayout.js';

/** `{nodes, links}` of the present document, or null before the first answer. */
export const network = signal(null);
export const showNetwork = (shown = !ui.peek().network) => setUi({ network: shown, ...(shown ? { screen: ui.peek().screen, drawing: null } : {}) });

let timer = 0, asking = false, last = '';
async function ask() {
  timer = 0;
  if (asking || !doc.peek()) return;
  const document = doc.peek(), { dynamics, state } = document.model, key = JSON.stringify([dynamics, state.fields, state.n_species, document.studio.species]);
  if (key === last) return;
  asking = true;
  try { network.value = await api('network', { body: { document } }); last = key; } catch { /* the last one stays; the next change asks again */ } finally { asking = false; }
  if (doc.peek() !== document) timer ||= setTimeout(ask, 120);
}
effect(() => { if (ui.value.network && doc.value) timer ||= setTimeout(ask, untracked(() => (network.value ? 120 : 0))); });
// a tool is for the lattice
effect(() => { if (active.value !== 'pointer') untracked(() => { if (ui.value.network) showNetwork(false); }); });

/** Where the user put a node by hand: id -> parts of width and height. They hold while the model has these nodes. */
const placed = signal({});
let known = '';
effect(() => { const ids = network.value?.nodes.map((node) => node.id).join() ?? ''; if (ids !== known) { known = ids; placed.value = {}; } });

const colourOf = (node) => (node.kind === 'field' ? 'var(--fields)' : doc.value?.studio.species[node.index]?.color ?? 'var(--cell-1)');
/** How many cells of the type there are, or the mean of the field. */
function amount(node) {
  void series.version.value;
  const { values } = series, name = node.kind === 'field' ? `field:${node.name}` : info.value?.n_species > 1 ? `cells:${node.index}` : 'cells';
  const known = values[name] ?? (node.kind === 'cells' ? values[`cells:${node.name}`] : null), value = known?.at(-1);
  if (value === null || value === undefined) return '';
  return value >= 10000 ? `${formatNumber(value / 1000, 3)}k` : formatNumber(value, 3);
}
/** Show on the lattice what a node stands for. */
function look(node) {
  setUi({ network: false });
  if (node.kind === 'field') setView({ mode: 'field', field: node.name }); else setView(info.value?.n_species > 1 ? { mode: 'density', species: node.index } : { mode: 'cells' });
}

function Node({ node, at, lit, onLight, frame }) {
  const hold = useRef(null), colour = colourOf(node), number = amount(node);
  const down = (event) => { if (event.button) return; hold.current = { x: event.clientX, y: event.clientY, from: at, moved: false }; event.currentTarget.setPointerCapture(event.pointerId); };
  const move = (event) => {
    const start = hold.current; if (!start) return;
    const dx = event.clientX - start.x, dy = event.clientY - start.y; if (!start.moved && Math.hypot(dx, dy) < 4) return;
    start.moved = true;
    const part = (value, size) => Math.min(size - 36, Math.max(36, value)) / size;
    placed.value = { ...placed.value, [node.id]: { x: part(start.from.x + dx, frame.width), y: part(start.from.y + dy, frame.height) } };
  };
  const click = () => { const { moved } = hold.current ?? {}; hold.current = null; if (!moved) look(node); };
  return html`<div class=${`net-node ${node.kind} ${at.above ? 'above' : ''}`} style=${{ left: `${at.x}px`, top: `${at.y}px`, '--c': colour }}>
    <button type="button" class="net-disc" onPointerDown=${down} onPointerMove=${move} onPointerCancel=${() => { hold.current = null; }} onClick=${click}
      aria-label=${`${node.name}: show it on the lattice`} data-tip="Click: show it on the lattice. Drag: move it."><span class="num">${number}</span></button>
    <div class="net-text"><strong>${node.name}</strong>
      ${node.does.length > 0 && html`<ul>${node.does.map((item) => html`<li><button type="button" class=${`net-does ${item.off ? 'off' : ''} ${lit && lit !== item.rule ? 'dim' : ''}`} style=${{ '--g': `var(--${item.group})` }} data-tip=${told(item)}
        onMouseEnter=${() => onLight(item.rule)} onMouseLeave=${() => onLight(null)} onClick=${() => showRule(item.rule)}>${item.text}</button></li>`)}</ul>`}</div></div>`;
}
const told = (item) => `${sentences.value[item.rule] ?? 'Shows the rule'}${item.off ? ' A parameter is 0: nothing happens now.' : ''}`;

const keyOf = (link) => [link.from, link.to, link.into, link.text, link.rule].join(' ');
const GROUPS = { movement: 'movement', growth: 'growth', switching: 'switching', fields: 'fields', evolution: 'evolution', custom: 'other' };

export function NetworkView() {
  const root = useRef(null), [frame, setFrame] = useState(null), [lit, setLit] = useState(null), net = network.value;
  useLayoutEffect(() => {
    const size = () => setFrame({ width: root.current.clientWidth, height: root.current.clientHeight }), observer = new ResizeObserver(size);
    observer.observe(root.current); size(); return () => observer.disconnect();
  }, []);
  useEffect(() => () => setLit(null), [net]);
  const places = useMemo(() => net && frame && arrange(net.nodes, frame, placed.value), [net, frame, placed.value]);
  const drawn = useMemo(() => places && routes(net, places, frame), [places]);
  const groups = net ? Object.keys(GROUPS).filter((group) => [...net.links, ...net.nodes.flatMap((node) => node.does)].some((item) => item.group === group)) : [];
  return html`<section class=${`network ${status.value.playing ? 'running' : ''} ${paper.value ? 'paper' : ''}`} aria-label="Network of the model">
    <div class="net-field" ref=${root}>
      ${drawn && html`<svg width=${frame.width} height=${frame.height} aria-hidden="true">${drawn.map(({ link, path, head }) => html`
        <g key=${keyOf(link)} class=${`net-link ${link.kind} ${link.off ? 'off' : ''} ${lit ? (lit === link.rule ? 'lit' : 'dim') : ''}`} style=${{ '--g': `var(--${link.group})` }}><path class="line" d=${path} /><path class="head" d=${head} /></g>`)}</svg>
        ${net.nodes.map((node) => html`<${Node} key=${node.id} node=${node} at=${places[node.id]} lit=${lit} onLight=${setLit} frame=${frame} />`)}
        ${drawn.map(({ link, label }) => { const name = (id) => net.nodes.find((node) => node.id === id).name; return html`
          <button type="button" key=${keyOf(link)} class=${`net-label ${link.off ? 'off' : ''} ${lit && lit !== link.rule ? 'dim' : ''}`} style=${{ left: `${label.x}px`, top: `${label.y}px`, '--g': `var(--${link.group})` }}
            aria-label=${`${name(link.from)} ${link.text} ${link.into ? `the change from ${name(link.to)} into ${name(link.into)}` : name(link.to)}: show the rule`} data-tip=${told(link)} onMouseEnter=${() => setLit(link.rule)} onMouseLeave=${() => setLit(null)} onFocus=${() => setLit(link.rule)} onBlur=${() => setLit(null)}
            onClick=${() => showRule(link.rule)}>${link.text}</button>`; })}`}
      ${net && !net.links.length && !net.nodes.some((node) => node.does.length) && html`<div class="net-empty"><${Empty} icon="waypoints" title="No rules yet"><p>Add a rule, and what it does appears here.</p><//></div>`}
    </div>
    <footer class="net-key"><span><svg width="34" height="12" aria-hidden="true"><path class="line" d="M2 6H26" /><path class="head" d="M32 6l-8-4v8z" /></svg>becomes or makes</span>
      <span><svg width="34" height="12" aria-hidden="true"><path class="line dashed" d="M2 6H26" /><path class="head" d="M32 6l-8-4v8z" /></svg>influences</span>
      <span><svg width="34" height="12" aria-hidden="true"><path class="line dashed" d="M2 6H28" /><path class="bar" d="M30 1v10" /></svg>lowers</span>
      <i></i>${groups.map((group) => html`<span><b style=${{ background: `var(--${group})` }}></b>${GROUPS[group]}</span>`)}
      ${Object.keys(placed.value).length > 0 && html`<${Button} kind="ghost" size="small" icon="rotate-ccw" onClick=${() => { placed.value = {}; }}>Arrange again<//>`}</footer></section>`;
}
