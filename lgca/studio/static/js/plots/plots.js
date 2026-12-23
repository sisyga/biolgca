// The panel "Measurements": what the model does over time, as small charts that share their time axis.
import { html, useState, useEffect, signal } from '../lib.js';
import { info, doc, ui, series, edit } from '../store.js';
import { sessionUrl, want } from '../connection.js';
import { Button, Popover, Segmented, Menu, Help, Empty, formatNumber } from '../ui.js';
import { Icon } from '../icons.js';
import { Timeline } from './timeline.js';
import { Histogram } from './histogram.js';
import { lineColour, css } from './colour.js';
import { SweepDialog } from './sweep.js';
import { job } from './sweepjob.js';
import { lookingBack } from '../view/tools/lookback.js';

const range = signal(0);  // 0: the whole run, else the last so many steps

/** The charts that this model offers: `{id, title, help, lines, spread, histogram}`. */
export function charts(model, species, theme) {
  if (!model) return [];
  const known = new Map(model.measures.map((item) => [item.name, item])), list = [], ink = css('--data');
  const label = (name) => known.get(name)?.label || name;
  if (model.n_species > 1) {
    list.push({ id: 'cells', title: 'Cells', whole: true, help: 'The number of cells of every type.', lines: Array.from({ length: model.n_species }, (_, i) => ({ name: `cells:${i}`, label: species[i]?.name || `type ${i + 1}`, colour: lineColour(species[i]?.color || '#888888', theme) })) });
  } else list.push({ id: 'cells', title: 'Cells', whole: true, help: known.get('cells')?.help || 'The number of cells on the lattice.', lines: [{ name: 'cells', label: 'cells', colour: lineColour(species[0]?.color || '#888888', theme) }] });
  for (const { name, help } of model.measures) {
    if (/^(cells(:.*)?|trait_sd:.*)$/.test(name)) continue;
    const trait = /^trait:(.*)/.exec(name)?.[1], spread = trait && known.has(`trait_sd:${trait}`) ? { name: `trait_sd:${trait}`, fill: css('--data-soft') } : null;
    list.push({ id: name, title: label(name), help, lines: [{ name, label: label(name), colour: ink }], spread, unit: known.get(name)?.unit });
  }
  list.push({ id: 'per-node', title: 'Cells per node', help: 'How crowded the nodes are: the share of the nodes that hold so many cells.', histogram: true, trait: null });
  for (const trait of model.traits) list.push({ id: `spread:${trait}`, title: `${trait} of the cells, now`, help: `How the trait ${trait} is spread over the cells.`, histogram: true, trait });
  return list;
}

/** Shown without a choice of the user: what the rules of this model can change. */
function usual(list, model, operators) {
  const offered = new Set(list.map((chart) => chart.id)), chosen = [], add = (...ids) => chosen.push(...ids.filter((id) => offered.has(id) && !chosen.includes(id)));
  const names = operators.filter((rule) => !rule._muted).flatMap((rule) => [rule.name, ...(rule.terms ?? []).map((term) => term.name), ...[rule, ...(rule.terms ?? [])].flatMap((item) => [...JSON.stringify(item.parameters?.program ?? '').matchAll(/"block":"(\w+)"/g)].map((found) => found[1]))]).join(' '),
    kinds = new Set(model.operators.map(({ kind }) => kind));
  if (kinds.has('birth_death') || kinds.has('phenotype_switch') || !operators.length) add('cells');
  add(...list.map((chart) => chart.id).filter((id) => /^(field|trait):/.test(id)).slice(0, 2));
  if (/align|nematic|persist|directed|guidance|cue_(keep|nematic|neighbours)|flux/.test(names)) add('alignment');
  if (kinds.has('phenotype_switch') || /rest_or_move|\bmove\b|resting|go_or/.test(names)) add('moving');
  add('per-node', 'cells');
  return chosen.slice(0, 4);
}

function Chart({ chart, onHide }) {
  const [at, setAt] = useState(null), [log, setLog] = useState(false);
  const past = lookingBack.value;              // the step that the lattice shows, if it is not the present one
  void (at === null && past === null && series.version.value);  // the numbers follow the run, unless the pointer or the time line reads the past
  const row = past === null ? -1 : series.steps.indexOf(past), step = at ? at.step : row < 0 ? null : past;
  const value = (line, i) => (at ? at.values[i] : series.values[line.name]?.at(row));
  const single = chart.lines?.length === 1;
  return html`<section class="plot" aria-label=${chart.title}>
    <div class="plot-head"><h3>${chart.title}</h3><${Help} text=${chart.help} />
      ${single && html`<span class="now">${formatNumber(value(chart.lines[0], 0), chart.whole ? 7 : 3)}</span>`}
      ${!single && html`<span class="now"></span>`}
      <${Menu} align="end" button=${({ toggle, open }) => html`<${Button} kind="ghost" size="small" icon="ellipsis" tip="Options of this chart" onClick=${toggle} aria-expanded=${open} />`} items=${[
        chart.lines && { label: log ? 'Linear axis' : 'Logarithmic axis', icon: 'chart-line', onClick: () => setLog(!log) },
        { label: 'Hide', icon: 'eye-off', onClick: onHide }]} /></div>
    ${chart.histogram ? html`<${Histogram} trait=${chart.trait} />` : html`
      ${!single && html`<div class="plot-legend">${chart.lines.map((line, i) => html`<span><i style=${{ background: line.colour }}></i>${line.label} <b>${formatNumber(value(line, i), 7)}</b></span>`)}</div>`}
      <${Timeline} lines=${chart.lines} spread=${chart.spread} whole=${chart.whole} unit=${chart.unit} last=${range.value} log=${log} onCursor=${(next) => setAt(next)} />
      <div class="plot-at">${step === null ? '' : `at step ${step}`}</div>`}</section>`;
}

export function PlotsPanel() {
  const [sweeping, setSweeping] = useState(false);
  const model = info.value, species = doc.value?.studio.species ?? [];
  const list = charts(model, species, ui.value.theme);
  const picked = doc.value?.studio.charts, shown = model ? (picked ?? usual(list, model, doc.value.model.dynamics.operators)) : [];
  const visible = list.filter((chart) => shown.includes(chart.id));
  const pick = (id, on) => edit(on ? 'Show a chart' : 'Hide a chart', (draft) => { draft.studio.charts = on ? [...shown, id] : shown.filter((item) => item !== id); });
  const trait = visible.find((chart) => chart.histogram && chart.trait)?.trait ?? null;
  useEffect(() => { want('plots', trait ? { trait_values: trait } : null); return () => want('plots', null); }, [trait]);
  return html`<div class="plots">
    <header><h2>Measurements</h2>
      <${Segmented} label="Steps shown" value=${range.value} onChange=${(value) => { range.value = value; }} options=${[{ value: 0, label: 'All', tip: 'The whole run' }, { value: 200, label: 'Last 200', tip: 'Only the last 200 steps' }]} />
      <${Popover} align="end" button=${({ toggle }) => html`<${Button} kind="ghost" icon="plus" tip="Choose what to measure" onClick=${toggle} />`}>${() => html`<div role="menu">
        ${list.map((chart) => html`<label class="menu-item" data-tip=${chart.help}><input type="checkbox" checked=${shown.includes(chart.id)} onChange=${(event) => pick(chart.id, event.target.checked)} /><span class="grow">${chart.title}</span></label>`)}</div>`}<//>
    </header>
    <div class="plot-list scroll">
      ${visible.map((chart) => html`<${Chart} key=${chart.id} chart=${chart} onHide=${() => pick(chart.id, false)} />`)}
      ${model && !visible.length && html`<${Empty} icon="chart-line" title="Nothing is measured"><p>Choose with + what to follow while the model runs.</p><//>`}
      ${model && html`<div class="plots-foot">
        <${Button} icon="chart-column" onClick=${() => setSweeping(true)}>Compare parameter values<//>
        ${job.value?.state === 'running' && html`<div class="sweep-chip hint num"><div class="progress"><i style=${{ width: `${(100 * job.value.done) / job.value.total}%` }}></i></div>${job.value.done} of ${job.value.total} runs</div>`}
        <a class="btn" href=${sessionUrl('timeseries.csv')} download><${Icon} name="download" />Save measurements (CSV)</a></div>`}
    </div>${sweeping && html`<${SweepDialog} onClose=${() => setSweeping(false)} />`}</div>`;
}
