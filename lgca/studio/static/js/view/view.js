// The lattice view as a component: the bar with its settings, the lattice, and the line below it with the
// node under the pointer and the legend.
import { html, useRef, useEffect, useState } from '../lib.js';
import { info, problems, status, ui, view } from '../store.js';
import { Empty } from '../ui.js';
import { mountStage, trouble } from './stage.js';
import { OptionsBar, CutSlider } from './options.js';
import { Legend } from './legend.js';
import { Readout } from './readout.js';
import { NetworkView } from './network.js';
import { paper, fitting } from './look.js';

/** The tools of js/view/tools, once they are loaded; the lattice does not wait for them. */
function useTools() {
  const [tools, setTools] = useState(null);
  useEffect(() => { import('./tools/tools.js').then((module) => setTools(module), (error) => console.error('tools', error)); }, []);
  return tools;
}

function Notice() {
  if (trouble.value === 'webgl') {
    return html`<div class="stage-notice"><${Empty} icon="triangle-alert" title="This browser cannot draw the lattice"><p>The view needs WebGL 2. Use a current Firefox, Chrome, Edge or Safari, and switch on “hardware acceleration” in its settings. The model runs all the same, and its measurements are plotted.</p><//></div>`;
  }
  if (trouble.value === 'lost') return html`<div class="stage-notice"><${Empty} icon="refresh-cw" title="The graphics card was reset"><p>The picture comes back in a moment.</p><//></div>`;
  if (info.value) return null;
  const error = problems.value.find((p) => p.level === 'error');
  if (error) return html`<div class="stage-notice"><${Empty} icon="triangle-alert" title="The model does not run yet"><p>${error.message}</p><//></div>`;
  return html`<div class="stage-notice"><p>${status.value.connected ? 'Building the model…' : 'Connecting to the model…'}</p></div>`;
}

export function StageView() {
  const element = useRef(null), canvas = useRef(null), layer = useRef(null), tools = useTools();
  useEffect(() => mountStage(element.current, canvas.current, layer.current), []);
  const light = paper.value, now = fitting.value;
  return html`<section class="stage" data-ground=${light ? 'bright' : 'dark'} data-painted=${light && view.value.background !== 'bright'} data-drawing=${!!ui.value.drawing} aria-label="Lattice">
    <${OptionsBar} />
    <div class="stage-field" ref=${element}>
      <canvas class="lattice" ref=${canvas} tabindex="0" role="img" aria-label=${now ? `The lattice, shown as ${now.mode}. Arrow keys move the view, plus and minus zoom, 0 shows all.` : 'The lattice'}></canvas>
      <canvas class="layer" ref=${layer} aria-hidden="true"></canvas>
      <${Notice} />
      ${tools?.ToolBar && html`<${tools.ToolBar} />`}
      ${tools?.ToolPanels && html`<${tools.ToolPanels} />`}
      <${CutSlider} />
    </div>
    <div class="stage-foot"><${Readout} /><${Legend} /></div>
    ${ui.value.network && info.value && html`<${NetworkView} />`}
  </section>`;
}

