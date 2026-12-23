import { html } from '../lib.js';
import { ui, status, info, doc, problems, frame } from '../store.js';
import { togglePlay, step, reset } from '../connection.js';
import { Button, Toasts, Tooltips, Confirm } from '../ui.js';
import { lazy } from './lazy.js';

const StageView = lazy(() => import('../view/view.js'), 'StageView');
const RulesPanel = lazy(() => import('../rules/rules.js'), 'RulesPanel');
const SetupPanel = lazy(() => import('../setup/setup.js'), 'SetupPanel');
const PlotsPanel = lazy(() => import('../plots/plots.js'), 'PlotsPanel');
const Builder = lazy(() => import('../blocks/builder.js'), 'Builder');

export function App() {
  document.documentElement.dataset.theme = ui.value.theme;
  if (!doc.value) return html`<p>Starting…</p>`;
  return html`<div style="display:grid;grid-template-columns:340px 1fr 320px;height:100vh">
    <div class="scroll"><${SetupPanel} /><${RulesPanel} /></div>
    <main><${Button} onClick=${togglePlay}>${status.value.playing ? 'Pause' : 'Play'}<//><${Button} onClick=${() => step()}>Step<//><${Button} onClick=${() => reset()}>Reset<//>
      step ${status.value.step} ${JSON.stringify(info.value?.family)} ${problems.value.map((p) => p.message).join('; ')}
      <${StageView} /></main>
    <${PlotsPanel} />${ui.value.builder && html`<${Builder} />`}</div><${Toasts} /><${Tooltips} /><${Confirm} />`;
}
