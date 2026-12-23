// The menu of designs: each is shown as a small window in its own colours. A click changes the design and leaves the
// menu open, so that one can try several.
import { html } from '../lib.js';
import { ui } from '../store.js';
import { Button, Popover } from '../ui.js';
import { setTheme } from './actions.js';
import { THEMES, themeOf } from './themes.js';

/** Bar, panel with an accent, lattice with three cells. */
const Miniature = ({ theme }) => html`<span class="theme-mini" data-theme=${theme.name} aria-hidden="true"><i class="bar"></i><i class="side"><b></b><b></b><em></em></i>
  <i class="field" data-theme=${theme.centre ?? theme.name}><u style="background:var(--cell-1)"></u><u style="background:var(--cell-2)"></u><u style="background:var(--cell-3)"></u></i></span>`;

/** The arrow keys go through the designs, as in every group of radio buttons. */
function walk(event) {
  const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[event.key]; if (!step) return;
  const all = [...event.currentTarget.querySelectorAll('[role=radio]')], next = all[(all.indexOf(document.activeElement) + step + all.length) % all.length];
  event.preventDefault(); next.focus(); next.click();
}

export function ThemeMenu() {
  const now = themeOf(ui.value.theme), groups = [...new Set(THEMES.map((theme) => theme.group))];
  return html`<${Popover} align="end" class="theme-menu" button=${({ open, toggle }) => html`<${Button} kind="ghost" icon="palette" tip=${open ? undefined : `Design: ${now.label} (T: light or dark)`} aria-label="Design" aria-expanded=${open} onClick=${toggle} />`}>
    <div role="radiogroup" aria-label="Design" onKeyDown=${walk}>${groups.map((group) => html`<h3>${group}</h3><div class="theme-grid">${THEMES.filter((theme) => theme.group === group).map((theme) => html`
      <button type="button" role="radio" key=${theme.name} aria-checked=${theme === now} tabindex=${theme === now ? 0 : -1} onClick=${() => setTheme(theme.name)}><${Miniature} theme=${theme} /><span>${theme.label}${theme.note && html`<small>${theme.note}</small>`}</span></button>`)}</div>`)}</div><//>`;
}
