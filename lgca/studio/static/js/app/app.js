// The window as a whole: layout, dialogs, tour, messages. What it contains lives in the modules beside it.
import { html, useEffect } from '../lib.js';
import { ui, doc } from '../store.js';
import { Toasts, Tooltips, Confirm } from '../ui.js';
import { Window } from './layout.js';
import { Dialogs } from './dialogs.js';
import { Tour } from './tour.js';
import { LessonWatch } from '../lessons/panel.js';
import { themeOf } from './themes.js';
import { listenForShortcuts } from './shortcuts.js';

export function App() {
  document.documentElement.dataset.theme = themeOf(ui.value.theme).name;
  useEffect(() => listenForShortcuts(), []);
  const title = doc.value?.model.description.title;
  useEffect(() => { document.title = title ? `${title} – biolgca Studio` : 'biolgca Studio'; }, [title]);
  if (!doc.value) return html`<div class="starting" role="status"><img src="/static/icon.svg" alt="" width="56" height="56" /><span>Starting biolgca Studio…</span></div>`;
  return html`<${Window} /><${Dialogs} /><${Tour} /><${LessonWatch} /><${Toasts} /><${Tooltips} /><${Confirm} />`;
}

/** In place of the window when it cannot start. */
export function StartFailed({ error }) {
  const forbidden = error.status === 403;
  return html`<div class="starting failed" role="alert"><img src="/static/icon.svg" alt="" width="56" height="56" />
    <h1>${forbidden ? 'This address needs its token' : 'biolgca Studio could not start'}</h1>
    <p>${forbidden ? html`Open the full address that <code>biolgca studio</code> printed in the terminal, with <code>?token=…</code> at the end.` : html`Check that <code>biolgca studio</code> is still running in the terminal, then load this page again.`}</p>
    ${!forbidden && html`<p class="hint">${error.message}</p>`}
    <button type="button" class="btn primary large" onClick=${() => location.reload()}>Load again</button></div>`;
}
