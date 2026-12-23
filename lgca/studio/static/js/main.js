// Starts the window: catalogue, first document, connection.
import { html, render } from './lib.js';
import { connect, loadCatalogue } from './connection.js';
import { openDocument, setUi } from './store.js';
import { App, StartFailed } from './app/app.js';
import { openFirst, startAutosave } from './app/autosave.js';
import { playSoon } from './app/actions.js';
import { welcomeSeen } from './app/welcome.js';

const root = document.getElementById('app');
render(html`<${App} />`, root);
const parameters = new URLSearchParams(location.search);
const welcome = parameters.has('welcome');   // asked for once: a reload brings the model back without it
if (parameters.has('token') || welcome) { for (const name of ['token', 'welcome']) parameters.delete(name); history.replaceState(null, '', `${location.pathname}${parameters.size ? `?${parameters}` : ''}`); }
try {
  await loadCatalogue();
  let first = false;
  if (window.studioStart) openDocument(await window.studioStart()); else ({ first } = await openFirst());
  startAutosave();
  // browsers that are driven by a program (tests) meet the window without the welcome page
  if (welcome || (!welcomeSeen() && !navigator.webdriver)) {
    setUi({ dialog: 'welcome' });
    if (first) playSoon();   // something moves behind it
  }
  connect();
} catch (error) {
  render(html`<${StartFailed} error=${error} />`, root);
  throw error;
}
