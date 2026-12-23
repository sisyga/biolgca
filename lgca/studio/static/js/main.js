import { html, render } from './lib.js';
import { api, connect, loadCatalogue } from './connection.js';
import { openDocument } from './store.js';
import { App } from './app/app.js';

const root = document.getElementById('app');
render(html`<${App} />`, root);
const parameters = new URLSearchParams(location.search);
if (parameters.has('token')) { parameters.delete('token'); history.replaceState(null, '', `${location.pathname}${parameters.size ? `?${parameters}` : ''}`); }
try {
  await loadCatalogue();
  if (window.studioStart) openDocument(await window.studioStart());
  else openDocument(await api('start'));
  connect();
} catch (error) {
  root.textContent = `biolgca Studio could not start: ${error.message}`;
  throw error;
}
