import { html } from '../lib.js';
import { frame } from '../store.js';
export function StageView() { return html`<pre>${frame.value ? `${frame.value.step}: ${frame.value.counts.reduce((a, b) => a + b, 0)} cells` : ''}</pre>`; }
