// One plain sentence per rule with its present values, written by the server (`operators/describe`).
import { signal, effect } from '../lib.js';
import { doc } from '../store.js';
import { api } from '../connection.js';

/** Rule id -> sentence. */
export const sentences = signal({});

let timer = 0, asking = false, again = false, resting = 0, last = '';
effect(() => { if (doc.value) schedule(); });

function schedule() { if (!timer) timer = setTimeout(ask, 120); }

async function ask() {
  timer = 0;
  if (asking) { again = true; return; }
  if (Date.now() < resting || !doc.peek()) return;
  const { dynamics, state } = doc.peek().model, key = JSON.stringify([dynamics, state, doc.peek().studio.species]);
  if (key === last) return;
  asking = true;
  try {
    const answer = await api('operators/describe', { body: { document: doc.peek() } });
    last = key;
    sentences.value = Object.fromEntries(answer.filter((item) => item.summary).map((item) => [item.id, item.summary]));
  } catch (error) {
    if (error.status === 404 || error.status === 0 || error.status >= 500) resting = Date.now() + 20000;  // no such service: the catalogue's text stands in
  } finally {
    asking = false;
    if (again) { again = false; schedule(); }
  }
}
