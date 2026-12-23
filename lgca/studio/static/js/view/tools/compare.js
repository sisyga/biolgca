// A kept state beside the present one: the same part of the lattice, with the same colours, drawn anew when the view
// changes. Holding the button puts it in the place of the present one, to see what is different.
import { html, useEffect, useRef, useState } from '../../lib.js';
import { info, view, series } from '../../store.js';
import { Button } from '../../ui.js';
import { Icon } from '../../icons.js';
import { stage } from '../stage.js';
import { anatomy } from './state.js';
import { compared, lookAt } from './past.js';

const WIDTH = 300, spaced = (n) => Math.round(n).toLocaleString('en').replace(/,/g, '\u202f');

export function Compare() {
  const kept = compared.value, box = useRef(null), [held, setHeld] = useState(false), [, redraw] = useState(0);
  useEffect(() => {
    if (!kept) return undefined;
    let timer = 0, drawn = '', alive = true;
    const draw = () => {
      if (!alive) return;
      const at = stage.whereabouts(), now = JSON.stringify([view.value, at.x, at.y, at.scale, at.fitted, at.turned, info.value?.run]);
      if (now !== drawn) {
        drawn = now;
        try {
          const ratio = Math.min(2, devicePixelRatio || 1), job = stage.begin({ width: Math.round(WIDTH * ratio), factor: 0.75 * ratio, legend: false });
          try { const canvas = job.draw(kept.frame); canvas.setAttribute('role', 'img'); canvas.setAttribute('aria-label', `The lattice at step ${kept.step}`); box.current?.replaceChildren(canvas); } finally { job.end(); }
        } catch { box.current?.replaceChildren('The kept state belongs to another lattice.'); }
      }
      redraw((n) => n + 1); timer = setTimeout(draw, 400);
    };
    draw();
    return () => { alive = false; clearTimeout(timer); };
  }, [kept]);
  useEffect(() => { if (!held) return undefined; stage.show(kept.frame); return () => stage.show(null); }, [held]);
  if (!kept || !info.value || anatomy.value) return null;
  const at = (step) => { const i = series.steps.indexOf(step); return i < 0 ? null : series.values.cells?.[i] ?? null; };
  const then = at(kept.step), now = series.values.cells?.at(-1), present = series.steps.at(-1) ?? 0;
  return html`<section class="tool-panel compare over" aria-label="Compare with a kept state">
    <header><${Icon} name="columns-2" size=${16} /><h3>Kept state, step <span class="num">${spaced(kept.step)}</span></h3><${Button} kind="ghost" size="small" icon="x" tip="Close" onClick=${() => { compared.value = null; }} /></header>
    <div class="compare-picture" ref=${box}></div>
    <div class="tool-body">${then !== null && now !== undefined && html`<p class="caption num">${spaced(then)} cells then, ${spaced(now)} at step ${spaced(present)}${then && now !== then ? `: ${now > then ? '+' : '−'}${spaced(Math.abs(((now - then) / then) * 100))} %` : ''}</p>`}
      <div class="row"><${Button} size="small" icon="eye" tip="While you hold it, the lattice shows the kept state in place of the present one" onPointerDown=${(event) => { event.currentTarget.setPointerCapture(event.pointerId); setHeld(true); }} onPointerUp=${() => setHeld(false)} onPointerCancel=${() => setHeld(false)}
          onKeyDown=${(event) => { if (event.key === 'Enter') setHeld(true); }} onKeyUp=${() => setHeld(false)}>Hold to swap<//>
        <${Button} size="small" icon="bookmark" tip="Show it on the lattice; from there the run can be continued" onClick=${() => lookAt(kept.step)}>Go there<//></div></div></section>`;
}
