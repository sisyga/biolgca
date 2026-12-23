// Panels from their own modules: one that fails leaves the rest of the window alone.
import { html, useState, useEffect, useErrorBoundary } from '../lib.js';
import { Empty, Button } from '../ui.js';

/** `const Rules = lazy(() => import('../rules/rules.js'), 'RulesPanel')`. A panel that fails shows its
 *  error in its place; with `{optional: true}` it stays away and only the console says why. */
export function lazy(load, name, { optional = false } = {}) {
  let Panel = null;
  return function LazyPanel(props) {
    const [, loaded] = useState(0), [failed, setFailed] = useState(null);
    const [error, resetError] = useErrorBoundary((exc) => console.error(name, exc));
    useEffect(() => {
      if (Panel) return;
      load().then((module) => {
        if (!module[name]) throw new Error(`${name} is not there yet`);
        Panel = module[name]; loaded(1);
      }).catch((exc) => { console[optional ? 'info' : 'error'](name, exc); setFailed(exc); });
    }, []);
    const wrong = error || failed;
    if (wrong && optional) return null;
    if (wrong) return html`<${Empty} icon="bug" title="This part of the window stopped"><p class="hint">${String(wrong.message || wrong)}</p>
      <${Button} size="small" onClick=${() => (failed ? location.reload() : resetError())}>Try again<//><//>`;
    return Panel ? html`<${Panel} ...${props} />` : null;
  };
}

/** An export of a module that may be missing: `await optional(() => import('../view/tools/media.js'), 'savePicture')`. */
export const optional = (load, name) => load().then((module) => module[name] ?? null, () => null);
