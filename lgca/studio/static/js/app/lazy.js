import { html, useState, useEffect, useErrorBoundary } from '../lib.js';
import { Empty, Button } from '../ui.js';

/** A panel from its own module: `const Rules = lazy(() => import('../rules/rules.js'), 'RulesPanel')`.
 *  A panel that fails shows its error in its place, and the rest of the window goes on working. */
export function lazy(load, name) {
  let Panel = null;
  return function LazyPanel(props) {
    const [, loaded] = useState(0), [failed, setFailed] = useState(null);
    const [error, resetError] = useErrorBoundary((exc) => console.error(name, exc));
    useEffect(() => { if (!Panel) load().then((module) => { Panel = module[name]; loaded(1); }, (exc) => { console.error(name, exc); setFailed(exc); }); }, []);
    const wrong = error || failed;
    if (wrong) return html`<${Empty} icon="bug" title="This panel stopped"><p class="hint">${String(wrong.message || wrong)}</p>
      <${Button} size="small" onClick=${() => (failed ? location.reload() : resetError())}>Try again<//><//>`;
    return Panel ? html`<${Panel} ...${props} />` : null;
  };
}
