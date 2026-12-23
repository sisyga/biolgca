// The tab "Setup": where the model lives and how it starts. One section per part of the document.
import { html, useMemo } from '../lib.js';
import { doc, defaultSpecies } from '../store.js';
import { LatticeSection } from './lattice.js';
import { CellsSection, KindQuestion } from './cells.js';
import { StartSection } from './start.js';
import { FieldsSection } from './fields.js';
import { TraitsSection } from './traits.js';
import { RunSection, AboutSection } from './run.js';

export function SetupPanel() {
  return doc.value && html`<${Panel} document=${doc.value} />`;
}

function Panel({ document }) {
  const { model, studio } = document, n = model.state.n_species;
  const species = useMemo(() => Array.from({ length: n }, (_, index) => ({ ...defaultSpecies(index, n), ...studio.species?.[index] })), [studio.species, n]);
  return html`<div class="setup-panel">
    <${LatticeSection} model=${model} /><${CellsSection} model=${model} species=${species} /><${StartSection} model=${model} species=${species} />
    <${FieldsSection} model=${model} /><${TraitsSection} model=${model} /><${RunSection} model=${model} /><${AboutSection} document=${document} />
    <${KindQuestion} /></div>`;
}
