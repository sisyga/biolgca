// The toolbox: categories with an icon and a line of explanation, and a flyout at a fixed scale in which
// every block is followed by what it does.
import { ICONS } from '../icons.js';
import { resolveColour } from './theme.js';

export function registerToolbox(Blockly) {
  const { registry, ToolboxCategory, VerticalFlyout } = Blockly;

  class StudioCategory extends ToolboxCategory {
    createIconDom_() {
      const icon = document.createElement('span');
      icon.className = 'studio-category-icon';
      icon.innerHTML = `<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICONS[this.toolboxItemDef_.icon] ?? ICONS.puzzle}</svg>`;
      return icon;
    }
    createLabelDom_(name) {
      const label = document.createElement('span');
      label.id = `${this.getId()}.label`; label.className = 'studio-category-label';
      label.append(name);
      return label;
    }
    createRowContainer_() {
      const row = super.createRowContainer_();
      if (this.toolboxItemDef_.studioHelp) row.dataset.tip = this.toolboxItemDef_.studioHelp;
      return row;
    }
    addColourBorder_() { this.rowDiv_.style.setProperty('--category', resolveColour(this.toolboxItemDef_.studioColour)); }
    getColour_() { return ''; }
    setSelected(selected) {
      this.rowDiv_?.classList.toggle('blocklyToolboxSelected', selected);
      this.htmlDiv_?.setAttribute('aria-selected', String(selected));
    }
  }
  registry.register(registry.Type.TOOLBOX_ITEM, ToolboxCategory.registrationName, StudioCategory, true);

  class StudioFlyout extends VerticalFlyout {
    getFlyoutScale() { return 0.92; }
    /** `workspace.flyoutLimit()` keeps the frame of an empty rule in sight; longer blocks are cut at the edge. */
    reflowInternal_() {
      super.reflowInternal_();
      const limit = this.targetWorkspace.flyoutLimit?.() ?? Infinity;
      if (this.width_ <= limit) return;
      this.width_ = limit;
      this.position();
      this.targetWorkspace.recordDragTargets();
    }
    layout_(contents) { super.layout_(contents); this.workspace_.scale = this.getFlyoutScale(); }
  }
  for (const kind of ['label', 'button']) {     // Blockly ignores the gap given with these
    const Inflater = registry.getClass(registry.Type.FLYOUT_INFLATER, kind);
    registry.register(registry.Type.FLYOUT_INFLATER, kind, class extends Inflater { gapForItem(state, gap) { return state.gap ?? gap; } }, true);
  }
  registry.register(registry.Type.FLYOUTS_VERTICAL_TOOLBOX, 'studio', StudioFlyout, true);
}
