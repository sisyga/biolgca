// The look of the blocks: a Blockly theme made of the colours of the design, and a
// renderer (zelos with smaller measures and our type). Blocks are tinted paper with a coloured edge rather
// than solid colour, so that long rules stay readable and calm.

import { themeOf } from '../app/themes.js';

const property = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

/** A colour of the catalogue (`#hex`, `var(--growth)`, `--growth` or `growth`) as #rrggbb. */
export function resolveColour(colour) {
  if (!colour) return property('--logic');
  if (colour.startsWith('#')) return colour;
  const name = /--[\w-]+/.exec(colour)?.[0] ?? `--${colour}`;
  const value = property(name);
  return value.startsWith('#') ? value : property('--logic');
}
const channels = (hex) => [1, 3, 5].map((start) => parseInt((hex.length === 4 ? `#${[...hex.slice(1)].map((c) => c + c).join('')}` : hex).slice(start, start + 2), 16));
/** `share` of the first colour in the second. */
export function mix(first, second, share) {
  const a = channels(first), b = channels(second);
  return `#${a.map((value, i) => Math.round(value * share + b[i] * (1 - share)).toString(16).padStart(2, '0')).join('')}`;
}

export function makeTheme(Blockly, categories) {
  const panel = property('--panel'), design = document.documentElement.dataset.theme, dark = !!themeOf(design).dark, ink = property('--ink');
  const styles = {}, group = {};
  const style = (colour, strength = 1) => ({
    colourPrimary: mix(colour, panel, (dark ? 0.24 : 0.15) * strength), colourSecondary: property(dark ? '--bg' : '--panel'),
    colourTertiary: mix(colour, dark ? property('--panel') : '#ffffff', dark ? 0.72 : 0.62),
  });
  for (const category of categories) {
    const colour = resolveColour(category.color);
    styles[category.name] = style(colour);
    group[category.name] = { colour };
  }
  styles.studio = { ...style(property('--ink-3'), dark ? 0.8 : 0.9), hat: '' };
  group.studio = { colour: property('--ink-3') };
  const name = `studio-${design}`;
  return new Blockly.Theme(name, styles, group, {
    workspaceBackgroundColour: property('--panel-2'), toolboxBackgroundColour: panel, toolboxForegroundColour: ink,
    flyoutBackgroundColour: panel, flyoutForegroundColour: ink, flyoutOpacity: 1, scrollbarColour: property('--line-2'), scrollbarOpacity: 0.9,
    insertionMarkerColour: property('--accent'), insertionMarkerOpacity: 0.35, selectedGlowColour: property('--accent'), cursorColour: property('--accent'), studioFieldColour: property(dark ? '--bg' : '--panel'),
  });
}

/** Registers the renderer `studio` once. */
/** The length of a row of a block from which the next part starts a new one. */
const ROW = { statement: 630, value: 600 };

export function registerRenderer(Blockly) {
  const { ConstantProvider, Renderer } = Blockly.zelos;
  class StudioConstants extends ConstantProvider {
    constructor() {
      super(3.5);
      this.CORNER_RADIUS = 5; this.FIELD_BORDER_RECT_RADIUS = 5;
      this.NOTCH_WIDTH = 26; this.NOTCH_HEIGHT = 5; this.NOTCH_OFFSET_LEFT = 14;
      this.STATEMENT_BOTTOM_SPACER = -this.NOTCH_HEIGHT;
      this.FIELD_TEXT_FONTSIZE = 10; this.FIELD_TEXT_FONTWEIGHT = '500';
      this.FIELD_TEXT_FONTFAMILY = '"Instrument Sans", system-ui, "Segoe UI", sans-serif';
      this.FIELD_DROPDOWN_COLOURED_DIV = false;
      this.FIELD_DROPDOWN_SVG_ARROW_SIZE = 9; this.FIELD_DROPDOWN_SVG_ARROW_PADDING = 5;
      this.FIELD_BORDER_RECT_X_PADDING = 7; this.FIELD_BORDER_RECT_Y_PADDING = 4.5;
      this.SELECTED_GLOW_SIZE = 0.6;
      this.MAX_DYNAMIC_CONNECTION_SHAPE_WIDTH = 16;      // values of several rows are cards, not balloons
      const arrow = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#7d8a94" stroke-width="3.6" stroke-linecap="round" stroke-linejoin="round"><path d="m5 9 7 7 7-7"/></svg>';
      this.FIELD_DROPDOWN_SVG_ARROW_DATAURI = `data:image/svg+xml;base64,${btoa(arrow)}`;
    }
    /** Yes/no blocks are hexagons, vectors have square ends, numbers are round: the ends show what fits. */
    shapeFor(connection) {
      if (connection.type === Blockly.ConnectionType.INPUT_VALUE || connection.type === Blockly.ConnectionType.OUTPUT_VALUE) {
        const check = connection.getCheck() ?? connection.targetConnection?.getCheck() ?? [];
        if (check.includes('boolean')) return this.HEXAGONAL;
        if (check.includes('vector')) return this.SQUARED;
        return this.ROUNDED;
      }
      return super.shapeFor(connection);
    }
    setDynamicProperties_(theme) { super.setDynamicProperties_(theme); this.FIELD_BORDER_RECT_COLOUR = theme.getComponentStyle('studioFieldColour') || '#fff'; }
    generateSecondaryColour_(colour) { return colour; }
    generateTertiaryColour_(colour) { return colour; }
    /** Everything else about the look is in css/blocks.css. */
    getCSS_(selector) {
      return [...super.getCSS_(selector).map((line) => line.replace(/ !important/, '')),
        `${selector} .blocklyText, ${selector} .blocklyFlyoutLabelText { font: ${this.FIELD_TEXT_FONTWEIGHT} ${this.FIELD_TEXT_FONTSIZE}pt ${this.FIELD_TEXT_FONTFAMILY}; }`];
    }
  }
  const widthOf = (input) => input.fieldRow.reduce((sum, field) => sum + (field.isVisible() ? field.getSize().width + 7 : 0), 0)
    + (input.type === Blockly.inputs.inputTypes.VALUE ? (input.connection.targetBlock()?.getHeightWidth().width ?? 30) + 7 : 0);
  class StudioInfo extends Blockly.zelos.RenderInfo {
    /** Hidden fields (the type of cell while there is only one) leave no gap. */
    createRows_() {
      this.used = 0;
      super.createRows_();
      for (const row of this.rows) row.elements = row.elements.filter((element) => !element.field || element.field.isVisible());
    }
    /** Long blocks go on in the next row, like text, so that a rule fits its window without shrinking. */
    shouldStartNewRow_(input, last) {
      const room = this.block_.isInFlyout ? (this.block_.workspace.targetWorkspace?.flyoutLimit?.() ?? 700) / 0.92 - 34 : this.block_.workspace.rowRoom?.() ?? Infinity;
      const limit = Math.min(room - (this.outputConnection ? 30 : 0), this.outputConnection ? ROW.value : ROW.statement), width = widthOf(input), next = this.block_.inputList[this.block_.inputList.indexOf(input) + 1];
      // A text and the number that follows it stay together.
      const more = next && !next.fieldRow.length && next.type === Blockly.inputs.inputTypes.VALUE && widthOf(next) < 130 ? widthOf(next) : 0;
      const tail = !next && !input.connection && width < 90;      // a last word does not get a row of its own
      const starts = super.shouldStartNewRow_(input, last) || (!!last && !tail && this.used > 70 && this.used + width + more > limit);
      this.used = starts ? width : this.used + width;
      return starts;
    }
    /** Two texts next to each other are one sentence: a word space between them. */
    getInRowSpacing_(prev, next) {
      return prev?.field instanceof Blockly.FieldLabel && next?.field instanceof Blockly.FieldLabel ? 3.5 : super.getInRowSpacing_(prev, next);
    }
  }
  class StudioRenderer extends Renderer {
    makeConstants_() { return new StudioConstants(); }
    makeRenderInfo_(block) { return new StudioInfo(this, block); }
  }
  Blockly.blockRendering.register('studio', StudioRenderer);
}
