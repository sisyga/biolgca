// Loads Blockly (static/vendor/blockly, 700 kB) when the builder is opened for the first time, and sets up
// once what all workspaces share: renderer, fields, context menu, tooltips.
import { registerRenderer } from './theme.js';
import { registerFields } from './fields.js';
import { registerToolbox } from './toolbox.js';
import { registerMenus } from './menus.js';
import { registerConnections } from './connections.js';

export const MEDIA = '/static/vendor/blockly/media/';
let loading = null;

function script(source) {
  return new Promise((resolve, reject) => {
    const element = Object.assign(document.createElement('script'), { src: source, onload: resolve });
    element.onerror = () => { element.remove(); reject(new Error(`${source} could not be loaded`)); };
    document.head.append(element);
  });
}

/** Blockly measures texts on a canvas, by default with rounded widths of letters; the blocks are drawn with exact ones. */
function measureExactly(Blockly) {
  const text = Blockly.utils.dom.createSvgElement('text', {});
  text.textContent = 'a';
  Blockly.utils.dom.getFastTextWidthWithSizeString(text, '10pt', '500', '"Instrument Sans"');
  const context = document.querySelector('.blocklyComputeCanvas')?.getContext('2d');
  if (context && 'textRendering' in context) context.textRendering = 'geometricPrecision';
}

export function loadBlockly() {
  loading ||= (async () => {
    if (!window.Blockly) {
      await script('/static/vendor/blockly/blockly_compressed.js');
      await script('/static/vendor/blockly/en.js');
    }
    // Widths of text are measured once and kept: the font has to be there before the first block is drawn.
    await Promise.all(['500 13px "Instrument Sans"', '600 13px "Instrument Sans"'].map((font) => document.fonts.load(font)));
    const { Blockly } = window;
    Blockly.Scrollbar.scrollbarThickness = 9;
    Blockly.Msg.CONTROL_KEY = 'Ctrl';   // as on the other keys the page names
    measureExactly(Blockly);
    registerRenderer(Blockly); registerFields(Blockly); registerToolbox(Blockly); registerMenus(Blockly); registerConnections(Blockly);
    return Blockly;
  })().catch((error) => { loading = null; throw error; });
  return loading;
}
