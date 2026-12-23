// Pictures of the stage: the lattice with its legend, title and step, as a file.
import { doc } from '../../store.js';
import { stage } from '../stage.js';

export const modelTitle = () => doc.value?.model.description.title || 'Untitled model';
export const fileStem = () => modelTitle().trim().toLowerCase().normalize('NFKD').replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '') || 'model';
export const titleAt = (step) => `${modelTitle()}${step === undefined ? '' : `, step ${step}`}`;

/** Sizes to choose from: for the screen `scale` times its pixels, for print the width of a column or a page in mm. */
export const SIZES = [
  { value: 'screen', label: 'Slide', text: 'Twice the pixels of the screen, for slides and web pages.', scale: 2 },
  { value: 'column', label: 'Column', text: '85 mm wide at 300 dpi: one column of a journal. The text has 8 points.', width: 85 },
  { value: 'page', label: 'Page', text: '174 mm wide at 300 dpi: the full width of a page. The text has 8 points.', width: 174 },
  { value: 'poster', label: 'Poster', text: '174 mm wide at 600 dpi, to be enlarged for a poster.', width: 174, dpi: 600 },
];

/** The view as an image file. `size`: the value of one of SIZES. */
export function pictureOf({ size = 'screen', legend = true, title = true, background } = {}) {
  const { scale, width, dpi = 300 } = SIZES.find((item) => item.value === size) ?? SIZES[0];
  return stage.toBlob({ ...(width ? { width, dpi } : { scale }), legend, background, title: title ? titleAt(stage.shown.value?.step) : '' });
}
