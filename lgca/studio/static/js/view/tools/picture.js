// Pictures of the stage: the lattice with its colour bar, title and step, as a file or for a video.
import { doc, view, setView } from '../../store.js';
import { stage } from '../stage.js';

export const modelTitle = () => doc.value?.model.description.title || 'Untitled model';
export const fileStem = () => modelTitle().trim().toLowerCase().normalize('NFKD').replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '') || 'model';
export const nextPaint = (n = 2) => new Promise((resolve) => { const wait = () => { n -= 1; if (n < 0) resolve(); else requestAnimationFrame(wait); }; wait(); });

/** Runs `work` with the background asked for, and puts the user's own back. */
export async function withBackground(background, work) {
  const before = view.value.background;
  if (!background || background === before) return work();
  setView({ background }); await nextPaint(3);
  try { return await work(); } finally { setView({ background: before }); }
}

/** The view as an image file. `scale`: 1, 2 or 4 times the pixels of the screen. */
export async function pictureOf({ scale = 2, legend = true, title = true, type = 'image/png' } = {}) {
  const step = stage.shown.value?.step;
  return stage.toBlob({ scale, type, quality: 0.97, legend, title: title ? `${modelTitle()}${step === undefined ? '' : `, step ${step}`}` : null });
}

/** Width and height of such a picture on the screen's own scale. */
export async function sizeOf(options) {
  const picture = await createImageBitmap(await pictureOf({ ...options, scale: 1, type: 'image/jpeg' })), { width, height } = picture;
  picture.close();
  return { width, height };
}

/** The view drawn into a canvas, with even sides as video encoders want them. */
export async function drawInto(canvas, options) {
  const picture = await createImageBitmap(await pictureOf(options));
  if (canvas.dataset.sized !== '1') {   // the first picture sets the size of all
    canvas.width = picture.width - (picture.width % 2); canvas.height = picture.height - (picture.height % 2); canvas.dataset.sized = '1';
  }
  canvas.getContext('2d', { willReadFrequently: true }).drawImage(picture, 0, 0, canvas.width, canvas.height); picture.close();
  return canvas;
}
