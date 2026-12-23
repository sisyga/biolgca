// Encodes a GIF away from the window. In: {start: {width, height, samples}}, {picture, delay}, {finish}. Out: {bytes} after each, {file}.
import { GifEncoder } from './gif.js';

let gif = null;
onmessage = ({ data }) => {
  try {
    if (data.start) { const { width, height, samples } = data.start; gif = new GifEncoder(width, height, samples.map((buffer) => new Uint8ClampedArray(buffer))); postMessage({ bytes: gif.bytes }); }
    if (data.picture) { gif.add(new Uint8ClampedArray(data.picture), data.delay); postMessage({ bytes: gif.bytes }); }
    if (data.finish) { const file = gif.finish(); postMessage({ file: file.buffer }, [file.buffer]); }
  } catch (error) { postMessage({ error: String(error?.message || error) }); }
};
