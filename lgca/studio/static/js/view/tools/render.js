// Renders a video or GIF picture by picture: from the frames in memory, or by running the model on.
import { frame } from '../../store.js';
import { pause, send } from '../../connection.js';
import { stage } from '../stage.js';
import { store } from './past.js';
import { drawInto, nextPaint, withBackground } from './picture.js';
import { MovieWriter, codecFor } from './movie.js';

/** Frames of the run in memory between two steps, every `every`-th. */
export function framesOfRun({ from, to, every }) {
  const chosen = store.entries.map((entry, index) => ({ index, step: entry.step })).filter(({ step }) => step >= from && step <= to);
  return chosen.filter((_, i) => i % every === 0).map(({ index }) => index);
}

/** Bits per second that keep small bright cells crisp. */
export const bitrateFor = (width, height, fps) => Math.round(Math.min(40e6, Math.max(1.5e6, width * height * fps * 0.16)));

class GifWriter {
  constructor(width, height, samples, fps) {
    this.fps = fps; this.count = 0; this.bytes = 0; this.failed = null; this.waiting = [];
    this.worker = new Worker(new URL('./gif.worker.js', import.meta.url), { type: 'module' });
    this.worker.onmessage = ({ data }) => { if (data.error) this.failed = new Error(data.error); if (data.bytes) this.bytes = data.bytes; this.waiting.shift()?.(data); };
    this.worker.onerror = (event) => { this.failed = new Error(event.message || 'the GIF encoder stopped'); this.waiting.splice(0).forEach((resolve) => resolve({})); };
    this.ask({ start: { width, height, samples } });
  }

  ask(message, transfer) { const answer = new Promise((resolve) => { this.waiting.push(resolve); }); this.worker.postMessage(message, transfer); return answer; }

  async add(canvas) {
    const { data } = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height), at = (n) => Math.round((100 * n) / this.fps);
    const sent = this.ask({ picture: data.buffer, delay: Math.max(2, at(this.count + 1) - at(this.count)) }, [data.buffer]);   // GIF counts in hundredths of a second
    this.count += 1;
    if (this.waiting.length > 3) await sent;
    if (this.failed) throw this.failed;
  }

  async finish() { const { file } = await this.ask({ finish: true }); this.worker.terminate(); if (this.failed) throw this.failed; return new Blob([file], { type: 'image/gif' }); }

  cancel() { this.worker.terminate(); }
}

/**
 * `source`: `{kind: 'past', from, to, every}` or `{kind: 'next', steps, every}`. `progress({done, total, bytes})` after each
 * picture; `signal` (AbortSignal) ends it. Gives `{blob, extension, pictures}`; the live view returns in any case.
 */
export async function render({ source, format, fps, scale, legend, title, background, progress, signal }) {
  const past = source.kind === 'past', list = past ? framesOfRun(source) : null, total = past ? list.length : Math.floor(source.steps / source.every) + 1;
  if (!total) throw new Error('there are no pictures in this range');
  const canvas = document.createElement('canvas'), options = { scale, legend, title, type: format === 'gif' ? 'image/png' : 'image/jpeg' };   // JPEG is much faster; noise would spoil a GIF
  const check = () => { if (signal?.aborted) throw new DOMException('cancelled', 'AbortError'); };
  const picture = async (index) => { check(); stage.show(index); await nextPaint(1); return drawInto(canvas, options); };
  let writer = null;
  pause();
  return withBackground(background, async () => {
    try {
      const nth = async (i) => {
        if (past) return picture(store.at(list[i]));
        if (i > 0) { const target = frame.value.step + source.every; await send('step', { n: source.every }); for (let wait = 0; frame.value.step < target && wait < 200; wait += 1) await new Promise((resolve) => { setTimeout(resolve, 10); }); }
        return picture({ ...frame.value });
      };
      await nth(0);
      if (format === 'gif') {   // the colours are chosen from a few pictures of the whole run
        const samples = [], grab = () => samples.push(canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data.buffer);
        grab();
        if (past) for (const part of [0.33, 0.66, 1]) { const i = Math.round(part * (total - 1)); if (i > 0) { await picture(store.at(list[i])); grab(); } }
        writer = new GifWriter(canvas.width, canvas.height, samples, fps);
        if (past) await nth(0);
      } else {
        const config = await codecFor(format, canvas.width, canvas.height, fps, bitrateFor(canvas.width, canvas.height, fps));
        if (!config) throw new Error(`this browser cannot write ${format.toUpperCase()} files of ${canvas.width} × ${canvas.height} pixels; choose another format or a smaller size`);
        writer = new MovieWriter(format, config);
      }
      for (let i = 0; i < total; i += 1) {
        if (i > 0) await nth(i);
        check(); await writer.add(canvas);
        progress?.({ done: i + 1, total, bytes: writer.bytes });
      }
      const blob = await writer.finish();
      return { blob, extension: format, pictures: total, width: canvas.width, height: canvas.height };
    } catch (error) { writer?.cancel(); throw error; } finally { stage.show(null); }
  });
}
