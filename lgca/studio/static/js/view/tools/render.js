// Renders a video or GIF picture by picture: from the frames in memory, or by running the model on.
import { frame, status } from '../../store.js';
import { pause, play, send } from '../../connection.js';
import { stage } from '../stage.js';
import { store } from './past.js';
import { titleAt } from './picture.js';
import { MovieWriter, codecFor } from './movie.js';

/** The packed frames of the run between two steps, every `every`-th; they stay valid when the run goes on. */
export function framesOfRun({ from, to, every }) {
  return store.entries.filter(({ step }) => step >= from && step <= to).filter((_, i) => i % every === 0);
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

/** Lets the page answer clicks and draw the run between two pictures. */
const breathe = (busy) => new Promise((resolve) => { setTimeout(resolve, Math.min(24, busy * 0.2)); });

/** Pictures between two steps, 1 for none, so that the cells glide at about 30 pictures per second. */
export const tweens = (fps, glide) => (glide ? Math.max(2, Math.min(6, Math.round(30 / fps))) : 1);

/**
 * `source`: `{kind: 'past', from, to, every}` or `{kind: 'next', steps, every}`; `size`: width in pixels; `glide`: cells move
 * between the steps. `progress({done, total, bytes, left})` after each picture, `left` in seconds; `signal` (AbortSignal)
 * ends it. Gives `{blob, extension, pictures, width, height}`. The stage is not touched (stage.begin).
 */
export async function render({ source, format, fps, size, legend, title, background, glide = false, progress, signal }) {
  const past = source.kind === 'past', list = past ? framesOfRun(source) : null, steps = past ? list.length : Math.floor(source.steps / source.every) + 1;
  if (!steps) throw new Error('there are no pictures in this range');
  const between = tweens(fps, glide), total = (steps - 1) * between + 1, rate = fps * between, wasPlaying = !past && status.value.playing;
  const check = () => { if (signal?.aborted) throw new DOMException('cancelled', 'AbortError'); };
  if (!past) await pause();
  const { run } = frame.value, job = stage.begin({ width: size, factor: size / 640, legend, title: title ? titleAt(0) : '', background });
  let writer = null, done = 0, pace = 0;
  const draw = (one, left = 0) => { check(); return job.draw(one, { title: title ? titleAt(one.step) : '', glide: left }); };
  try {
    const nth = async (i) => {
      if (past) return store.open(list[i]);
      if (i > 0) {
        const target = frame.value.step + source.every; await send('step', { n: source.every });
        for (let wait = 0; frame.value.step < target && wait < 500; wait += 1) { check(); await new Promise((resolve) => { setTimeout(resolve, 10); }); }
      }
      if (frame.value.run !== run) throw new Error('the model was built again meanwhile');
      return frame.value;
    };
    if (past) {                          // the ranges of the colours hold for the whole film
      let since = performance.now();
      for (const entry of list) { check(); job.measure(store.open(entry)); if (performance.now() - since > 30) { await breathe(30); since = performance.now(); } }
    }
    let one = await nth(0); draw(one);
    const { width, height } = job;
    if (format === 'gif') {              // the colours are chosen from a few pictures of the whole run
      const grab = () => job.canvas.getContext('2d').getImageData(0, 0, width, height).data.buffer, samples = [grab()];
      if (past) for (const part of [0.33, 0.66, 1]) { const i = Math.round(part * (steps - 1)); if (i > 0) { draw(await nth(i)); samples.push(grab()); } }
      writer = new GifWriter(width, height, samples, rate);
    } else {
      const config = await codecFor(format, width, height, rate, bitrateFor(width, height, rate));
      if (!config) throw new Error(`this browser cannot write ${format.toUpperCase()} files of ${width} × ${height} pixels; choose another format or a smaller size`);
      writer = new MovieWriter(format, config);
    }
    for (let i = 0; i < steps; i += 1) {
      if (i > 0) one = await nth(i);
      for (let part = i ? 1 : between; part <= between; part += 1) {
        const start = performance.now();
        draw(one, 1 - part / between); await writer.add(job.canvas); done += 1;
        const busy = performance.now() - start; await breathe(busy);
        const took = performance.now() - start; pace = done < 3 ? took : pace + (took - pace) * 0.12;
        progress?.({ done, total, bytes: writer.bytes, left: done < 5 ? null : (pace * (total - done)) / 1000 });
      }
    }
    const blob = await writer.finish(); check();
    return { blob, extension: format, pictures: total, width, height, seconds: total / rate };
  } catch (error) { writer?.cancel(); throw error; } finally { job.end(); if (wasPlaying) play(); }
}
