// Pictures and videos of the view: dialogs, the film that is made in the background, the live recording of the screen, and the button for the tool bar.
// Other modules use `savePicture()`, `openPictureDialog()`, `openVideoDialog()` and `VideoButton`.
import { html, signal, useEffect, useRef, useState } from '../../lib.js';
import { view, info } from '../../store.js';
import { saveBlob } from '../../connection.js';
import { Button, Dialog, Field, NumberField, Note, Segmented, Slider, Switch, toast } from '../../ui.js';
import { Icon } from '../../icons.js';
import { stage } from '../stage.js';
import { paper } from '../look.js';
import { store, rewritten } from './past.js';
import { SIZES as PICTURES, fileStem, pictureOf, titleAt } from './picture.js';
import { framesOfRun, bitrateFor, render, tweens } from './render.js';
import { codecFor } from './movie.js';

const spaced = (n) => Math.round(n).toLocaleString('en').replace(/,/g, '\u202f');
const megabytes = (bytes) => (bytes < 1e5 ? `${Math.max(1, Math.round(bytes / 1e3))} kB` : `${(bytes / 1e6).toFixed(bytes < 1e7 ? 1 : 0)} MB`);
const remembered = (key, defaults) => { try { return { ...defaults, ...JSON.parse(localStorage.getItem(key)) }; } catch { return defaults; } };
const PICTURE = 'studio.picture', VIDEO = 'studio.video';

/** 'picture' | 'video' | null */
const open = signal(null);
export const openPictureDialog = () => { open.value = 'picture'; };
export const openVideoDialog = () => { open.value = 'video'; };

// ------------------------------------------------------------------ pictures

const pictureDefaults = () => remembered(PICTURE, { size: 'screen', legend: true, title: true, background: paper.value ? 'bright' : 'dark' });

/** Save the view as a PNG file at once, with the settings used last. */
export async function savePicture(options = {}) {
  const wish = { ...pictureDefaults(), ...options };
  try {
    const blob = await pictureOf(wish);
    saveBlob(blob, `${fileStem()}-step-${stage.shown.value?.step ?? 0}.png`); toast('Picture saved to your downloads');
    return true;
  } catch (error) { toast(`The picture could not be made: ${error.message}`, { level: 'error' }); return false; }
}

/** Paper is white: going from the screen to print changes the background, too; it can be set back. */
const sized = (wish, size) => (size !== 'screen' && wish.size === 'screen' ? { size, background: 'bright' } : { size });

function PictureDialog() {
  const [wish, setWish] = useState(pictureDefaults), [made, setMade] = useState(null), [busy, setBusy] = useState(true);
  const change = (changes) => { const next = { ...wish, ...changes }; localStorage.setItem(PICTURE, JSON.stringify(next)); setWish(next); };
  useEffect(() => {
    let alive = true, url = null;
    setBusy(true);
    pictureOf(wish).then(async (blob) => {
      const bitmap = await createImageBitmap(blob), { width, height } = bitmap; bitmap.close();
      if (!alive) return;
      url = URL.createObjectURL(blob); setMade({ blob, url, width, height }); setBusy(false);
    }).catch((error) => { if (alive) { setBusy(false); setMade({ error: error.message }); } });
    return () => { alive = false; if (url) setTimeout(() => URL.revokeObjectURL(url), 2000); };
  }, [wish]);
  const close = () => { open.value = null; };
  const save = () => { saveBlob(made.blob, `${fileStem()}-step-${stage.shown.value?.step ?? 0}.png`); toast('Picture saved to your downloads'); close(); };
  const copy = async () => {
    try { await navigator.clipboard.write([new ClipboardItem({ 'image/png': made.blob })]); toast('Picture copied. Paste it into your slides or text.'); close(); } catch { toast('The browser does not allow copying here. Save the picture instead.', { level: 'warning' }); }
  };
  return html`<${Dialog} title="Picture of the lattice" width=${720} onClose=${close} class="media-dialog" footer=${html`
      <span class="grow hint num">${busy ? 'Drawing the picture…' : made?.width ? `${made.width} × ${made.height} pixels, ${megabytes(made.blob.size)}` : ''}</span>
      <${Button} icon="copy" disabled=${busy || !made?.blob} onClick=${copy}>Copy<//><${Button} kind="primary" icon="download" autofocus disabled=${busy || !made?.blob} onClick=${save}>Save PNG<//>`}>
    <div class="media-columns"><div class=${`preview ${busy ? 'busy' : ''}`}>${made?.error ? html`<${Note} level="error">The picture could not be made: ${made.error}<//>` : made?.url && html`<img src=${made.url} alt="Preview of the picture" />`}</div>
      <div class="stack options">
        <${Field} label="For" hint=${PICTURES.find((item) => item.value === wish.size)?.text}><div class="choices">${PICTURES.map((item) => html`<button type="button" key=${item.value} aria-pressed=${wish.size === item.value} onClick=${() => change(sized(wish, item.value))}>${item.label}</button>`)}</div><//>
        <${Field} label="Background" hint=${wish.background === 'dark' && wish.size !== 'screen' ? 'White prints better' : null}><${Segmented} label="Background" value=${wish.background} options=${[{ value: 'dark', label: 'Dark' }, { value: 'bright', label: 'White' }]} onChange=${(background) => change({ background })} /><//>
        <${Switch} label="Legend" checked=${wish.legend} onChange=${(legend) => change({ legend })} />
        <${Switch} label="Title and step" checked=${wish.title} onChange=${(title) => change({ title })} />
      </div></div><//>`;
}

// -------------------------------------------------------------------- video

const FORMATS = {
  mp4: { label: 'MP4', text: 'Plays in slides, on phones and in every video player.' },
  webm: { label: 'WebM', text: 'Plays in browsers and in VLC; good for web pages.' },
  gif: { label: 'GIF', text: 'Moves by itself in slides, web pages and chats, with fewer colours and larger files.' },
};
const SIZES = [{ value: 640, label: 'Small' }, { value: 960, label: 'Medium' }, { value: 1440, label: 'Large' }];
let usable = null;           // formats that this browser can write
const formats = async () => { usable ||= { mp4: !!(await codecFor('mp4', 960, 720, 20, 3e6)), webm: !!(await codecFor('webm', 960, 720, 20, 3e6)), gif: true }; return usable; };

/** The film that is being made, `{done, total, bytes, left}`, and the last one that is ready; both outlive the dialog. */
const making = signal(null), ready = signal(null);
let abort = null;

async function makeVideo(options) {
  abort = new AbortController(); forget(); making.value = { done: 0, total: 0, bytes: 0, left: null };
  try {
    const made = await render({ ...options, signal: abort.signal, progress: (now) => { making.value = now; } });
    ready.value = { ...made, url: URL.createObjectURL(made.blob), name: `${fileStem()}.${made.extension}` };
    if (open.value !== 'video') toast('The video is ready', { duration: 15000, action: { label: 'Look and save', onClick: openVideoDialog } });
  } catch (error) { if (error.name !== 'AbortError') toast(`The video could not be made: ${error.message}`, { level: 'error' }); } finally { making.value = null; abort = null; }
}
const forget = () => { if (ready.value) URL.revokeObjectURL(ready.value.url); ready.value = null; };
const waiting = (left) => (left === null ? '' : left < 2 ? 'nearly done' : left < 90 ? `about ${left < 10 ? Math.ceil(left) : 5 * Math.ceil(left / 5)} s left` : `about ${Math.round(left / 60)} min left`);

function VideoDialog() {
  void rewritten.value;
  const first = store.first, last = store.last, work = making.value, result = ready.value;
  const [wish, setWish] = useState(() => ({ ...remembered(VIDEO, { format: 'mp4', fps: 15, size: 960, legend: true, title: true, glide: false, background: paper.value ? 'bright' : 'dark', steps: 100 }), kind: store.length > 1 ? 'past' : 'next', from: first, to: last, every: 1 }));
  const [can, setCan] = useState(null), [shape, setShape] = useState(null);
  const change = (changes) => { const next = { ...wish, ...changes }, { format, fps, size, legend, title, glide, background, steps } = next; localStorage.setItem(VIDEO, JSON.stringify({ format, fps, size, legend, title, glide, background, steps })); setWish(next); };
  useEffect(() => { formats().then((known) => { setCan(known); setWish((now) => (known[now.format] ? now : { ...now, format: known.webm ? 'webm' : 'gif' })); }); }, []);
  const idle = !work && !result;
  useEffect(() => {        // one picture shows what the film will look like, and its size
    if (!idle || !stage.shown.value) return undefined;
    let job = null;
    const timer = setTimeout(() => {
      try {
        job = stage.begin({ width: wish.size, factor: wish.size / 640, legend: wish.legend, title: wish.title ? titleAt(stage.shown.value.step) : '', background: wish.background });
        const canvas = job.draw(stage.shown.value); setShape({ width: job.width, height: job.height, url: canvas.toDataURL('image/jpeg', 0.85) });
      } catch { /* the model is being replaced */ } finally { job?.end(); }
    }, 60);
    return () => clearTimeout(timer);
  }, [idle, wish.size, wish.legend, wish.title, wish.background]);
  const mayGlide = wish.every === 1 && view.value.mode === 'cells' && (wish.kind === 'next' || store.last - store.first < store.length), glide = mayGlide && wish.glide, between = tweens(wish.fps, glide);
  const past = wish.kind === 'past', steps = past ? framesOfRun(wish).length : Math.floor(wish.steps / wish.every) + 1, pictures = (steps - 1) * between + 1, seconds = pictures / (wish.fps * between);
  const { width, height } = shape ?? { width: wish.size, height: wish.size };
  const guess = wish.format === 'gif' ? pictures * width * height * 0.08 : 0.9 * (bitrateFor(width, height, wish.fps * between) * seconds) / 8;
  const close = () => { open.value = null; };
  const start = () => makeVideo({ source: past ? { kind: 'past', from: wish.from, to: wish.to, every: wish.every } : { kind: 'next', steps: wish.steps, every: wish.every }, format: wish.format, fps: wish.fps, size: wish.size, legend: wish.legend, title: wish.title, glide, background: wish.background });
  const save = () => { saveBlob(result.blob, result.name); toast('Video saved to your downloads'); };
  const live = () => { startScreen(); open.value = null; };
  const footer = work ? html`<${Button} onClick=${() => abort?.abort()}>Cancel<//><${Button} kind="primary" onClick=${close}>Go on working<//>`
    : result ? html`<span class="grow hint num">${Number(result.seconds.toPrecision(2))} s, ${result.width} × ${result.height}, ${megabytes(result.blob.size)}</span><${Button} onClick=${forget}>Make another<//><${Button} kind="primary" icon="download" onClick=${save}>Save ${FORMATS[result.extension].label}<//>`
      : wish.kind === 'live' ? null : html`<span class="grow hint num">${spaced(pictures)} pictures, ${seconds < 90 ? `${Number(seconds.toPrecision(2))} s` : `${(seconds / 60).toFixed(1)} min`}, roughly ${megabytes(guess)}</span>
        <${Button} kind="primary" icon="film" disabled=${!can || steps < 2} onClick=${start}>Make the video<//>`;
  return html`<${Dialog} title="Video of the run" width=${work || result ? 600 : 760} onClose=${close} class="media-dialog" footer=${footer}>
    ${work ? html`<div class="stack making"><p>${work.total ? html`Drawing picture <b class="num">${spaced(Math.min(work.done + 1, work.total))}</b> of <span class="num">${spaced(work.total)}</span>` : 'Looking through the run for the range of the colours…'}</p>
        <div class="progress" role="progressbar" aria-valuemin="0" aria-valuemax=${work.total} aria-valuenow=${work.done}><i style=${{ width: `${(100 * work.done) / (work.total || 1)}%` }}></i></div>
        <p class="hint num">${work.done > 5 ? `${waiting(work.left)}; about ${megabytes((work.bytes / work.done) * work.total)} in the end` : 'Estimating the time…'}</p>
        <p class="hint">You can close this window and go on working; the film is made meanwhile.</p></div>`
    : result ? html`<div class="preview wide">${result.extension === 'gif' ? html`<img src=${result.url} alt="The finished animation" />` : html`<video src=${result.url} controls autoplay loop muted></video>`}</div>`
      : html`<div class="media-columns film-columns"><div class="stack">
        <${Segmented} label="What to show" value=${wish.kind} onChange=${(kind) => change({ kind, every: 1, from: store.first, to: store.last })} options=${[{ value: 'past', label: 'The run so far', disabled: store.length < 2, tip: 'Made from the pictures in memory; the model may go on meanwhile' }, { value: 'next', label: 'The next steps', tip: 'The model runs on while the video is made' }, { value: 'live', label: 'The screen, live', tip: 'Films what you see, with zooming and painting, until you stop it' }]} />
        ${wish.kind === 'live' ? html`<${Note}>Films the lattice as you see it, with everything you do: zoom, paint, change parameters. For an even film without waiting times, choose “The run so far”.<//>
          <div><${Button} kind="primary" icon="video" onClick=${live}>Start filming<//></div>` : html`
        <div class="cols-3">${past
          ? html`<${Field} label="From step"><${NumberField} integer min=${0} max=${last} value=${wish.from} aria-label="From step" onChange=${(from) => change({ from })} /><//>
            <${Field} label="To step"><${NumberField} integer min=${first} max=${last} value=${wish.to} aria-label="To step" onChange=${(to) => change({ to })} /><//>
            <${Field} label="Use every" help="1: every picture in memory; 2: every second one, and so on"><${NumberField} integer min=${1} max=${1000} value=${wish.every} aria-label="Use every nth picture" onChange=${(every) => change({ every })} /><//>`
          : html`<${Field} label="Number of steps"><${NumberField} integer min=${1} max=${100000} value=${wish.steps} aria-label="Number of steps" onChange=${(steps) => change({ steps })} /><//>
            <${Field} label="Steps per picture"><${NumberField} integer min=${1} max=${10000} value=${wish.every} aria-label="Steps per picture" onChange=${(every) => change({ every })} /><//>`}</div>
        <${Slider} label=${glide ? 'Steps per second' : 'Pictures per second'} min=${2} max=${30} hardMin=${1} hardMax=${60} integer value=${wish.fps} onInput=${(fps) => change({ fps })} />
        <${Field} label="Format" hint=${FORMATS[wish.format].text}><${Segmented} label="Format" value=${wish.format} onChange=${(format) => change({ format })}
            options=${Object.entries(FORMATS).map(([value, { label }]) => ({ value, label, disabled: can ? !can[value] : false, tip: can && !can[value] ? `This browser cannot write ${label} files` : undefined }))} /><//>
        <${Field} label="Size" hint=${`${width} × ${height} pixels`}><${Segmented} label="Size" value=${wish.size} options=${SIZES} onChange=${(size) => change({ size })} /><//>`}</div>
        ${wish.kind !== 'live' && html`<div class="stack options"><div class="preview small">${shape && html`<img src=${shape.url} alt="What a picture of the film looks like" />`}</div>
          <${Switch} label="Title and step" checked=${wish.title} onChange=${(title) => change({ title })} /><${Switch} label="Legend" checked=${wish.legend} onChange=${(legend) => change({ legend })} />
          <${Switch} label="White background" checked=${wish.background === 'bright'} onChange=${(on) => change({ background: on ? 'bright' : 'dark' })} />
          ${view.value.mode === 'cells' && html`<${Switch} label="Cells glide between steps" checked=${glide} disabled=${!mayGlide} onChange=${(on) => change({ glide: on })} />`}</div>`}</div>`}<//>`;
}

/** How far the film is, while the dialog is closed. */
export function MakingChip() {
  const work = making.value; if (!work || open.value === 'video') return null;
  const part = work.total ? Math.floor((100 * work.done) / work.total) : 0;
  return html`<button type="button" class="chip filming making-chip over" onClick=${openVideoDialog} data-tip="Making the video. Click for details" style=${{ '--part': `${part}%` }}><${Icon} name="film" size=${13} />Making the video <span class="num">${part} %</span>${work.left !== null && html`<span class="hint">${waiting(work.left)}</span>`}</button>`;
}

export function MediaDialogs() {
  return open.value === 'picture' ? html`<${PictureDialog} />` : open.value === 'video' ? html`<${VideoDialog} />` : null;
}

// ------------------------------------------------------------ filming the screen

/** `{since}` while the screen is filmed. */
export const filming = signal(null);
let recorder = null;

export function startScreen() {
  const type = ['video/mp4;codecs=avc1.640028', 'video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm', 'video/mp4'].find((name) => globalThis.MediaRecorder?.isTypeSupported(name));
  if (!type) { toast('This browser cannot film the lattice. Make a video of the run so far instead.', { level: 'warning' }); return; }
  try {
    const stream = stage.stream(30), parts = [];
    recorder = new MediaRecorder(stream, { mimeType: type, videoBitsPerSecond: 8e6 });
    recorder.ondataavailable = ({ data }) => { if (data.size) parts.push(data); };
    recorder.onerror = () => { toast('Filming stopped because of an error in the browser', { level: 'error' }); stopScreen(); };
    recorder.onstop = () => {
      stream.getTracks().forEach((track) => track.stop()); filming.value = null; recorder = null;
      if (parts.length) { saveBlob(new Blob(parts, { type: type.split(';')[0] }), `${fileStem()}-film.${type.startsWith('video/mp4') ? 'mp4' : 'webm'}`); toast('Film saved to your downloads'); }
    };
    recorder.start(1000); filming.value = { since: performance.now() };
  } catch (error) { recorder = null; toast(`Filming could not start: ${error.message}`, { level: 'error' }); }
}
export function stopScreen() { if (recorder?.state !== 'inactive') recorder?.stop(); }

/** Shows that the screen is filmed, for how long, and ends it. */
export function FilmingChip() {
  const time = useRef(null), since = filming.value?.since;
  useEffect(() => {
    if (since === undefined) return undefined;
    const timer = setInterval(() => { const s = Math.floor((performance.now() - since) / 1000); if (time.current) time.current.textContent = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`; }, 250);
    return () => clearInterval(timer);
  }, [since]);
  if (since === undefined) return null;
  return html`<button type="button" class="chip filming over" onClick=${stopScreen} data-tip="Stop filming and save the film"><i></i>Filming <span class="num" ref=${time}>0:00</span><b><${Icon} name="square" size=${11} />Stop</b></button>`;
}

export function VideoButton({ label, ...rest }) {
  return html`<${Button} kind="ghost" icon="video" tip="Make a video or an animated GIF of the run" disabled=${!info.value} onClick=${openVideoDialog} ...${rest}>${label}<//>`;
}
