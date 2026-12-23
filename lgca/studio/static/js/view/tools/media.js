// Pictures and videos of the view: dialogs, the live recording of the screen, and the button for the tool bar.
// Other modules use `savePicture()`, `openPictureDialog()`, `openVideoDialog()` and `VideoButton`.
import { html, signal, useEffect, useRef, useState } from '../../lib.js';
import { status, view } from '../../store.js';
import { saveBlob } from '../../connection.js';
import { Button, Dialog, Field, NumberField, Note, Segmented, Slider, Switch, toast } from '../../ui.js';
import { Icon } from '../../icons.js';
import { stage } from '../stage.js';
import { store, rewritten } from './past.js';
import { fileStem, pictureOf, sizeOf, withBackground } from './picture.js';
import { framesOfRun, bitrateFor, render } from './render.js';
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

const pictureDefaults = () => remembered(PICTURE, { scale: 2, legend: true, title: true, background: view.value.background });

/** Save the view as a PNG file at once, with the settings used last. */
export async function savePicture(options = {}) {
  const wish = { ...pictureDefaults(), ...options };
  try {
    const blob = await withBackground(wish.background, () => pictureOf(wish));
    saveBlob(blob, `${fileStem()}-step-${stage.shown.value?.step ?? 0}.png`); toast('Picture saved to your downloads');
    return true;
  } catch (error) { toast(`The picture could not be made: ${error.message}`, { level: 'error' }); return false; }
}

function PictureDialog() {
  const [wish, setWish] = useState(pictureDefaults), [made, setMade] = useState(null), [busy, setBusy] = useState(true);
  const change = (changes) => { const next = { ...wish, ...changes }; localStorage.setItem(PICTURE, JSON.stringify(next)); setWish(next); };
  useEffect(() => {
    let alive = true, url = null;
    setBusy(true);
    withBackground(wish.background, () => pictureOf(wish)).then(async (blob) => {
      const { width, height } = await createImageBitmap(blob);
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
      <span class="grow hint num">${made?.width ? `${made.width} × ${made.height} pixels, ${megabytes(made.blob.size)}` : ''}</span>
      <${Button} icon="copy" disabled=${busy || !made?.blob} onClick=${copy}>Copy<//><${Button} kind="primary" icon="download" autofocus disabled=${busy || !made?.blob} onClick=${save}>Save PNG<//>`}>
    <div class="media-columns"><div class=${`preview ${busy ? 'busy' : ''}`}>${made?.error ? html`<${Note} level="error">The picture could not be made: ${made.error}<//>` : made?.url && html`<img src=${made.url} alt="Preview of the picture" />`}</div>
      <div class="stack options">
        <${Field} label="Size" help="How many pixels, compared with the screen. Take 2× for slides and 4× for print."><${Segmented} label="Size" value=${wish.scale} options=${[{ value: 1, label: '1×' }, { value: 2, label: '2×' }, { value: 4, label: '4×' }]} onChange=${(scale) => change({ scale })} /><//>
        <${Field} label="Background"><${Segmented} label="Background" value=${wish.background} options=${[{ value: 'dark', label: 'Dark' }, { value: 'bright', label: 'Bright' }]} onChange=${(background) => change({ background })} /><//>
        <${Switch} label="Colour bar" checked=${wish.legend} onChange=${(legend) => change({ legend })} />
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

function VideoDialog() {
  void rewritten.value;
  const first = store.first, last = store.last;
  const [wish, setWish] = useState(() => ({ ...remembered(VIDEO, { format: 'mp4', fps: 15, size: 960, legend: true, title: true, background: view.value.background, steps: 100 }), kind: store.length > 1 ? 'past' : 'next', from: first, to: last, every: 1 }));
  const [can, setCan] = useState(null), [work, setWork] = useState(null), [result, setResult] = useState(null), abort = useRef(null);
  const change = (changes) => { const next = { ...wish, ...changes }, { format, fps, size, legend, title, background, steps } = next; localStorage.setItem(VIDEO, JSON.stringify({ format, fps, size, legend, title, background, steps })); setWish(next); };
  useEffect(() => { formats().then((known) => { setCan(known); setWish((now) => (known[now.format] ? now : { ...now, format: known.webm ? 'webm' : 'gif' })); }); return () => { abort.current?.abort(); }; }, []);
  useEffect(() => () => { if (result) URL.revokeObjectURL(result.url); }, [result]);
  const past = wish.kind === 'past', pictures = past ? framesOfRun(wish).length : Math.floor(wish.steps / wish.every) + 1, seconds = pictures / wish.fps;
  const [box, setBox] = useState({ width: 700, height: 700 }), even = (n) => 2 * Math.floor(n / 2);
  useEffect(() => { sizeOf(wish).then(setBox, () => {}); }, [wish.legend, wish.title]);
  const width = even(wish.size), height = even((wish.size * box.height) / box.width);
  const guess = wish.format === 'gif' ? pictures * width * height * 0.09 : 0.6 * (bitrateFor(width, height, wish.fps) * seconds) / 8;
  const close = () => { abort.current?.abort(); open.value = null; };
  const start = async () => {
    abort.current = new AbortController(); setResult(null); setWork({ done: 0, total: pictures, bytes: 0, since: performance.now() });
    try {
      const scale = wish.size / box.width, source = past ? { kind: 'past', from: wish.from, to: wish.to, every: wish.every } : { kind: 'next', steps: wish.steps, every: wish.every };
      const made = await render({ source, format: wish.format, fps: wish.fps, scale, legend: wish.legend, title: wish.title, background: wish.background, signal: abort.current.signal, progress: (now) => setWork((before) => ({ ...before, ...now })) });
      setResult({ ...made, url: URL.createObjectURL(made.blob) });
    } catch (error) { if (error.name !== 'AbortError') toast(`The video could not be made: ${error.message}`, { level: 'error' }); } finally { setWork(null); abort.current = null; }
  };
  const save = () => { saveBlob(result.blob, `${fileStem()}.${result.extension}`); toast('Video saved to your downloads'); };
  const live = () => { startScreen(); open.value = null; };
  const left = work && work.done > 2 ? ((performance.now() - work.since) / work.done) * (work.total - work.done) / 1000 : null;
  const footer = work ? html`<${Button} onClick=${() => abort.current?.abort()}>Cancel<//>`
    : result ? html`<span class="grow hint num">${result.pictures} pictures, ${result.width} × ${result.height}, ${megabytes(result.blob.size)}</span><${Button} onClick=${() => setResult(null)}>Change settings<//><${Button} kind="primary" icon="download" onClick=${save}>Save ${FORMATS[result.extension].label}<//>`
      : html`<span class="grow hint num">${spaced(pictures)} pictures, ${seconds < 90 ? `${Number(seconds.toPrecision(2))} s` : `${(seconds / 60).toFixed(1)} min`}, roughly ${megabytes(guess)}</span>
        <${Button} kind="primary" icon="film" disabled=${!can || pictures < 2} onClick=${start}>Make the video<//>`;
  return html`<${Dialog} title="Video of the run" width=${600} onClose=${close} class="media-dialog" footer=${footer}>
    ${work ? html`<div class="stack making"><p>Drawing picture <b class="num">${spaced(Math.min(work.done + 1, work.total))}</b> of <span class="num">${spaced(work.total)}</span>. You can watch it on the lattice.</p>
        <div class="progress" role="progressbar" aria-valuemin="0" aria-valuemax=${work.total} aria-valuenow=${work.done}><i style=${{ width: `${(100 * work.done) / work.total}%` }}></i></div>
        <p class="hint num">${megabytes(work.bytes)} so far${work.done > 2 ? `, about ${megabytes((work.bytes / work.done) * work.total)} in the end` : ''}${left !== null ? `, ${left < 1.5 ? 'nearly done' : `${Math.ceil(left)} s left`}` : ''}</p></div>`
    : result ? html`<div class="preview wide">${result.extension === 'gif' ? html`<img src=${result.url} alt="The finished animation" />` : html`<video src=${result.url} controls autoplay loop muted></video>`}</div>`
      : html`<div class="stack">
        <${Segmented} label="What to show" value=${wish.kind} onChange=${(kind) => change({ kind, every: 1, from: store.first, to: store.last })} options=${[{ value: 'past', label: 'The run so far', disabled: store.length < 2, tip: 'Made from the pictures in memory; the model stays as it is' }, { value: 'next', label: 'The next steps', tip: 'The model runs on while the video is made' }, { value: 'live', label: 'The screen, live', tip: 'Films what you see, with zooming and painting, until you stop it' }]} />
        ${wish.kind === 'live' ? html`<${Note}>Films the lattice as you see it, with everything you do: zoom, paint, change parameters. For an even film without waiting times, choose “The run so far”.<//>
          <div><${Button} kind="primary" icon="video" onClick=${live}>Start filming<//></div>` : html`
        <div class="cols-3">${past
          ? html`<${Field} label="From step"><${NumberField} integer min=${0} max=${last} value=${wish.from} aria-label="From step" onChange=${(from) => change({ from })} /><//>
            <${Field} label="To step"><${NumberField} integer min=${first} max=${last} value=${wish.to} aria-label="To step" onChange=${(to) => change({ to })} /><//>
            <${Field} label="Use every" help="1: every picture in memory; 2: every second one, and so on"><${NumberField} integer min=${1} max=${1000} value=${wish.every} aria-label="Use every nth picture" onChange=${(every) => change({ every })} /><//>`
          : html`<${Field} label="Number of steps"><${NumberField} integer min=${1} max=${100000} value=${wish.steps} aria-label="Number of steps" onChange=${(steps) => change({ steps })} /><//>
            <${Field} label="Steps per picture"><${NumberField} integer min=${1} max=${10000} value=${wish.every} aria-label="Steps per picture" onChange=${(every) => change({ every })} /><//>`}</div>
        <${Slider} label="Pictures per second" min=${2} max=${30} hardMin=${1} hardMax=${60} integer value=${wish.fps} onInput=${(fps) => change({ fps })} />
        <div class="cols-2"><${Field} label="Format" hint=${FORMATS[wish.format].text}><${Segmented} label="Format" value=${wish.format} onChange=${(format) => change({ format })}
            options=${Object.entries(FORMATS).map(([value, { label }]) => ({ value, label, disabled: can ? !can[value] : false, tip: can && !can[value] ? `This browser cannot write ${label} files` : undefined }))} /><//>
          <${Field} label="Size" hint=${`${width} × ${height} pixels`}><${Segmented} label="Size" value=${wish.size} options=${SIZES} onChange=${(size) => change({ size })} /><//></div>
        <div class="row wrap"><${Switch} label="Title and step" checked=${wish.title} onChange=${(title) => change({ title })} /><${Switch} label="Colour bar" checked=${wish.legend} onChange=${(legend) => change({ legend })} />
          <${Switch} label="Bright background" checked=${wish.background === 'bright'} onChange=${(on) => change({ background: on ? 'bright' : 'dark' })} /></div>`}</div>`}<//>`;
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
  return html`<${Button} kind="ghost" icon="video" tip="Make a video or an animated GIF of the run" disabled=${!status.value.connected && !store.length} onClick=${openVideoDialog} ...${rest}>${label}<//>`;
}
