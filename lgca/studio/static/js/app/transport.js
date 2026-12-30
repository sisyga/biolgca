// Play, pause, step, restart, seed and speed, under the stage. The step counter is written straight into
// the page, because it changes with every frame.
import { html, computed, effect, useEffect, useRef } from '../lib.js';
import { status, info, speed, doc, rules } from '../store.js';
import { togglePlay, step, reset, setSpeed } from '../connection.js';
import { Button, Popover, NumberField, Field, Segmented } from '../ui.js';
import { Icon } from '../icons.js';
import { ruleTitle } from '../rules/facts.js';
import { newSeed, setSeed, setEngine, record, saveData } from './actions.js';

// -------------------------------------------------------------------- speed

/** Slow motion to as fast as it can: model steps per picture and pictures per second. */
export const SPEEDS = [
  { steps_per_frame: 1, fps: 1 }, { steps_per_frame: 1, fps: 2 }, { steps_per_frame: 1, fps: 4 }, { steps_per_frame: 1, fps: 8 },
  { steps_per_frame: 1, fps: 12 }, { steps_per_frame: 1, fps: 24 }, { steps_per_frame: 2, fps: 30 }, { steps_per_frame: 5, fps: 30 },
  { steps_per_frame: 10, fps: 30 }, { steps_per_frame: 10, fps: 0 }];
const TOP = SPEEDS.length - 1;
const perSecond = ({ steps_per_frame, fps }) => (fps ? steps_per_frame * fps : Infinity);
/** The position of the speed control that comes closest to the present speed. */
const position = computed(() => {
  const now = perSecond(speed.value);
  if (now === Infinity) return TOP;
  let best = 0;
  SPEEDS.forEach((item, index) => { if (index < TOP && Math.abs(Math.log(perSecond(item) / now)) < Math.abs(Math.log(perSecond(SPEEDS[best]) / now))) best = index; });
  return best;
});
export const changeSpeed = (direction) => setSpeed(SPEEDS[Math.max(0, Math.min(TOP, position.value + direction))]);
const speedText = (item) => (item.fps === 0 ? 'as fast as it can' : `${Number(perSecond(item).toPrecision(3))} ${perSecond(item) === 1 ? 'step' : 'steps'} per second`);

/** What runs the rules, in a word or two. */
const engine = computed(() => {
  const { backend, operators = [] } = info.value || {}, compiled = operators.filter((item) => item.compiled).length;
  if (!backend) return '';
  if (backend.gpu.runs) return 'GPU';
  return !backend.fast || backend.reason || (operators.length && !compiled) ? 'NumPy' : compiled === operators.length ? 'compiled' : 'mixed';
});

function Speed() {
  const now = speed.value, at = position.value;
  return html`<div class="speed" data-tour="speed">
    <button type="button" class="speed-end" aria-label="Slower" data-tip="Slower (−)" onClick=${() => changeSpeed(-1)}><${Icon} name="turtle" size=${17} /></button>
    <input type="range" min="0" max=${TOP} step="1" value=${at} aria-label="Speed" aria-valuetext=${speedText(now)} data-tip=${`Speed: ${speedText(now)}`}
      style=${{ '--fill': `${(100 * at) / TOP}%` }} onInput=${(event) => setSpeed(SPEEDS[Number(event.target.value)])} />
    <button type="button" class="speed-end" aria-label="Faster" data-tip="Faster (+)" onClick=${() => changeSpeed(1)}><${Icon} name="rabbit" size=${17} /></button>
    <${Popover} align="end" class="speed-panel" button=${({ toggle, open }) => html`<button type="button" class="engine-button" aria-label=${`Speed, ${engine.value}`} aria-expanded=${open} onClick=${toggle}
        data-tip=${ENGINES[engine.value]}><${Icon} name="gauge" size=${16} /><span>${engine.value}</span></button>`}>
      <div class="popover-pad stack">
        <strong>Speed</strong>
        <p class="hint">Now: ${speedText(now)}. Skipping steps between pictures shows slow changes sooner; the model itself is the same.</p>
        <div class="cols-2">
          <${Field} label="Steps per picture"><${NumberField} integer min=${1} max=${10000} value=${now.steps_per_frame} aria-label="Steps per picture" onChange=${(value) => setSpeed({ steps_per_frame: value })} /><//>
          <${Field} label="Pictures per second" help="0: as fast as it can"><${NumberField} min=${0} max=${60} value=${now.fps} aria-label="Pictures per second" onChange=${(value) => setSpeed({ fps: value })} /><//>
        </div><${Engine} /></div><//></div>`;
}
const ENGINES = { GPU: 'Speed. The graphics card runs the model', compiled: 'Speed. The compiled core runs the rules', mixed: 'Speed. The compiled core runs some of the rules, NumPy the others', NumPy: 'Speed. NumPy runs the rules' };

/** Below the speed: what runs the rules, and which of them it cannot take. */
function Engine() {
  const { backend, operators = [] } = info.value || {};
  if (!backend) return null;
  if (!backend.available) return html`<p class="hint engine-panel">NumPy runs the rules. With the compiled core they run faster; <code>pip install "biolgca[fast]"</code> installs it.</p>`;
  const { gpu } = backend, titles = new Map(rules.value.map((rule) => [rule._id, ruleTitle(rule)])), slow = backend.fast && !backend.reason ? operators.filter((item) => !item.compiled) : [];
  return html`<div class="engine-panel"><${Field} label="Rules run on" help="The same rules everywhere, but a seed gives other random numbers, so another run. The graphics card is by far the fastest on large lattices.">
      <${Segmented} label="Rules run on" value=${gpu.wanted ? 'gpu' : backend.fast ? 'fast' : 'numpy'} onChange=${setEngine} options=${[{ value: 'numpy', label: 'NumPy' }, { value: 'fast', label: 'Compiled' },
        { value: 'gpu', label: 'GPU', disabled: !!gpu.missing, tip: gpu.missing ? `Not here: ${gpu.missing}` : null }]} /><//>
    ${!gpu.runs && !backend.reason && (gpu.against || (gpu.wanted && gpu.reason)) && html`<p class="hint">The compiled core runs this model, not the graphics card: ${gpu.against || gpu.reason}.</p>`}
    ${backend.fast && backend.reason && html`<p class="hint">NumPy runs this model: ${backend.reason}.</p>`}
    ${slow.map((item) => html`<p class="hint" key=${item.id}>NumPy runs “${titles.get(item.id) || item.name}”: ${item.reason}.</p>`)}</div>`;
}

// -------------------------------------------------------------------- seed

const seed = computed(() => doc.value?.model.time.seed ?? null);
function Seed() {
  return html`<${Popover} class="seed-panel" button=${({ toggle, open }) => html`
      <button type="button" class="seed" aria-expanded=${open} onClick=${toggle} data-tip="Same seed, same run">
        <span>seed</span><b class="num">${seed.value ?? 'random'}</b></button>`}>
    <div class="popover-pad stack">
      <strong>Seed</strong>
      <p class="hint">Cells decide at random. The same seed repeats the same run. Compare several seeds before you trust a result.</p>
      <div class="row"><${NumberField} integer min=${0} max=${4294967295} value=${seed.value} aria-label="Seed" onChange=${(value) => setSeed(value)} />
        <${Button} icon="dices" onClick=${newSeed}>New seed<//></div>
    </div><//>`;
}

// ---------------------------------------------------------------- recording

const recording = computed(() => status.value.recording);
export function RecordingChip() {
  if (!recording.value) return null;
  const finish = async () => { if (await record(false)) saveData('recording.npz'); };
  return html`<button type="button" class="rec" onClick=${finish} data-tip="Stop recording and save the run as a file for Python"><span class="rec-dot"></span>Recording<span class="stop">Stop and save</span></button>`;
}

// ------------------------------------------------------------------ counter

/** Step number and pace; not rendered by Preact, so that 60 frames a second cost nothing. */
function Counter() {
  const number = useRef(null), rate = useRef(null);
  useEffect(() => effect(() => {
    const { step: now, playing: runs, steps_per_second: perSec } = status.value;
    if (number.current) number.current.textContent = now.toLocaleString('en').replace(/,/g, '\u202f');
    if (rate.current) rate.current.textContent = runs ? (perSec ? `${perSec < 9.95 ? perSec.toFixed(1) : Math.round(perSec)} steps/s` : '…') : (now === 0 ? 'at the start' : 'paused');
  }), []);
  return html`<div class="counter" role="timer" aria-live="off" data-tip="Time steps">
    <span class="counter-label">step</span><span class="counter-number num" ref=${number}>0</span><span class="counter-rate num" ref=${rate}></span></div>`;
}

// ---------------------------------------------------------------- transport

const playing = computed(() => status.value.playing);
const ready = computed(() => status.value.connected && !!info.value);
export const PlayButton = () => html`<button type="button" class=${`play-button ${playing.value ? 'on' : ''}`} data-tour="play" disabled=${!ready.value}
  aria-label=${playing.value ? 'Pause' : 'Play'} data-tip=${playing.value ? 'Pause (Space)' : 'Play (Space)'} onClick=${togglePlay}>
  <${Icon} name=${playing.value ? 'pause' : 'play'} size=${22} /></button>`;

export function Transport() {
  const off = !ready.value;
  return html`<div class="transport" role="group" aria-label="Run the model" data-tour="transport"><div class="transport-row">
    <div class="transport-left"><${Counter} /><${RecordingChip} /></div>
    <div class="transport-main">
      <${Button} kind="ghost" icon="rotate-ccw" iconSize=${18} tip="Restart (R)" disabled=${off} onClick=${() => reset()} />
      <${PlayButton} />
      <${Button} kind="ghost" icon="step-forward" iconSize=${18} tip="One step (→)" disabled=${off} onClick=${() => step(1)} />
    </div>
    <div class="transport-right">
      <div class="seeds"><${Button} kind="ghost" icon="dices" iconSize=${18} tip="Restart with a new seed (Shift+R)" disabled=${off} onClick=${newSeed} /><${Seed} /></div>
      <${Speed} /></div>
  </div></div>`;
}
