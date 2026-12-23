// Controls that only the Setup tab needs: choices with a drawing, sliders that do not restart the model at
// every pixel, the colour of a type of cells, and names.
import { html, useState, useRef, useEffect } from '../lib.js';
import { sealEdit, SPECIES_COLORS } from '../store.js';
import { Slider, Popover } from '../ui.js';
import { Icon } from '../icons.js';

/** Radio buttons that show a drawing: `options` of `{value, label, picture, help, disabled}`. */
export function Choices({ label, value, options, onChange, columns = options.length, class: cls = '' }) {
  const root = useRef(null);
  const onKeyDown = (event) => {
    const move = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[event.key];
    if (!move) return;
    event.preventDefault();
    const open = options.filter((option) => !option.disabled), index = open.findIndex((option) => option.value === value);
    const next = open[(index + move + open.length) % open.length];
    onChange(next.value);
    requestAnimationFrame(() => root.current?.querySelector('[aria-checked="true"]')?.focus());
  };
  return html`<div class=${`su-choices ${cls}`} role="radiogroup" aria-label=${label} ref=${root} style=${{ '--columns': columns }} onKeyDown=${onKeyDown}>
    ${options.map((option) => html`<button type="button" class="su-choice" role="radio" aria-checked=${option.value === value} data-value=${option.value}
      tabindex=${option.value === value || (!options.some((item) => item.value === value) && option === options[0]) ? 0 : -1}
      disabled=${option.disabled} data-tip=${option.help} onClick=${() => { if (option.value !== value) onChange(option.value); }}>
      ${option.picture}<span>${option.label}</span></button>`)}</div>`;
}

/**
 * A slider whose changes reach the document at most every `every` milliseconds while it is dragged, because
 * a new start or lattice restarts the model. `onCommit(value)` should use `edit` with a merge key.
 */
export function LiveSlider({ value, onCommit, every = 250, ...rest }) {
  const [draft, setDraft] = useState(null);
  const work = useRef({ timer: 0, last: undefined, next: undefined, commit: onCommit });
  work.current.commit = onCommit;
  useEffect(() => () => clearTimeout(work.current.timer), []);
  const flush = () => { const state = work.current; clearTimeout(state.timer); state.timer = 0; if (state.next !== state.last) { state.last = state.next; state.commit(state.next); } };
  return html`<${Slider} ...${rest} value=${draft ?? value}
    onInput=${(next) => { const state = work.current; if (draft === null) state.last = value; setDraft(next); state.next = next; if (!state.timer) state.timer = setTimeout(flush, every); }}
    onChange=${(next) => { const state = work.current; if (draft === null && state.next !== next) state.last = value; state.next = next; flush(); sealEdit(); setDraft(null); }} />`;
}

/** Runs the last of many calls at most every `every` ms: `const run = useThrottle(300); run(() => ...)`; `run.now()`. */
export function useThrottle(every) {
  const state = useRef({ timer: 0, work: null });
  useEffect(() => () => clearTimeout(state.current.timer), []);
  const now = () => { const { work, timer } = state.current; clearTimeout(timer); state.current = { timer: 0, work: null }; work?.(); };
  const run = (work) => { state.current.work = work; state.current.timer ||= setTimeout(now, every); };
  run.now = now;
  run.drop = () => { clearTimeout(state.current.timer); state.current = { timer: 0, work: null }; };
  return run;
}

const COLOR_NAMES = ['green', 'red', 'blue', 'yellow', 'violet', 'cyan', 'orange', 'lime'];

/** The colour of a type of cells: the palette of the microscope, or any other colour. */
export function ColorPicker({ value, label, onChange }) {
  return html`<${Popover} class="su-color-popover" button=${({ open, toggle }) => html`<button type="button" class="su-swatch-button" aria-label=${`Colour of ${label}`} data-tip="Colour" aria-expanded=${open} onClick=${toggle}><i style=${{ background: value }}></i></button>`}>
    ${(close) => html`<div class="su-color-picker"><div class="su-swatches">${SPECIES_COLORS.map((color, index) => html`
        <button type="button" class="su-swatch" aria-label=${COLOR_NAMES[index]} aria-pressed=${color === value.toLowerCase()} style=${{ background: color }} onClick=${() => { onChange(color); close(); }}>
          ${color === value.toLowerCase() && html`<${Icon} name="check" size=${14} stroke=${3} />`}</button>`)}</div>
      <label class="su-custom-color"><input type="color" value=${value} onChange=${(event) => onChange(event.target.value)} /><span>Another colour…</span></label></div>`}
  <//>`;
}

/** A name that must be a Python identifier and not taken: spaces and hyphens become _, as in the blocks; anything else wrong is said at once. */
export function NameField({ value, taken, onChange, label, what }) {
  const [draft, setDraft] = useState(null);
  const name = draft?.trim().replace(/[\s-]+/g, '_') ?? value;
  const problem = name === value ? null : nameProblem(name, taken, what);
  const commit = () => { if (name !== value && !problem) onChange(name); setDraft(null); };
  return html`<div class="su-name-field"><input type="text" class="input mono" aria-label=${label} aria-invalid=${!!problem} spellcheck=${false} value=${draft ?? value}
      onInput=${(event) => setDraft(event.target.value)} onBlur=${commit}
      onKeyDown=${(event) => { if (event.key === 'Enter') event.target.blur(); else if (event.key === 'Escape') { event.stopPropagation(); setDraft(null); } }} />
    ${problem && html`<div class="hint error" role="alert">${problem}</div>`}</div>`;
}
// Words of Python, and the attributes and methods of the model classes (lgca/base.py and others): a field becomes
// an attribute of the model, so it cannot have one of these names.
const RESERVED = new Set(`
  and as assert async await break class continue def del elif else except finally for from global if import in is
  lambda nonlocal not or pass raise return try while with yield True False None
  K add_family animate_config animate_density animate_density_cubes animate_flow animate_flux animate_scalarfield
  apply_abc apply_boundaries apply_inflowbc apply_pbc apply_rbc bc c calc_entropy calc_family_generations
  calc_family_pop_alive calc_flux calc_generation_pop calc_generation_pop_t calc_init_families_pop
  calc_init_families_pop_t calc_max_label calc_mean_alignment calc_normalized_entropy calc_permutations
  calc_polar_alignment_parameter calc_prop_mean calc_prop_mean_spatiotemp calc_velocity_correlation calc_vorticity
  capacity cell_density channel_pop channel_weight cix ciy ciz convert_bool_to_ib convert_int_to_ib coord_pairs data
  dims dx dy dz enable_propagation filter_family_population_t geometry get_flux_permutations get_permutations get_prop
  get_si_permutations gradient i init_coords init_families init_nodes interaction interaction_params interactions l
  length_checker list_families_alive live_animate_config live_animate_density live_animate_flow live_animate_flux lx
  ly lz maxlabel mean_prop_t muller_plot n_species nb_sum nodes nodes_t nonborder num_families_alive
  num_families_alive_t num_families_total num_families_total_t occupied orientation plot_config plot_density
  plot_density_cubes plot_flow plot_flux plot_prop_2dhist plot_prop_hist plot_prop_spatial plot_prop_timecourse
  plot_scalarfield plot_vectorfield print_interactions print_nodes propagate_ancestor_to_descendants
  propagate_family_prop_to_cells propagate_pop_to_parents propagation props r_int r_poly random_reset restchannels rng
  set_bc set_dims set_interaction set_r_int setup_figure species_density timeevo timestep total_population
  total_population_t update_dynamic_fields velocities velocitychannels xcoords ycoords zcoords`.split(/\s+/));
export function nameProblem(name, taken = [], what = 'name') {
  if (!name) return 'Type a name.';
  if (!/^[A-Za-z_]\w*$/.test(name)) return 'Use letters, digits and _ only, and start with a letter, e.g. matrix_density.';
  if (RESERVED.has(name)) return `“${name}” already means something in biolgca. Choose another name.`;
  if (taken.includes(name)) return `There is already a ${what} called “${name}”.`;
  return null;
}
export function freeName(base, taken) {
  if (!taken.includes(base) && !RESERVED.has(base)) return base;
  for (let i = 2; ; i += 1) if (!taken.includes(`${base}_${i}`)) return `${base}_${i}`;
}
