// Ties the workspace to the document and the server: every change of the blocks is checked, a valid program
// goes into the document (and so into the running model) at once, an invalid one leaves the last valid rule
// running. Title, values and ranges of the rule share the undo history of the workspace.
import { signal, effect, batch, untracked } from '../lib.js';
import { doc, setUi, sealEdit } from '../store.js';
import { api } from '../connection.js';
import { rule } from './choices.js';
import { adapt } from './templates.js';
import { readRule, writeRule, fingerprint, looseOf, keepLoose } from './rule.js';
import { RuleWorkspace } from './workspace.js';
import { parameterUses, same } from './program.js';

/** The answer of the check: `{state: 'waiting' | 'ready' | 'offline', ok, issues, text, python, operator}`. */
export const report = signal({ state: 'waiting', ok: true, issues: [], text: '', python: '' });
/** `{canUndo, canRedo, loose, empty, uses}` of the workspace. */
export const board = signal({ canUndo: false, canRedo: false, loose: 0, empty: true, uses: {} });

const DELAY = 250;
const settingsOf = ({ title, values, ranges }) => ({ title, values, ranges });

export class Editor {
  constructor(Blockly, element, target, blocks) {
    const now = readRule(target);
    this.target = target;
    this.program = now.program;
    batch(() => { rule.value = now; report.value = { state: 'waiting', ok: true, issues: [], text: '', python: '' }; });
    this.board = new RuleWorkspace(Blockly, element, {
      blocks, kind: now.kind, onChange: (result) => this.changed(result), onSettings: (settings) => this.applySettings(settings), onState: () => this.state(),
    });
    this.board.onParameters = (settings) => this.settings(settings, { structure: true });
    this.written = fingerprint(now);
    this.board.load(now, looseOf(target.key));
    this.state();
    this.stop = effect(() => { const current = doc.value; untracked(() => this.follow(current)); });
    this.check();
  }

  dispose() {
    this.stop();
    clearTimeout(this.timer);
    const last = this.waiting ? this.check(true) : null;
    this.board.dispose();
    this.disposed = true;
    if (last) last.finally(sealEdit); else sealEdit();
    rule.value = null;
  }

  // ------------------------------------------------------------- from the document

  /** The document changed: by us (nothing to do), by undo or another panel (load the rule again). */
  follow() {
    if (this.disposed || !this.stop && !this.written) return;
    const now = readRule(this.target);
    if (!now) { setUi({ screen: 'model', builder: null }); return; }
    const print = fingerprint(now);
    if (print !== this.written) {
      this.written = print; this.program = now.program;
      rule.value = now;
      this.board.load(now, looseOf(this.target.key));
      this.schedule(0);
    }
    const { state, space } = doc.value.model, about = JSON.stringify([space.geometry, state.n_species, state.restchannels, state.volume_exclusion, state.identity_based, Object.keys(state.fields), Object.keys(state.traits), doc.value.studio.species]);
    if (this.about !== undefined && this.about !== about) { this.board.refreshChoices(); this.schedule(0); }
    this.about = about;
  }

  // ------------------------------------------------------------ from the workspace

  changed({ program, loose, changed }) {
    keepLoose(this.target.key, loose);
    if (!changed) return;
    this.program = program;
    this.schedule();
  }
  state() {
    if (!this.board) return;
    const next = { canUndo: this.board.canUndo, canRedo: this.board.canRedo, loose: this.board.workspace.getTopBlocks(false).length - 1, empty: !this.program.length, uses: parameterUses(this.program, this.board.table) };
    if (!same(next, board.value)) board.value = next;
  }

  schedule(delay = DELAY) { this.waiting = true; clearTimeout(this.timer); this.timer = setTimeout(() => this.check(), delay); }

  /** Ask the server; `leaving`: the builder closes, only the document matters. */
  async check(leaving = false) {
    this.waiting = false;
    const turn = this.turn = (this.turn || 0) + 1, { target, program } = this, { kind, title, values, ranges } = rule.value;
    let answer;
    try { answer = await api('blocks/check', { body: { kind, program, values, document: doc.value } }); } catch (error) {
      if (turn === this.turn && !leaving && !this.disposed) { report.value = { ...report.value, state: 'offline', message: error.message }; this.schedule(4000); }
      return;
    }
    if (turn !== this.turn) return;
    if (answer.ok) this.write({ program, title, values, ranges, name: answer.operator });
    if (leaving || this.disposed) return;
    report.value = { state: 'ready', ok: true, issues: [], text: '', python: '', ...answer };
    this.board.showIssues(report.value.issues ?? []);
    this.state();
  }

  write(changes) {
    const now = readRule(this.target);
    if (!now) return;
    if (Object.entries(changes).every(([key, value]) => same(value, now[key]))) return;
    this.written = fingerprint({ ...now, ...changes });
    writeRule(this.target, changes);
  }

  // --------------------------------------------------------- title and parameters

  /** Change title, values or ranges as one step of undo; `structure`: names changed, check before writing. */
  settings(next, { structure = false } = {}) {
    const before = this.dragFrom ?? settingsOf(rule.value);
    this.dragFrom = null;
    const after = { ...settingsOf(rule.value), ...next };
    rule.value = { ...rule.value, ...after };
    this.board.recordSettings(before, after);
    if (structure) this.schedule(0); else this.pushSettings();
  }
  /** A slider that moves: the running model follows, undo gets one step when it is let go. */
  live(next) {
    this.dragFrom ??= settingsOf(rule.value);
    rule.value = { ...rule.value, ...next };
    this.pushSettings();
  }
  /** Undo or redo of title, values and ranges. */
  applySettings(settings) { rule.value = { ...rule.value, ...settings }; this.schedule(0); }
  /** Title and numbers need no check: they go to the document at once, for names that are in it. */
  pushSettings() {
    const now = readRule(this.target), { title, values, ranges } = rule.value;
    if (!now) return;
    const known = (all, old) => Object.fromEntries(Object.entries(old).map(([name, value]) => [name, all[name] ?? value]));
    this.write({ title, values: known(values, now.values), ranges: { ...known(ranges, now.ranges), ...Object.fromEntries(Object.entries(ranges).filter(([name]) => name in now.values)) } });
    this.schedule();
  }

  addParameter(name, value, range) {
    const { values, ranges } = rule.value;
    this.settings({ values: { ...values, [name]: value }, ranges: { ...ranges, [name]: range } }, { structure: true });
    this.board.refreshChoices();
  }
  renameParameter(from, to) {
    const move = (all) => Object.fromEntries(Object.entries(all).map(([name, value]) => [name === from ? to : name, value]));
    this.board.group(() => {
      this.settings({ values: move(rule.value.values), ranges: move(rule.value.ranges) }, { structure: true });
      this.board.renameParameter(from, to);
    });
    this.board.refreshChoices();
  }
  /** Blocks that read it get its present value instead. */
  removeParameter(name) {
    const { [name]: value, ...values } = rule.value.values, { [name]: _, ...ranges } = rule.value.ranges;
    this.board.group(() => { this.board.inlineParameter(name, value); this.settings({ values, ranges }, { structure: true }); });
    this.board.refreshChoices();
  }

  // -------------------------------------------------------------------- templates

  /** Replace the rule by a template, with what the template needs of the model. */
  async start(template) {
    const program = await adapt(template);
    if (!program || this.disposed) return;
    this.board.group(() => {
      const { title } = rule.value, given = /^My (rule|cue)$/.test(title) || this.fromTemplate === title;
      this.fromTemplate = template.title;
      this.settings({ title: given || !title ? template.title : title, values: { ...template.values }, ranges: structuredClone(template.ranges ?? {}) }, { structure: true });
      this.board.replace(program);
    });
    this.board.closeToolbox();
    requestAnimationFrame(() => { if (!this.disposed) this.board.fit(); });
  }
}
