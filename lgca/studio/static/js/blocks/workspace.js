// One Blockly workspace that holds one rule: fills the toolbox, loads and reads the program, and shows
// which block a problem belongs to. Knows nothing about the document except through js/blocks/choices.js.
import { BODY, HATS, NUMBER, PREFIX, blockTable, blockAt, blockToState, readWorkspace, statementsToState, encode, walk, isParameter, stateToBlock } from './program.js';
import { MEDIA } from './load.js';
import { defineBlocks } from './definitions.js';
import { makeTheme } from './theme.js';
import { FIRST, choices, rule, create, ensure, lacks, remembered, isIdentityBased, speciesCount } from './choices.js';
import { contextsAt, contextsOf } from './connections.js';
import { toast } from '../ui.js';

const SETTINGS = 'studio_settings';
/** The copied block, for all rules: `{state, uses: {parameter: [value, range]}}`. */
let clipboard = null;
/** Room for the empty frame beside the open toolbox. */
const FRAME = 206;

export class RuleWorkspace {
  /**
   * `onChange({program, paths, loose, settings})` after every change (not while a block is dragged);
   * `onSettings(settings)` when undo brings back title, values or ranges.
   */
  constructor(Blockly, element, { blocks, kind, onChange, onSettings, onState }) {
    this.Blockly = Blockly; this.element = element; this.kind = kind;
    this.blocks = blocks; this.table = blockTable(blocks);
    this.onChange = onChange; this.onSettings = onSettings; this.onState = onState;
    this.paths = []; this.last = '';
    defineBlocks(Blockly, this.table);
    this.usable = blocks.blocks.filter((block) => kind === 'rule' || ['any', 'cue', undefined].includes(block.context));
    this.phrases = phrasesFor(blocks, kind);
    this.categories = blocks.categories.filter((category) => this.usable.some((block) => block.category === category.name));
    this.workspace = Blockly.inject(element, {
      renderer: 'studio', theme: makeTheme(Blockly, blocks.categories), media: MEDIA, sounds: false, trashcan: false, collapse: false, comments: false, disable: false,
      toolbox: this.toolbox(), plugins: { flyoutsVerticalToolbox: 'studio', connectionChecker: 'studio', metricsManager: 'studio' },
      grid: { spacing: 24, length: 1, colour: getComputedStyle(document.documentElement).getPropertyValue('--line-2').trim(), snap: false },
      zoom: { controls: false, wheel: false, pinch: true, startScale: 1, minScale: 0.4, maxScale: 1.6, scaleSpeed: 1.15 },
      move: { scrollbars: true, drag: true, wheel: true },
    });
    this.workspace.registerToolboxCategoryCallback('studio:phrases', () => this.readyMade());
    for (const category of this.categories) this.workspace.registerToolboxCategoryCallback(`studio:${category.name}`, () => this.contents(category));
    for (const [name, work] of Object.entries({ parameter: () => create('parameter', {}), trait: () => create('trait', {}), species: () => ensure.species(2), rest: () => ensure.rest() })) this.workspace.registerButtonCallback(`studio:${name}`, work);
    this.listener = (event) => this.onEvent(event);
    this.workspace.addChangeListener(this.listener);
    this.workspace.flyoutLimit = () => { const room = this.workspace.getMetricsManager().getViewMetrics().width; return this.empty ? Math.max(360, room - FRAME) : Math.max(360, Math.min(room - 24, room * 0.66)); };
    this.workspace.rowRoom = () => Math.max(400, this.workspace.getMetricsManager().getViewMetrics().width - 64);
    // a name typed into a number makes a parameter (js/blocks/fields.js)
    this.workspace.hasParameter = (name) => name in (rule.value?.values ?? {});
    this.workspace.nameNumber = (field, name) => this.nameNumber(field, name);
    this.defineSettingsEvent();
    this.watchFlyout();
    this.size = `${element.clientWidth}x${element.clientHeight}`;
  }

  dispose() {
    this.disposed = true;
    window.removeEventListener('pointerdown', this.forget, true); window.removeEventListener('keydown', this.forget, true);
    this.Blockly.hideChaff();
    this.workspace.dispose();
  }

  // ---------------------------------------------------------------- toolbox

  toolbox() {
    return { kind: 'categoryToolbox', contents: [...(this.phrases.length ? [{ kind: 'category', name: 'Ready-made', custom: 'studio:phrases', toolboxitemid: 'studio-phrases', icon: 'wand-sparkles', studioColour: 'var(--accent)', studioHelp: 'Whole steps for common wishes, such as following a signal. Take one and change it.' }] : []), ...this.categories.map((category) => ({ kind: 'category', name: category.title, custom: `studio:${category.name}`, toolboxitemid: `studio-${category.name}`, icon: category.icon, studioColour: category.color, studioHelp: category.help }))] };
  }
  /** Whole steps to take and change; those that the model cannot run are named by what they lack. */
  readyMade() {
    const fits = this.phrases.filter((phrase) => !lacksOf(phrase.program, this.table)), missing = new Set(this.phrases.map((phrase) => lacksOf(phrase.program, this.table)).filter(Boolean));
    return [{ kind: 'label', text: 'Whole steps for common wishes. Take one and change it.', 'web-class': 'studio-flyout-head', gap: 12 }, ...fits.flatMap((phrase) => this.phrase(phrase)), ...hints(missing)];
  }
  phrase({ title, program }) {
    return [{ kind: 'label', text: title, 'web-class': 'studio-flyout-title', gap: 3 }, { ...this.fresh(this.table[program.block], program), gap: 18 }];
  }
  contents(category) {
    const blocks = this.usable.filter((block) => block.category === category.name), missing = new Set(blocks.map(lacks).filter(Boolean));
    return [...lines(firstSentence(category.help) || category.title, Math.min(80, this.workspace.flyoutLimit() / 6.2)).map((text, index, all) => ({ kind: 'label', text, 'web-class': 'studio-flyout-head', gap: index < all.length - 1 ? 1 : 12 })), ...blocks.filter((block) => !lacks(block)).flatMap((block) => this.entry(block)),
      ...hints(missing)];
  }
  /** A block of the toolbox with the line that says what it does; own parameters appear one by one. */
  entry(definition) {
    const label = lines(firstSentence(definition.help), Math.min(86, this.workspace.flyoutLimit() / 5.3)).map((text) => ({ kind: 'label', text, 'web-class': 'studio-flyout-help', gap: 1 }));
    label.at(-1).gap = 15;
    if (isParameter(definition)) {
      const names = Object.keys(rule.value?.values ?? {});
      const argument = definition.arguments.find((item) => item.type === 'name').name;
      return [...names.map((name) => ({ ...this.fresh(definition, { [argument]: name }), gap: 10 })), { kind: 'button', text: 'New parameter…', callbackkey: 'studio:parameter', gap: 8 }, ...label];
    }
    const reads = definition.shape === 'value' && definition.arguments?.find((argument) => argument.of === 'variable');
    if (reads) return remembered.value.length ? [...remembered.value.map((name) => ({ ...this.fresh(definition, { [reads.name]: name }), gap: 8 })), ...label] : [];
    return [{ ...this.fresh(definition), gap: 3 }, ...label];
  }
  /** A new block with its default values; choices without a default take the first thing there is. */
  fresh(definition, given = {}) {
    const program = { ...given, block: definition.type };
    for (const argument of definition.arguments ?? []) {
      let value = structuredClone(given[argument.name] ?? argument.default);
      if ((value === undefined || value === null) && !['number', 'boolean', 'vector', 'statements', 'constant', 'text'].includes(argument.type)) {
        const list = choices(argument).filter((choice) => !choice.create);
        if (!list.some((choice) => choice.value === null)) value = list[0]?.value ?? null;
      }
      if (value !== undefined) program[argument.name] = value;
    }
    walk(program, (block) => {              // blocks inside the default values, too
      for (const argument of this.table[block.block]?.arguments ?? []) if (FIRST.has(argument.type) && (block[argument.name] ?? null) === null) block[argument.name] = choices(argument).find((choice) => !choice.create)?.value ?? null;
    });
    const strip = (state) => { delete state.id; delete state.data; for (const input of Object.values(state.inputs ?? {})) { if (input.block) strip(input.block); if (input.shadow) strip(input.shadow); } return state; };
    return { kind: 'block', ...strip(blockToState(program, this.table, definition.shape)) };
  }
  /** Show the blocks that match a search text, or close the results with an empty one. */
  search(text) {
    const words = text.toLowerCase().split(/\s+/).filter(Boolean), toolbox = this.workspace.getToolbox(), flyout = toolbox.getFlyout();
    toolbox.clearSelection();
    if (!words.length) { flyout.hide(); return; }
    const titles = Object.fromEntries(this.categories.map((category) => [category.name, category.title]));
    const rank = (block) => {
      const names = `${block.message.replace(/%\w+/g, ' ')} ${block.type}`.toLowerCase(), keys = `${names} ${block.keywords ?? ''}`;
      const all = `${keys} ${titles[block.category]} ${block.help} ${block.example ?? ''} ${JSON.stringify(block.arguments ?? [])}`.toLowerCase();
      return words.every((word) => names.includes(word)) ? 3 : words.every((word) => says(keys, word)) ? 2 : words.every((word) => says(all, word)) ? 1 : 0;
    };
    const ranked = this.usable.map((block) => [rank(block), block]).filter(([score]) => score).sort((a, b) => b[0] - a[0]);
    const steps = this.phrases.filter((phrase) => words.every((word) => says(`${phrase.title} ${phrase.keywords}`.toLowerCase(), word)));
    const fits = ranked.filter(([, block]) => !lacks(block)).slice(0, 12).map(([, block]) => block), phrases = steps.filter((phrase) => !lacksOf(phrase.program, this.table)).slice(0, 4);
    // what the words mean but this model cannot do: say what it takes instead of "nothing found"
    const missing = new Set([...ranked.filter(([score]) => score > 1).map(([, block]) => lacks(block)), ...steps.map((phrase) => lacksOf(phrase.program, this.table))].filter(Boolean));
    const wanted = `“${text.trim()}”`, some = fits.length + phrases.length > 0;
    flyout.show([{ kind: 'label', text: some ? `Blocks for ${wanted}` : missing.size ? `For ${wanted} the model needs something more.` : `No block for ${wanted}. Try “division”, “neighbours” or “signal”.`, 'web-class': 'studio-flyout-head' },
      ...phrases.flatMap((phrase) => this.phrase(phrase)), ...(phrases.length && fits.length ? [{ kind: 'label', text: 'Single blocks', 'web-class': 'studio-flyout-title', gap: 6 }] : []), ...fits.flatMap((block) => this.entry(block)), ...hints(missing)]);
  }
  /** Without a mouse: Enter in the search takes the first block that was found, the arrow down goes to the list. */
  takeFirst() {
    const [block] = this.workspace.getFlyout().getWorkspace().getTopBlocks(true);
    if (!block || !this.workspace.getFlyout().isVisible()) return false;
    this.take(block);
    return true;
  }
  /** Add a copy of a block of the toolbox to the rule, as a click on it does. */
  take(block) {
    this.group(() => {
      const { id: _, x: __, y: ___, ...state } = this.Blockly.serialization.blocks.save(block);
      const made = this.Blockly.serialization.blocks.append(state, this.workspace, { recordUndo: true });
      this.append({ blockId: made.id, group: this.Blockly.Events.getGroup() });
      if (!made.disposed) this.Blockly.getFocusManager().focusNode(made);
    });
  }
  enterFlyout() {
    const [block] = this.workspace.getFlyout().getWorkspace().getTopBlocks(true);
    if (!block || !this.workspace.getFlyout().isVisible()) return false;
    this.Blockly.getFocusManager().focusNode(block);
    return true;
  }
  /** The view to begin with: the rule in full, or for an empty one the toolbox open beside the frame. */
  open() {
    if (!this.empty) { this.fit(); return; }
    this.openCategory(0);
    this.fit({ left: this.workspace.getFlyout().getWidth() - 14 });
    this.openCategory(0);
  }
  get empty() { return !this.last || this.last === '[]'; }
  openCategory(index = 0) { const toolbox = this.workspace.getToolbox(); toolbox.setSelectedItem(toolbox.getToolboxItems()[index]); }
  closeToolbox() { this.workspace.getToolbox().clearSelection(); this.workspace.getFlyout().hide(); }
  /** Lists on the blocks and in the toolbox follow the document. */
  refreshChoices() {
    const { Events } = this.Blockly, record = Events.getRecordUndo();
    Events.setRecordUndo(false);
    for (const block of this.workspace.getAllBlocks(false)) for (const input of block.inputList) for (const field of input.fieldRow) field.refresh?.();
    Events.setRecordUndo(record);
    if (this.workspace.getFlyout()?.isVisible()) this.workspace.getToolbox().refreshSelection();
  }

  // ------------------------------------------------------------ load and read

  /** Show a rule: replaces everything and forgets the history of undo. */
  load({ program }, loose = []) {
    this.state(program, loose, false);
    this.workspace.clearUndo();
    this.onState?.();
  }
  /** Replace the program as one undoable step (a template). */
  replace(program) {
    const saved = readWorkspace(this.save(), this.table);
    this.state(program, saved.loose, true);
  }
  state(program, loose, undoable) {
    const body = statementsToState(program, this.table), { Blockly, workspace } = this;
    const hat = { type: HATS[this.kind], x: 24, y: 20, ...(body ? { inputs: { [BODY]: { block: body } } } : {}) };
    workspace.connectionChecker.lenient = true;
    try {
      if (!undoable) {
        Blockly.serialization.workspaces.load({ blocks: { languageVersion: 0, blocks: [hat, ...loose] } }, workspace, { recordUndo: false });
        this.read(true);
        return;
      }
      Blockly.Events.setGroup(true);
      const own = this.hat(), first = own.getInputTargetBlock(BODY);
      if (first) first.dispose(false);
      if (body) {
        const made = Blockly.serialization.blocks.append(body, workspace, { recordUndo: true });
        own.getInput(BODY).connection.connect(made.previousConnection);
      }
      Blockly.Events.setGroup(false);
    } finally { workspace.connectionChecker.lenient = false; }
  }
  hat() { return this.workspace.getTopBlocks(false).find((block) => block.type === HATS[this.kind]); }
  save() { return this.Blockly.serialization.workspaces.save(this.workspace); }

  /** Read the program out of the workspace and report it if it changed. */
  read(silent = false) {
    if (this.disposed) return;
    const result = readWorkspace(this.save(), this.table);
    this.paths = result.paths;
    for (const block of this.workspace.getTopBlocks(false)) block.getSvgRoot().classList.toggle('studio-loose', block.type !== HATS[this.kind]);
    const names = new Set();
    walk(result.program, (block) => { for (const argument of this.table[block.block]?.arguments ?? []) if (argument.of === 'variable' && this.table[block.block].shape === 'statement' && block[argument.name]) names.add(block[argument.name]); });
    if (encode([...names]) !== encode(remembered.value)) { remembered.value = [...names]; this.refreshChoices(); }
    const now = JSON.stringify(result.program);
    const changed = now !== this.last, first = this.empty && !silent && changed;
    this.last = now;
    if (first) this.settle();
    if (changed || !silent) this.clearLoose();
    if (!silent) this.onChange?.({ ...result, changed });
    this.onState?.();
    return result;
  }

  /** Loose blocks that the rule would cover move below it. */
  clearLoose() {
    const { Events } = this.Blockly, hat = this.hat(), record = Events.getRecordUndo();
    if (!hat) return;
    const box = hat.getBoundingRectangle();
    let free = box.bottom + 28;
    Events.setRecordUndo(false);
    for (const block of this.workspace.getTopBlocks(true)) {
      if (block === hat) continue;
      const own = block.getBoundingRectangle();
      if (own.left < box.right && own.right > box.left && own.top < box.bottom && own.bottom > box.top) block.moveBy(0, free - own.top);
      const now = block.getBoundingRectangle();
      if (now.top >= box.bottom) free = Math.max(free, now.bottom + 14);
    }
    Events.setRecordUndo(record);
  }

  /** A click on a block of the toolbox adds it at the end of the rule (Blockly alone would leave it loose). */
  watchFlyout() {
    let from = null;
    const svg = this.element.querySelector('.blocklyFlyout');
    svg.addEventListener('pointerdown', (event) => { from = event; }, true);
    svg.addEventListener('pointerup', (event) => { if (from && Math.hypot(event.clientX - from.clientX, event.clientY - from.clientY) < 5) this.clicked = true; from = null; }, true);
    // Enter on a block of the toolbox adds it too; Blockly alone would leave it loose and ask for a place
    this.element.addEventListener('keydown', (event) => {
      const block = event.key === 'Enter' && this.Blockly.getFocusManager().getFocusedNode();
      if (!block || block.workspace !== this.workspace.getFlyout()?.getWorkspace() || !block.studioDefinition) return;
      event.preventDefault(); event.stopPropagation();
      this.take(block.getRootBlock());
    }, true);
    // the event that a block was made may come late on a slow machine: the click counts until the next one
    this.forget = () => { this.clicked = false; };
    window.addEventListener('pointerdown', this.forget, true); window.addEventListener('keydown', this.forget, true);
  }
  append(event) {
    this.clicked = false;
    const block = this.workspace.getBlockById(event.blockId), { Events } = this.Blockly;
    if (!block || block.getParent()) return;
    Events.setGroup(event.group);
    this.closeToolbox(); this.onAdded?.();
    const together = this.joinDecision(block);
    if (together) { Events.setGroup(false); this.reveal(together); this.point(this.pathOf(together)); toast('Added to the choice of direction that is there: the cues are weighed in one decision.'); this.fromToolbox = together.id; this.askMissing(together.id); return; }
    if (block.previousConnection) this.placeFor(block)?.connect(block.previousConnection);
    else this.emptySocket(block.outputConnection.getCheck())?.connect(block.outputConnection);
    if (!block.getParent()) {                 // nowhere to put it: below the rule, in sight
      const box = this.hat().getBoundingRectangle(), at = block.getRelativeToSurfaceXY();
      block.moveBy(box.left + 20 - at.x, box.bottom + 28 - at.y);
    }
    Events.setGroup(false);
    this.reveal(block);
    this.fromToolbox = block.id; this.askMissing(block.id);
  }
  /** Copy or cut the chosen block with all that is inside; false if none is chosen. */
  copy(cut = false) {
    const block = this.Blockly.getSelected();
    if (!block?.studioDefinition || block.isShadow() || block.workspace !== this.workspace) return false;
    const state = this.Blockly.serialization.blocks.save(block, { addNextBlocks: false }), uses = {};
    walk([stateToBlock(state, this.table)], (item) => { if (isParameter(this.table[item.block]) && item.name in (rule.value?.values ?? {})) uses[item.name] = [rule.value.values[item.name], rule.value.ranges[item.name]]; });
    clipboard = { state, uses };
    if (cut) block.dispose(true);
    return true;
  }
  /** Put the copied block at the end of the rule, also in another rule; it brings its own parameters along. */
  paste() {
    if (!clipboard) return false;
    const { state, uses } = clipboard, missing = Object.entries(uses).filter(([name]) => !(name in (rule.value?.values ?? {})));
    this.group(() => {
      if (missing.length) {
        const { values, ranges } = rule.value;
        this.onParameters?.({ values: { ...values, ...Object.fromEntries(missing.map(([name, [value]]) => [name, value])) }, ranges: { ...ranges, ...Object.fromEntries(missing.filter(([, [, range]]) => range).map(([name, [, range]]) => [name, range])) } });
      }
      const block = this.Blockly.serialization.blocks.append(structuredClone(state), this.workspace, { recordUndo: true });
      if (block.previousConnection) this.placeFor(block)?.connect(block.previousConnection); else this.emptySocket(block.outputConnection.getCheck())?.connect(block.outputConnection);
      if (!block.getParent()) { const box = this.hat().getBoundingRectangle(), at = block.getRelativeToSurfaceXY(); block.moveBy(box.left + 20 - at.x, box.bottom + 28 - at.y); }
      this.reveal(block);
      this.Blockly.common.setSelected(block);
    });
    if (missing.length) this.refreshChoices();
    return true;
  }
  /**
   * A second "choose direction" would undo the first one. Its cues join the first instead, if both are about
   * the same cells; answers the first of these cues, or null.
   */
  joinDecision(block) {
    const cues = block.getInput('cues')?.connection, own = this.hat().getInput(BODY).connection;
    if (block.type !== `${PREFIX}choose_direction` || !cues?.targetBlock()) return null;
    const about = (item) => ['species', 'channels'].map((name) => item.getFieldValue(name)).join();
    for (let item = own.targetBlock(); item; item = item.getNextBlock()) {
      if (item.type !== block.type || about(item) !== about(block)) continue;
      const first = cues.targetBlock();
      first.previousConnection.disconnect();
      let last = item.getInput('cues').connection;
      while (last.targetBlock()) last = last.targetBlock().nextConnection;
      last.connect(first.previousConnection);
      block.dispose(false);
      return first;
    }
    return null;
  }
  /** A second "choose direction" that was dragged in stays where it is; what it does to the first is said. */
  warnOfTwo(id) {
    const block = this.workspace.getBlockById(id);
    if (block?.type !== `${PREFIX}choose_direction` || !block.getParent()) return;
    const about = (item) => ['species', 'channels'].map((name) => item.getFieldValue(name)).join();
    for (let item = this.hat().getInput(BODY).connection.targetBlock(); item; item = item.getNextBlock()) {
      if (item === block || item.type !== block.type || about(item) !== about(block)) continue;
      toast('The same cells choose their direction twice: the lower block decides, the upper one is lost. Put all cues into one block.', { level: 'warning' });
      return;
    }
  }
  pathOf(block) { this.read(true); return this.paths.find(([, id]) => id === block.id)?.[0] ?? ['program']; }
  /** A new block that needs a field or trait in a model without one asks for it at once. */
  askMissing(id) {
    const block = this.workspace.getBlockById(id), asks = this.fromToolbox === id;
    this.fromToolbox = null;
    if (!asks || !block) return;
    for (const own of block.getDescendants(false)) for (const input of own.inputList) for (const field of input.fieldRow) if (field.isMissing?.()) { field.create(field.argument.type); return; }
  }
  /** The end of the rule, or for cues that of the last "choose direction" (a new one if there is none). */
  placeFor(block) {
    const end = (connection) => { let last = connection; while (last?.targetBlock()) last = last.targetBlock().nextConnection; return last; };
    const contexts = contextsOf(block), own = this.hat().getInput(BODY).connection;
    if (contextsAt(own).some((context) => contexts.includes(context))) return end(own);
    const inputOf = (parent) => Object.values(parent.studioArguments ?? {}).find((argument) => argument.type === 'statements' && contexts.includes(argument.context))?.name;
    const parents = this.hat().getDescendants(true).filter((parent) => inputOf(parent));
    let parent = parents.at(-1);
    if (!parent) {
      const definition = this.usable.find((item) => !lacks(item) && item.arguments?.some((argument) => argument.type === 'statements' && contexts.includes(argument.context)));
      if (!definition) return null;
      const input = definition.arguments.find((argument) => argument.type === 'statements').name, { kind, ...state } = this.fresh(definition, { [input]: [] });
      parent = this.Blockly.serialization.blocks.append(state, this.workspace, { recordUndo: true });
      end(own).connect(parent.previousConnection);
    }
    return end(parent.getInput(inputOf(parent)).connection);
  }
  /** The first socket of the rule that waits for a value of this type. */
  emptySocket(check) {
    for (const block of this.hat().getDescendants(true)) {
      for (const input of block.inputList) if (input.connection && !input.connection.targetBlock() && input.connection.getCheck()?.some((type) => check?.includes(type))) return input.connection;
    }
    return null;
  }

  onEvent(event) {
    const { Events } = this.Blockly;
    if (event.type === Events.BLOCK_CREATE && this.clicked) this.append(event);
    if (event.type === Events.BLOCK_DRAG) {
      this.dragging = event.isStart;
      // dragged out of the toolbox: the search is over, so that the open toolbox does not cover the rule
      if (event.blockId === this.fromToolbox) { this.onAdded?.(); this.closeToolbox(); }
      if (!event.isStart) { this.schedule(); this.warnOfTwo(event.blockId); this.askMissing(event.blockId); }
      return;
    }
    if (event.type === Events.BLOCK_CREATE) this.fromToolbox = event.blockId;
    if (event.isUiEvent) return;
    this.schedule();
  }
  schedule() { cancelAnimationFrame(this.pending); this.pending = requestAnimationFrame(() => { if (!this.dragging) this.read(); }); }

  // --------------------------------------------------------------- undo

  /** Title, values and ranges of the rule take part in the undo history of the workspace. */
  defineSettingsEvent() {
    const { Blockly } = this, own = this;
    this.SettingsEvent = class extends Blockly.Events.Abstract {
      constructor(before, after) { super(); this.type = SETTINGS; this.isBlank = false; this.workspaceId = own.workspace.id; this.before = before; this.after = after; }
      isNull() { return JSON.stringify(this.before) === JSON.stringify(this.after); }
      run(forward) { own.onSettings?.(structuredClone(forward ? this.after : this.before)); }
      toJson() { return { ...super.toJson(), before: this.before, after: this.after }; }
    };
  }
  recordSettings(before, after) { this.Blockly.Events.fire(new this.SettingsEvent(structuredClone(before), structuredClone(after))); }
  /** Several changes as one step of undo. */
  group(work) {
    const { Events } = this.Blockly, before = Events.getGroup();
    if (!before) Events.setGroup(true);
    try { return work(); } finally { if (!before) Events.setGroup(false); }
  }
  undo(redo = false) {
    this.Blockly.hideChaff();
    // Blockly records a change one frame later: wait for that, or the step before it would be undone.
    requestAnimationFrame(() => setTimeout(() => { if (!this.disposed) { this.workspace.undo(redo); this.schedule(); } }, 0));
  }
  get canUndo() { return this.workspace.getUndoStack().length > 0; }
  get canRedo() { return this.workspace.getRedoStack().length > 0; }

  // --------------------------------------------------------- own parameters

  /** Every field on the blocks that names the own parameter `name`. */
  parameterFields(name) {
    const fields = [];
    for (const block of this.workspace.getAllBlocks(false)) {
      const definition = this.table[block.type.slice(PREFIX.length)];
      if (!isParameter(definition)) continue;
      const field = block.getField(definition.arguments.find((argument) => argument.type === 'name').name);
      if (field.getValue() === encode(name)) fields.push(field);
    }
    return fields;
  }
  /** Put the parameter `name` in the place of a number; a new one starts with this number. */
  nameNumber(field, name) {
    const number = field.getSourceBlock(), socket = number.outputConnection?.targetConnection, { values, ranges } = rule.value;
    const definition = Object.values(this.table).find(isParameter);
    if (!socket || !definition) return;
    const value = field.number(), { low, high } = field.range(), made = !(name in values);
    this.group(() => {
      if (made) this.onParameters?.({ values: { ...values, [name]: value }, ranges: { ...ranges, [name]: [low, high] } });
      const { kind: _, ...state } = this.fresh(definition, { [definition.arguments.find((argument) => argument.type === 'name').name]: name });
      const block = this.Blockly.serialization.blocks.append(state, this.workspace, { recordUndo: true });
      if (!number.isShadow()) number.dispose(false);
      socket.connect(block.outputConnection);
      this.Blockly.common.setSelected(block);
    });
    if (made) this.refreshChoices();
  }
  renameParameter(from, to) { for (const field of this.parameterFields(from)) field.setValue(encode(to)); }
  /** Put the number in the place of every block that reads the parameter. */
  inlineParameter(name, value) {
    for (const field of this.parameterFields(name)) {
      const block = field.getSourceBlock(), target = block.outputConnection.targetConnection;
      block.dispose(false);
      const inner = target?.targetBlock();
      if (inner?.type === NUMBER) inner.setFieldValue(value, 'VALUE');
    }
  }

  // ------------------------------------------------------ problems and views

  blockFor(path) {
    let block = this.workspace.getBlockById(blockAt(this.paths, path ?? ['program']));
    while (block?.isShadow()) block = block.getParent();
    return block;
  }
  showIssues(issues) {
    const texts = new Map();
    for (const issue of this.empty ? [] : issues) {
      const block = this.blockFor(issue.path);
      if (block) texts.set(block, [...(texts.get(block) ?? []), issue.message]);
    }
    const { Events } = this.Blockly, record = Events.getRecordUndo();
    Events.setRecordUndo(false);
    for (const block of this.workspace.getAllBlocks(false)) {
      const text = texts.get(block)?.join('\n') ?? null;
      if ((block.studioWarning ?? null) !== text) { block.studioWarning = text; block.setWarningText(text); }
    }
    Events.setRecordUndo(record);
  }
  /** Show which block a sentence is about, without choosing it or moving the view. */
  mark(path, on) { this.blockFor(path)?.getSvgRoot().classList.toggle('studio-marked', on); }
  /** Bring a block into view and point at it. */
  point(path, bubble = false) {
    const block = this.blockFor(path);
    if (!block) return;
    this.reveal(block);
    this.Blockly.common.setSelected(block);
    const root = block.getSvgRoot();
    root.classList.remove('studio-flash'); void root.getBoundingClientRect(); root.classList.add('studio-flash');
    if (bubble) block.getIcon(this.Blockly.icons.IconType.WARNING)?.setBubbleVisible(true);
  }
  /** Scroll only if the first line of the block is out of sight. */
  reveal(block) {
    const view = this.workspace.getMetricsManager().getViewMetrics(true), at = block.getBoundingRectangle();
    if (at.left < view.left || at.top < view.top || at.left + 120 > view.left + view.width || at.top + 48 > view.top + view.height) this.workspace.centerOnBlock(block.id);
  }
  zoom(direction) { this.workspace.zoomCenter(direction); }
  /** The whole rule in view, at most in its natural size, starting at the top left. */
  fit({ left = 0, glide = false } = {}) {
    const { workspace } = this, metrics = workspace.getMetricsManager(), view = metrics.getViewMetrics();
    const box = workspace.getBlocksBoundingBox();
    const width = box.right - box.left + 48, height = box.bottom - box.top + 48;
    const scale = Math.max(0.75, Math.min(1, (view.width - left) / width, view.height / height));
    if (!glide) workspace.setScale(scale);
    const own = workspace.getScale(), x = 24 + left - box.left * own, y = 20 - box.top * own, from = [workspace.scrollX, workspace.scrollY];
    if (!glide || matchMedia('(prefers-reduced-motion: reduce)').matches) { workspace.scroll(x, y); return; }
    const start = performance.now(), move = (now) => {
      if (this.disposed || this.dragging) return;
      const part = Math.min(1, (now - start) / 220), eased = 1 - (1 - part) ** 3;
      workspace.scroll(from[0] + (x - from[0]) * eased, from[1] + (y - from[1]) * eased);
      if (part < 1) requestAnimationFrame(move);
    };
    requestAnimationFrame(move);
  }
  /** After the first block the frame moves from beside the toolbox to its place at the left. */
  settle() {
    const { workspace } = this, view = workspace.getMetricsManager().getViewMetrics(true);
    if (workspace.getBlocksBoundingBox().right > view.left + view.width) this.fit({ glide: true });
  }
  tidy() { this.workspace.cleanUp(); this.fit(); }
  /** Follow the size of the container; closes open lists, so only when it really changed. */
  resize() {
    const { clientWidth, clientHeight } = this.element, size = `${clientWidth}x${clientHeight}`;
    if (size === this.size) return;
    const room = this.workspace.rowRoom();
    this.size = size;
    this.Blockly.svgResize(this.workspace);
    if (this.workspace.rowRoom() !== room) for (const block of this.workspace.getAllBlocks(false)) block.queueRender();
  }
  setTheme() { this.workspace.setTheme(makeTheme(this.Blockly, this.blocks.categories)); this.workspace.getToolbox().refreshTheme(); }
}

/** Blocks that the model has no use for are not offered; a line says why, and a button changes the model. */
const MISSING = {
  species: ['There are more blocks for two or more cell types.', 'Add a cell type'],
  rest: ['There are more blocks for models with rest channels.', 'Add a rest channel'],
  identity: ['There are more blocks for cells that carry their own traits.', 'New trait…'],
  counted: ['Adding cells and changing their type work in models without traits.'],
  dimensions: ['There are more blocks for flat (2D) lattices.'],
};

/** Lines and buttons at the end of a list for what the model lacks. */
const hints = (missing) => [...missing].flatMap((what) => { const [text, button] = MISSING[what]; return [{ kind: 'label', text, 'web-class': 'studio-flyout-help' }, ...(button ? [{ kind: 'button', text: button, callbackkey: `studio:${what === 'identity' ? 'trait' : what}`, gap: 18 }] : [])]; });

/** Whether a text has the word, also in another form: "secretes" finds "secretion", "dying" does not. */
function says(text, word) {
  if (text.includes(word)) return true;
  const stem = word.replace(/(?:ations?|ions?|ing|ed|es|s|e)$/, '');
  return stem.length >= 4 && text.includes(stem);
}

/** What the model lacks for a program, looking at all of its blocks; null if nothing. */
function lacksOf(program, table) {
  let found = null;
  walk(program, (block) => {
    const definition = table[block.block];
    found ??= definition ? lacks(definition) : 'unknown';
    for (const argument of definition?.arguments ?? []) if (argument.type === 'species' && block[argument.name] >= speciesCount()) found ??= isIdentityBased() ? 'counted' : 'species';
  });
  return found;
}
/** The ready-made steps for a rule; for a cue what they put inside "choose direction". */
function phrasesFor(blocks, kind) {
  const all = blocks.phrases ?? [];
  if (kind === 'rule') return all.map((phrase) => ({ ...phrase, program: phrase.block }));
  return all.filter((phrase) => phrase.block.cues?.length === 1).map((phrase) => ({ ...phrase, program: phrase.block.cues[0] }));
}

export function firstSentence(text = '') {
  return /^.*?(?<!\b(?:e\.g|i\.e))[.!?](?=\s|$)/s.exec(text)?.[0] ?? text;
}
/** A text in lines of at most `width` letters, three of them at most. */
function lines(text, width = 86) {
  const rows = [''];
  for (const word of text.split(/\s+/)) if (rows.at(-1).length + word.length < width) rows[rows.length - 1] += ` ${word}`; else rows.push(word);
  const [first, second, third, ...rest] = rows.map((row) => row.trim());
  return [first, second, third && third + (rest.length ? '…' : '')].filter(Boolean);
}
