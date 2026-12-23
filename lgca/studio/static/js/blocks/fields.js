// The fields on the blocks: a drop-down whose entries follow the document, and a number with a slider.
import { ICONS } from '../icons.js';
import { FIRST, choices, create, isHidden, labelFor } from './choices.js';
import { NONE, decode, encode } from './program.js';
import { formatNumber, niceStep } from '../ui.js';

const CREATE = 'create:', DOT = 13;

export function registerFields(Blockly) {
  const { utils, fieldRegistry } = Blockly;

  /** Drop-down list; its value is JSON text (js/blocks/program.js). */
  class ChoiceField extends Blockly.FieldDropdown {
    constructor(argument) {
      super(Blockly.Field.SKIP_SETUP);
      this.argument = argument;
      this.menuGenerator_ = () => this.entries();
      this.setValue(encode(argument.default ?? choices(argument).find((choice) => !choice.create)?.value ?? null));
    }
    static fromJson(options) { return new this(options.argument); }
    choices() { return choices(this.argument); }
    selected() {
      const value = decode(this.getValue()), known = this.choices().filter((choice) => !choice.create);
      if (this.argument.of === 'variable' && this.sourceBlock_?.previousConnection && value) return { value, label: value };   // the block that gives the name
      return known.find((choice) => encode(choice.value) === encode(value)) ?? null;
    }
    entries() {
      const list = this.choices(), entries = [], value = this.getValue();
      const made = list.filter((choice) => choice.create), known = list.filter((choice) => !choice.create);
      if (value !== null && value !== undefined && !this.selected()) entries.push([labelFor(this.argument, decode(value)), value]);
      for (const choice of known) entries.push([choice.colour ? menuEntry(choice.label, { colour: choice.colour }) : choice.label, encode(choice.value)]);
      if (made.length && entries.length) entries.push('separator');
      for (const choice of made) entries.push([menuEntry(choice.label, { icon: 'plus' }), CREATE + choice.create]);
      return entries;
    }
    /** Any value is kept, also one that the document lacks: the check explains it, nothing is lost. */
    doClassValidation_(value) { return typeof value === 'string' ? value : null; }
    doValueUpdate_(value) { this.value_ = value; this.isDirty_ = true; this.selectedOption = [this.label(), value]; }
    label() { return this.selected()?.label ?? labelFor(this.argument, decode(this.getValue())); }
    getText_() { return this.label(); }
    /** The names and colours of the document may have changed. */
    refresh() { this.selectedOption = [this.label(), this.getValue()]; this.hideOrShow(); this.forceRerender(); }
    hideOrShow() { this.setVisible(!isHidden(this.argument, decode(this.getValue()))); }
    initView() {
      super.initView();
      this.dot = utils.dom.createSvgElement('circle', { r: 4.5, class: 'studio-dot' }, this.fieldGroup_);
      this.hideOrShow();
    }
    render_() {
      super.render_();
      const colour = this.selected()?.colour;
      this.dot.style.display = colour ? '' : 'none';
      const missing = !this.selected();
      this.fieldGroup_.classList.toggle('studio-missing', missing);
      if (!colour) return;
      this.dot.setAttribute('fill', colour);
      this.dot.setAttribute('cx', this.getConstants().FIELD_BORDER_RECT_X_PADDING + 4.5);
      this.dot.setAttribute('cy', this.size_.height / 2);
      this.textElement_.setAttribute('x', Number(this.textElement_.getAttribute('x')) + DOT);
      this.svgArrow?.setAttribute('transform', this.svgArrow.getAttribute('transform').replace(/\(([\d.]+)/, (_, x) => `(${Number(x) + DOT}`));
      this.size_ = new utils.Size(this.size_.width + DOT, this.size_.height);
      this.positionBorderRect_();
    }
    onItemSelected_(menu, item) {
      const value = item.getValue();
      if (value.startsWith(CREATE)) this.create(value.slice(CREATE.length)); else this.setValue(value);
    }
    /** Ask for a new thing of this kind and choose it. */
    create(type) {
      create(type, this.argument).then((made) => {
        if (made === null || made === undefined || !this.sourceBlock_ || this.sourceBlock_.isDisposed()) return;
        this.setValue(encode(made)); this.refresh();
        // What was open for the same reason in the blocks inside gets it as well.
        for (const block of this.sourceBlock_.getDescendants(false)) for (const input of block.inputList) for (const field of input.fieldRow) if (field.argument?.type === type && field.getValue() === encode(null)) field.setValue(encode(made));
      });
    }
    /** The model has no field or trait that this could be. */
    isMissing() { return FIRST.has(this.argument.type) && !this.selected() && !this.choices().some((choice) => !choice.create); }
  }
  fieldRegistry.register('studio_choice', ChoiceField);

  /** A number: typed, nudged with the arrow keys or moved with the slider below it. */
  class NumberField extends Blockly.FieldNumber {
    doClassValidation_(value) {
      const text = String(value ?? '').trim().replace(',', '.');
      if (this.argumentOf()?.optional && (!text || text === NONE)) return NONE;
      if (!text) return null;
      const number = text.endsWith('%') ? Number((Number(text.slice(0, -1)) / 100).toPrecision(14)) : Number(text);
      return Number.isFinite(number) ? number : null;
    }
    getText_() { return this.isBeingEdited_ && this.htmlInput_ ? this.htmlInput_.value : this.getValue() === NONE ? 'no limit' : formatNumber(this.getValue(), 6); }
    getEditorText_(value) { return value === NONE ? '' : String(value); }
    /** The argument of the block in whose socket the number lies. */
    argumentOf() {
      const target = this.sourceBlock_?.outputConnection?.targetConnection;
      return target ? target.getSourceBlock().studioArguments?.[target.getParentInput()?.name] : this.argument;
    }
    number() { const value = this.getValue(); return value === NONE ? 0 : value; }
    /** The limits of the slider: those of the socket that the number lies in, else around the value. */
    range() {
      const argument = this.argumentOf(), value = this.number();
      let low = argument?.min ?? Math.min(0, 2 * value), high = argument?.max ?? (value > 0 && value <= 1 ? 1 : value === 0 ? 1 : Math.max(0, niceStep(2 * Math.abs(value))));
      if (value < low) low = 2 * value; if (value > high) high = 2 * value;
      return { low, high, integer: argument?.integer || argument?.step === 1 };
    }
    showEditor_(event) {
      super.showEditor_(event, false, false);
      const { low, high, integer } = this.range(), step = integer ? 1 : niceStep((high - low) / 200);
      const slider = Object.assign(document.createElement('input'), { type: 'range', min: low, max: high, step });
      slider.setAttribute('aria-label', 'Value');
      const show = () => { slider.value = this.number(); slider.style.setProperty('--fill', `${Math.max(0, Math.min(100, (100 * (this.number() - low)) / (high - low)))}%`); };
      show();
      slider.addEventListener('input', () => {
        const before = this.getValue();
        this.setEditorValue_(Number(Number(slider.value).toPrecision(10)), false);
        Blockly.Events.fire(new Blockly.Events.BlockFieldIntermediateChange(this.sourceBlock_, this.name || null, before, this.getValue()));
        show(); this.resizeEditor_();
      });
      const ends = [low, high].map((value) => Object.assign(document.createElement('span'), { textContent: formatNumber(value) }));
      const box = Object.assign(document.createElement('div'), { className: 'studio-number-slider' });
      box.append(ends[0], slider, ends[1]);
      if (this.argumentOf()?.optional) {
        const none = Object.assign(document.createElement('button'), { type: 'button', textContent: 'No limit' });
        none.addEventListener('click', () => { this.setValue(NONE); Blockly.hideChaff(); });
        box.append(none);
      }
      this.updateSlider = show;
      const div = Blockly.DropDownDiv; div.clearContent(); div.getContentDiv().append(box);
      div.getContentDiv().style.height = '';
      div.showPositionedByField(this, () => { this.updateSlider = null; }, undefined, false);
    }
    /** The parameter that a typed text names: "death rate" is `death_rate`; null for numbers, and where no block fits. */
    named() {
      const text = this.htmlInput_?.value.trim().replace(/[\s-]+/g, '_') ?? '', socket = this.sourceBlock_?.outputConnection?.targetConnection;
      return socket && this.sourceBlock_.workspace.nameNumber && /^[A-Za-z]\w*$/.test(text) ? text : null;
    }
    onHtmlInputChange() {
      super.onHtmlInputChange();
      const name = this.named(), content = Blockly.DropDownDiv.getContentDiv();
      let hint = content.querySelector('.studio-number-name');
      this.htmlInput_?.classList.toggle('names-parameter', Boolean(name));
      if (!name) { hint?.remove(); return; }
      if (!hint) { hint = Object.assign(document.createElement('p'), { className: 'studio-number-name' }); hint.setAttribute('role', 'status'); content.append(hint); }
      hint.textContent = this.sourceBlock_.workspace.hasParameter(name) ? `Enter: use the parameter “${name}”` : `Enter: make the parameter “${name}”`;
    }
    widgetDispose_() {
      const name = this.givenUp ? null : this.named(), { workspace } = this.sourceBlock_ ?? {};
      this.givenUp = false;
      super.widgetDispose_();
      if (name) setTimeout(() => { if (this.sourceBlock_ && !this.sourceBlock_.isDisposed()) workspace.nameNumber(this, name); }, 0);
    }
    onHtmlInputKeyDown_(event) {
      if (event.key === 'Escape') this.givenUp = true;
      if (event.key === 'ArrowUp' || event.key === 'ArrowDown') {
        event.preventDefault(); event.stopPropagation();
        const { integer } = this.range(), before = this.getValue(), value = this.number();
        const base = integer ? 1 : 10 ** Math.floor(Math.log10(Math.abs(value) || 0.1) - 0.5);
        const step = base * (event.shiftKey ? 10 : 1) * (event.key === 'ArrowUp' ? 1 : -1);
        this.setEditorValue_(Number((value + step).toPrecision(10)), false);
        Blockly.Events.fire(new Blockly.Events.BlockFieldIntermediateChange(this.sourceBlock_, this.name || null, before, this.getValue()));
        this.updateSlider?.(); this.resizeEditor_();
        return;
      }
      super.onHtmlInputKeyDown_(event);
      // The keyboard goes on from the number that was typed.
      if ((event.key === 'Enter' || event.key === 'Escape') && !this.isBeingEdited_ && this.sourceBlock_?.rendered) Blockly.getFocusManager().focusNode(this);
    }
    static fromJson(options) { const field = new this(options.value ?? 0); field.argument = options.argument; return field; }
  }
  fieldRegistry.register('studio_number', NumberField);
}

function menuEntry(label, { colour, icon }) {
  const element = document.createElement('span');
  element.className = icon ? 'studio-entry create' : 'studio-entry';
  element.title = label;
  if (colour) { const dot = document.createElement('i'); dot.style.background = colour; element.append(dot); }
  if (icon) element.insertAdjacentHTML('beforeend', `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round">${ICONS[icon]}</svg>`);
  element.append(label);
  return element;
}
