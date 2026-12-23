// The dialogs that the lists on the blocks open: a new parameter, field or trait.
import { html, useState } from '../lib.js';
import { doc } from '../store.js';
import { Button, Dialog, Field, NumberField, Note, Segmented } from '../ui.js';
import { ensure, isIdentityBased, question, remembered, rule } from './choices.js';

/** Why a name cannot be used, or null. Names end up in Python and in the paths of parameter studies. */
export function nameProblem(name, taken = []) {
  const text = name.trim();
  if (!text) return 'Give it a name.';
  if (!/^[A-Za-z_]\w*$/.test(text)) return 'Use letters, digits and _ only, and start with a letter.';
  if (taken.includes(text)) return `“${text}” exists already.`;
  if (/^(False|None|True|and|as|assert|async|await|break|class|continue|def|del|elif|else|except|finally|for|from|global|if|import|in|is|lambda|nonlocal|not|or|pass|raise|return|try|while|with|yield)$/.test(text)) return `“${text}” has a meaning in Python: choose another name.`;
  return null;
}
const free = (base, taken) => { let name = base; for (let count = 2; taken.includes(name); count += 1) name = `${base}_${count}`; return name; };

export function Questions({ editor }) {
  const ask = question.value;
  if (!ask || !editor) return null;
  const Form = { parameter: NewParameter, field: NewField, vector_field: NewField, trait: NewTrait, variable: NewVariable }[ask.type];
  return Form ? html`<${Form} key=${ask.type} editor=${editor} ask=${ask} />` : null;
}

function NameDialog({ title, name, setName, taken, onMake, ask, children }) {
  const [tried, setTried] = useState(false), problem = nameProblem(name, taken);
  const make = () => { if (problem) setTried(true); else ask.resolve(onMake(name.trim())); };
  return html`<${Dialog} title=${title} width=${420} onClose=${() => ask.resolve(null)} footer=${html`<${Button} onClick=${() => ask.resolve(null)}>Cancel<//><${Button} kind="primary" onClick=${make}>Create<//>`}>
    <form class="stack" onSubmit=${(event) => { event.preventDefault(); make(); }}>
      <${Field} label="Name"><input class="input" autofocus value=${name} aria-label="Name" spellcheck=${false} aria-invalid=${tried && !!problem} onInput=${(event) => setName(event.target.value)} onFocus=${(event) => event.target.select()} />
        ${(tried || (problem && name.trim())) && html`<div class="hint blk-wrong">${problem}</div>`}<//>
      ${children}<button type="submit" hidden></button></form><//>`;
}

function NewVariable({ ask }) {
  const taken = remembered.value, [name, setName] = useState(() => free('before', taken));
  return html`<${NameDialog} title="A name for the value" ask=${ask} name=${name} setName=${setName} taken=${taken} onMake=${(own) => own}>
    <p class="hint">“Remember” keeps a number under this name; blocks further down in the rule can use it.</p><//>`;
}

function NewParameter({ editor, ask }) {
  const taken = Object.keys(rule.value.values);
  const [name, setName] = useState(() => free('rate', taken)), [value, setValue] = useState(0.1), [low, setLow] = useState(0), [high, setHigh] = useState(1);
  const make = (own) => { editor.addParameter(own, value, [Math.min(low, value), Math.max(high, value)]); return own; };
  return html`<${NameDialog} title="New parameter" ask=${ask} name=${name} setName=${setName} taken=${taken} onMake=${make}>
    <p class="hint">A number with a name. You change it with a slider while the model runs, and later vary it in a parameter study.</p>
    <div class="cols-3"><${Field} label="Value"><${NumberField} aria-label="Value" value=${value} onChange=${setValue} /><//><${Field} label="Slider from"><${NumberField} aria-label="Slider from" value=${low} onChange=${setLow} /><//><${Field} label="to"><${NumberField} aria-label="Slider to" value=${high} onChange=${setHigh} /><//></div><//>`;
}

const SCALAR = [
  { value: 'constant', label: 'Same everywhere', pattern: { $pattern: 'constant', value: 1 } },
  { value: 'gradient', label: 'Gradient', pattern: { $pattern: 'gradient', axis: 0, from: 0, to: 1 } },
  { value: 'spot', label: 'Spot', pattern: { $pattern: 'spot', center: [0.5, 0.5], width: 0.15, height: 1, base: 0 } },
];
const VECTOR = [
  { value: 'direction', label: 'One direction', pattern: { $pattern: 'direction', angle: 0, strength: 1 } },
  { value: 'radial', label: 'Outwards', pattern: { $pattern: 'radial', center: [0.5, 0.5], strength: 1 } },
  { value: 'vortex', label: 'Around the centre', pattern: { $pattern: 'vortex', center: [0.5, 0.5], strength: 1 } },
];
function NewField({ ask }) {
  const vector = ask.type === 'vector_field', shapes = vector ? VECTOR : SCALAR, taken = Object.keys(doc.value.model.state.fields);
  const [name, setName] = useState(() => free(vector ? 'guide' : 'signal', taken)), [shape, setShape] = useState(shapes[vector ? 0 : 1].value);
  return html`<${NameDialog} title=${vector ? 'New direction field' : 'New field'} ask=${ask} name=${name} setName=${setName} taken=${taken} onMake=${(own) => ensure.field(own, structuredClone(shapes.find((item) => item.value === shape).pattern))}>
    <p class="hint">${vector ? 'A direction at every node, such as fibres of the matrix or a flow.' : 'One number at every node, such as oxygen or a signal. Cells can read it and change it.'}</p>
    <${Field} label="At the start" hint="Change the details later under Setup."><${Segmented} label="At the start" value=${shape} options=${shapes} onChange=${setShape} /><//><//>`;
}

function NewTrait({ ask }) {
  const taken = Object.keys(doc.value.model.state.traits);
  const [name, setName] = useState(() => free('rate', taken)), [value, setValue] = useState(0.1);
  return html`<${NameDialog} title="New trait" ask=${ask} name=${name} setName=${setName} taken=${taken} onMake=${(own) => ensure.trait(own, value)}>
    <p class="hint">A number that every cell carries and passes on to its daughters.</p>
    <${Field} label="Value of every cell at the start"><${NumberField} aria-label="Value at the start" value=${value} onChange=${setValue} /><//>
    ${!isIdentityBased() && html`<${Note}>The model counts cells so far. With a trait it follows every cell on its own, and starts again.<//>`}<//>`;
}
