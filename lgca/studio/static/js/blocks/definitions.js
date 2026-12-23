// The blocks of Blockly, made from the catalogue: message, sockets, fields, colour and help of every block,
// and the few that are not in the catalogue (the frames, the numbers in the sockets, unknown blocks).
import { BODY, HATS, NUMBER, BOOLEAN, PREFIX, RAW, SOCKETS } from './program.js';

const HAT_TEXT = { rule: 'Each time step, at every node', cue: 'Each cell chooses its direction' };

/** Defines a Blockly block for every block of the catalogue (again when the catalogue changes). */
export function defineBlocks(Blockly, table) {
  const define = (type, json, extend) => {
    delete Blockly.Blocks[type];
    Blockly.Blocks[type] = { init() { this.jsonInit(json); extend?.(this); } };
  };
  for (const [kind, type] of Object.entries(HATS)) {
    define(type, { message0: HAT_TEXT[kind], message1: '%1', args1: [{ type: 'input_statement', name: BODY }], style: 'studio',
      tooltip: kind === 'rule' ? 'The blocks in here run from top to bottom, once in every time step and at every node of the lattice.' : 'The blocks in here say which directions the cells of a node prefer.' },
    (block) => { block.setDeletable(false); block.setMovable(false); });
  }
  define(NUMBER, { message0: '%1', args0: [{ type: 'studio_number', name: 'VALUE', value: 0 }], output: 'number', style: 'studio', tooltip: 'A number. Click to type or to use the slider; the arrow keys change it in steps. Or drop a block here.' });
  define(BOOLEAN, { message0: '%1', args0: [{ type: 'studio_choice', name: 'VALUE', argument: { type: 'choice', default: true, options: [{ value: true, label: 'always' }, { value: false, label: 'never' }] } }], output: 'boolean', style: 'studio', tooltip: 'Yes or no. Drop a question block here.' });
  for (const shape of ['value', 'statement']) {
    define(RAW[shape], { message0: 'block this version does not know', style: 'studio', ...(shape === 'value' ? { output: null } : { previousStatement: null, nextStatement: null }), tooltip: 'It stays in the rule unchanged.' });
  }
  for (const definition of Object.values(table)) define(PREFIX + definition.type, blockJson(definition), (block) => { block.studioDefinition = definition; block.studioArguments = Object.fromEntries((definition.arguments ?? []).map((argument) => [argument.name, argument])); block.setTooltip(() => tooltip(block, definition)); });
}

function tooltip(block, definition) {
  const loose = block.rendered && !block.isInFlyout && !block.workspace.isFlyout && !Object.values(HATS).includes(block.getRootBlock().type);
  return [loose ? 'Not part of the rule yet: attach it, or it does nothing.' : '', definition.help].filter(Boolean).join(' ') + (definition.example ? `\u0000${definition.example}` : '');
}

/** The definition in Blockly's JSON: `%name` in the message becomes the input or field of that argument. */
function blockJson(definition) {
  const byName = Object.fromEntries((definition.arguments ?? []).map((argument) => [argument.name, argument])), args = [];
  let message = definition.message.replace(/(%\w+)\s*,\s*/g, '$1 ').replace(/%([A-Za-z_]\w*)/g, (whole, name, offset, rest) => {
    if (!byName[name]) return whole;
    // After a longer text the socket may go to the next row (js/blocks/theme.js): that needs an input of its own.
    const { type } = byName[name], before = args.at(-1)?.type, long = rest.slice(0, offset).split(/%\w+/).at(-1).length >= 15;
    const breaks = definition.shape === 'statement' && (type === 'statements' ? long || (before && !SOCKETS.has(before) && before !== 'statements') : SOCKETS.has(type) && long);
    if (breaks) args.push(null);
    args.push(byName[name]); delete byName[name];
    return breaks ? `%${args.length - 1} %${args.length}` : `%${args.length}`;
  });
  // An argument that the message forgets is still there to be set.
  for (const argument of Object.values(byName)) { args.push(argument); message += ` ${argument.label || argument.name.replaceAll('_', ' ')} %${args.length}`; }
  const convert = (argument) => {
    if (!argument) return { type: 'input_dummy' };
    const { name, type } = argument;
    if (type === 'statements') return { type: 'input_statement', name };
    if (['number', 'boolean', 'vector'].includes(type)) return { type: 'input_value', name, check: type };
    if (type === 'constant') return { type: 'studio_number', name, value: argument.default ?? 0, argument };
    if (type === 'text') return { type: 'field_input', name, text: argument.default ?? '' };
    return { type: 'studio_choice', name, argument };
  };
  return {
    message0: message, args0: args.map(convert), inputsInline: true, style: definition.category,
    ...(definition.shape === 'value' ? { output: definition.output ?? null } : { previousStatement: null, nextStatement: null }),
  };
}
