// Programs of the block language and workspaces of Blockly: the conversion in both directions, as pure
// functions on JSON (docs/development/studio.md, "Blocks"; no DOM, no Blockly object).
//
// A block of the catalogue has the Blockly type `lgca_<type>`. Its sockets are inputs and its choices are
// fields with the name of the argument. The value of a choice is kept as JSON text, so that null, numbers
// and strings come back as they were. What the workspace cannot show (an unknown block, an extra key) is
// carried along and written back unchanged: opening a rule in the builder never changes it.

export const HATS = { rule: 'studio_rule', cue: 'studio_cue' };
export const NUMBER = 'studio_number', BOOLEAN = 'studio_boolean', RAW = { value: 'studio_raw', statement: 'studio_raw_statement' };
export const BODY = 'PROGRAM', PREFIX = 'lgca_';
export const SOCKETS = new Set(['number', 'boolean', 'vector']);
/** What the number of an optional socket says for null. */
export const NONE = 'none';

export const encode = (value) => JSON.stringify(value === undefined ? null : value);
export const decode = (text) => { try { return JSON.parse(text); } catch { return text; } };
const isObject = (value) => value !== null && typeof value === 'object' && !Array.isArray(value);
export const isBlock = (value) => isObject(value) && typeof value.block === 'string';
const sorted = (_, value) => (isObject(value) ? Object.fromEntries(Object.entries(value).sort(([a], [b]) => (a < b ? -1 : 1))) : value);
/** Equal content, whatever the order of the keys. */
export const same = (a, b) => JSON.stringify(a ?? null, sorted) === JSON.stringify(b ?? null, sorted);

/** Look-up of the catalogue: `catalogue.blocks` -> {type: block}. */
export function blockTable(blocks) { return Object.fromEntries((blocks?.blocks ?? []).map((block) => [block.type, block])); }

let counter = 0;
const nextId = () => `b${(counter += 1).toString(36)}_${Math.random().toString(36).slice(2, 8)}`;

// ------------------------------------------------------------- program -> workspace

/** The Blockly state of a list of statements (a chain linked by `next`), or null for none. */
export function statementsToState(program, table) {
  let state = null;
  for (const statement of [...(program ?? [])].reverse()) {
    const own = blockToState(statement, table, 'statement');
    if (state) own.next = { block: state };
    state = own;
  }
  return state;
}

export function blockToState(value, table, shape = 'value') {
  const definition = isBlock(value) ? table[value.block] : null;
  if (!definition || definition.shape !== shape) return { type: RAW[shape], id: nextId(), data: JSON.stringify({ raw: value }) };
  const state = { type: PREFIX + definition.type, id: nextId() }, fields = {}, inputs = {}, omitted = [];
  const known = new Set(['block']);
  for (const argument of definition.arguments ?? []) {
    known.add(argument.name);
    const given = Object.hasOwn(value, argument.name);
    if (!given) omitted.push(argument.name);
    const content = given ? value[argument.name] : argument.default;
    if (SOCKETS.has(argument.type)) {
      const socket = socketToState(content, argument, table);
      if (socket) inputs[argument.name] = socket;
    } else if (argument.type === 'statements') {
      const body = Array.isArray(content) ? statementsToState(content, table) : null;
      if (body) inputs[argument.name] = { block: body };
    } else if (argument.type === 'constant') fields[argument.name] = typeof content === 'number' ? content : 0;
    else if (argument.type === 'text') fields[argument.name] = content ?? '';
    else fields[argument.name] = encode(content);
  }
  const extra = Object.fromEntries(Object.entries(value).filter(([key]) => !known.has(key)));
  if (Object.keys(fields).length) state.fields = fields;
  if (Object.keys(inputs).length) state.inputs = inputs;
  if (omitted.length || Object.keys(extra).length) state.data = JSON.stringify({ omitted, extra });
  return state;
}

/** The content of a socket: a shadow with the number, or a block above a shadow with the default. */
export function socketToState(content, argument, table) {
  if (content === undefined || content === null) return argument.optional && argument.type === 'number' ? { shadow: { type: NUMBER, id: nextId(), fields: { VALUE: NONE } } } : null;
  const shadow = shadowFor(argument, content);
  if (!isObject(content) && !Array.isArray(content) && shadow) return { shadow };
  return { ...(shadow ? { shadow } : {}), block: blockToState(content, table, 'value') };
}

/** The number (or yes/no) that lies in a socket until a block is dropped on it. */
export function shadowFor(argument, content) {
  const plain = [content, argument.default, 0].find((item) => typeof item === (argument.type === 'boolean' ? 'boolean' : 'number'));
  if (argument.type === 'number') return typeof content === 'boolean' || typeof content === 'string' ? null : { type: NUMBER, id: nextId(), fields: { VALUE: plain } };
  if (argument.type === 'boolean' && typeof plain === 'boolean') return typeof content === 'number' || typeof content === 'string' ? null : { type: BOOLEAN, id: nextId(), fields: { VALUE: encode(plain) } };
  return null;
}

// ------------------------------------------------------------- workspace -> program

/** The statements of a chain. `paths`, if given, receives [path, id] of every block. */
export function stateToStatements(state, table, path = ['program'], paths = null) {
  const program = [];
  for (let block = state, index = 0; block; block = block.next?.block, index += 1) program.push(stateToBlock(block, table, [...path, index], paths));
  return program;
}

export function stateToBlock(state, table, path = [], paths = null) {
  paths?.push([path, state.id]);
  const data = state.data ? decode(state.data) : {};
  if (state.type === RAW.value || state.type === RAW.statement) return data.raw ?? null;
  if (state.type === NUMBER) return state.fields.VALUE === NONE ? null : Number(state.fields.VALUE);
  if (state.type === BOOLEAN) return decode(state.fields.VALUE);
  const definition = table[state.type.slice(PREFIX.length)];
  const program = { block: definition.type };
  for (const argument of definition.arguments ?? []) {
    const { name, type } = argument, own = [...path, name];
    let value;
    if (SOCKETS.has(type)) {
      const socket = state.inputs?.[name], inner = socket?.block ?? socket?.shadow;
      value = inner ? stateToBlock(inner, table, own, paths) : null;
    } else if (type === 'statements') value = stateToStatements(state.inputs?.[name]?.block, table, own, paths);
    else if (type === 'constant') value = Number(state.fields?.[name] ?? argument.default ?? 0);
    else if (type === 'text') value = state.fields?.[name] ?? '';
    else value = decode(state.fields?.[name] ?? 'null');
    // An argument that the program left out stays out while it has its default value.
    if (data.omitted?.includes(name) && same(value, argument.default ?? (type === 'statements' ? [] : type === 'text' ? '' : type === 'constant' ? 0 : null))) continue;
    program[name] = value;
  }
  return { ...program, ...data.extra };
}

/** The whole workspace: `Blockly.serialization.workspaces.save(...)` -> {program, paths, loose}. */
export function readWorkspace(saved, table) {
  const blocks = saved?.blocks?.blocks ?? [], hat = blocks.find((block) => Object.values(HATS).includes(block.type));
  const paths = hat ? [[['program'], hat.id]] : [];
  return {
    program: stateToStatements(hat?.inputs?.[BODY]?.block, table, ['program'], paths), paths,
    loose: blocks.filter((block) => block !== hat),
  };
}

/** The id of the block that a path of the server belongs to: the block itself or the nearest around it. */
export function blockAt(paths, path) {
  let best = null, length = -1;
  for (const [own, id] of paths) {
    if (own.length > length && own.length <= path.length && own.every((part, index) => String(part) === String(path[index]))) { best = id; length = own.length; }
  }
  return best;
}

// ------------------------------------------------------------- walking a program

/** Calls `visit(block, path)` for every block of a program, statements and values. */
export function walk(node, visit, path = ['program']) {
  if (Array.isArray(node)) node.forEach((item, index) => walk(item, visit, [...path, index]));
  else if (isObject(node)) {
    if (isBlock(node)) visit(node, path);
    for (const [key, value] of Object.entries(node)) if (value !== null && typeof value === 'object') walk(value, visit, [...path, key]);
  }
}

/** How often every name is used by blocks that read an own parameter. */
export function parameterUses(program, table) {
  const uses = {};
  walk(program, (block) => { if (isParameter(table[block.block])) { const name = parameterName(block, table); if (name) uses[name] = (uses[name] || 0) + 1; } });
  return uses;
}
/** The block that reads an own parameter of the rule: a value called "parameter" with one name. */
export const isParameter = (definition) => definition?.type === 'parameter';
const parameterName = (block, table) => block[table[block.block].arguments.find((argument) => argument.type === 'name')?.name];
