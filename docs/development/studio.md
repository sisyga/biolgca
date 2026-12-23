# biolgca Studio: design and contracts

`biolgca studio` starts a local web server and opens the graphical interface in a browser. This file
says how the parts fit together. It is the contract between them: change it together with the code.

## Goals

A student who has never read the source code can, in the first ten minutes: load an example, watch it,
stop it, change a parameter, go on, **build an interaction of their own from blocks**, and save the
model, the figure, the video and the data. What they build is an ordinary biolgca model: it runs with
`biolgca run` and `run_model`, and the interface shows the Python that does the same.

Decisions:

- **Custom interactions are data.** A rule built from blocks is a JSON program in the parameters of a
  registered operator (`blocks.birth_death` and so on, `lgca/blocks/`). Model files stay free of code
  (AGENTS.md), can be swept with `lgca.study`, and their parameters have paths like any other.
- **One meaning.** The program is compiled to Python source made of `LatticeState` operations; that
  source runs, and the same source is shown to the user.
- **The catalogue drives the interface.** Blocks and rules are described in Python; the interface draws
  its forms and blocks from `GET /api/catalogue`, so a block added in Python appears without JavaScript.
- **No build step.** The interface is ES modules served as files (Preact, htm, signals, uPlot and Blockly
  are bundled in `static/vendor`). Editing a file and reloading the page is enough. It works offline.
- **One new dependency**, `tornado` (extra `gui`), which JupyterLab installs anyway.
- **Local and private.** The server listens on 127.0.0.1 and asks for a token, as Jupyter does. A remote
  machine is used through an SSH tunnel.

## Files

| Path | Content |
| --- | --- |
| `lgca/blocks/` | block language: `catalogue.py`, `templates.py`, `check.py`, `compiler.py` (to Python), `words.py` (description), `operations.py` (what programs use besides `LatticeState`), `operators.py` |
| `lgca/studio/__init__.py` | `launch(spec=None, ...)` |
| `lgca/studio/server.py` | tornado application, token, HTTP and WebSocket handlers |
| `lgca/studio/session.py` | `Session`: one running model in a thread; play, pause, sync, paint, inspect |
| `lgca/studio/brush.py`, `anatomy.py` | painting cells and fields; one step taken apart |
| `lgca/studio/messages.py` | exceptions and warnings of the library as messages for the user, with the rule they come from |
| `lgca/studio/sweeps.py` | "Compare parameter values": many runs in worker processes |
| `lgca/studio/frames.py` | binary frames, measurements per step |
| `lgca/studio/documents.py` | documents: patterns and arrays, to and from `ModelSpec` |
| `lgca/studio/catalogue.py` | what the interface shows about rules, cues, parameters, lattices |
| `lgca/studio/patterns.py` | patterns of cells and fields as lines of NumPy, run by `documents.py` and shown by `export.py` |
| `lgca/studio/describe.py` | every rule in one sentence; checks of blocks |
| `lgca/studio/gallery.py`, `lgca/studio/examples/*.json` | examples of the gallery; a file is a document with `gallery: {question, level, order}` |
| `lgca/studio/export.py` | model file, Python script, project file, data |
| `lgca/studio/static/index.html`, `css/`, `js/` | the interface |

## The document

The browser owns the document and always sends all of it. It is JSON:

```json
{
  "format": "biolgca-studio", "version": 1,
  "model": {
    "description": {"title": "...", "details": "...", "tags": []},
    "space": {"geometry": "hex", "dims": [60, 60], "boundary": "periodic"},
    "state": {"density": 0.3, "nodes": null, "restchannels": 1, "volume_exclusion": true,
              "identity_based": false, "n_species": 1, "capacity": null, "initializer": null,
              "parameters": {}, "fields": {}, "traits": {}},
    "time": {"steps": 100, "seed": 1},
    "dynamics": {"operators": [], "propagation": "default", "field_updates": "simultaneous"}
  },
  "studio": {"species": [{"name": "cells", "color": "#3ddc84"}], "view": {}, "notes": ""}
}
```

`model` is the `model` section of a model file (`lgca.model.model_spec_to_dict`) with three additions:

- **Operators** carry `"_id"` (a stable string, made by the browser, e.g. `"r3"`) and may carry
  `"_muted": true` (switched off: not part of the running model) and `"_label"` (the user's name for it).
  Keys that start with `_` never reach biolgca.
- **Arrays** are references, `{"$array": "<sha256 prefix>", "shape": [...], "dtype": "bool"}`, to arrays
  that the server keeps (`AssetStore`), so that the document stays small. Never inline.
- **Patterns** describe an initial state or field instead of an array, and are filled in for the current
  lattice by the server. They may stand for `state.nodes`, a field or a trait:

```json
{"$pattern": "cells", "seedless": false, "regions": [
   {"shape": "everywhere", "species": 0, "density": 0.5, "channels": "all"},
   {"shape": "disc", "species": 1, "density": 3, "channels": "rest", "center": [0.5, 0.5], "radius": 0.1},
   {"shape": "rectangle", "species": 0, "density": 2, "channels": "all", "from": [0, 0], "to": [0.2, 1]}]}
{"$pattern": "constant", "value": 1.0}
{"$pattern": "gradient", "axis": 0, "from": 0.0, "to": 1.0}
{"$pattern": "spot", "center": [0.5, 0.5], "width": 0.1, "height": 1.0, "base": 0.0}
{"$pattern": "noise", "mean": 1.0, "sd": 0.1}
{"$pattern": "stripes", "axis": 0, "period": 0.25, "low": 0.0, "high": 1.0}
{"$pattern": "direction", "angle": 0.0, "strength": 1.0}          (vector field, 2D/3D: constant direction)
{"$pattern": "radial", "center": [0.5, 0.5], "strength": 1.0}     (vector field: away from the centre)
{"$pattern": "vortex", "center": [0.5, 0.5], "strength": 1.0}     (vector field: around the centre)
```

  Lengths and positions are fractions of the lattice (0 to 1), `density` is the mean number of cells per
  node inside the region (of the given channels). Random patterns use the model's seed.
  Radius and `width` (where a spot has fallen to 61 %) are fractions of the shorter side, `angle` is in
  degrees, anticlockwise. A disc smaller than a node is one node. `channels` may be a list of channel numbers.
  Around a periodic lattice, discs, spots and vectors take the shorter way. `seedless: true` draws the same
  cells whatever the seed. A trait takes only `constant`. `spec_from_document(document, assets, seed=...)`
  builds the model with another seed, also for the patterns. What does not fit raises `DocumentError`, a
  `ValueError` with a `path` such as `state.nodes.regions[1].density` (without the leading `model.`).

  Node `i` of an axis with `n` nodes is at `(i + 0.5) / n`. A `radius` or `width` is a fraction of the shorter
  side, measured in real distances (rows of a hexagonal lattice are √3/2 apart); a disc covers at least the node
  at its centre. `density` is a mean number: a region holds an exact number of cells only where it fills its
  channels (with volume exclusion). The start "One cell" is therefore a region of one node and one channel with
  volume exclusion, and an array without.

A **project file** (`*.biolgca.json`) is the document with its arrays added under `"arrays"`. A **model
file** is the plain `ModelSpec` JSON (patterns filled in, muted rules left out). Both can be opened.

## HTTP

The page is opened as `/?token=...`; the server then sets a cookie. Every other request needs the cookie
or `Authorization: token ...`. The `Host` header must be localhost, 127.0.0.1 or [::1] (any port), and an
`Origin` header must match it. Errors are `{"error": {"message": "...", "operator": "r2", "path": "..."}}`,
where `operator` is the `_id` of the rule in question or null. A part of the interface that is not installed
answers with the status 501.

| Request | Answer |
| --- | --- |
| `GET /api/catalogue` | see "Catalogue" |
| `GET /api/gallery` | `[{id, title, group, summary, question, tags, geometry, level}]` |
| `GET /api/gallery/<id>` | a document |
| `POST /api/open` (raw file body, `?name=`) | a document, from a project, model (JSON/YAML) or `.npz`-backed file |
| `POST /api/export/model`, `/python`, `/project` (a document) | the file, as attachment |
| `POST /api/blocks/check` `{"kind": "rule" or "cue", "program", "values", "document"}` | see "Blocks" |
| `POST /api/operators/describe` `{"document"}` | `[{id, summary}]`, one line per rule |
| `GET /api/session/<id>/timeseries.csv`, `/state.npz`, `/recording.npz` | data of the running model |
| `GET /api/start` | the document to open first: the file given to `biolgca studio`, or the first example |
| `POST /api/sweep`, `GET` and `DELETE /api/sweep/<id>`, `GET /api/sweep/<id>.csv` | see "Sweeps" |
| `GET /ws?session=<id>` | WebSocket |

## WebSocket

Client messages are JSON with an `id`; the answer has `"re": id` and `"ok"`. A session outlives a lost
connection for ten minutes; a client that reconnects with the same session id goes on.

| `type` | Fields | Effect |
| --- | --- | --- |
| `sync` | `document`, `restart` (bool) | make the running model match the document. If only the dynamics (and names, notes, view) changed, the cells stay and the run goes on (`CompiledModel.reconfigure`); otherwise, or with `restart`, the model is built again at step 0. Answer: `info`, `restarted`, `warnings`. A document that fails changes nothing. |
| `play`, `pause` | | |
| `step` | `n` | `n` steps, then a frame |
| `reset` | `seed` (`"same"`, `"new"` or a number) | build again; `"new"` draws a seed, returned as `info.seed` |
| `speed` | `steps_per_frame`, `fps` (0: as fast as possible) | |
| `subscribe` | `fields: [names]`, `traits: [names]`, `trait_values: name or null` | what frames carry besides the cells |
| `ack` | `frame` | flow control: at most two frames are under way |
| `paint` | `tool` (`add`, `erase`, `field`), `nodes` (flat indices, C order of `dims`), `species`, `channels`, `amount`, `field`, `value` | change the running state |
| `inspect` | `node` (flat index) | channels, cells, traits and fields of one node |
| `snapshot`, `restore` | `snapshot` | keep the state / go back to it |
| `record` | `on`, `every`, `limit_mb` | keep the channel counts of the run for `/recording.npz` |
| `anatomy` | | one step taken apart, on a copy of the model: `stages: [{operator: id or null, name, title, changed: [flat indices], counts: base64, dtype, shape}]` - the state before, after every rule, and after propagation. The running model does not change. |

The server sends, unasked: `{"type": "status", "playing", "step", "steps_per_second", "recording"}`;
`{"type": "failed", "message", "operator", "step"}` (a step failed, was rolled back, and the run paused);
`{"type": "notice", "level", "message"}`; and binary frames.

**Frame:** `uint32` little-endian header length `n`, `n` bytes of UTF-8 JSON, padding with spaces so that
the payload starts at a multiple of 8 (the padding is part of `n`; `4 + n` is a multiple of 8), then the
arrays, each starting at a multiple of 8.

```json
{"frame": 17, "step": 340, "playing": true, "run": 3,
 "series": {"steps": [331, 332], "values": {"cells": [120, 121], "alignment": [0.4, 0.41]}},
 "arrays": {"counts": {"dtype": "u1", "shape": [60, 60, 1, 7], "offset": 0},
            "field:oxygen": {"dtype": "f4", "shape": [60, 60], "offset": 25200, "min": 0.1, "max": 1.0},
            "trait:kappa": {"dtype": "f4", "shape": [60, 60], "offset": 39600, "min": 0, "max": 4},
            "trait_values:kappa": {"dtype": "f4", "shape": [1234], "offset": 54000}}}
```

`counts` is `dims + (n_species, K)` in C order, also with one species and for identity-based models
(`u1`, `u2` or `u4`). Fields with one value per node have the shape `dims`, vector fields `dims + (d,)`;
a mean trait is NaN where a node is empty. `series` holds the measurements of every step since the last
frame. `run` grows by one whenever the model is built again: clear histories when it changes.

**More about the messages** (`lgca/studio/session.py`):

- An error in an answer is as in HTTP. `warnings` are `[{level, message, operator, path}]`. `sync` also answers
  `changed`: whether the running model differs from before.
- `status` also has `recorded` (steps) and `recorded_mb`. A run pauses two minutes after its page was closed; the
  model stays for ten.
- `inspect` answers `{step, node, position, channels: [[cells in channel k] per species], total, neighbours, fields:
  {name: value}, cells: [{label, species, channel, traits}]}` (`cells` only for identity-based models).
- `paint` answers `{changed, step}`: how many cells or nodes it changed.
- `snapshot` answers `{snapshot, step, snapshots: [{snapshot, step}]}`. The newest 20 are kept; `forget: [names]`
  drops others first. `restore` answers `{info, step}` and begins a new `run`, whose series starts with the
  measurements up to that step. The rules stay those of the document.
- A stage of `anatomy` also has `fields`: the names of the fields that it changed.
- Measurements (`measures: [{name, label, help, range}]`): `cells`, `cells:<species>`, `occupied` (share of the nodes
  with a cell), `moving` (share of the cells in velocity channels), `alignment` (length of the mean direction of the
  moving cells, 0 to 1), `field:<name>` (mean over the nodes), `trait:<name>` and `trait_sd:<name>` (over the cells),
  `families` (families with living cells). A value that does not exist, such as the alignment of no cells, is null.
- The server closes the socket with 4409 when another tab goes on with the same session (a copied tab; the page then
  takes a new session id) and with 4429 when too many windows are open (12).

**`info`** (answer of `sync` and `reset`): `run, step, seed, geometry, dims, boundary, n_species, K,
velocitychannels, restchannels, volume_exclusion, identity_based, family` (`classical`, `nove`, `ib`,
`nove_ib`), `capacity, c` (velocity vectors, one `[x, y, ...]` per velocity channel), `fields: [{name,
vector}]`, `traits: [names]`, `measures: [{name, label}]`, `operators: [{id, name, kind}]`.

Lattice geometry in the plane (y points up): square `(x, y)`; hex `(x + 0.5 * (y % 2 == 0), y * sqrt(3)/2)`;
1D `x`. After a step, a cell in velocity channel `i` at node `r` came from `r - c_i`: views may let it
glide there without further data.

## Sweeps

`POST /api/sweep` `{"document", "changes": {"<path>": [values]}, "seeds": 4, "steps": 100, "measure": "cells" or
[names]}` runs every combination of the values (of one or two parameters) with `seeds` seeds, the first being that of
the document. Runs start from the document, not from the running model. A path is one of the model,
`state.density` or `dynamics.operators[0].parameters.beta` (counted without the muted rules, as in
`lgca.study`), or begins with the `_id` of a rule: `r3.parameters.values.r_b`, `r3.terms[0].beta`.

The answer, and that of `GET /api/sweep/<id>`, is `{id, state, done, total, paths, steps, measures, rows, failed,
error, seconds}` with `state` one of `running`, `done`, `failed`, `cancelled`, and a row `{values: [one per path],
seed, result, results: {measure: value}, error}`: `result` is the first measure at the end, null if the run failed.
`DELETE` stops the runs; the rows so far stay, also for the `.csv`. One sweep runs at a time (otherwise 409), in at
most eight processes and half of the processors that the server may use (`taskset` limits them).

## Starting

`biolgca studio [model file] [--port 8765] [--no-browser] [--plugins MODULE] [--token TOKEN]`. A port in use is
followed by the next free one. The token is drawn anew every time unless it is given (or in `BIOLGCA_STUDIO_TOKEN`,
which other users of the machine cannot read from the list of processes). In Python, `lgca.studio.launch(spec or
path)` does the same; in a notebook it returns at once a handle with `.url` and `.stop()`.

To work on the interface: `uv run python -m lgca.studio.server 8765 dev`, then open `/?token=dev`.

## Catalogue

```json
{"version": "2.2.0",
 "geometries": [{"value": "hex", "label": "Hexagonal", "dimensions": 2, "velocitychannels": 6, "help": "..."}],
 "rules": [{"name": "polar_alignment", "title": "Align with neighbours", "group": "movement",
            "kind": "reorientation", "families": ["classical", "nove", "ib", "nove_ib"], "species": "any",
            "summary": "...", "formula": "...", "icon": "compass", "color": "...",
            "cue": true, "parameters": [ <parameter> ]}],
 "groups": [{"name": "movement", "title": "Movement", "color": "...", "help": "..."}],
 "switch_cues": [{"name": "density", "title": "Local density", "parameters": [ ... ]}],
 "blocks": { ... , see "Blocks" }}
```

A **parameter**: `{"name", "label", "type", "default", "help", "advanced": bool, "required": bool, "min",
"max", "step", "log": bool, "options": [{"value", "label"}], "when": {"family": [...]} }` with `type` one of
`number`, `integer`, `boolean`, `choice`, `probability` (number, one per species, or a response to cues of
`lgca.switching`), `species`, `species_list`, `channels`, `field`, `vector_field`, `trait`, `rates` (matrix
of probabilities), `mutation`, `pde_cells`, `pde_boundary`, `reactions`, `advection`, `json` (anything else).

Beyond this minimum (`lgca/studio/catalogue.py`):

- A rule has `start` (the parameters to write when it is added: with the defaults of the code some rules do
  nothing), `needs` (`"rest_channels"`, `"scalar_field"`, `"vector_field"`, `"trait"`: what the model must
  have) and `species` (`"any"`, `"several"`, `"two"`, `"one or two"`, `"one"`). The entry
  `reorientation` stands for a combination of cues: it has a `template`, the whole operator to insert, and
  its terms are the rules with `cue: true` (`cue_only`: a term that is no rule of its own).
- A parameter has `limits` (`[low, high]`, `null` for open: what the code accepts, while `min` and `max` are
  the ends of the slider), `unit`, `forms` (what the value may be: `"number"`, `"species"` for a list with one
  number per cell type, `"trait"` for the name of a trait, `"field"` for the name of a field, `"cues"` for a
  response), `nullable` (may be left empty), `effective` (what an empty value means), `unless` (not together
  with this parameter or these), and in `when` also `species: "several"`. Parameters that all cues share have
  a `level`: in a combination `"term"` ones are keys of the term, `"rule"` ones go to `parameters` of the
  combination, and those without a level to `parameters` of the term. `rates` have `entries`
  (`"probability"` or `"number"`), `diagonal` (whether it counts) and `rows` (what a row adds up to).
- `switch_forms` lists the forms of a response to cues: the `key` of its list of cues or, for `boltzmann`,
  the key that tells it apart, the `parameters` of the whole, the `cue_parameters` of every cue and a `start`.
- `mutations` (distributions, operations, a `start`), `reactions`, `boundaries`, `region_shapes` (shapes of
  the pattern `cells`) and `patterns` (for fields, with `kind` `scalar` or `vector`) describe their forms.

## Blocks

A **program** is a list of statements. Every statement and expression is an object
`{"block": "<type>", "<argument>": value, ...}`; numbers, strings and booleans stand for themselves.

```json
{"name": "blocks.birth_death", "parameters": {
  "title": "Contact-inhibited growth",
  "program": [
    {"block": "divide", "species": null, "channels": "rest", "into": "all",
     "p": {"block": "arithmetic", "op": "*", "a": {"block": "parameter", "name": "r_b"},
           "b": {"block": "arithmetic", "op": "-", "a": 1, "b": {"block": "crowding", "where": "here"}}}},
    {"block": "die", "species": null, "channels": "all", "p": {"block": "parameter", "name": "r_d"}}],
  "values": {"r_b": 0.2, "r_d": 0.02},
  "ranges": {"r_b": [0, 1], "r_d": [0, 0.2]}}}
```

The operator's name follows from the widest thing its statements do: `blocks.field`, `blocks.reorientation`,
`blocks.phenotype_switch` or `blocks.birth_death` (`lgca.blocks.kind_of(program)`). Statements run in
order; each sees the cells as the one before left them. `values` are the rule's own parameters, with the
paths `dynamics.operators[i].parameters.values.<name>`; `ranges` are the limits of their sliders.

A program of the kind `cue` (a term of a `ReorientationSpec`) is
`{"name": "blocks.cue", "beta": 1.0, "parameters": {"title", "program": [cue statements], "values", "ranges"}}`.

**Catalogue of blocks:** `{"categories": [{"name", "title", "color", "icon", "help"}], "blocks": [<block>],
"templates": [{"id", "title", "summary", "program", "values", "ranges", "needs"}]}`, a block being

```json
{"type": "die", "category": "cells", "shape": "statement", "context": "rule",
 "message": "each %species %channels cell dies with probability %p",
 "arguments": [{"name": "species", "type": "species", "default": null},
               {"name": "channels", "type": "channels", "default": "all"},
               {"name": "p", "type": "number", "default": 0.1}],
 "output": null, "kind": "birth_death", "families": [...], "help": "...", "example": "..."}
```

`shape` is `statement` or `value`; `output` of a value is `number`, `boolean` or `vector`; `context` is
`rule`, `cue` or `any`. Argument types: `number`, `boolean`, `vector` (sockets that take a block; `default`
is a number or a block), `statements` (a list of statements), and the fields `choice` (with `options`),
`species`, `channels`, `field`, `vector_field`, `trait`, `name` (of a parameter or variable), `text`,
`constant` (a plain number typed into the block). The interface builds its blocks from this alone.

Further keys that the catalogue uses:

- `message` names every argument once as `%name`; a `statements` argument starts a new line of the block.
- Arguments: `options` (`[{"value", "label"}]`) also come with `channels`; `"any": true` on a `species` means
  that null (any species) may be chosen, `"own": true` adds the choice `"own"` (the species of the cell
  itself); `"optional": true` on a socket means that it may stay empty (null: no limit), any other empty
  socket is an error; `of` says whether a `name` is that of a `parameter` or a `variable` (a remembered
  value). `context` of a `statements` argument says which statements fit in it: `"cue"`, `"daughter"`, or
  null for the same as around the block (`if`).
- The default null of a `boolean` or `vector` is an empty socket; that of a `field`, `vector_field` or
  `trait` means "the first one of the model". An argument left out of a program has its default.
- Blocks: `context` also takes `daughter` (changes of a daughter's traits, inside `divide_mutate`);
  `families` lists the model families in which it works; `min_species`, `needs_rest` (rest channels) and
  `dimensions` (of the lattice) are further conditions. Offer only the blocks that fit the model, and
  hide `species` fields when the model has one species.
- Categories: `color` is a colour of `css/tokens.css`, e.g. `var(--growth)`, and `icon` a name of
  `js/icons.js`. A block in the category `traits`, `logic` or `numbers` may be a statement or a value.
- Templates: `needs` is `{"n_species", "fields": [names], "vector_fields": [names], "traits": {name: initial
  value}, "restchannels", "families", "dimensions"}`; `kind` is `rule` or `cue`. The programs name fields and
  traits as `needs` does; rename them to those of the model when a template is inserted.

A cell-wise statement about a probability limits it to 0..1. Values have one entry for the whole model, per
node, or per cell; a value per node may stand where one per cell is expected, not the other way round (a
field has one value per node).

How programs run (`lgca/blocks/compiler.py`):

- A program becomes one Python function of the lattice state. The source that is shown is the source that runs:
  pasted into a script it gives the same run for the same seed. It uses the operations of `LatticeState` and a
  few of `lgca.blocks.operations` (`reorient`, `move_cells`, `rest_or_move`, ...), which are public.
- A program that needs no single cells compiles to code over arrays that works in all four model families. One
  block that needs them (a trait, a random number for every cell) makes the whole rule act on the table of
  cells, `state.cells`; it then works in identity-based models only.
- The condition of an `if` is decided once. About a node, it holds for the node; about a cell (its species,
  its state, a trait), it holds for these cells: where cells have labels they are followed through what the
  blocks inside do, with their daughters. Cells without labels cannot be followed after they have moved, so the
  check refuses such blocks and says what to use instead.
- The cells of a node choose their directions together, as in a `ReorientationSpec` with the same cues (the
  runs are identical). `choose_direction` and `shuffle` therefore fit in an `if` about nodes, not about cells.
- `x / 0` is 0, so that "per cell" works at empty nodes. A probability or strength that is not a number stops
  the run with a message that names the rule and the block.
- Names are checked against a pattern, strings are written with `repr`, and titles occur in the docstring only,
  without quotes and backslashes: a model file cannot bring code. The function sees NumPy and the operations,
  no builtins except `bool`, `float`, `int` and `len`.

**Check** answers `{"ok", "operator", "kind", "issues": [{"level": "error" or "warning", "message",
"path": ["program", 0, "p", "a"]}], "text": "Every resting cell divides ...", "python": "..."}`; `path`
leads to the block in question (`["values", "r_b"]` for a parameter). `python` is null while there are errors.
`families` lists the model families in which the program works.

In Python (`lgca.blocks`): `catalogue()`, `check(program, kind="rule", values=None, context=None, title="",
ranges=None)` (the answer above; `context` is `model_context(document["model"], studio=document["studio"])`, or
null to check the program alone), `to_python(program, values=..., title=..., kind=...)`, `describe(program,
values=..., context=..., kind=...)`, `kind_of(program)`, `operator_name(program)`, `fields_read(program)` (the fields it
reads or changes), `place_in_words(program, path)` ("block 2.1, 'each cell dies with …'"). None of them raises for a malformed program
except `to_python`, which raises `ProgramError` (a `ValueError` with `.issues`).

## The interface

`js/lib.js` re-exports Preact, hooks, signals and `html`; `js/store.js` holds the state as signals and the
only functions that change the document (`edit`, `undo`, `redo`); `js/connection.js` is the only module
that talks to the server; `js/ui.js` and `css/ui.css` are the shared controls, `css/tokens.css` the
colours, type and spacing. Panels live in folders of their own:

| Folder | Content | Entry |
| --- | --- | --- |
| `js/app/` | top bar, layout, transport, gallery, open/save/export, shortcuts, tour | `app.js` |
| `js/view/` | lattice view (WebGL2), view options, painting, node inspector, history, video | `view.js` |
| `js/rules/` | rules of a time step: cards, library, parameter editors | `rules.js` |
| `js/blocks/` | block builder (Blockly) | `builder.js` |
| `js/setup/` | lattice, species, initial cells, fields, traits | `setup.js` |
| `js/plots/` | measurements over time, distributions | `plots.js` |

The app loads each panel with `lazy`, so that a panel that fails leaves the others alone.

**Around the panels** (`js/app/`). `ui.dialog` names the open dialog (`gallery`, `new`, `python`, `record`,
`shortcuts`, `welcome`, `concepts`), `ui.drawer` the panel that is out in a window below 1000 pixels (`left`,
`right`, null). `actions.js` holds what buttons, shortcuts and other panels call: `openExample`, `openFile`,
`saveProject`, `setSeed`, `showRule(id)`. The stage stays mounted when the builder opens; only the grid changes. A new seed
is a change of the document (`time.seed`), so that a saved model repeats the run on the screen. The tour finds
its places by `data-tour="..."`. `autosave.js` keeps the model in the browser, with the arrays that it refers to.

The pictures of the gallery, `static/thumbs/<id with - for :>.webp`, are drawn from short runs:
`uv run python docs/studio_thumbs.py --missing`, or with the ids of examples that have changed.

**The stage** (`js/view/stage.js`) is what other modules may use of the lattice view:

```js
export const stage = {
  element, canvas,               // the stage and its canvas once mounted (null before)
  nodeAt(clientX, clientY),      // flat index of the node (C order of dims) or null
  nodeCenter(index),             // {x, y, size}: CSS pixels within the element, size of a node
  show(frame),                   // show this frame instead of the live one (history, anatomy); null: live again;
                                 // with `frame.glide` the cells glide in from the nodes they came from
  shown,                         // signal: the frame on view
  highlight(nodes, colour, { key, width }),  // outline nodes; null: none; outlines with different keys stay side by side
  fit(), zoom(factor), refresh(),  // show the whole lattice; zoom around the middle; draw soon
  toBlob({ scale, type, legend, title }),  // a picture of the view with its colour bar -> Promise<Blob>
  stream(fps),                   // MediaStream of the canvas, for video
  tool,                          // signal: null (pan and zoom) or {name, cursor, down(node, event), move(node, event), up(event), hover(node)}
};
```

Tools that use it (`js/view/tools/`: painting, node inspector, history, anatomy, video) are components
that the view places in its corners; they never touch the renderer.

**Inside the view.** `look.js` turns `store.view`, `info` and the document into what is drawn (a setting that
does not fit the model falls back, without being changed); `stage.js` connects frames, pointer and clock;
`renderer/` draws: `geometry.js` (positions, channels within a node), `derive.js` (density, flux, colour
ranges), `camera.js`, `history1d.js` (rows of a kymograph), `shaders.js`, `renderer.js`; `overlay.js` draws
axes, scale bar and outlines on a 2D canvas above. `geometry.js`, `derive.js`, `camera.js` and `colormaps.js`
use no DOM, so they also load in Node (from a folder whose `package.json` says `"type": "module"`). A
frame is computed once when it arrives; while cells glide only a uniform changes. For browsers without a
graphics card, sprites are quads read from textures by `gl_VertexID` rather than instances, and every
combination of options has its own small shader; keep both when changing the renderer.
