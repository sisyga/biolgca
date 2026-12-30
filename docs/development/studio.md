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
| `lgca/blocks/` | block language: `catalogue.py`, `templates.py` (whole rules to start from), `phrases.py` (ready-made steps, search words), `check.py`, `compiler.py` (to Python), `words.py` (description), `operations.py` (what programs use besides `LatticeState`), `operators.py` |
| `lgca/studio/__init__.py` | `launch(spec=None, ...)` |
| `lgca/studio/server.py` | tornado application, token, HTTP and WebSocket handlers |
| `lgca/studio/session.py` | `Session`: one running model in a thread; play, pause, sync, paint, inspect |
| `lgca/studio/brush.py`, `anatomy.py` | painting cells and fields; one step taken apart |
| `lgca/studio/values.py` | the present value of every value block at one node |
| `lgca/studio/messages.py` | exceptions and warnings of the library as messages for the user, with the rule they come from |
| `lgca/studio/sweeps.py` | "Compare parameter values": many runs in worker processes |
| `lgca/studio/frames.py` | binary frames, measurements per step |
| `lgca/studio/documents.py` | documents: patterns and arrays, to and from `ModelSpec` |
| `lgca/studio/catalogue.py` | what the interface shows about rules, cues, parameters, lattices |
| `lgca/studio/patterns.py` | patterns of cells and fields as lines of NumPy, run by `documents.py` and shown by `export.py` |
| `lgca/studio/python_rules.py`, `python_templates.py` | rules written in Python inside a document; code to start from |
| `lgca/studio/describe.py` | every rule in one sentence; checks of blocks |
| `lgca/studio/gallery.py`, `lgca/studio/examples/*.json` | examples of the gallery; a file is a document with `gallery: {question, level, order}` |
| `lgca/studio/course.py`, `lgca/studio/lessons/*.json` | the guided lessons (below) |
| `lgca/studio/export.py` | model file, Python script, project file, data |
| `lgca/studio/replay.py` | repeats a run cell by cell: what the Python script calls |
| `lgca/studio/static/index.html`, `css/`, `js/` | the interface |
| `lgca/fast/`, `rust/` | the compiled core that runs the rules, if `lgca_core` is installed ("Compiled core") |
| `browser/` | the interface as a web page without a server (`browser/README.md`) |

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
{"$pattern": "area", "center": [0.1, 0.5], "size": [0.2, 1], "value": 1.0, "base": 0.0}     (one value in a box, another outside)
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
  channels (with volume exclusion), or with `"exact": true`, which puts `density` cells, a whole number, on every node
  of the region. The start "One cell" is a region of one node and one channel, exact without volume exclusion.

  A reference to an array of cells or of a field may carry `"like"`: the pattern that comes close to it
  (`similar_cells`, `similar_field` in `patterns.py`). It takes the place of the array on a lattice that the array
  does not fit.

**Another lattice** (`js/setup/carry.js`, called by `change` in `js/setup/model.js`). When only `space` changes, the start
goes along. Densities follow the number of channels (or the crowding scale), so that nodes stay as full; a sparse start
keeps some 20 cells. Boxes and discs keep their share of an axis, but small ones at least their size in nodes, up to a
part of the axis. Along a new axis, a box away from all edges is as long as before, and any other goes from edge to edge;
a box that only a lost axis bounds is turned to the first one. A line with cells at one end, and a strip, become a long
lattice. `model.js` remembers the model before the first of such changes until its start is edited: every lattice is made
from that one, and going back restores it.

A **project file** (`*.biolgca.json`) is the document with its arrays added under `"arrays"`. A **model
file** is the plain `ModelSpec` JSON (patterns filled in, muted rules left out). Both can be opened.

`studio.backend` (`"fast"`, `"gpu"` or `"numpy"`) is the user's choice of what runs the rules. Without it, Studio takes the
graphics card if there is one that can run the model (`lgca.gpu.reason_not_to`; cards that are only emulated do not count),
else the compiled core, else NumPy (`Session._wanted`). A project file also has `studio.ran`: `{backend, lgca_core or numpy (the version), biolgca,
seed, steps, changes}` of the run in the window. If another core is installed where the project is opened, a notice
says that the same seed may give another run. A model file has no place for this, so that it is the last line of the
details, which goes away when Studio opens the file.

## HTTP

The page is opened as `/?token=...`; the server then sets a cookie. Every other request needs the cookie
or `Authorization: token ...`. The `Host` header must be localhost, 127.0.0.1 or [::1] (any port), and an
`Origin` header must match it. Errors are `{"error": {"message": "...", "operator": "r2", "path": "..."}}`,
where `operator` is the `_id` of the rule in question or null.

The browser that the server opens itself gets `/?once=...` instead, which works a single time: the address of a
program that is started can be read by other users of the computer. When the page finds that another server answers
at its address (403), it sets `status.refused` and asks the user to open the new address.

**Files of the page.** `index.html` is written with plain addresses (`/static/js/store.js`). When it is sent, the
server adds the hash of every file (`?v=...`) to the links and, through the import map, to every module, and preloads
the modules of the first view (`_FIRST_MODULES` in `server.py`: add a panel that is shown at once). Such answers are
kept by the browser until the file changes, so a slow tunnel carries them once; an edited file is still seen with the
next reload. Modules go on importing each other by relative paths, and scripts of tests by `/static/js/...`.

**What strangers may send.** A model or project file is data and must never run code, and no text in it may become
code: not in the exported script, not in the function of a block rule, not in the page. New places where a text of
the document goes into Python belong in `test_names_and_texts_cannot_write_code_into_the_script`; in JavaScript,
texts go through htm or `textContent`, never `innerHTML`. Files with more than 200 levels, with aliases that stand
for more than the file holds, or with more than 1 GB of arrays are refused, and so is a lattice with more than
60 million channels (nodes x cell types x channels), before any array is made.

**What a document does not keep.** The observers of a model file (`analysis`): the interface measures for itself, and
an exported model file records the numbers of cells and the densities. The exported script imports the modules of the
user's own rules, cues and reactions; for those of a notebook it says where to copy their code.

**Repeating a run.** The session keeps the document that the run was built from and a log of all that was changed
since: rules, strokes of the brush, the compiled core switched on or off, each with its step (`Session.what_ran`).
The exported script writes them as `changes()`, and `lgca.studio.replay.replay` makes them again after the same
steps, so that it ends with the same cells. For this, everything that changes the running model must be in the log,
and nothing else may draw from its random numbers. A model that has not made a step starts anew with the new rules,
without an entry. Going back to a kept state goes back to its log. If the core is missing where the script runs, it
stops and says so; another version of the core gives a warning.

| Request | Answer |
| --- | --- |
| `GET /api/catalogue` | see "Catalogue" |
| `GET /api/gallery` | `[{id, title, group, summary, question, tags, geometry, level}]` |
| `GET /api/gallery/<id>` | a document |
| `GET /api/lessons`, `GET /api/lessons/<id>` | the guided lessons, one of them with its steps (see Lessons) |
| `POST /api/open` (raw file body, `?name=`) | a document, from a project, model (JSON/YAML) or `.npz`-backed file |
| `POST /api/export/model`, `/python`, `/project` `{"document", "session", "repeat"}` | the file, as attachment. The session, if it runs this document, adds what ran it; with `repeat` (default) the script repeats this run, else it runs the model from its start |
| `POST /api/blocks/check` `{"kind": "rule" or "cue", "program", "values", "document"}` | see "Blocks" |
| `POST /api/python/check` `{"source"}` | see "Rules written in Python"; only in the browser version |
| `POST /api/operators/describe` `{"document"}` | `[{id, summary}]`, one line per rule |
| `POST /api/network` `{"document"}` | `{nodes, links}`: cell types and fields, and what the rules make them do to each other (`network.py`) |
| `GET /api/session/<id>/timeseries.csv`, `/state.npz`, `/recording.npz` | data of the running model |
| `GET /api/start` | the document to open first: the file given to `biolgca studio`, or the first example |
| `POST /api/sweep`, `GET` and `DELETE /api/sweep/<id>`, `GET /api/sweep/<id>.csv` | see "Sweeps" |
| `GET /ws?session=<id>` | WebSocket |

## WebSocket

Client messages are JSON with an `id`; the answer has `"re": id` and `"ok"`. A session outlives a lost
connection for ten minutes; a client that reconnects with the same session id goes on.

| `type` | Fields | Effect |
| --- | --- | --- |
| `sync` | `document`, `restart` (bool) | make the running model match the document. If only the dynamics (and names, notes, view) changed, the cells stay and the run goes on (`CompiledModel.reconfigure`); otherwise, or with `restart`, the model is built again at step 0. `studio.backend` takes effect from the present state on. Answer: `info`, `restarted`, `warnings`. A document that fails changes nothing. |
| `play`, `pause` | | |
| `step` | `n` | `n` steps, then a frame |
| `reset` | `seed` (`"same"`, `"new"` or a number) | build again; `"new"` draws a seed, returned as `info.seed` |
| `speed` | `steps_per_frame`, `fps` (0: as fast as possible, with up to 30 frames a second and as many steps between them as the model manages) | |
| `subscribe` | `fields: [names]`, `traits: [names]`, `trait_values: name or null` | what frames carry besides the cells |
| `ack` | `frame` | flow control: at most two frames are under way |
| `paint` | `tool` (`set`, `add`, `erase`, `fill`, `clear`, `trait`, `field`), `nodes` (flat indices, C order of `dims`), `species`, `over`, `direction`, `channels`, `amount`, `trait`, `field`, `value` or `values` (one per node), `fresh` | change the running state; `fresh`: with random numbers from outside the model |
| `capture` | `cells` (bool), `fields: [names]` | references to the present cells, traits and fields, for a document that starts from them |
| `inspect` | `node` (flat index) | channels, cells, traits and fields of one node |
| `snapshot`, `restore` | `snapshot`, `keep`, `take`, `forget` | keep the state / go back to it |
| `record` | `on`, `every`, `limit_mb` | keep the channel counts of the run for `/recording.npz` |
| `values` | `program`, `values`, `node` | the present value of every value block of a rule |
| `anatomy` | | one step taken apart, on a copy of the model: `stages: [{operator: id or null, name, title, changed: [flat indices], counts: base64, dtype, shape}]` - the state before, after every rule, and after propagation. The running model does not change. |

The server sends, unasked: `{"type": "status", "playing", "step", "steps_per_second", "recording"}`, with `operators` and
`backend` as in the model info when what runs the rules has changed;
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

A model that runs on the graphics card sends the cells as the card packs them. If all channels of a node fit into 32
bits, `bits` (shape `dims`, `u1`, `u2` or `u4`) is there instead of `counts`, with a bit for each channel, the first one lowest;
the header then has `channels: [n_species, K]`. A million nodes with six channels are 1 MB.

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
- `paint` answers `{changed, step}`: how many cells or nodes it changed. `set` leaves `amount` cells of `species` on
  every node and takes away those of `over` (null: of all types); with a `direction` (a vector) the cells are new and
  their net flux points there. `fill` and `clear` change single channels: entry i of `channels` belongs to entry i of
  `nodes`. `trait` gives all cells of the nodes the `value` of `trait`. `values` gives a field another value at every
  node: a stroke with a soft edge is one command.
- `capture` answers `{nodes, fields: {name: reference}, traits: {name: reference}, count, step}`: `nodes` is a `{"$array"}` reference that `state.nodes`
  takes (null without `cells`), `count` the number of cells.
- `values` (`program`, `values`, `node` or null for the busiest one) reads every value block of a rule at one node of
  the running model, before the rule acts: `{step, node, position, values: [{path, value, why}]}`. A vector is given as
  `[length]`; `value` is null if there is one per cell (`why: "cells"`), if it is drawn at random (`"random"`), or if it
  cannot be calculated (`"error"`). Nothing of the model changes, also not its random numbers.
- `snapshot` answers `{snapshot, step, snapshots: [{snapshot, step}]}`. The newest 20 stay, fewer if they take
  more than 1 GB together (`snapshots` lists what is there); those with `keep: true`
  (the user asked for them, at most 20 more) stay until `forget: [names]` drops them. `take: false` only forgets.
  `restore` answers `{info, step}` and begins a new `run`, whose series starts with the
  measurements up to that step. The rules stay those of the document.
- A stage of `anatomy` also has `fields`: the names of the fields that it changed; for identity-based models `events`
  (`{born, died, turned, traits}`: numbers of cells) and, up to 30 000 cells, `cells`: base64 int32, three
  rows of one length (label, node, channel), sorted by label, so that one cell can be followed through the step.
- Measurements (`measures: [{name, label, help, range}]`): `cells`, `cells:<species>`, `occupied` (share of the nodes
  with a cell), `moving` (share of the cells in velocity channels), `alignment` (length of the mean direction of the
  moving cells, 0 to 1), `field:<name>` (mean over the nodes), `trait:<name>` and `trait_sd:<name>` (over the cells),
  `families` (families with living cells). A value that does not exist, such as the alignment of no cells, is null.
- The server closes the socket with 4409 when another tab goes on with the same session (a copied tab; the page then
  takes a new session id) and with 4429 when too many windows are open (12).

**`info`** (answer of `sync` and `reset`): `run, step, seed, geometry, dims, boundary, n_species, K,
velocitychannels, restchannels, volume_exclusion, identity_based, family` (`classical`, `nove`, `ib`,
`nove_ib`), `capacity, c` (velocity vectors, one `[x, y, ...]` per velocity channel), `fields: [{name,
vector}]`, `traits: [names]`, `measures: [{name, label}]`, `operators: [{id, name, kind, compiled,
reason}]` (`reason`: why a rule runs in NumPy), `backend: {available, fast, reason, gpu}` (`reason`: why the whole model does;
`gpu: {wanted, runs, missing, reason, against}`: whether the graphics card is asked to run the model and does, why there is none here,
what in the model it cannot take, and the same where the choice was left to Studio).

Lattice geometry in the plane (y points up): square `(x, y)`; hex `(x + 0.5 * (y % 2 == 0), y * sqrt(3)/2)`;
1D `x`. After a step, a cell in velocity channel `i` at node `r` came from `r - c_i`: views may let it
glide there without further data.

## Compiled core

With `lgca_core` installed (`rust/`, built with `maturin`), a session runs its model with `backend="fast"`
(`lgca/fast/`). Every rule is run once on arrays that write down what is done to them; the core repeats this program
for the whole lattice, together with the propagation, also in identity-based models and for `pde`. What cannot be written
down runs in NumPy as before: rules that loop over cells or nodes, and the inflow boundary (`architecture.md`, "Compiled core").
A seed gives other random numbers in the core than in NumPy, so another run of the same model: files say which of them
ran it. The session measures in the core and copies the cells to
Python only for a frame (`model.step(export=False)`).

On the graphics card (`lgca/gpu/`, `architecture.md`) a session makes many steps at once, as many as fit between two
pictures. The card adds up the cells per channel, the occupied nodes and the fields after every one of them, so that the
measurements stay complete, and packs the picture. Python passes both on without looking at single nodes. The arrays of the
model are filled only when something else reads them: a click on a node, a file, a bookmark. Every change of a rule or a
parameter works as before. Sweeps run in the compiled core, whose processes do not share a card.

States for undo and for the way back (`snapshot`) share with the model what never changes, such as the coordinates and
the matrices of field equations. Without that, a few of them fill the memory of a page at a million nodes.

If the card fails (`CardLostError`: lost, or without room), the session gives it up, goes back to the newest state of the same run
that it has, and the compiled core goes on from there (`Session._recover`).

**Memory.** `patterns.MAX_NODES` and `MAX_CHANNELS` limit the lattice. They are chosen so that models with one type of cells and a
field fit into the 4 GB of a page; whether another one does shows when it is built. After a `MemoryError` the session drops
its automatic states and tries again, then lets the running model go and builds the new one alone. If that fails too, the
old model is built again and the message says that the memory is full. Rules that are changed are tried on a piece of a large lattice
(`lgca.regular.piece`), not on a second copy of it, and the traits of dead cells are dropped now and then
(`lgca.cells.forget_the_dead`).

## Rules written in Python

`{"name": "python.rule", "parameters": {"title", "source", "values"}}`: `source` holds a function with `@interaction` or
`@reorientation_term`, with `np` and both decorators at hand, and `values` those of its parameters that differ from the
defaults. Opening a document must not run code on the user's machine, so the operator exists only after
`python_rules.enable()`, which the browser version calls: there, Python runs in a worker of the page. Elsewhere the
document is refused with an explanation. A loop is stopped after 10 seconds. The first sync with new code makes one step
on a copy of the model (`Session._try_code`), so that a mistake is shown with its line at "Run" and changes nothing.

`check` answers `{ok, error, line}` and, of a rule that is right, `name, kind, families, summary, parameters` (as in the
catalogue). `catalogue.python` (null where such rules are not allowed) holds the `templates` and the `words` of the
reference beside the editor. The editor is `js/blocks/pythoneditor.js`. A rule made of blocks goes on as Python with the
code that `blocks/check` gives. The exported script defines the function.

## Sweeps

`POST /api/sweep` `{"document", "changes": {"<path>": [values]}, "seeds": 4, "steps": 100, "measure": "cells" or
[names]}` runs every combination of the values (of one or two parameters) with `seeds` seeds, the first being that of
the document. Runs start from the document, not from the running model. A path is one of the model,
`state.density` or `dynamics.operators[0].parameters.beta` (counted without the muted rules, as in
`lgca.study`), or begins with the `_id` of a rule: `r3.parameters.values.r_b`, `r3.terms[0].beta`.

Runs use the compiled core if the document does (`studio.backend`), in the worker processes too. All values get the
same seeds, so that they can be compared run by run.

The answer, and that of `GET /api/sweep/<id>`, is `{id, state, done, total, paths, steps, measures, rows, failed,
error, seconds}` with `state` one of `running`, `done`, `failed`, `cancelled`, and a row `{values: [one per path],
seed, result, results: {measure: value}, backend, error}`: `result` is the first measure at the end, null if the run
failed; `backend` is what ran it, e.g. `lgca_core 0.2.0`. The table has one row per run, with numbers in full. The page
calculates means, standard errors and 95% intervals (t distribution) from the rows, and the picture says which it shows.
`DELETE` stops the runs; the rows so far stay, also for the `.csv`. One sweep runs at a time (otherwise 409), in at
most eight processes and half of the processors that the server may use (`taskset` limits them).

## Without a server

`browser/` puts the interface on a page without a server (`browser/README.md`: build and checks). `browser.py` answers
the same requests as `server.py`, in Pyodide, so a new address of `/api` belongs in both. A worker has no threads: there
`Session._start` and `Sweep._start`, which start a thread here, start a task of the event loop, and a comparison runs one
run after another. The page gives comparisons a second worker where there is memory for it (`bridge.js`): it is started
when the window for comparisons opens (`window.studioPrepare`), gets the arrays of the document as a project file, and
is closed after a minute without work. `browser/tests/check.mjs` tries the built page in Chromium, Firefox and WebKit.

## Starting

`biolgca studio [model file] [--port 8765] [--no-browser] [--plugins MODULE] [--token TOKEN]`. A port in use is
followed by the next free one. The token is drawn anew every time unless it is given (or in `BIOLGCA_STUDIO_TOKEN`,
which other users of the machine cannot read from the list of processes). In Python, `lgca.studio.launch(spec or
path)` does the same; in a notebook it returns at once a handle with `.url` and `.stop()`.

The server ends with Ctrl+C, SIGTERM, and when the terminal or the SSH connection is closed (SIGHUP; not under
`nohup`). Workers of a comparison end with it, however it ended.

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

## Lessons

A guided lesson is a file `lgca/studio/lessons/<id>.json`. `GET /api/lessons` lists them (`id`, `title`, `minutes`,
`level`, `summary`, `learn`, `steps`: their number), `GET /api/lessons/<id>` gives one:

```json
{"order": 1, "title": "...", "minutes": 6, "level": "beginner", "summary": "...", "learn": ["..."],
 "document": {...},
 "steps": [{"title": "...", "text": "...", "where": {...}, "check": {...}, "hint": "...", "do": [...],
            "brief": "...", "code": "...", "numbers": [...], "question": "...", "answer": "..."}]}
```

Only `title` and `text` are required; texts are written like notes (`**bold**`, `` `code` ``, `- ` lists). A step with a
`check` also has `where`, `hint` and `do`; `tests/studio_test.py` runs what the lessons claim. `brief` is the task in one line, shown while a
dialog hides the panel. The page (`js/lessons/`) marks the document with `studio.lesson: "<id>"`, so that the lesson pauses
while another model is open. The place in the lesson and the finished lessons are in `localStorage` (`studio.lesson`,
`studio.lessons`; the step at which a lesson was left in `studio.lesson.left`).

**`check`**, a condition; it is looked at a few times per second and stays fulfilled once it was. Values are compared with
`is`, `not`, `above`, `below`, `between: [a, b]`. Rules that are switched off do not count.

| Condition | Holds when |
| --- | --- |
| `{"all": [...]}`, `{"any": [...]}`, `{"no": {...}}` | all, one, or not |
| `{"rule": "random_walk"}` | the model has the rule; `"blocks"`: a rule of one's own; `"a\|b"`: either |
| `{"block": "die", "p": {"number": {"below": 0.1}}}` | a rule of one's own has such a block. Arguments: values, patterns of blocks, `{"has": [...]}` (contains these anywhere inside), `{"any": [...]}`, `{"number": {...}}` (typed in, or the value of a parameter) |
| `{"parameter": "beta", "rule": "polar_alignment", "below": 0.3}` | a rule has the parameter with such a value |
| `{"document": "model.state.restchannels", "is": 4}`, `{"changed": "model.space"}` | a part of the document; it differs from the beginning of the step |
| `{"view": "mode", "is": "trait"}`, `{"screen": "builder"}`, `{"tab": "setup"}`, `{"dialog": "python"}` | what the window shows |
| `{"playing": true}`, `{"steps": 50}`, `{"restarted": true}` | the run; steps count from the beginning of the lesson step or the last change of the model |
| `{"measure": "cells", "above": 100}`, also `falls_by`, `rises_by` (fractions of the largest, smallest value since) | a measurement |
| `{"clicked": "selector", "text": "regular expression"}`, `{"shown": "selector"}` | a control was used; something is on the screen |

**`do`** ("Do it for me"), a list of actions. On the document (one step of undo): `{"add_rule", "parameters"}`,
`{"remove_rule"}`, `{"own_rule": title}`, `{"program", "kind", "values", "ranges"}` (of the last rule of one's own; numbers
that the student has set stay), `{"parameter", "rule", "value"}`, `{"set": path, "value"}`. They also bring the model to
the state of a later step (going on with a lesson, "Start this step afresh"). On the window and the run: `view`, `screen`,
`tab`, `dialog`, `play`, `pause`, `steps`, `restart`, `speed`, `wait` (ms), `{"click": selector, "text"}`,
`{"choose": selector of a list, "text"}`, `{"fill": selector, "value"}`.

**`where`** ("Show me where"): `screen` or `tab` is opened, and a light goes to the first entry of `at` (a selector or
`{"selector", "text"}`) that is on the screen; in a dialog, only what is in it counts. `block` opens the toolbox at a block
instead: a type, or a list of `{"block", "until": condition}` for a step with several blocks.

**`numbers`**: rows of a small table, `{"label", "formula", "value": ["-", 1, ["/", "r_d", "r_b"]]}` with the parameters
of the model, or `{"label", "measure", "last": 40, "per": 9600}`, a mean over the last steps.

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
  `trait` is an empty choice, which the check reports ("Choose a trait."). The builder fills in the first one of the
  model when a block is taken from the toolbox. An argument left out of a program has its default.
- Blocks: `context` also takes `daughter` (changes of a daughter's traits, inside `divide_mutate`);
  `families` lists the model families in which it works; `min_species`, `needs_rest` (rest channels) and
  `dimensions` (of the lattice) are further conditions. Offer only the blocks that fit the model, and
  hide `species` fields when the model has one species.
- Every block has `keywords`: other words that people search it by ("apoptosis" for `die`), separated by spaces.
- Categories: `color` is a colour of `css/tokens.css`, e.g. `var(--growth)`, and `icon` a name of
  `js/icons.js`. A block in the category `traits`, `logic` or `numbers` may be a statement or a value.
- Templates: `needs` is `{"n_species", "fields": [names], "vector_fields": [names], "traits": {name: initial
  value}, "restchannels", "families", "dimensions"}`; `kind` is `rule` or `cue`. The programs name fields and
  traits as `needs` does; rename them to those of the model when a template is inserted. `needs.species`
  (`[{"name", "color", "start": [regions]}]`) gives names, colours and a start to types that the model does not have
  yet; `filling` in a region is the share of a full node, so that it suits every lattice. `needs.starts`
  (`{field: pattern}`) is how a new field begins. `keywords` are further words for the search. `js/blocks/needs.js` applies
  all this for the library and the builder; what the user has named or changed is kept.
- `phrases` (`[{"id", "title", "keywords", "block"}]`) are ready-made steps, e.g. "Die where a field is too low": one
  statement with everything inside. Write one for every wish that takes more than two blocks.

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
  the run with a message that names the rule and the block; the condition of an `if` around the block keeps such numbers
  out (`if oxygen > 0` protects the logarithm of the oxygen). Powers of cell numbers are calculated with decimal
  numbers where NumPy's integers would overflow.

What blocks mean, where one could think otherwise (tests: `tests/blocks_test.py`):

- Statements act **one after the other**. In `divide`, then `die`, daughters can die in the step of their birth; in two
  `divide` blocks they divide again; a cell that was infected can recover in the next statement (put the recovery first
  to prevent it). `divide_or_die` decides both from the cells as they are, like the rule `birth_death` of the library.
- Within a statement all cells act at once. With volume exclusion they compete for the channels that were free before
  it; chance decides who gets one, the others stay as they are (no division, no move).
- A division fails only if no channel is free. In the library's `birth_death` with volume exclusion the daughter aims at
  a random channel and fails if it is taken: write `p × (1 − crowding here)` for the same.
- `move` to a rest channel is about moving cells, to a velocity channel about resting cells, also for `all`: cells that
  are there already keep their channel and take none from the others. Moving cells that `move` to a velocity channel turn.
- `crowding` is all cells of the node divided by the capacity, which is the number of channels unless the model sets one:
  a full node with two species under volume exclusion has the crowding 2. Over neighbours it is the mean of those that
  exist; a wall is no empty neighbour. The number of cells beyond a wall is 0 in `count`, `gradient`,
  `density_gradient` and `cue_neighbours`, as in the library's rules, so there gradients of cells point away from walls.
- `alignment` counts every step with length 1, also the diagonal ones of the Moore lattice, and resting cells as 0.
- A random number "for every node" is shared by the cells of the node: they die together if the probability is 0 or 1.
- `daughter_event` draws once for all changes inside; changes next to each other are drawn one by one.
- Names are checked against a pattern, strings are written with `repr`, and titles occur in the docstring only,
  without quotes and backslashes: a model file cannot bring code. The function sees NumPy and the operations,
  no builtins except `bool`, `float`, `int` and `len`.

**Check** answers `{"ok", "operator", "kind", "issues": [{"level": "error" or "warning", "message",
"path": ["program", 0, "p", "a"]}], "text": "Every resting cell divides ...", "python": "..."}`; `path`
leads to the block in question (`["values", "r_b"]` for a parameter). `python` is null while there are errors.
`families` lists the model families in which the program works.

In Python (`lgca.blocks`): `catalogue()`, `check(program, kind="rule", values=None, context=None, title="",
ranges=None)` (the answer above, with `sentences`: the part of `text` about each statement; `context` is `model_context(document["model"], studio=document["studio"])`, or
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

**Small windows.** Below 1000 pixels the side panels are drawers over the lattice; the block editor closes them. Below 700
pixels (a phone) the top bar keeps only icons, the toolbox of the block editor becomes a narrow rail, and the lattice
below it shows without its tools. A phone on its side (height below 500) has the blocks, or the step of a lesson, beside
the lattice. A finger cannot hover: a tap on `.help` or `.tap-tip` shows what `data-tip` says. Fields have letters of 16
pixels on touch screens, because Safari enlarges the page otherwise. `test_a_phone_reaches_every_button` looks for buttons
outside the window.

**What runs the rules** is small print beside the speed (`compiled`, `mixed` or `NumPy`; `js/app/transport.js`) with the
switch of the compiled core behind it. Only a rule that NumPy runs inside a compiled model says so on its card, with the
reason.

The pictures of the gallery, `static/thumbs/<id with - for :>.webp`, are drawn from short runs:
`uv run python docs/studio_thumbs.py --missing`, or with the ids of examples that have changed.

**Words.** A label is a noun or a verb, a help text one or two short sentences. Text says what cannot be seen: no
sentence repeats a title, a picture or a control. One thing has one name everywhere (node, channel, type, strength), and
a change of a label includes the lessons (`where`, `check`), the tour, the guide and the tests that name it.

**Look.** The lattice and its cells are the picture, everything else is its frame. Text has four sizes (`--text-s` to
`--text-xl`), distances come from `--s1` to `--s6`, and hierarchy comes from weight and space before boxes and lines.
Colour belongs to the data; `--accent` says "this can be pressed" and nothing else. Things to press are at least 24
pixels wide and high.

**Designs** (`js/app/themes.js`, `css/themes.css`, `css/painted.css`). `THEMES` lists them for the menu
(`thememenu.js`); a design is `data-theme="<name>"` on the page and sets every colour token of `css/tokens.css`. `centre`
names the design of the lattice view where a light design keeps it on dark ground, `field` is the ground of the lattice
for WebGL (the same as `--st-field`), `paper` a view that is bright by design: cells are then drawn as on white, darker
where there are more. The two painted ones add grain, washes and a serif for headings in `painted.css`. Use tokens in
style sheets, never a colour of your own. Every design needs them all, and text on every ground a contrast of at least
4.5 (WCAG AA); no test checks this. The choice is kept in the browser (`studio.theme`), not
in the document. In a document, `view.background` is `'dark'` for the ground of the design, whatever its colour, and
`'bright'` for white.

**The stage** (`js/view/stage.js`) is what other modules may use of the lattice view:

```js
export const stage = {
  element, canvas,               // the stage and its canvas once mounted (null before)
  nodeAt(clientX, clientY),      // flat index of the node (C order of dims) or null
  nodeCenter(index),             // {x, y, size}: CSS pixels within the element, size of a node
  show(frame),                   // show this frame instead of the live one (history, anatomy); null: live again;
                                 // with `frame.glide` (ms) the cells glide in from the nodes they came from
  shown,                         // signal: the frame on view
  highlight(nodes, colour, { key, width, channel }),  // outline nodes, or one channel of a node; null: none; outlines with different keys stay side by side
  focus(node, { across, bottom }),  // bring a node to the middle; bottom: height that a panel covers at the lower edge
  whereabouts(), place(at),      // remember where the view is; go back there
  near,                          // signal: channels are large enough to be told apart
  channelAt(clientX, clientY, node),  // the channel of the node under the pointer
  clicked,                       // signal: null, or a function told the node of a click while no tool is in hand
  fit(), zoom(factor), refresh(),  // show the whole lattice; zoom around the middle; draw soon
  toBlob({ scale, type, legend, title, background, width, dpi }),  // a picture of the view with its colour bar -> Promise<Blob>
  begin({ width, height, factor, legend, title, background }),     // many pictures of one size -> job, see below
  stream(fps),                   // MediaStream of the canvas, for video
  tool,                          // signal: null (pan and zoom) or {name, cursor, down(node, event), move(node, event), up(event), hover(node, event), fine}
                                 // fine: told of every move of the pointer, also within a node
};
```

**The builder** (`js/blocks/`). `editor.js` holds the open rule and asks for its check, `workspace.js` wraps Blockly and knows
nothing about the document; `live.js` writes the present values on the blocks ("Values"). What differs from plain Blockly:

- A click, or Enter, on a block of the toolbox puts it at the end of the rule or into the first empty socket. Enter in
  the search takes the first block found. A value also snaps to the value under the pointer (`connections.js`).
- A name typed into a number makes a parameter with this value, or uses the one that has the name (`fields.js`).
- A second "choose direction" for the same cells would undo the first. When it is added from the toolbox, its cues
  join the first one.
- Copied blocks can be pasted into another rule; they bring their parameters along.
- The open builder is remembered in `sessionStorage` (`studio.builder.open`) and opens again after a reload.

**The library of rules** (`js/rules/library.js`, `search.js`) searches titles, summaries and `keywords` with a list of
synonyms. A substance in the search ("follow oxygen") becomes the name of the new field. A card says what to do when a
rule has no visible effect yet (`js/rules/card.js`, `Next`).

**Pictures and videos** (`js/view/press.js`) are drawn on a canvas of their own by a second renderer: the stage does
not flicker, is not resized, and may go on. `const job = stage.begin(options)` fixes size and colours, then
`job.draw(frame, { title, glide })` draws a frame and returns `job.canvas` (a 2D canvas of `job.width` x `job.height`
pixels, the same one every time: read it before the next `draw`; synchronous, ready for `new VideoFrame(job.canvas)`),
`job.measure(frame)` only widens the colour ranges, so that they do not jump during a film (call it for every frame
first, if the frames are known), and `job.end()` frees the memory; always call it. `width` and `height` are pixels (even
numbers if you pass even ones; without `height` as much as the lattice needs), `factor` pixels per CSS pixel, which sets
the size of the text (a picture of 960 pixels with `factor: 1.5` is laid out like one of 640); `background` is `'dark'`,
`'bright'` or left out for that of the view: no need to change `store.view`. `glide` (1 to 0) is how far the cells still
are from their nodes, for films with movement between the steps. `toBlob` takes `scale` (pixels per pixel of the screen)
or, for print, `width` in millimetres with `dpi` (85 mm and 300 by default): text then has 8 points on paper.

Tools that use it (`js/view/tools/`: painting, node inspector, history, anatomy, video) are components
that the view places in its corners; they never touch the renderer.

**Views and what a stroke means in them** (`look.js`, `tools/state.js`, `tools/brush.js`). There is one tool to draw and
one to erase; `medium` says what they change, and it follows from the view:

| `view.mode` | shows | a stroke |
|---|---|---|
| `density` | cells per node | sets the number of cells |
| `species` | cell types, mixed by colour | sets the number of cells of the type in hand, in place of the others |
| `flux` | direction of the net flux as colour; in 3D as arrows, coloured by strength | gives every node cells that head one way |
| `flow` (2D) | the same as arrows, coloured by density | gives every node cells that head the way of the stroke |
| `cells` | every channel ("Configuration") | with size 0 and channels in sight, fills or empties single ones; else fills all |
| `field` | one field | sets its value, or its direction for a vector field |
| `trait` | mean of a trait | sets the trait of the cells there |

A new view needs an entry in `MODES`, a `medium`, and a hint in `tools/brushpanel.js`.

**Drawing the start** (`tools/drawing.js`, `ui.drawing`). `startDrawing({ field, empty })` takes the model back to step 0
and puts the brush in the hand; while it is drawn, `keeper` (`tools/state.js`) makes every stroke a part of the document
(`capture`, then `edit`): so it is saved, exported and undone like every other change, and the model is built anew from
it. The next stroke waits for that. The first step of a run ends the drawing. Without it, the brush changes the run
and leaves the document alone; "Start from the view" (`setup/stage-start.js`) keeps that, too.

**The network** (`network.js`, `ui.network`) lies over the lattice, which goes on below; every choice of a view, a tool or
"Draw" closes it. `lgca/studio/network.py` reads it from the rules, and never fails: a rule that it cannot read
appears by its title at the cells and fields that it names. A new rule or block gets a reader there; until then its title
stands in. A link is a `change` (cells become another type, a field is released or used up) or an `influence`, with a
`sign`; an influence on the change into another type has `into` and points at the link of that change. What a node does
without another one is in its `does`. `netlayout.js` places nodes, links and labels, without a page: it pushes labels
apart until none covers a node or another label. Nodes that are moved by hand stay there while the model has these nodes.

A kept state can be compared with the present one (`tools/compare.js`): the same part of the lattice, drawn by
`stage.begin` with the frame that `tools/past.js` kept with the bookmark.

**Inside the view.** `look.js` turns `store.view`, `info` and the document into what is drawn (a setting that
does not fit the model falls back, without being changed); `follow.js` shows what a
model gains (cell types, a field), unless the user has chosen a view: then the button of the mode gets a dot;
`stage.js` connects frames, pointer and clock;
`renderer/` draws: `geometry.js` (positions, channels within a node), `derive.js` (density, flux, colour
ranges, light from above for 3D cells), `packed.js` (the same from `bits`, looked up in tables that `derive.js` fills),
`camera.js`,
`history1d.js` (rows of a kymograph), `shaders.js`, `renderer.js`; `overlay.js` draws
axes, scale bar and outlines on a 2D canvas above. `geometry.js`, `derive.js`, `camera.js` and `colormaps.js`
use no DOM, so they also load in Node (from a folder whose `package.json` says `"type": "module"`). A
frame is computed once when it arrives; while cells glide only a uniform changes. For browsers without a
graphics card, sprites are quads read from textures by `gl_VertexID` rather than instances, and every
combination of options has its own small shader; keep both when changing the renderer.
Vector fields are drawn as arrows, or as lines without a head where only the axis counts, in steps of whole nodes, so
that they stay apart when the view zooms out.

In 3D a colour wheel has no place for up and down, so directions are arrows there, with shaded solid shapes: the net flux of
a node (program `moves`), or single cells in the colour of their type (`movers`, colouring `direction`, "Arrows" in the
menu). Nodes with cells but no net flux are grey balls (`balls`). `movesInSpace` in `derive.js` makes the list of arrows and
balls. Where arrows would be smaller than `ROOM`, or hide each other in a full lattice, `b` x `b` x `b` nodes share one that
shows their mean (`Renderer.blockFor`); the layer that is cut keeps its own arrows. A picture or a film takes `b` from the
view, and the legend says it.
