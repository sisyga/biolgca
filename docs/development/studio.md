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
  registered operator (`blocks.birth_death` and so on, `lgca/blocks.py`). Model files stay free of code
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
| `lgca/blocks.py` | block language: catalogue, checks, compiler to Python, description in words, operators |
| `lgca/studio/__init__.py` | `launch(spec=None, ...)` |
| `lgca/studio/server.py` | tornado application, token, HTTP and WebSocket handlers |
| `lgca/studio/session.py` | `Session`: one running model in a thread; play, pause, sync, paint, inspect |
| `lgca/studio/frames.py` | binary frames, measurements per step |
| `lgca/studio/documents.py` | documents: patterns and arrays, to and from `ModelSpec` |
| `lgca/studio/catalogue.py` | what the interface shows about rules, cues, parameters, lattices |
| `lgca/studio/gallery.py` | examples of the gallery |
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

A **project file** (`*.biolgca.json`) is the document with its arrays added under `"arrays"`. A **model
file** is the plain `ModelSpec` JSON (patterns filled in, muted rules left out). Both can be opened.

## HTTP

The page is opened as `/?token=...`; the server then sets a cookie. Every other request needs the cookie
or `Authorization: token ...`. The `Host` header must be localhost, 127.0.0.1 or [::1] (any port), and an
`Origin` header must match it. Errors are `{"error": {"message": "...", "operator": 2, "path": "..."}}`.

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

**`info`** (answer of `sync` and `reset`): `run, step, seed, geometry, dims, boundary, n_species, K,
velocitychannels, restchannels, volume_exclusion, identity_based, family` (`classical`, `nove`, `ib`,
`nove_ib`), `capacity, c` (velocity vectors, one `[x, y, ...]` per velocity channel), `fields: [{name,
vector}]`, `traits: [names]`, `measures: [{name, label}]`, `operators: [{id, name, kind}]`.

Lattice geometry in the plane (y points up): square `(x, y)`; hex `(x + 0.5 * (y % 2 == 0), y * sqrt(3)/2)`;
1D `x`. After a step, a cell in velocity channel `i` at node `r` came from `r - c_i`: views may let it
glide there without further data.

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

**Check** answers `{"ok", "operator", "kind", "issues": [{"level": "error" or "warning", "message",
"path": ["program", 0, "p", "a"]}], "text": "Every resting cell divides ...", "python": "..."}`; `path`
leads to the block in question.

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

**The stage** (`js/view/stage.js`) is what other modules may use of the lattice view:

```js
export const stage = {
  element, canvas,               // the stage and its canvas once mounted (null before)
  nodeAt(clientX, clientY),      // flat index of the node (C order of dims) or null
  nodeCenter(index),             // {x, y, size}: CSS pixels within the element, size of a node
  show(frame),                   // show this frame instead of the live one (history, anatomy); null: live again
  shown,                         // signal: the frame on view
  highlight(nodes, colour),      // outline nodes; null: none
  toBlob({ scale, type, legend, title }),  // a picture of the view with its colour bar -> Promise<Blob>
  stream(fps),                   // MediaStream of the canvas, for video
  tool,                          // signal: null (pan and zoom) or {name, cursor, down(node, event), move(node, event), up(event), hover(node)}
};
```

Tools that use it (`js/view/tools/`: painting, node inspector, history, anatomy, video) are components
that the view places in its corners; they never touch the renderer.
