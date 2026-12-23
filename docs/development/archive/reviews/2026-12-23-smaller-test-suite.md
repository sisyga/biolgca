# The smaller test suite of December 2026

The maintainer asked to trim the tests to the essential end-to-end tests, with the
public repository of [Morpheus](https://gitlab.com/morpheus.lab/morpheus) as a model.
This file says what was cut, what was kept and why, and what the smaller suite misses.
The full suite is in the history: `git show v2.2.0:tests/<file>`; version 2.2.0 was
released with it.

| | before | after |
|---|---|---|
| test files | 121 | 15 |
| test cases | 7,642 | 877 |
| lines | 37,000 | 5,600 |
| `pytest -q --run-slow -n 14` on the same computer | about 105 s | about 40 s |

## What Morpheus tests

About 60 cases in 14 files, most of them with a small model file: a whole model runs, and
the test compares a number with an analytic solution or a measured value (diffusion on
every lattice, initial conditions, solvers, the shape of cells, directed motion, sorting).
One published model is reproduced. There are no tests of the interface, plots, error
messages, the command line or single bugs.

## What was kept

One file per topic. A test builds and runs a model as a user would, on several
geometries and model families, and compares with something independent:

- `lattice_test.py`: movement, boundaries, density of random starts.
- `interactions_test.py`, `growth_and_switching_test.py`: one step of the built-in rules
  against their transition probabilities.
- `fields_test.py`: diffusion, decay, flow, uptake and steady states against analytic
  solutions.
- `legacy_names_test.py`: the interaction names of earlier versions against the frozen
  legacy functions.
- `zoo_test.py`, `examples_test.py`: the published results of the zoo, and the effect that
  every curated example promises.
- `workflows_test.py`, `running_test.py`: custom rules, traits, families, recording and
  analysis; model files, command line, sweeps, changed parameters, continued runs.
- `plots_test.py`, `docs_test.py`: every plot runs with its defaults, and the code of the
  README and the how-to pages runs. Morpheus has neither; they are cheap, and a
  broken README is what a new user meets first.
- `blocks_test.py`: rules made of blocks do the same as their Python code, as the built-in
  rules and as calculations by hand; every block runs in every family that it claims.
- `studio_test.py`, `studio_server_test.py`: the examples, lessons, exported scripts and
  sessions of biolgca Studio run the model that they show, and the server and the files of
  strangers cannot be misused.
- `studio_browser_test.py`: four ways through the page in a real browser. It needs
  Playwright and is skipped without it, also on GitHub.

Bugs that gave wrong results without an error got a compact case where one fitted into
these tests.

## What was cut

Tests of error messages and refused input, of single helper functions, of details of plots
and the explorer, of output files and provenance, of `check_interaction`, of the packaging
and the CI file, and most tests that belong to a single bug. Of Studio: the tests of its
catalogue, network view, designs, tools for painting, texts and number formats.

## What the smaller suite misses

Measured with the 136 commits of the [bug hunt](2026-12-23-bug-hunt.md) that change the
package. 59 of them could be undone alone on the final code; the suite ran on each result.
For the other 77 it ran on the code before and after the commit, and a fix counts as
caught if a test fails before and passes after. In the full suite the fixes came with tests
of their own. The measurement is older than the tests of biolgca Studio and the block rules;
what the smaller suite misses there was not measured.

**19 of the 136 fixes are caught.** The other 117, by the main effect of the bug:

| effect of the bug | missed | caught |
|---|---|---|
| wrong results of a model, without an error | 28 | 14 |
| wrong recordings, analysis or provenance | 12 | 1 |
| a valid model stopped with an error, or ran out of memory | 23 | 1 |
| wrong input accepted, misleading messages | 23 | 0 |
| command line, sweeps, output files | 12 | 2 |
| plots, animations and the explorer | 11 | 1 |
| `check_interaction` and rule contracts | 3 | 0 |
| zoo, examples and documentation | 5 | 0 |

The 28 missed bugs with wrong results of a model need special conditions:

- **Fields:** default chemotaxis of `get_lgca` at reflecting or absorbing walls
  (d5194b4); fast diffusion of a rough field (f6d11a2), strong flow with little
  diffusion (177d020) and fields without diffusion (fdcaa03, f2637e5) with the iterative
  solvers; two `pde` operators on one field (a1ccf08); steady fields after
  `reconfigure` (81edf2e).
- **Rules of the user:** a rule that returns its counts instead of setting them (ef355d4);
  parameters of cues, reactions and effects with reserved names (bd8b269); terms that take over
  an alias (43c331f); array defaults behind decorators (3d80f1a); arrays without ghost nodes in
  neighbourhood sums (20f7cab); nematic tensors in 1D and 3D (87e3c96); one mutation effect for all
  daughters (3048ffc); cues inside terms that see some species only (13ab002).
- **`get_lgca` models:** named interactions that are kept, copied or called from a
  function (0e3a1ad, 2b43385, 69ada2c); defaults that replace the fields or families of the
  model (808fa75), or a capacity that sticks after `random_reset` (36bd809); labels and ghost
  nodes after `random_reset`, with the region initializer and after `set_r_int`
  (5610589, 8115457, ee7fb6a); the capacity of nodes given without rest channels (2d925e8).
- **Rare or extreme settings:** event probabilities below 1e-7 (6dd4d05); two strong cues,
  one scaled by a trait, where the Markov chain gets stuck (0ef6dd7).
- **After an error:** the state after a failed or interrupted step (e031a01, c891825).

New bugs of these kinds will not be noticed by the suite either. AGENTS.md therefore
asks for a script or test that fails without the fix for every fix, even if it is not
committed.

GitHub also showed the difference on the day of the change: the full suite failed on
macOS and in an environment with a second folder of packages, because of two error
messages. The smaller suite has no test of either.
