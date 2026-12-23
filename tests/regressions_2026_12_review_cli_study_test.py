"""Regressions found in the review of the December 2026 fixes: worker processes of :func:`lgca.study.sweep`."""

import importlib
import multiprocessing
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
import warnings
from pathlib import Path

import pytest

import lgca
from lgca._warnings import is_user_code
from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec
from lgca.pipeline import (
    InteractionPipelineSpec,
    ReorientationSpec,
    ReorientationTermSpec,
)
from lgca.study import sweep

pytestmark = pytest.mark.needs_processes

FORK = pytest.param("fork", marks=pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods() or sys.platform == "darwin", reason="no safe fork"))


def _model(*operators, **state):
    return ModelSpec(space=SpaceSpec(geometry="lin", dims=30), state=StateSpec(density=0.5, restchannels=1, **state),
                     time=TimeSpec(steps=2, seed=1), dynamics=InteractionPipelineSpec(operators=list(operators)))


@pytest.fixture
def write(tmp_path, monkeypatch):
    """Writes a module that worker processes can import."""
    names = []

    def write(name, source):
        (tmp_path / f"{name}.py").write_text(textwrap.dedent(source), encoding="utf-8")
        importlib.invalidate_caches()
        names.append(name)
        return name

    monkeypatch.syspath_prepend(str(tmp_path))
    yield write
    for name in names:
        sys.modules.pop(name, None)


def _run_script(folder, source):
    """The printed lines of a script that runs in a Python of its own, and its errors."""
    script = folder / "script.py"
    script.write_text(textwrap.dedent(source), encoding="utf-8")
    environment = {**os.environ, "PYTHONPATH": str(Path(lgca.__file__).parents[1])}
    done = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=120, cwd=folder,
                          env=environment, check=False)
    return done.stdout.splitlines(), done.stderr


@pytest.fixture
def logged(write, tmp_path):
    """A model whose runs log that they started: run 0 fails once another one runs, the others take ``pause``."""
    log = tmp_path / "started.txt"
    log.touch()
    importlib.import_module(write("sweep_logged_rule", '''
        import time
        from pathlib import Path
        from lgca import interaction

        @interaction(kind="field", families="classical", name="sweep_logged_rule.run")
        def run(state, x=0, pause=0.0, log=""):
            """Logs the run."""
            if state.step > 1:
                return
            with open(log, "a") as file:
                file.write(f"{x}\\n")
            if x == 0:
                while len(Path(log).read_text().split()) < 2:
                    time.sleep(0.01)
                raise ValueError("run 0 fails")
            time.sleep(pause)
    '''))

    def start(runs, pause):
        spec = _model({"name": "sweep_logged_rule.run", "parameters": {"log": str(log), "pause": pause}})
        sweep(spec, grid={"x": runs}, n_jobs=2, plugins=["sweep_logged_rule"], showprogress=False)

    return start, lambda: len(log.read_text().split())


def test_a_failed_run_cancels_the_waiting_runs_in_processes(logged):
    start, started = logged
    with pytest.raises(RuntimeError, match="run 0 fails"):
        start(range(12), pause=1.5)
    # run 0, the run next to it, and the one that the free worker may take before it hears of the failure
    at_error = started()
    assert at_error <= 3
    time.sleep(2.5)
    assert started() == at_error


def test_an_interrupt_cancels_the_waiting_runs_in_processes(logged):
    import _thread

    start, started = logged
    before = signal.signal(signal.SIGINT, signal.default_int_handler)  # a shell job in the background ignores it

    def interrupt():
        while started() < 3:
            time.sleep(0.01)
        _thread.interrupt_main()  # Ctrl-C

    thread = threading.Thread(target=interrupt)
    thread.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            start(range(1, 41), pause=0.2)
    finally:
        thread.join()
        signal.signal(signal.SIGINT, before)
    at_interrupt = started()
    assert at_interrupt < 30
    time.sleep(1)
    assert started() == at_interrupt


NESTED = '''
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec
    from lgca.pipeline import InteractionPipelineSpec
    from lgca.study import sweep


    def study(backend="processes"):
        spec = ModelSpec(space=SpaceSpec(geometry="lin", dims=30), state=StateSpec(density=0.5),
                         time=TimeSpec(steps=2), dynamics=InteractionPipelineSpec(operators=[
                             {"name": "birth_death", "parameters": {"birth_rate": 0.2}}]))
        try:
            return sweep(spec, seeds=[1, 2], n_jobs=2, backend=backend, showprogress=False).population.tolist()
        except RuntimeError as exc:
            return f"RuntimeError: {exc}"


    if __name__ == "__main__":
        print(study())
'''


@pytest.mark.parametrize("method", ["spawn", "forkserver", FORK])
def test_a_sweep_in_a_process_of_the_user_starts_its_workers(method, tmp_path):
    """In a process made by fork too, which holds the fork server of its parent but cannot use it."""
    if method not in multiprocessing.get_all_start_methods():
        pytest.skip(f"no {method} on this system")
    lines, errors = _run_script(tmp_path, NESTED + f'''
        with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("{method}")) as pool:
            print(pool.submit(study).result())
    ''')
    assert len(lines) == 2, errors
    assert lines[1] == lines[0] and lines[0].startswith("[")


def test_a_sweep_in_a_daemonic_process_says_what_works_there(tmp_path):
    lines, errors = _run_script(tmp_path, NESTED + '''
        with multiprocessing.get_context("spawn").Pool(1) as pool:
            print(pool.apply(study))
            print(pool.apply(study, ("threads",)))
    ''')
    assert len(lines) == 3, errors
    assert "daemonic" in lines[1] and "n_jobs=1" in lines[1] and "__main__" not in lines[1]
    assert lines[2] == lines[0]


def test_a_script_without_a_main_guard_is_told_so(tmp_path):
    lines, errors = _run_script(tmp_path, """
        from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec
        from lgca.study import sweep

        spec = ModelSpec(space=SpaceSpec(geometry="lin", dims=30), state=StateSpec(density=0.5), time=TimeSpec(steps=2))
        print(sweep(spec, seeds=[1, 2], n_jobs=2, showprogress=False).population.tolist())
    """)
    assert lines == []
    assert "put the code that calls sweep under" in errors.splitlines()[-1]


def test_a_plugin_that_sweeps_at_import_does_not_start_workers_without_end(tmp_path):
    """Every worker imports it, sweeps again and would start workers that do the same."""
    (tmp_path / "experiment.py").write_text(textwrap.dedent('''
        import os
        from pathlib import Path
        from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec
        from lgca.study import sweep

        log = Path(__file__).with_name("imports.txt")
        with open(log, "a") as file:
            file.write("imported ")
        if len(log.read_text().split()) > 8:  # a brake, should it fail
            os._exit(1)
        spec = ModelSpec(space=SpaceSpec(geometry="lin", dims=30), state=StateSpec(density=0.5), time=TimeSpec(steps=2))
        sweep(spec, seeds=[1, 2], n_jobs=2, plugins=["experiment"], showprogress=False)
    '''), encoding="utf-8")
    _, errors = _run_script(tmp_path, '''
        if __name__ == "__main__":
            import experiment
    ''')
    assert "put the code that calls sweep under" in errors
    assert len((tmp_path / "imports.txt").read_text().split()) <= 3


@pytest.mark.parametrize("error", [EOFError(), ConnectionResetError(), BrokenPipeError(),
                                   RuntimeError("did not receive acknowledgement of fd")])  # on macOS
def test_a_fork_server_that_ends_early_gives_the_advice_too(monkeypatch, error):
    """Where a script has no main guard, the pool can lose the fork server before it has a worker."""
    def submit(*args, **kwargs):
        raise error

    monkeypatch.setattr("lgca.study.ProcessPoolExecutor.submit", submit)
    with pytest.raises(RuntimeError, match=f"{type(error).__name__}.*put the code that calls sweep under"):
        sweep(_model(), seeds=[1, 2], n_jobs=2, showprogress=False)


@pytest.mark.parametrize("folder, is_user", [("home/me/.local/lib/python3.13/site-packages/yaml", False),
                                             ("usr/lib/python3/dist-packages/yaml", False),
                                             ("home/me/project", True)])
def test_packages_outside_the_main_environment_are_not_user_code(folder, is_user):
    """``pip install --user``, Debian packages, ``uv run --with``: their errors are reported in one line."""
    assert is_user_code(str(Path(Path.cwd().anchor, folder, "scanner.py"))) is is_user


def test_worker_processes_know_the_rules_of_the_script_by_their_names(tmp_path):
    """The workers import the script as ``__mp_main__``; its rules have the names they have in the script."""
    lines, errors = _run_script(tmp_path, '''
        from lgca import interaction, stack
        from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec
        from lgca.pipeline import InteractionPipelineSpec
        from lgca.study import sweep


        @interaction(kind="birth_death", families="classical")
        def die(state, p=0.3):
            """Cells die."""
            state.remove_cells(p)


        @stack(kind="birth_death", families="classical")
        def die_twice(state, p=0.3):
            """Cells die twice."""
            return [die(p=p), die(p=p)]


        if __name__ == "__main__":
            for rule in (die, die_twice):
                spec = ModelSpec(space=SpaceSpec(geometry="lin", dims=50), state=StateSpec(density=0.5),
                                 time=TimeSpec(steps=2), dynamics=InteractionPipelineSpec(operators=[rule()]))
                for n_jobs in (1, 2):
                    table = sweep(spec, seeds=[1, 2], n_jobs=n_jobs, showprogress=False)
                    print(table.population.tolist(), table.attrs["provenance"]["rules"])
    ''')
    assert len(lines) == 4, errors
    assert lines[0] == lines[1] and lines[2] == lines[3]
    assert "version" not in errors  # the same code, although its module has two names


VERSIONED = '''
    import numpy as np
    from lgca import interaction, mutation_effect, reorientation_term, stack, switch_cue
    from lgca.fields import reaction

    @interaction(kind="birth_death", families="classical")
    def die(state, p=0.5):
        """Cells die."""
        state.remove_cells({value} * p)

    @interaction(kind="birth_death", families="classical", register=False)
    def die_unregistered(state, p=0.5):
        """Cells die."""
        state.remove_cells({value} * p)

    @stack(kind="birth_death", families="classical")
    def die_stacked(state, p=0.5):
        """Cells die."""
        return [die(p={value} * p)]

    @reorientation_term(coupling="rest", name="versioned_rest")
    def rest(state):
        """Cells rest."""
        return {value}

    @reaction(name="versioned_reaction")
    def make(state, c):
        """The field grows."""
        return {value} + 0 * c, 0.0

    @switch_cue(name="versioned_cue")
    def cue(state):
        """The same everywhere."""
        return np.full(state.density.shape, {value})
'''


def _versioned(kind, module):
    """A model that runs one kind of code of the module, and the name of this code."""
    if kind == "rule":
        return _model(module.die()), "sweep_versioned.die"
    if kind == "unregistered":
        from lgca.rules import FunctionInteractionOperator

        return _model(FunctionInteractionOperator(module.die_unregistered)), "sweep_versioned.die_unregistered"
    if kind == "stack":
        return _model(module.die_stacked()), "sweep_versioned.die_stacked"
    if kind == "term":
        return _model(ReorientationSpec(terms=[ReorientationTermSpec(name="versioned_rest")])), "versioned_rest"
    if kind == "reaction":
        return _model({"name": "pde", "parameters": {
            "field": "oxygen", "decay": 1.0, "reactions": [{"name": "versioned_reaction"}]}},
            fields={"oxygen": 1.0}), "versioned_reaction"
    return _model({"name": "birth_death", "parameters": {"birth_rate": {
        "max": 0.1, "cues": [{"name": "versioned_cue", "kappa": 1.0, "theta": 0.5}]}}}), "switch_cue.versioned_cue"


def _sweep_versioned(spec, **options):
    """The messages of the warnings of a sweep of four runs."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sweep(spec, seeds=range(4), plugins=["sweep_versioned"], showprogress=False, **options)
    return [str(warning.message) for warning in caught if "version" in str(warning.message)]


@pytest.mark.parametrize("kind", ["rule", "unregistered", "stack", "term", "reaction", "cue"])
def test_a_sweep_warns_once_if_its_workers_run_other_code(kind, write):
    module = importlib.import_module(write("sweep_versioned", VERSIONED.format(value="0.0")))
    spec, name = _versioned(kind, module)
    assert _sweep_versioned(spec, n_jobs=2) == []
    write("sweep_versioned", VERSIONED.format(value="1.0 * 1.0"))  # edited, and not imported again here
    assert _sweep_versioned(spec) == _sweep_versioned(spec, n_jobs=2, backend="threads") == []
    (message,) = _sweep_versioned(spec, n_jobs=2)
    assert repr(name) in message and "estart Python" in message
    importlib.reload(module)
    assert _sweep_versioned(_versioned(kind, module)[0], n_jobs=2) == []


def test_a_sweep_warns_if_the_session_replaced_a_rule_of_the_module(write):
    module = importlib.import_module(write("sweep_versioned", VERSIONED.format(value="0.0")))

    @lgca.interaction(kind="birth_death", families="classical", name="sweep_versioned.die", replace=True)
    def die(state, p=0.5):
        """Another version, as defined in a cell of a notebook."""
        state.remove_cells(p)

    (message,) = _sweep_versioned(_model(module.die()), n_jobs=2)
    assert "'sweep_versioned.die'" in message


def test_workers_that_keep_the_code_from_before_a_reload_are_reported(tmp_path):
    """The fork server imports the main script with its modules once, at the first sweep."""
    if "forkserver" not in multiprocessing.get_all_start_methods():
        pytest.skip("workers import the files anew")
    rule = '''
        from lgca import interaction

        @interaction(kind="birth_death", families="classical")
        def die(state, p=0.5):
            """Cells die."""
            state.remove_cells({value} * p)
    '''
    (tmp_path / "sweep_reloaded.py").write_text(textwrap.dedent(rule.format(value="0")), encoding="utf-8")
    lines, errors = _run_script(tmp_path, '''
        import importlib
        import textwrap
        import warnings
        from pathlib import Path

        import sweep_reloaded
        from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec
        from lgca.pipeline import InteractionPipelineSpec
        from lgca.study import sweep


        def versions():
            """The warnings of a sweep, and whether its workers ran the rule from before the reload."""
            spec = ModelSpec(space=SpaceSpec(geometry="lin", dims=50), state=StateSpec(density=1.0),
                             time=TimeSpec(steps=1), dynamics=InteractionPipelineSpec(operators=[sweep_reloaded.die()]))
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                table = sweep(spec, seeds=[1, 2, 3], n_jobs=2, plugins=["sweep_reloaded"], showprogress=False)
            return sum("another version" in str(warning.message) for warning in caught), int(table.population.min() > 0)


        if __name__ == "__main__":
            print(*versions())
            path = Path("sweep_reloaded.py")
            path.write_text(path.read_text().replace("0 * p", "2.0 * p"))
            importlib.reload(sweep_reloaded)
            print(*versions())
    ''')
    # the fork server of older Pythons, e.g. 3.11, does not import the main script: its workers run the new rule
    assert lines in (["0 1", "1 1"], ["0 1", "0 0"]), errors
    if sys.version_info >= (3, 14):
        assert lines[1] == "1 1", errors
