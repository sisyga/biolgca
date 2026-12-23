"""Regressions found in the review of the December 2026 fixes: worker processes of :func:`lgca.study.sweep`."""

import importlib
import multiprocessing
import os
import subprocess
import sys
import textwrap
import threading
import time
import warnings
from pathlib import Path

import pytest

import lgca
from lgca.model import ModelSpec, SpaceSpec, StateSpec, TimeSpec
from lgca.pipeline import InteractionPipelineSpec, ReorientationSpec, ReorientationTermSpec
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
                    print(table.population.tolist(), sorted(table.attrs["provenance"]["rules"]))
    ''')
    assert len(lines) == 4, errors
    assert lines[0] == lines[1] and lines[2] == lines[3]
    assert "version" not in errors  # the same code, although its module has two names
