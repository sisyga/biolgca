"""Command-line interface for portable biolgca model workflows."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import tempfile
import traceback
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from importlib import import_module
from pathlib import Path

import numpy as np

from ._warnings import raised_in_user_code, warn_user
from .examples import describe_example, example_names, save_example_spec
from .model import (
    ARRAY_FILE_SUFFIX,
    BACKENDS,
    _resolve_backend,
    build_model,
    load_model_spec,
    save_model_spec,
)
from .provenance import sha256, vcs_commit
from .simulation import (
    DEFAULT_RECORDING_LIMIT_BYTES,
    RECORDED,
    CSVSnapshotObserver,
    FieldRecorder,
    ScalarTimeSeriesRecorder,
    _file_state,
    _leaves_its_directory,
    check_observers,
    estimate_recording_bytes,
)


def main(argv=None) -> int:
    """Run the ``biolgca`` command and return a process exit code."""

    parser = _build_parser()
    args = parser.parse_args(argv)
    search_path = list(sys.path)  # --plugins adds folders for the command, e.g. for the workers of a sweep
    try:
        return int(args.handler(args))
    except (OSError, ImportError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        if raised_in_user_code(exc):  # a bug in the user's own rule or plugin: show where it is
            traceback.print_exception(exc, file=sys.stderr)
        else:  # lgca's own checks say what is wrong; the notes say which step was rolled back
            notes = "".join(f"\n  {note}" for note in getattr(exc, "__notes__", ()))
            print(f"error: {exc}{notes}", file=sys.stderr)
        return 2
    finally:
        sys.path[:] = search_path


def _build_parser() -> argparse.ArgumentParser:
    from .model import _package_version

    parser = argparse.ArgumentParser(prog="biolgca")
    parser.add_argument("--version", action="version", version=f"biolgca {_package_version()}")
    commands = parser.add_subparsers(dest="command", required=True)

    examples = commands.add_parser("examples", help="list (the default) or export curated models")
    examples.set_defaults(handler=_examples_list)
    example_commands = examples.add_subparsers(dest="examples_command")
    list_command = example_commands.add_parser("list", help="list curated examples")
    list_command.set_defaults(handler=_examples_list)
    export = example_commands.add_parser("export", help="export a curated model")
    export.add_argument("name", help="the name of an example, as `biolgca examples list` shows it")
    export.add_argument("path", type=Path, help="the model file to write (.json, .yaml or .yml)")
    export.add_argument("--overwrite", action="store_true")
    export.set_defaults(handler=_examples_export)

    plugins_help = ("import these trusted modules first, e.g. the module that registers your own rules "
                    "(comma-separated or repeated)")

    validate = commands.add_parser("validate", help="build a model and try its first step, without writing files")
    validate.add_argument("model", type=Path, help="the model file (.json, .yaml or .yml)")
    validate.add_argument("--trusted-paths", action="store_true")
    validate.add_argument("--backend", choices=BACKENDS, default="numpy",
                          help="what runs the first step; with fast or auto, also list which rules the compiled core "
                               "runs, and why it does not run the others")
    validate.add_argument("--plugins", action="append", default=[], metavar="MODULE", help=plugins_help)
    validate.set_defaults(handler=_validate)

    run = commands.add_parser("run", help="run a model into an explicit directory")
    run.add_argument("model", type=Path, help="the model file (.json, .yaml or .yml)")
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--overwrite", action="store_true",
                     help="write into an existing directory: files with the names that the run writes are replaced; "
                          "the other files of an earlier run in it, also those of its observers, are removed if its "
                          "metadata.json lists them and they have not changed since; everything else stays")
    run.add_argument("--trusted-paths", action="store_true")
    run.add_argument("--show-progress", action="store_true")
    run.add_argument("--backend", choices=BACKENDS, default=None,
                     help="what runs the time steps: numpy (the default), fast (the compiled core, package "
                          "biolgca-core; the same seed gives another run of the same model) or auto (fast if it is "
                          "installed); the model.resolved.json of an earlier run runs with the one of that run, "
                          "which metadata.json next to it names, so that the run is repeated")
    run.add_argument("--threads", type=int, default=None, metavar="N",
                     help="processor cores that may share a step of the compiled core; the result does not depend on "
                          "it (default: all, up to 8)")
    run.add_argument("--plugins", action="append", default=[], metavar="MODULE", help=plugins_help)
    run.set_defaults(handler=_run)

    sweep = commands.add_parser("sweep", help="run a model over parameter values and seeds into a table")
    sweep.add_argument("model", type=Path, help="the model file (.json, .yaml or .yml)")
    sweep.add_argument("--output", type=Path, required=True, help="directory for table.csv and sweep.json")
    sweep.add_argument("--vary", action="append", default=[], metavar="PATH=VALUES",
                       help="values of a parameter, e.g. kappa=-4,0,4 or dynamics.operators[0].parameters.r_b=0.1,0.2;"
                            " every combination runs (repeat for several parameters); a value is a number, "
                            "true/false (or True/False) or a word")
    sweep.add_argument("--seeds", default=None, help="seeds, e.g. 0:10 (0 to 9) or 1,2,3; default: the model's")
    sweep.add_argument("--measure", action="append", default=[], metavar="NAME",
                       help="a recording to measure as a time series, e.g. population (repeatable); "
                            "default: the population at the end")
    sweep.add_argument("--long", action="store_true", help="one row per run and recorded step")
    sweep.add_argument("--keep-files", action="store_true",
                       help="keep the files of the model's observers, in a folder per run (e.g. kappa=2_seed=1)")
    sweep.add_argument("--n-jobs", type=int, default=1, help="number of runs at the same time")
    sweep.add_argument("--backend", choices=BACKENDS, default="numpy",
                       help="what runs the time steps: numpy (the default), fast (the compiled core, package "
                            "biolgca-core) or auto (fast if it is installed)")
    sweep.add_argument("--errors", choices=("raise", "record"), default="raise",
                       help="a run that fails stops the sweep (raise), or gets a row with its error (record)")
    sweep.add_argument("--overwrite", action="store_true",
                       help="write into an existing directory: table.csv, sweep.json and the copied inputs are "
                            "replaced, and the inputs that only an earlier sweep read are removed if its sweep.json "
                            "lists them and they have not changed since; other files stay, also the folders of "
                            "--keep-files")
    sweep.add_argument("--trusted-paths", action="store_true")
    sweep.add_argument("--show-progress", action="store_true")
    sweep.add_argument("--plugins", action="append", default=[], metavar="MODULE", help=plugins_help)
    sweep.set_defaults(handler=_sweep)

    studio = commands.add_parser("studio", help="open biolgca Studio, the graphical interface, in the browser")
    studio.add_argument("model", type=Path, nargs="?", default=None,
                        help="the model or project file to open first (default: an example)")
    studio.add_argument("--port", type=int, default=8765, help="default: 8765, or the next free port")
    studio.add_argument("--no-browser", action="store_true", help="only print the address")
    studio.add_argument("--token", default=None, metavar="SECRET",
                        help="the secret in the address, to keep the same address after a restart (or set "
                             "BIOLGCA_STUDIO_TOKEN); default: a new one")
    studio.add_argument("--plugins", action="append", default=[], metavar="MODULE", help=plugins_help)
    studio.set_defaults(handler=_studio)
    return parser


def _import_plugins(args) -> list[str]:
    """Import the modules of ``--plugins``, also from the model file's directory and the working directory.

    The ``biolgca`` script, unlike ``python -m``, does not import from the working directory, so a rules
    module next to the model file would not be found. The two directories come last on ``sys.path``
    (until the command ends, see :func:`main`): they do not hide installed modules of the same name.
    """
    modules = [name.strip() for entry in args.plugins for name in entry.split(",") if name.strip()]
    if not modules:
        return modules
    model_folder = Path.cwd().resolve() if args.model is None else args.model.resolve().parent  # `studio` needs no file
    folders = [str(folder) for folder in dict.fromkeys((model_folder, Path.cwd().resolve()))
               if str(folder) not in sys.path]
    sys.path.extend(folders)
    for module in modules:
        try:
            import_module(module)
        except ModuleNotFoundError as exc:
            if exc.name is None or not (module == exc.name or module.startswith(exc.name + ".")):
                raise  # the module was found; a module that it imports is missing
            looked = ", ".join(dict.fromkeys((str(model_folder), str(Path.cwd().resolve()))))
            raise ModuleNotFoundError(
                f"--plugins {module}: no module named {exc.name!r} in the installed packages, nor in {looked}; "
                "give the module's name as Python imports it (without .py), or add the folder that contains "
                "it to PYTHONPATH", name=exc.name) from exc
    return modules


def _examples_list(args) -> int:
    for name in example_names():
        info = describe_example(name)
        print(f"{name}\t{info.title}")
    return 0


def _examples_export(args) -> int:
    target = args.path
    # the arrays of the example would replace the array file of another model of the same name
    for path in (target, target.with_name(target.stem + ARRAY_FILE_SUFFIX)):
        if path.exists() and not args.overwrite:
            raise ValueError(
                f"Output file already exists: {path}. Use --overwrite to replace it."
            )
    target.parent.mkdir(parents=True, exist_ok=True)
    save_example_spec(args.name, target)
    print(target)
    return 0


def _validate(args) -> int:
    _import_plugins(args)
    model_path = _existing_model_path(args.model)
    spec, _ = _load(model_path)
    # the checks of `biolgca run` before it writes, for a run directory that is not created
    placed = deepcopy(spec)
    output_dir = (Path(tempfile.gettempdir()) / "biolgca-validate").resolve()
    _resolve_output_paths(placed, output_dir, trusted_paths=args.trusted_paths)
    _preflight_output_namespace(placed, output_dir, trusted_paths=args.trusted_paths)
    compiled = build_model(
        spec,
        resource_base=model_path.parent,
        trusted_paths=args.trusted_paths,
        backend=args.backend,
    )
    _check_recorders(compiled)
    if compiled.spec.time.steps > 0:  # some values are checked only when the model steps, e.g. rates
        compiled.step()
    print(f"Valid biolgca model: {model_path}")
    if compiled.backend is not None:
        compiled.backend.prepare(compiled)
        for row in compiled.backend.report():
            print(f"  {row['name']}: " + ("compiled core" if row["compiled"] else f"NumPy ({row['reason']})"))
    return 0


def _run(args) -> int:
    _import_plugins(args)
    model_path = _existing_model_path(args.model)
    output_dir = _output_directory(args)
    backend = _run_backend(args.backend, model_path)

    spec, model_hash = _load(model_path)
    portable_spec = deepcopy(spec)
    _resolve_output_paths(spec, output_dir, trusted_paths=args.trusted_paths)
    results = _preflight_output_namespace(spec, output_dir, trusted_paths=args.trusted_paths)
    # the inputs are copied before the run, which reads the copies: the archive holds what ran (staged until
    # the model is built, so that a model that fails leaves no output directory)
    with tempfile.TemporaryDirectory(prefix="biolgca-") as staging:
        staging = Path(staging)
        copied = _with_copied_resources(portable_spec, model_path, staging, args.trusted_paths)
        resource_base = model_path.parent
        if copied is not portable_spec:
            spec = replace(spec, state=replace(spec.state, initializer=copied.state.initializer))
            resource_base = staging
        compiled = build_model(
            spec,
            resource_base=resource_base,
            trusted_paths=args.trusted_paths,
            backend=backend,
            threads=args.threads,
        )
        _check_recorders(compiled)
        # Record the seed actually used, including one drawn for an unseeded model.
        portable_spec = replace(copied, time=replace(copied.time, seed=compiled.spec.time.seed))
        save_model_spec(portable_spec, staging / "model.resolved.json")
        _check_resources(staging, output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        # the model and its inputs are read: they may be the files of the earlier run
        if _remove_earlier_files(output_dir, "metadata.json", other="sweep.json"):
            (output_dir / "metadata.json").unlink()  # it describes files that are gone
        for path in results:  # those of an earlier run that is not known to have written them
            _without_link(path)
        archived = _move_files(staging, output_dir)
    source = {"path": str(model_path), "sha256": model_hash}
    recordings = output_dir / "measurements.npz"
    before = _file_state(recordings)
    try:
        result = compiled.run(showprogress=args.show_progress)
        measured = _save_measurements(result, recordings)
    except BaseException as exc:  # also Ctrl+C: the next --overwrite finds the files of this run in metadata.json
        metadata = {**deepcopy(compiled.metadata), "failed": repr(exc)}
        written = _observer_files(compiled) + ([recordings] if _file_state(recordings) != before else [])
        try:
            _save_metadata(metadata, output_dir, source, archived, written)
        except OSError as error:  # e.g. a full disk, which may have stopped the run
            exc.add_note(f"metadata.json could not be written ({error})")
        raise
    written = _observer_files(compiled)
    if measured:
        result.metadata["measurements_file"] = recordings.name
        written.append(recordings)
    _save_metadata(result.metadata, output_dir, source, archived, written)
    print(output_dir)
    return 0


def _save_measurements(result, path: Path) -> bool:
    """Write the recordings of a run into an NPZ file; returns False, without a file, if there are none."""
    measurements = {}
    for name, (data_name, steps_name, _, _) in RECORDED.items():  # stored under the model's attribute names
        if name in result.data:
            measurements[data_name] = result.data[name]
            measurements[steps_name] = result.data.steps(name)
    for observer in (result.spec.analysis.observers if result.spec.analysis is not None else ()):
        for name in observer.fields if isinstance(observer, FieldRecorder) else ():
            measurements[f"field_{name}"] = result.data[name]
            measurements[f"field_{name}_steps"] = result.data.steps(name)
    if measurements:
        np.savez_compressed(_without_link(path), **measurements)
    return bool(measurements)


def _save_metadata(metadata, output_dir: Path, source, archived, written) -> None:
    """Write ``metadata.json`` of a run, also of one that failed.

    ``source`` describes the model file, ``archived`` are the files of the archive and ``written`` the results.
    """
    provenance = metadata.setdefault("provenance", {})
    provenance["model_file"] = source
    provenance["vcs"] = vcs_commit()
    # the files of the archive, which `biolgca run` and `validate` compare when the archived model is run again
    provenance["archive"] = _hashes(archived, output_dir)
    metadata["written_files"] = {**provenance["archive"], **_hashes(written, output_dir)}
    path = _without_link(output_dir / "metadata.json")
    path.write_text(json.dumps(_json_safe(metadata), indent=2), encoding="utf-8")


def _observer_files(compiled) -> list[Path]:
    """The files that the observers of a run wrote; an output file that was there before is not one of them."""
    files = []
    for observer in (compiled.spec.analysis.observers if compiled.spec.analysis is not None else ()):
        if isinstance(observer, CSVSnapshotObserver):
            files += observer.paths
        elif isinstance(observer, ScalarTimeSeriesRecorder) and observer._written:
            files.append(observer.output_path)
    return files


def _npz_source(parameters, model_path: Path, trusted_paths: bool) -> Path:
    """The file that a ``from_npz`` initializer with these parameters reads."""
    from .initializers import resolve_resource_path

    if parameters.get("path") is None:
        raise ValueError("from_npz path is required")
    return resolve_resource_path(parameters["path"], resource_base=model_path.parent, trusted_paths=trusted_paths)


def _with_copied_resources(spec, model_path: Path, output_dir: Path, trusted_paths: bool):
    """The model with the file of its ``from_npz`` initializer copied to the output directory.

    The spec saved there (``model.resolved.json``, ``sweep.json``) then refers to the copy.
    """
    initializer = spec.state.initializer
    if initializer is None or initializer["name"] != "from_npz":
        return spec
    parameters = dict(initializer.get("parameters") or {})
    source = _npz_source(parameters, model_path, trusted_paths)
    target = output_dir / "resources" / "initial_state.npz"
    target.parent.mkdir(parents=True, exist_ok=True)
    if source != target.resolve():
        shutil.copyfile(source, target)
    parameters["path"] = "resources/initial_state.npz"
    return replace(spec, state=replace(spec.state, initializer={"name": "from_npz", "parameters": parameters}))


def _with_copied_sweep_resources(spec, grid, model_path, output_dir, trusted_paths):
    """Archive the NPZ files the runs of a sweep read and keep their declarations portable.

    Returns the model and the grid, which refer to the copies, and archived path -> path as given.
    If the grid sets the initializer of every run, no run reads the model's own file: it is copied
    only if it exists (it may be a placeholder, or missing).
    """
    from .study import _canonical_path, vary

    initializers = {"state.initializer", "state.initializer.parameters", "state.initializer.parameters.path"}
    # Read every file before writing a copy: a file may be in resources/ of the output directory itself.
    varied, staged = False, []
    for path, options in grid.items():
        canonical = _canonical_path(spec, path)
        if canonical not in initializers:
            continue
        varied = True
        for index, value in enumerate(options):
            initializer = vary(spec, {path: value}).state.initializer
            if initializer is None or initializer.get("name") != "from_npz":
                continue
            parameters = dict(initializer.get("parameters") or {})
            source = _npz_source(parameters, model_path, trusted_paths)
            staged.append((path, index, canonical, parameters, source.read_bytes()))
    portable_spec, sources = spec, {}
    base = spec.state.initializer
    if base is not None and base["name"] == "from_npz":
        parameters = base.get("parameters") or {}
        given = parameters.get("path")
        if not varied or (given is not None and _npz_source(parameters, model_path, trusted_paths).is_file()):
            portable_spec = _with_copied_resources(spec, model_path, output_dir, trusted_paths)
            sources["resources/initial_state.npz"] = given
    portable_grid = deepcopy(grid)
    for count, (path, index, canonical, parameters, data) in enumerate(staged, start=1):
        target = output_dir / "resources" / f"initial_state_{count}.npz"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        sources[f"resources/{target.name}"] = parameters["path"]
        parameters["path"] = f"resources/{target.name}"
        if canonical == "state.initializer":
            portable_grid[path][index] = {"name": "from_npz", "parameters": parameters}
        elif canonical == "state.initializer.parameters":
            portable_grid[path][index] = parameters
        else:
            portable_grid[path][index] = parameters["path"]
    return portable_spec, portable_grid, sources


def _show_given_values(table, spec, grid, portable_grid) -> None:
    """In the table, the values of the grid as given, not the paths of the copies that the runs read."""
    from .study import resolve_path

    columns = {path: column for column, path in table.attrs["paths"].items()}
    for path, values in grid.items():
        archived = portable_grid[path]
        column = columns.get(resolve_path(spec, path))
        if column is None or archived == values:
            continue
        table[column] = [values[archived.index(value)] if value in archived else value for value in table[column]]


# what `biolgca run` writes into its directory itself, besides the files of the observers
_RUN_FILES = ("model.resolved.json", "model.resolved.arrays.npz", "metadata.json", "measurements.npz",
              "resources/initial_state.npz")


def _hashes(files, output_dir: Path) -> dict[str, str]:
    """Name in the output directory -> hash, of those files that lie in it (not those of --trusted-paths)."""
    hashes = {}
    for path in files:
        if path.is_relative_to(output_dir) and path.is_file():
            with path.open("rb") as handle:
                hashes[path.relative_to(output_dir).as_posix()] = hashlib.file_digest(handle, "sha256").hexdigest()
    return hashes


def _written_files(record: Path) -> dict[str, str]:
    """The files that an earlier run or sweep of this directory wrote, and their hashes, as its ``metadata.json``
    or ``sweep.json`` lists them; none if there is no such file, or if another program wrote it."""
    try:
        files = json.loads(record.read_text(encoding="utf-8"))["written_files"]
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    return files if isinstance(files, dict) else {}


def _remove_earlier_files(output_dir: Path, record: str, *, other: str) -> bool:
    """Remove the files of an earlier run or sweep (``--overwrite``): one that does not write them again would
    leave them next to its own model. Returns whether there was one.

    Only files that ``record`` lists and that did not change since are known to be its files. All others stay,
    also links, files outside the directory, and inputs that the ``other`` command archived here too.
    """
    shared = _written_files(output_dir / other)
    files = _written_files(output_dir / record)
    for name, recorded in files.items():
        path = output_dir / name
        if (path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(output_dir)
                and shared.get(name) != recorded and recorded in _hashes([path], output_dir).values()):
            path.unlink()
    return bool(files)


def _check_resources(staging: Path, output_dir: Path) -> None:
    """Raise if the copies of the inputs would replace files outside the output directory, through a link."""
    folder = output_dir / "resources"
    if (staging / "resources").is_dir() and not folder.resolve().is_relative_to(output_dir):
        raise ValueError(f"{folder} is a link to {folder.resolve()}, where the copies of the inputs would replace "
                         "files; remove the link or choose another --output")


def _move_files(staging: Path, output_dir: Path) -> list[Path]:
    """Copy the staged files into the output directory; returns their paths there."""
    moved = []
    for path in sorted(path for path in staging.rglob("*") if path.is_file()):
        target = output_dir / path.relative_to(staging)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, _without_link(target))
        moved.append(target)
    return moved


def _without_link(path: Path) -> Path:
    """The path of a file to write; a link there, also a hard one, is removed, or the file of the user that it
    leads to were replaced."""
    if path.is_symlink() or (path.is_file() and path.stat().st_nlink > 1):
        path.unlink()
    return path


def _run_backend(given: str | None, model_path: Path) -> str:
    """What runs the time steps: as given, else as in the run that archived this model, so that it is repeated
    (random numbers depend on it; metadata.json names it), else NumPy."""
    metadata = model_path.parent / "metadata.json"
    recorded = {}
    if metadata.is_file():
        try:
            provenance = json.loads(metadata.read_text(encoding="utf-8"))["provenance"]
            if model_path.name in provenance["archive"]:
                recorded = dict(provenance.get("backend") or {})
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass  # not the archive of a run; _load warns of one that cannot be read
    if recorded.get("name") not in BACKENDS:
        return _resolve_backend(given or "numpy")
    if given is None and recorded["name"] in ("fast", "gpu"):
        try:
            _resolve_backend(recorded["name"])
        except ImportError as exc:
            raise ImportError(f"{model_path} is the model of a run with the backend {recorded['name']!r}, and "
                              "only that repeats its random numbers; install it with "
                              f"pip install \"biolgca[{recorded['name']}]\", or run the model with other ones: --backend numpy"
                              ) from exc
    backend = _resolve_backend(given or recorded["name"])
    if backend == recorded["name"] != "numpy":
        import lgca_core

        if recorded.get("lgca_core") != lgca_core.__version__:
            warn_user(f"{model_path} ran with lgca_core {recorded.get('lgca_core')}, and version "
                      f"{lgca_core.__version__} is installed here: the random numbers may differ")
    return backend


def _load(model_path: Path):
    """The model of a file, and the hash of the file as read; warns if it is the archived model of an
    earlier run and its archive changed since (the run's metadata.json records the hashes)."""
    data = model_path.read_bytes()
    found = sha256(data)
    metadata = model_path.parent / "metadata.json"
    if metadata.is_file():
        try:
            archive = json.loads(metadata.read_text(encoding="utf-8")).get("provenance", {}).get("archive", {})
        except (ValueError, AttributeError) as exc:
            if model_path.name == "model.resolved.json":  # the archived model of a run: its check is skipped
                warn_user(f"{metadata} cannot be read ({exc}); the files of {model_path.parent} are not "
                          "checked against the hashes of the run that wrote them")
            archive = {}
        if isinstance(archive, dict) and model_path.name in archive:
            changed = [name for name, recorded in archive.items() if (model_path.parent / name).is_file() and
                       sha256(data if name == model_path.name else (model_path.parent / name).read_bytes())
                       != recorded]
            for name in changed:
                current = found if name == model_path.name else sha256((model_path.parent / name).read_bytes())
                warn_user(f"{name} changed after the run that wrote it (sha256 {current[:16]}..., its "
                          f"metadata.json records {archive[name][:16]}...): the results in {model_path.parent} "
                          f"do not belong to it")
    return load_model_spec(model_path), found


def _existing_model_path(path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Could not find model spec file: {resolved}")
    return resolved


def _output_directory(args) -> Path:
    output_dir = args.output.resolve()
    if output_dir.exists() and not output_dir.is_dir():
        raise ValueError(f"--output must be a directory, but {output_dir} is a file")
    if output_dir.exists() and not args.overwrite:
        raise ValueError(f"Output directory already exists: {output_dir}. Use --overwrite to reuse it.")
    return output_dir


@contextmanager
def _writable_directory(path: Path):
    """Create the directory and check that files can be written into it, before the work whose results go there;
    if the work fails, the directories created here are removed again, unless it left files in them."""
    created = [folder for folder in (path, *path.parents) if not folder.exists()]
    path.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile(dir=path):
        pass
    try:
        yield
    except BaseException:
        for folder in created:  # the innermost first
            try:
                folder.rmdir()
            except OSError:  # it holds files of the runs (--keep-files)
                break
        raise


def _sweep(args) -> int:
    from .model import _package_version, model_spec_to_dict
    from .study import final_population, sweep

    plugins = _import_plugins(args)
    model_path = _existing_model_path(args.model)
    output_dir = _output_directory(args)
    spec, model_hash = _load(model_path)
    grid = {}
    for entry in args.vary:
        path, values = _parse_vary(entry)
        if path in grid:
            raise ValueError(f"--vary repeats {path!r}; give each parameter once")
        grid[path] = values
    seeds = None if args.seeds is None else _parse_seeds(args.seeds)
    measure = {name: name for name in args.measure} or {"population": final_population}
    # the inputs are copied before the first run, and the runs read the copies: a file that changes during
    # the sweep changes no run, and the archive holds what ran (staged until the sweep succeeds)
    with tempfile.TemporaryDirectory(prefix="biolgca-") as staging:
        staging = Path(staging)
        portable_spec, portable_grid, resources = _with_copied_sweep_resources(spec, grid, model_path, staging,
                                                                               args.trusted_paths)
        copied = bool(resources)
        running = deepcopy(portable_spec if copied else spec)
        if args.keep_files:  # the files of every run in a folder of its own in the output directory
            _resolve_output_paths(running, output_dir, trusted_paths=args.trusted_paths)
            _preflight_output_namespace(_longest_run(running, grid), output_dir, trusted_paths=args.trusted_paths,
                                        reserved=())
        _check_resources(staging, output_dir)
        with _writable_directory(output_dir):
            table = sweep(running, grid=(portable_grid if copied else grid) or None, seeds=seeds, measure=measure,
                          n_jobs=args.n_jobs, long=args.long, plugins=plugins, showprogress=args.show_progress,
                          resource_base=staging if copied else model_path.parent, trusted_paths=args.trusted_paths,
                          keep_files=args.keep_files, errors=args.errors, backend=args.backend)
        _remove_earlier_files(output_dir, "sweep.json", other="metadata.json")
        archived = _move_files(staging, output_dir)
    if copied:
        _show_given_values(table, spec, grid, portable_grid)
    table.map(_csv_cell).to_csv(_without_link(output_dir / "table.csv"), index=False)
    provenance = dict(table.attrs.get("provenance", {}))
    provenance["model_file"] = {"path": str(model_path), "sha256": model_hash}
    provenance["vcs"] = vcs_commit()
    description = {
        "model": model_spec_to_dict(portable_spec), "grid": _json_safe(portable_grid), "paths": table.attrs["paths"],
        "seeds": _json_safe(sorted(set(table["seed"].tolist()))), "measure": list(measure), "long": args.long,
        "errors": args.errors,
        "resources": resources, "plugins": plugins, "biolgca_version": _package_version(),
        "provenance": provenance, "written_files": _hashes(archived, output_dir),
    }
    path = _without_link(output_dir / "sweep.json")
    path.write_text(json.dumps(_json_safe(description), indent=2), encoding="utf-8")
    print(output_dir)
    return 0


def _studio(args) -> int:
    from .studio import launch

    model = None if args.model is None else _existing_model_path(args.model)
    if not 0 <= args.port < 65536:
        raise ValueError(f"--port must be between 0 and 65535, got {args.port}")
    plugins = _import_plugins(args)
    # in the foreground, also if something started an event loop: the command ends with Ctrl+C
    launch(model, port=args.port, open_browser=not args.no_browser, token=args.token, plugins=plugins, background=False)
    return 0


def _longest_run(spec, grid):
    """The model with the largest number of steps of the grid: that run writes the most files."""
    from .study import _canonical_path

    for path, values in grid.items():
        if _canonical_path(spec, path) == "time.steps":
            steps = [int(value) for value in values if isinstance(value, (int, float)) and np.isfinite(value)]
            spec = replace(spec, time=replace(spec.time, steps=max(steps, default=0)))
    return spec


def _parse_vary(entry):
    path, separator, values = entry.partition("=")
    if not separator or not path.strip() or not values.strip():
        raise ValueError(f"--vary needs PATH=VALUES, e.g. kappa=-4,0,4; got {entry!r}")
    return path.strip(), [_parse_value(value) for value in values.split(",")]


_PYTHON_WORDS = {"True": True, "False": False, "None": None}


def _parse_value(text):
    """A value of ``--vary``: as JSON or as Python writes it (``True``, ``.5``, ``1.``), else a word."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    if text in _PYTHON_WORDS:  # not left as text: "False" would switch a flag on
        return _PYTHON_WORDS[text]
    if re.fullmatch(r"[+-]?[0-9]+", text):
        return int(text)
    if re.fullmatch(r"[+-]?([0-9]+\.?[0-9]*|\.[0-9]+)([eE][+-]?[0-9]+)?", text):
        return float(text)
    return text  # a word, e.g. a channel set such as velocity


def _parse_seeds(text):
    if ":" in text:
        start, _, stop = text.partition(":")
        return list(range(int(start), int(stop)))
    return [int(seed) for seed in text.split(",")]


def _csv_cell(value):
    if isinstance(value, (np.ndarray, list, tuple, dict)):
        return json.dumps(_json_safe(value))
    return value


def _validate_output_declarations(spec, *, trusted_paths: bool) -> None:
    if spec.analysis is None:
        return
    check_observers(spec.analysis.observers)  # as the run would, but before anything is written
    for observer in spec.analysis.observers:
        if (observer.__class__.__name__ == "NodeRecorder" and spec.state.identity_based
                and not spec.state.volume_exclusion):
            raise ValueError("CLI NodeRecorder cannot persist identity NoVE list states; "
                             "use ChannelDensityRecorder or DensityRecorder instead")
        if isinstance(observer, CSVSnapshotObserver):
            _validate_relative_output(observer.output_dir, trusted_paths=trusted_paths)
            _validate_relative_output(
                observer.filename.format(kind=observer.kind, step=0),
                trusted_paths=trusted_paths,
            )
        elif isinstance(observer, ScalarTimeSeriesRecorder) and observer.output_path is not None:
            _validate_relative_output(observer.output_path, trusted_paths=trusted_paths)


def _check_recorders(compiled) -> None:
    """What the run checks of its recorders when it starts, before anything is written."""
    observers = compiled.spec.analysis.observers if compiled.spec.analysis is not None else ()
    for observer in observers:
        check = getattr(observer, "_check", None)
        if check is not None:
            check(compiled.lgca)
    estimated = estimate_recording_bytes(compiled.lgca, compiled.spec.time.steps, observers)
    if estimated > DEFAULT_RECORDING_LIMIT_BYTES:
        raise ValueError(f"Recording requires about {estimated:,} bytes; the limit is "
                         f"{DEFAULT_RECORDING_LIMIT_BYTES:,}. Record less often (the schedule of the recorder), use "
                         "a smaller dtype for densities, or write snapshots with CSVSnapshotObserver")


def _resolve_output_paths(spec, output_dir: Path, *, trusted_paths: bool) -> None:
    _validate_output_declarations(spec, trusted_paths=trusted_paths)
    if spec.analysis is None:
        return
    for observer in spec.analysis.observers:
        if isinstance(observer, ScalarTimeSeriesRecorder) and observer.output_path is None:
            observer.output_path = Path("time_series.csv")  # the command line keeps what it records
        if isinstance(observer, CSVSnapshotObserver):
            observer.output_dir = _output_path(
                observer.output_dir, output_dir, trusted_paths=trusted_paths
            )
            observer._output_root = None if trusted_paths else output_dir
        elif isinstance(observer, ScalarTimeSeriesRecorder):
            observer.output_path = _output_path(
                observer.output_path, output_dir, trusted_paths=trusted_paths
            )


def _validate_relative_output(path, *, trusted_paths: bool) -> None:
    if not trusted_paths and _leaves_its_directory(path):
        raise ValueError(
            "Generated output paths must be relative and may not contain '..'; "
            "use --trusted-paths only for trusted local models."
        )


def _preflight_output_namespace(spec, output_dir, *, trusted_paths, reserved=_RUN_FILES):
    """Reject file collisions before any archive or observer output is written; returns the observers' files.

    ``reserved`` names the files that the command itself writes next to those of the observers.
    """
    results = []
    targets = {}
    directories = {}

    def reserve(path, owner):
        # Case folding also protects archives intended for case-insensitive OSes.
        resolved = path.resolve()
        key = resolved.as_posix().casefold()
        parents = [parent.as_posix().casefold() for parent in resolved.parents]
        previous_owner = targets.get(key) or directories.get(key)
        previous_owner = previous_owner or next((targets[parent] for parent in parents if parent in targets), None)
        if previous_owner is not None:
            raise ValueError(f"Output collision: {owner} and {previous_owner} at {path}")
        targets[key] = owner
        for parent in parents:
            directories[parent] = owner

    for name in reserved:
        reserve(output_dir / name, "reserved archive " + name)
    if spec.analysis is None:
        return results
    for index, observer in enumerate(spec.analysis.observers):
        owner = f"observer {index} ({type(observer).__name__})"
        if isinstance(observer, CSVSnapshotObserver):
            schedule = observer.schedule
            steps = (range(0, spec.time.steps + 1, schedule.every) if schedule.steps is None
                     else sorted(step for step in schedule.steps if step <= spec.time.steps))
            for step in steps:
                filename = observer.filename.format(kind=observer.kind, step=step)
                _validate_relative_output(filename, trusted_paths=trusted_paths)
                path = (observer.output_dir / filename).resolve()
                if not trusted_paths and not path.is_relative_to(output_dir):
                    raise ValueError("Snapshot output path escapes the run directory")
                reserve(path, f"{owner} step {step}")
                results.append(path)
        elif isinstance(observer, ScalarTimeSeriesRecorder):
            reserve(observer.output_path, owner)
            results.append(observer.output_path)
    return results


def _output_path(path, output_dir: Path, *, trusted_paths: bool) -> Path:
    raw = Path(path)
    _validate_relative_output(raw, trusted_paths=trusted_paths)
    resolved = raw.resolve() if raw.is_absolute() else (output_dir / raw).resolve()
    if not trusted_paths and not resolved.is_relative_to(output_dir):
        raise ValueError(
            "Generated output path escapes the run directory; use --trusted-paths "
            "only for trusted local models."
        )
    return resolved


def _json_safe(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


if __name__ == "__main__":
    raise SystemExit(main())
