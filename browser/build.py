"""Builds the browser version of biolgca Studio from a checkout: ``python browser/build.py OUT``.

Makes ``OUT/site``, a folder that any web server can serve, and with ``--artifact`` also ``OUT/artifact``, the same
for a place that serves no ``.zip``, ``.whl`` or ``.py`` files, such as an artifact of claude.ai. ``--install``
fetches what is missing: Pyodide, emsdk (1.7 GB) and the Rust target. They go to ``--tools``, outside the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

PYODIDE = "314.0.8"
PACKAGES = ["numpy", "scipy", "tqdm", "threadpoolctl"]  # biolgca loads them; what they need comes with them
HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parent
TARGET = "wasm32-unknown-emscripten"


def run(*command, cwd=REPOSITORY, env=None, quiet=False):
    """Run a command; returns what it prints if ``quiet``, and ends the build if it fails."""
    result = subprocess.run([str(part) for part in command], cwd=cwd, env={**os.environ, **(env or {})}, text=True,
                            stdout=subprocess.PIPE if quiet else None, check=False)
    if result.returncode:
        sys.exit(f"build.py: this failed: {' '.join(map(str, command))}")
    return (result.stdout or "").strip()


# ------------------------------------------------------------------ what the build needs

class Tools:
    """Pyodide, and the compilers that make the core for it."""

    def __init__(self, folder: Path):
        self.folder, self.emsdk = folder, folder / "emsdk"
        self.pyodide = folder / f"pyodide-{PYODIDE}" / "pyodide"

    def lock(self) -> dict:
        return json.loads((self.pyodide / "pyodide-lock.json").read_text(encoding="utf-8"))

    def emscripten(self) -> str:
        """The version of emsdk that this Pyodide was made with; the core must have the same."""
        return self.lock()["info"]["platform"].removeprefix("emscripten_").replace("_", ".")

    def python(self) -> str:
        return ".".join(self.lock()["info"]["python"].split(".")[:2])

    def missing(self):
        """``(what, how to get it by hand, a function that gets it or None)`` of what is not there."""
        for name, address in (("uv", "https://docs.astral.sh/uv"), ("cargo", "https://rustup.rs"), ("rustup", "https://rustup.rs"),
                              ("git", "https://git-scm.com")):
            if shutil.which(name) is None:
                yield name, f"see {address}", None
        if not (self.pyodide / "pyodide.asm.wasm").is_file():
            yield f"Pyodide {PYODIDE}", f"unpack {self.address()} in {self.pyodide.parent}", self.get_pyodide
            return  # it says which of the others are needed
        version = self.emsdk / "upstream/emscripten/emscripten-version.txt"
        if not version.is_file() or version.read_text().strip().strip('"') != self.emscripten():
            commands = ("git clone https://github.com/emscripten-core/emsdk", "cd emsdk", f"./emsdk install {self.emscripten()}",
                        f"./emsdk activate {self.emscripten()}")
            yield f"emsdk {self.emscripten()}", f"in {self.folder}: {' && '.join(commands)}", self.get_emsdk
        if shutil.which("rustup") and TARGET not in run("rustup", "target", "list", "--installed", cwd=REPOSITORY / "rust", quiet=True):
            yield (f"the Rust target {TARGET}", f"in rust/: rustup target add {TARGET}",
                   lambda: run("rustup", "target", "add", TARGET, cwd=REPOSITORY / "rust"))
        if shutil.which("uv") and subprocess.run(["uv", "python", "find", self.python()], capture_output=True, check=False).returncode:
            yield (f"Python {self.python()}", f"uv python install {self.python()}", lambda: run("uv", "python", "install", self.python()))

    @staticmethod
    def address() -> str:
        return f"https://github.com/pyodide/pyodide/releases/download/{PYODIDE}/pyodide-{PYODIDE}.tar.bz2"

    def get_pyodide(self):
        self.pyodide.parent.mkdir(parents=True, exist_ok=True)
        archive = self.pyodide.parent / "pyodide.tar.bz2"
        with urllib.request.urlopen(self.address()) as answer, open(archive, "wb") as file:
            shutil.copyfileobj(answer, file)
        with tarfile.open(archive) as packed:
            packed.extractall(self.pyodide.parent, filter="data")
        archive.unlink()

    def get_emsdk(self):
        if not self.emsdk.is_dir():
            run("git", "clone", "--depth", "1", "https://github.com/emscripten-core/emsdk", self.emsdk)
        else:
            run("git", "pull", "--ff-only", cwd=self.emsdk)  # an older one does not know the newest versions
        for step in ("install", "activate"):
            run(self.emsdk / "emsdk", step, self.emscripten(), cwd=self.emsdk)


def check(tools: Tools, install: bool, artifact: bool) -> None:
    """End the build with a list of what is missing, or get it."""
    if sys.version_info < (3, 12):
        sys.exit("build.py needs Python 3.12 or newer")
    tried = set()
    while missing := [item for item in tools.missing() if item[0] not in tried]:
        if not install or any(get is None for _, _, get in missing):
            lines = "".join(f"\n- {what}: {how}" for what, how, _ in missing)
            sys.exit(f"build.py: this is missing:{lines}" + ("" if install else "\n--install gets what can be downloaded."))
        what, _, get = missing[0]
        print(f"Getting {what}", flush=True)
        tried.add(what)
        get()
    if artifact and shutil.which("node") is None:
        sys.exit("build.py: --artifact needs node, see https://nodejs.org")


# ------------------------------------------------------------------ the steps of the build

def build_core(tools: Tools, out: Path) -> Path:
    """The wheel of the compiled core for this Pyodide."""
    abi, python = tools.lock()["info"]["abi_version"], run("uv", "python", "find", tools.python(), quiet=True)
    path = [Path(python).parent, tools.emsdk, tools.emsdk / "upstream/emscripten", os.environ["PATH"]]
    run("uvx", "maturin", "build", "--release", "--target", TARGET, "-i", f"python{tools.python()}", "-o", out, cwd=REPOSITORY / "rust", env={
        "PATH": os.pathsep.join(map(str, path)), "EMSDK": str(tools.emsdk), "EM_CONFIG": str(tools.emsdk / ".emscripten"),
        "MATURIN_PYEMSCRIPTEN_PLATFORM_VERSION": abi, "CARGO_TARGET_DIR": str(tools.folder / "target"),
        # Python catches what the core raises, and a side module of Pyodide has no unwinding
        "CARGO_PROFILE_RELEASE_PANIC": "abort", "RUSTFLAGS": "-C link-arg=-sSIDE_MODULE=2 -C target-feature=+simd128"})
    return next(out.glob("biolgca_core-*.whl"))


def build_wheel(out: Path) -> Path:
    # through a source archive: built in place, a wheel also gets the deleted modules that lie in `build/`
    run("uv", "build", "--quiet", "-o", out, REPOSITORY)
    return next(out.glob("biolgca-*.whl"))


def packages(lock) -> dict:
    """The entries of :data:`PACKAGES` and of all that they need."""
    need, todo = {}, list(PACKAGES)
    while todo:
        name = todo.pop()
        if name not in need:
            need[name] = lock["packages"][name]
            todo += need[name]["depends"]
    return need


def build_site(tools: Tools, wheel: Path, core: Path, out: Path, label: str | None = None) -> None:
    """The files of the interface with relative addresses, Python, and what stands in for the server."""
    shutil.copytree(REPOSITORY / "lgca/studio/static", out / "static")
    for path in (out / "static").rglob("*"):
        if path.suffix in (".js", ".css") and "vendor" not in path.parts:
            text = path.read_text(encoding="utf-8")
            path.write_text(text.replace("/static/", "../" if path.suffix == ".css" else "static/"), encoding="utf-8")
    page = (out / "static/index.html").read_text(encoding="utf-8").replace('"/static/', '"./static/')
    (out / "static/index.html").unlink()
    if label:
        text, _, tip = label.partition(": ")
        page = page.replace("</title>", f"</title>\n<script>window.studioLabel = {json.dumps({'text': text, 'tip': tip})};</script>", 1)
    write_page(out, page.replace('<script type="importmap">', '<script>window.studioBrowser = {};</script>\n'
                                 '<script src="./bridge.js"></script>\n<script type="importmap">', 1),
               {"pyodide": "py/", "packages": PACKAGES, "wheels": [f"py/{wheel.name}", f"py/{core.name}"]})
    for name in ("bridge.js", "worker.js", "browser.py"):
        shutil.copy(HERE / name, out / name)
    (out / "py").mkdir()
    for path in (wheel, core):
        shutil.copy(path, out / "py")
    lock = tools.lock()
    lock["packages"] = packages(lock)
    (out / "py/pyodide-lock.json").write_text(json.dumps(lock))
    for entry in lock["packages"].values():
        if hashlib.sha256((tools.pyodide / entry["file_name"]).read_bytes()).hexdigest() != entry["sha256"]:
            sys.exit(f"build.py: {entry['file_name']} of {tools.pyodide} is damaged; delete the folder and use --install")
        shutil.copy(tools.pyodide / entry["file_name"], out / "py")
    for name in ("pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm", "python_stdlib.zip"):
        shutil.copy(tools.pyodide / name, out / "py")


def write_page(out, page, config) -> None:
    page, number = re.subn(r"window\.studioBrowser = .*?;</script>", lambda _: f"window.studioBrowser = {json.dumps(config)};</script>", page)
    if number != 1:
        sys.exit("build.py: index.html of the interface has changed: its import map was not found")
    (out / "index.html").write_text(page, encoding="utf-8")


# what the archives hold besides code that runs
SKIP = re.compile(r"(^|/)(tests?|testing/tests|_pyinstaller|docs?|idlelib|turtledemo|ensurepip|tkinter|pydoc_data|lib2to3)/"
                  r"|\.(pyi|h|pxd|pyx|a|c|f|npz|npy|dat|rst)$")


def build_artifact(site: Path, modules: list[str], out: Path) -> None:
    """Without archives: Python sources as texts in JSON files, and compiled modules, which are WebAssembly, as ``.wasm``.

    ``modules`` are the files that all examples import (``modules.mjs``); of the compiled ones and of SciPy, only
    those are kept.
    """
    used = {re.sub(r".*/site-packages/|/lib/python3\.\d+/lib-dynload/|/home/pyodide/", "", name) for name in modules if name.endswith(".so")}
    parts = {name.split("/site-packages/")[1].split("/")[1] for name in modules if "/site-packages/scipy/" in name}
    shutil.copytree(site, out, ignore=shutil.ignore_patterns("py", "browser.py", "*.cur"))  # mouse pointers: not served
    for file in [path for path in out.rglob("LICENSE*") if not path.suffix]:
        file.rename(file.with_suffix(".txt"))
    (out / "py").mkdir()
    compiled, sources = [], []
    for archive in sorted(path for path in (site / "py").iterdir() if path.suffix in (".zip", ".whl")):
        files = []
        with zipfile.ZipFile(archive) as packed:
            for info in packed.infolist():
                name = info.filename
                if (info.is_dir() or SKIP.search(name) and not name.startswith("lgca/") or name.startswith("lgca/studio/static/")
                        or name.startswith("scipy/") and name.count("/") > 1 and name.split("/")[1] not in parts):
                    continue
                data = packed.read(info)
                if data[:4] == b"\0asm":
                    if name in used or ".libs/" in name or name.startswith("lgca_core/"):
                        plain = re.sub(r"[.]cpython-.*|([.]abi3)?[.]so$", "", name).replace(".libs/", "/").replace("/", ".")
                        (out / f"py/{plain}.wasm").write_bytes(data)
                        compiled.append({"path": name, "file": f"py/{plain}.wasm"})
                    continue
                try:
                    files.append({"path": name, "text": data.decode()})
                except UnicodeDecodeError:
                    pass  # a picture or a table that no example reads
        title = archive.name.split("-")[0].removesuffix(".zip")
        entries = ",\n".join(json.dumps(file, ensure_ascii=False) for file in files)
        (out / f"py/{title}.json").write_text(f"[\n{entries}\n]\n", encoding="utf-8")
        if title != "python_stdlib":
            sources.append(f"py/{title}.json")
    if lost := used - {entry["path"] for entry in compiled}:
        sys.exit(f"build.py: the artifact would miss {', '.join(sorted(lost))}")
    (out / "py/compiled.json").write_text(json.dumps(compiled, indent=1))
    for name in ("pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm"):
        shutil.copy(site / "py" / name, out / "py")
    lock = json.loads((site / "py/pyodide-lock.json").read_text())
    (out / "py/pyodide-lock.json").write_text(json.dumps({**lock, "packages": {}}))
    (out / "py/browser.json").write_text(json.dumps([{"path": "browser.py", "text": (site / "browser.py").read_text(encoding="utf-8")}]))
    write_page(out, (site / "index.html").read_text(encoding="utf-8"), {
        "pyodide": "py/", "sources": [*sources, "py/browser.json"], "stdlib": "py/python_stdlib.json", "compiled": "py/compiled.json"})


def described(folder: Path) -> str:
    files = [path for path in folder.rglob("*") if path.is_file()]
    return f"{folder}: {len(files)} files, {sum(path.stat().st_size for path in files) / 1e6:.0f} MB"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out", type=Path, help="a folder for the result; what an earlier build left there is replaced")
    parser.add_argument("--artifact", action="store_true", help="also make OUT/artifact, without archives")
    parser.add_argument("--install", action="store_true", help="get what is missing: Pyodide, emsdk (1.7 GB), the Rust target")
    parser.add_argument("--label", metavar="'TEXT: TIP'", help="what the page says about its version, beside its name")
    parser.add_argument("--tools", type=Path, default=Path(os.environ.get("BIOLGCA_BROWSER_TOOLS", Path.home() / ".cache/biolgca-browser")),
                        help="the folder of Pyodide and emsdk (default: BIOLGCA_BROWSER_TOOLS or ~/.cache/biolgca-browser)")
    given = parser.parse_args()
    out, tools, started = given.out.resolve(), Tools(given.tools.resolve()), time.time()
    check(tools, given.install, given.artifact)
    for name in ("wheels", "site", "artifact"):
        shutil.rmtree(out / name, ignore_errors=True)
    core, wheel = build_core(tools, out / "wheels"), build_wheel(out / "wheels")
    build_site(tools, wheel, core, out / "site", given.label)
    print(described(out / "site"))
    if given.artifact:
        run("node", HERE / "modules.mjs", tools.pyodide, wheel, core, out / "wheels/modules.json")
        build_artifact(out / "site", json.loads((out / "wheels/modules.json").read_text()), out / "artifact")
        print(described(out / "artifact"))
    print(f"Done in {time.time() - started:.0f} s. To look at it: python -m http.server -d {out / 'site'}")


if __name__ == "__main__":
    main()
