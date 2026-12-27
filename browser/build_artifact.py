"""Turn the browser version into files that a claude.ai artifact serves: python build_artifact.py WEB PYODIDE_DIR MODULES OUT

An artifact serves no .zip, .whl or .py files. So the Python sources go into JSON files as plain text, and the compiled
modules of NumPy and SciPy, which are WebAssembly, into .wasm files. Of the compiled modules only those in MODULES
(a JSON list of paths, recorded while every example ran) are kept.
"""
import json, re, shutil, sys, zipfile
from pathlib import Path
web, dist, modules, out = map(Path, sys.argv[1:5])
used = {re.sub(r".*/site-packages/|/lib/python3\.\d+/lib-dynload/", "", m) for m in json.loads(modules.read_text()) if m.endswith(".so")}
shutil.rmtree(out, ignore_errors=True)
shutil.copytree(web, out, ignore=shutil.ignore_patterns("py", "browser.py"))
(out / "py").mkdir()
SKIP = re.compile(r"(^|/)(tests?|testing/tests|_pyinstaller|docs?|idlelib|turtledemo|ensurepip|tkinter|pydoc_data|lib2to3)/|\.(pyi|h|pxd|pyx|a|c|f|npz|npy|dat|rst)$")
parts = {m.split("site-packages/")[1].split("/")[1] for m in json.loads(modules.read_text()) if "/site-packages/scipy/" in m}
left, compiled, sources = [], [], {}
for archive in sorted((web / "py").iterdir()):
    if archive.suffix not in (".zip", ".whl"):
        continue
    files = []
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            name = info.filename
            if info.is_dir() or SKIP.search(name) and not name.startswith("lgca/"):
                continue
            if name.startswith("scipy/") and name.count("/") > 1 and name.split("/")[1] not in parts:
                continue
            data = z.read(info)
            if data[:4] == b"\0asm":
                if name in used or ".libs/" in name or name.startswith("lgca_core/"):
                    file = f"py/{re.sub(r'[.]cpython-.*|([.]abi3)?[.]so$', '', name).replace('.libs/', '/').replace('/', '.')}.wasm"
                    (out / file).write_bytes(data)
                    compiled.append({"path": name, "file": file})
                continue
            if name.startswith("lgca/studio/static/"):
                continue
            try:
                files.append({"path": name, "text": data.decode()})
            except UnicodeDecodeError:
                left.append(name)
    title = archive.name.split("-")[0].removesuffix(".zip")
    (out / f"py/{title}.json").write_text("[\n" + ",\n".join(json.dumps(f, ensure_ascii=False) for f in files) + "\n]\n", encoding="utf-8")
    if title != "python_stdlib":
        sources[title] = f"py/{title}.json"
missing = used - {c["path"] for c in compiled}
(out / "py/compiled.json").write_text(json.dumps(compiled, indent=1))
for name in ("pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm"):
    shutil.copy(web / "py" / name, out / "py")
lock = json.loads((web / "py/pyodide-lock.json").read_text()); lock["packages"] = {}
(out / "py/pyodide-lock.json").write_text(json.dumps(lock))
(out / "py/browser.json").write_text(json.dumps([{"path": "browser.py", "text": (web / "browser.py").read_text()}]))
config = {"pyodide": "py/", "sources": [*sources.values(), "py/browser.json"], "stdlib": "py/python_stdlib.json", "compiled": "py/compiled.json"}
page = (out / "index.html").read_text()
page = re.sub(r"window\.studioBrowser = .*?;</script>", lambda _: f"window.studioBrowser = {json.dumps(config)};</script>", page)
page = page.replace("<title>biolgca Studio</title>", "<title>biolgca Studio, fast core (prototype)</title>\n<meta name=\"claude:search\" content=\"biolgca Studio, a graphical interface for lattice-gas cellular automata of moving, interacting cells. Build rules from blocks or write them in Python, run the model, change parameters while it runs and save data. The simulation runs in the browser, in a compiled core.\">")
(out / "index.html").write_text(page)
files = [p for p in out.rglob("*") if p.is_file()]
sizes = sorted(((round(p.stat().st_size / 1e6, 2), str(p.relative_to(out))) for p in files), reverse=True)
print(len(files), "files", round(sum(p.stat().st_size for p in files) / 1e6, 1), "MB; largest", sizes[:8])
print("types", sorted({p.suffix for p in files}), "| missing", missing, "| not text", left)
