"""Build the browser version: python build.py REPO PYODIDE_DIR WHEEL CORE_WHEEL OUT (CORE_WHEEL: rust/ built for Pyodide)"""
import json, re, shutil, sys
from pathlib import Path
repo, dist, wheel, core, out = map(Path, sys.argv[1:6])
here = Path(__file__).parent
PACKAGES = ["numpy", "scipy", "tqdm", "threadpoolctl"]
shutil.rmtree(out, ignore_errors=True)
shutil.copytree(repo / "lgca/studio/static", out / "static")
for path in (out / "static").rglob("*"):
    if path.suffix in (".js", ".css") and "vendor" not in path.parts:
        text = path.read_text(encoding="utf-8")
        new = text.replace("/static/", "../" if path.suffix == ".css" else "static/")
        if path.name == "connection.js":  # the one place that saves files; the package would get a small hook here
            old = "export function saveBlob(blob, name) {\n"
            assert old in new
            new = new.replace(old, old + "  if (window.studioSave) return window.studioSave(blob, name);\n")
        if path.name == "store.js":  # small windows: the panel that opened the block editor stayed open over it
            old = "ui.value = { ...ui.value, ...changes };"
            assert old in new
            new = new.replace(old, "ui.value = { ...ui.value, ...changes, ...(changes.screen === 'builder' ? { drawer: null } : {}) };")
        if new != text:
            path.write_text(new, encoding="utf-8")
page = (out / "static/index.html").read_text(encoding="utf-8")
(out / "static/index.html").unlink()
page = page.replace('"/static/', '"./static/').replace('<script type="importmap">', '<link rel="stylesheet" href="./phone.css">\n<script type="importmap">', 1)
(out / "py").mkdir()
config = {"pyodide": "py/", "packages": PACKAGES, "wheels": [f"py/{wheel.name}", f"py/{core.name}"]}
page = page.replace('<script type="importmap">', f"<script>window.studioBrowser = {json.dumps(config)};</script>\n<script src=\"./bridge.js\"></script>\n<script type=\"importmap\">", 1)
(out / "index.html").write_text(page, encoding="utf-8")
for name in ("bridge.js", "worker.js", "browser.py", "phone.css"):
    shutil.copy(here / name, out / name)
shutil.copy(wheel, out / "py")
shutil.copy(core, out / "py")
lock = json.loads((dist / "pyodide-lock.json").read_text())
need, todo = {}, list(PACKAGES)
while todo:
    name = todo.pop()
    if name not in need:
        need[name] = lock["packages"][name]
        todo += need[name]["depends"]
lock["packages"] = need
(out / "py/pyodide-lock.json").write_text(json.dumps(lock))
for name in ["pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm", "python_stdlib.zip", *(p["file_name"] for p in need.values())]:
    shutil.copy(dist / name, out / "py")
files = [p for p in out.rglob("*") if p.is_file()]
print(len(files), "files", round(sum(p.stat().st_size for p in files) / 1e6, 1), "MB")
print({p.name: round(p.stat().st_size / 1e6, 2) for p in (out / "py").iterdir()})
