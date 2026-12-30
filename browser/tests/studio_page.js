// For the public page of biolgca Studio: puts the files of another commit on top and starts it again, to try a branch on the
// graphics card of a computer where nothing is installed. Its compiled core is a stand-in, so that only models on the card run.
// await studioOf(commit, files); then it runs in the frame `studio`.   files: what `git diff --name-only COMMIT_OF_THE_PAGE COMMIT` lists
globalThis.studioOf = async (commit, files) => {
  const base = new URL('.', location.href).href, raw = `https://raw.githubusercontent.com/sisyga/biolgca/${commit}/`, scripts = 'lgca/studio/static/';
  const text = async (url) => { const answer = await fetch(url); if (!answer.ok) throw new Error(`${url} ${answer.status}`); return answer.text(); };
  const blob = (content) => URL.createObjectURL(new Blob([content], { type: 'text/javascript' }));
  const page = await text(base), own = {}, python = {};
  await Promise.all(files.map(async (file) => {
    if (file.startsWith(`${scripts}js/`)) {
      const at = `${base}static/${file.slice(scripts.length)}`;     // a blob has no place that relative addresses start from
      own[at] = blob((await text(raw + file)).replaceAll('/static/', 'static/').replace(/(from\s+|import\(|import\s+)'(\.[^']+)'/g, (_, before, to) => `${before}'${new URL(to, at).href}'`));
    } else if (file.startsWith('lgca/') && /\.(py|wgsl|json)$/.test(file)) python[file] = await text(raw + file);
  }));
  python['browser.py'] = await text(`${raw}browser/browser.py`);
  python['lgca_core.py'] = 'INTERFACE, TOO_MANY, __version__ = 3, 2 ** 31 - 1, "none"\ndef cores(): return 1\n';
  const worker = blob((await text(`${raw}browser/worker.js`)).replace(/for \(const wheel of wheels\).*\n.*browser\.py.*\n/, (lines) => `${lines.split('\n')[0]}
  for (const [path, content] of Object.entries(${JSON.stringify(python)})) { const to = '/home/pyodide/' + path; py.FS.mkdirTree(to.slice(0, to.lastIndexOf('/'))); py.FS.writeFile(to, content); }\n`));
  const bridge = (await text(`${raw}browser/bridge.js`)).replace("new URL('worker.js', base)", JSON.stringify(worker));
  const html = page.replace('<head>', `<head><base href="${base}">`).replace(/<script src="\.\/bridge\.js"><\/script>/, () => `<script>${bridge}</script>`)
    .replace(/"wheels": \[("[^"]*biolgca-[^"]*").*?\]/, '"wheels": [$1]')
    .replace('{"imports": {', () => `{"imports": {${Object.entries(own).map(([from, to]) => `${JSON.stringify(from)}: ${JSON.stringify(to)},`).join('\n')}`);
  // a frame, because this window goes on with the modules that it has loaded
  document.body.replaceChildren(Object.assign(document.createElement('iframe'), { id: 'studio', style: 'position: fixed; inset: 0; width: 100%; height: 100%; border: 0' }));
  const inner = document.getElementById('studio').contentDocument; inner.open(); inner.write(html); inner.close();
  return Object.keys(own).length;
};
