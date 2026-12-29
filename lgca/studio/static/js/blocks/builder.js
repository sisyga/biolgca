// The block builder: the screen in which a student puts an interaction together from blocks. Header, the
// workspace with its toolbox, and below it what the rule says in words, its parameters and its Python.
import { html, signal, useEffect, useRef, useState } from '../lib.js';
import { catalogue, doc, ui, setUi, ruleById } from '../store.js';
import { togglePlay } from '../connection.js';
import { Button, Empty, Help, Menu, TextField } from '../ui.js';
import { Icon } from '../icons.js';
import { loadBlockly } from './load.js';
import { targetOf, readRule } from './rule.js';
import { rule } from './choices.js';
import { Editor, board } from './editor.js';
import { Inspector } from './inspector.js';
import { Explain } from './explain.js';
import { Live } from './live.js';
import { Questions } from './questions.js';
import { templatesFor } from './templates.js';
import { isPython } from '../rules/python.js';
import { PythonBuilder } from './pythoneditor.js';
import { firstSentence } from './workspace.js';

const OPEN = 'studio.builder.open';
/** The editor of the open rule, for the parts of the screen. */
const editor = signal(null);

export function Builder() {
  if (doc.value && isPython(ruleById(ui.value.builder))) return html`<${PythonBuilder} key=${ui.value.builder} id=${ui.value.builder} />`;
  const target = targetOf(ui.value.builder), blocks = catalogue.value?.blocks;
  if (!target || !doc.value) return null;
  if (!blocks?.blocks?.length) return html`<${Empty} icon="blocks" title="No blocks">This version of biolgca has no block language.<//>`;
  if (!readRule(target)) return html`<${Empty} icon="blocks" title="This rule is gone"><${Button} onClick=${close}>Back to the model<//><//>`;
  return html`<${RuleBuilder} key=${target.key} target=${target} blocks=${blocks} />`;
}
const close = () => setUi({ screen: 'model', builder: null });

function RuleBuilder({ target, blocks }) {
  const host = useRef(null), [failed, setFailed] = useState(null), [explaining, setExplaining] = useState(false), [live, setLive] = useState(false);
  const { theme } = ui.value;
  useEffect(() => {
    let made = null, gone = false, observer = null;
    loadBlockly().then((Blockly) => {
      if (gone) return;
      made = new Editor(Blockly, host.current, target, blocks);
      editor.value = made;
      made.board.open();
      observer = new ResizeObserver(() => made.board.resize());
      observer.observe(host.current);
    }).catch((error) => { console.error(error); if (!gone) setFailed(error); });
    return () => { gone = true; observer?.disconnect(); editor.value = null; made?.dispose(); };
  }, []);
  useEffect(() => { editor.value?.board.setTheme(); }, [theme]);
  useEffect(() => {
    // Ctrl+Z belongs to the workspace while the builder is open, wherever the focus is except in a text.
    const onKey = (event) => {
      const key = event.key.toLowerCase();
      // Space plays also after a click on the empty workspace; on a block it belongs to Blockly.
      if (event.code === 'Space' && !event.repeat && event.target.classList?.contains('blocklyWorkspace')) { event.preventDefault(); event.stopImmediatePropagation(); togglePlay(); return; }
      if ((event.ctrlKey || event.metaKey) && !event.altKey && !event.shiftKey && ['c', 'x', 'v'].includes(key) && event.target.closest?.('.blk-host, body') && !event.target.closest('input, textarea, .dialog, .blk-inspector') && !getSelection().toString()) {
        const board = editor.value?.board;
        if (key === 'v' ? board?.paste() : board?.copy(key === 'x')) { event.preventDefault(); event.stopImmediatePropagation(); }
        return;
      }
      if (!(event.ctrlKey || event.metaKey) || event.altKey || !['z', 'y'].includes(key) || event.target.closest?.('input:not([type=range]):not([type=checkbox]), textarea, .dialog')) return;
      event.preventDefault(); event.stopImmediatePropagation();
      editor.value?.board.undo(key === 'y' || event.shiftKey);
    };
    window.addEventListener('keydown', onKey, true);
    return () => window.removeEventListener('keydown', onKey, true);
  }, []);
  useEffect(() => {   // a page that is loaded again comes back to the builder (js/rules/actions.js)
    sessionStorage.setItem(OPEN, JSON.stringify({ builder: ui.value.builder, title: doc.value.model.description.title }));
    return () => sessionStorage.removeItem(OPEN);
  }, []);
  const ready = !!editor.value;
  return html`<div class="blk">
    <${Header} explaining=${explaining} onExplain=${() => setExplaining(!explaining)} live=${live} onLive=${() => setLive(!live)} blocks=${blocks} />
    <div class="blk-space">
      <${Search} />
      <div class="blk-host" ref=${host} aria-label="Workspace of blocks"></div>
      ${!ready && !failed && html`<${Skeleton} />`}
      ${failed && html`<${Empty} icon="triangle-alert" title="The blocks could not be loaded"><p class="hint">${failed.message}</p><${Button} onClick=${() => location.reload()}>Load the page again<//><//>`}
      ${ready && live && !board.value.empty && html`<${Live} editor=${editor.value} onClose=${() => setLive(false)} />`}
      ${ready && html`<${LooseHint} /><${Zoom} />`}
      ${ready && explaining && html`<${Explain} editor=${editor.value} onClose=${() => setExplaining(false)} />`}
    </div>
    <${Inspector} editor=${editor.value} templates=${templatesFor(blocks, rule.value?.kind)} />
    <${Questions} editor=${editor.value} />
  </div>`;
}

// ------------------------------------------------------------------- header

function Header({ explaining, onExplain, live, onLive, blocks }) {
  const own = editor.value, { canUndo, canRedo } = board.value, now = rule.value, templates = templatesFor(blocks, now?.kind);
  return html`<header class="blk-head">
    <${Icon} name=${now?.kind === 'cue' ? 'compass' : 'blocks'} size=${18} />
    <${TextField} class="blk-title" aria-label=${now?.kind === 'cue' ? 'Name of the cue' : 'Name of the rule'} value=${now?.title ?? ''} onChange=${(title) => { if (title.trim()) own?.settings({ title: title.trim() }); }} />
    <${Help} text=${now?.kind === 'cue' ? 'One of the cues that decide where cells go' : 'The running model follows every change'} />
    <span class="grow"></span>
    ${templates.length > 0 && html`<${Menu} align="end" button=${({ open, toggle }) => html`<${Button} kind="ghost" icon="wand-sparkles" disabled=${!own} aria-expanded=${open} onClick=${toggle} tip="Start from an example">Start from…<//>`}
      items=${templates.map((template) => ({ label: template.title, description: firstSentence(template.summary), onClick: () => own.start(template) }))} />`}
    <${Button} kind="ghost" icon="graduation-cap" active=${explaining} disabled=${!own || board.value.empty} onClick=${onExplain} tip="Explain block by block">Explain<//>
    <${Button} kind="ghost" icon="scan-eye" active=${live} disabled=${!own || board.value.empty} onClick=${onLive} tip="Show the value of every block at one node">Values<//>
    <${Button} kind="ghost" icon="undo-2" tip="Undo (Ctrl+Z)" disabled=${!canUndo} onClick=${() => own.board.undo()} />
    <${Button} kind="ghost" icon="redo-2" tip="Redo (Ctrl+Shift+Z)" disabled=${!canRedo} onClick=${() => own.board.undo(true)} />
    <${Button} kind="primary" icon="check" onClick=${close} tip="Back to the model">Done<//>
  </header>`;
}

// ---------------------------------------------------------------- workspace

function Search() {
  const [text, setText] = useState(''), own = editor.value;
  const show = (value) => { setText(value); own?.board.search(value); };
  useEffect(() => {
    if (!own) return undefined;   // choosing a category ends the search
    const listener = (event) => { if (event.type === window.Blockly.Events.TOOLBOX_ITEM_SELECT && event.newItem) setText(''); };
    own.board.workspace.addChangeListener(listener);
    own.board.onAdded = () => setText('');
    return () => { if (!own.disposed) own.board.workspace.removeChangeListener(listener); };
  }, [own]);
  return html`<div class="blk-search"><${Icon} name="search" size=${14} />
    <input type="search" placeholder="Find a block" aria-label="Find a block" value=${text} disabled=${!own} onInput=${(event) => show(event.target.value)}
      onFocus=${() => { if (text) own?.board.search(text); }} onKeyDown=${(event) => {
        if (event.key === 'Escape') { show(''); event.stopPropagation(); }
        else if (event.key === 'Enter' && text && own?.board.takeFirst()) event.preventDefault();
        else if (event.key === 'ArrowDown' && text && own?.board.enterFlyout()) event.preventDefault();
      }} /></div>`;
}

function Skeleton() {
  return html`<div class="blk-skeleton" aria-label="Loading the blocks"><div class="rail">${[72, 58, 80, 64, 70, 52].map((width) => html`<i style=${{ width: `${width}%` }}></i>`)}</div>
    <div class="area"><i style="width:260px"></i><i style="width:380px"></i><i style="width:310px"></i></div></div>`;
}

function LooseHint() {
  const { loose } = board.value;
  return loose ? html`<div class="blk-loose" role="status"><${Icon} name="info" size=${14} />${loose === 1 ? 'The pale block does nothing yet: attach it, or drag it to the left to delete it.' : 'The pale blocks do nothing yet: attach them, or drag them to the left to delete them.'}</div>` : null;
}

function Zoom() {
  const own = editor.value.board;
  return html`<div class="blk-zoom" role="group" aria-label="Zoom"><${Button} kind="ghost" icon="zoom-in" class="pinched" tip="Larger" onClick=${() => own.zoom(1)} /><${Button} kind="ghost" icon="zoom-out" class="pinched" tip="Smaller" onClick=${() => own.zoom(-1)} />
    <${Button} kind="ghost" icon="maximize" tip="Show the whole rule" onClick=${() => own.fit()} /></div>`;
}
