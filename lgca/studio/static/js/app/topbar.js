// The top bar: name of the model, files, undo, state of the server, panels, theme, help.
import { html, useState } from '../lib.js';
import { ui, setUi, doc, dirty, edit, undo, redo, canUndo, canRedo, undoLabel, redoLabel } from '../store.js';
import { Button, Menu } from '../ui.js';
import { StateChip } from './connection_state.js';
import { SaveMenu } from './savemenu.js';
import { chooseFile, setDialog, toggleTheme, isNarrow, showSide } from './actions.js';
import { notesOpen, showNotes } from './notes.js';
import { startTour } from './tour.js';
import { atHome } from '../lessons/state.js';
import { MOD } from './shortcuts.js';

/** The name of the model; click it to change it. */
function ModelName() {
  const title = doc.value.model.description.title, [draft, setDraft] = useState(null);
  const keep = () => {
    const name = (draft ?? '').trim();
    if (draft !== null && name && name !== title) edit('Rename the model', (next) => { next.model.description.title = name; });
    setDraft(null);
  };
  const text = draft ?? title;
  return html`<div class="model-name">
    <span class="sizer" data-text=${text || ' '}><input type="text" value=${text} aria-label="Name of the model" spellcheck=${false} size="1" maxlength="120" data-tip=${draft === null ? 'Rename the model' : undefined}
      onFocus=${(event) => { setDraft(title); event.target.select(); }} onInput=${(event) => setDraft(event.target.value)} onBlur=${keep}
      onKeyDown=${(event) => { if (event.key === 'Enter') event.target.blur(); if (event.key === 'Escape') { event.target.value = title; setDraft(null); event.stopPropagation(); requestAnimationFrame(() => event.target.blur()); } }} /></span>
    ${dirty.value && html`<span class="unsaved" data-tip="Not saved to a file yet. A copy is kept in this browser."><span class="dot"></span><span class="words">Not saved</span></span>`}</div>`;
}

function UndoButtons() {
  return html`<div class="group" role="group" aria-label="Undo">
    <${Button} kind="ghost" icon="undo-2" disabled=${!canUndo.value} onClick=${undo} tip=${canUndo.value ? `Undo: ${undoLabel.value} (${MOD}Z)` : 'Nothing to undo'} />
    <${Button} kind="ghost" icon="redo-2" disabled=${!canRedo.value} onClick=${redo} tip=${canRedo.value ? `Redo: ${redoLabel.value} (${MOD}Shift+Z)` : 'Nothing to redo'} /></div>`;
}

export function TopBar() {
  const { screen, right, theme, drawer } = ui.value, building = screen === 'builder';
  const toggleRight = () => (isNarrow() ? setUi({ drawer: drawer === 'right' ? null : 'right' }) : setUi({ right: !right }));
  return html`<header class="topbar">
    ${!building && html`<${Button} class="only-narrow" kind="ghost" icon="panel-left" tip="Rules and setup" active=${drawer === 'left'} onClick=${() => (drawer === 'left' ? setUi({ drawer: null }) : showSide('left'))} />`}
    <div class="wordmark"><img src="/static/icon.svg" alt="" width="26" height="26" /><span>biolgca <b>Studio</b></span></div>
    <nav class="group files" aria-label="Files">
      <${Button} kind="ghost" icon="plus" class="labelled" tip="Start a new model" onClick=${() => setDialog('new')}>New<//>
      <${Button} kind="ghost" icon="book-open" class="labelled" data-tour="examples" tip="Models to watch, take apart and change" onClick=${() => setDialog('gallery')}>Examples<//>
      <${Button} kind="ghost" icon="folder-open" class="labelled" tip=${`Open a project or model file (${MOD}O). You can also drop a file onto the window.`} onClick=${chooseFile}>Open<//>
      <${SaveMenu} />
    </nav>
    <${UndoButtons} />
    <${ModelName} />
    <div class="group end">
      <${StateChip} />
      ${!building && !atHome.value && html`<${Button} kind="ghost" icon="lightbulb" class="notes-button" active=${notesOpen.value && (right || drawer === 'right')} tip=${notesOpen.value ? 'Hide the notes about this model' : 'What this model shows and what to try'}
        onClick=${() => showNotes(!(notesOpen.value && (isNarrow() ? drawer === 'right' : right)))} />`}
      ${!building && html`<${Button} kind="ghost" icon="chart-line" active=${isNarrow() ? drawer === 'right' : right} tip=${right ? 'Hide the measurements' : 'Show the measurements'} onClick=${toggleRight} data-tour="measurements" />`}
      <${Button} kind="ghost" icon=${theme === 'dark' ? 'sun' : 'moon'} tip=${theme === 'dark' ? 'Light panels' : 'Dark panels'} onClick=${toggleTheme} />
      <${Menu} align="end" button=${({ toggle, open }) => html`<${Button} kind="ghost" icon="circle-help" tip="Help" aria-expanded=${open} onClick=${toggle} />`} items=${[
        { label: 'Lessons', description: 'Build six models step by step', icon: 'book-open', onClick: () => setDialog('lessons') },
        { label: 'Take the tour', description: 'Two minutes, with your own hands', icon: 'graduation-cap', onClick: startTour },
        { label: 'How a time step works', description: 'Cells, channels, rules, movement', icon: 'info', onClick: () => setDialog('concepts') },
        { label: 'Keyboard shortcuts', icon: 'keyboard', hint: '?', onClick: () => setDialog('shortcuts') },
        '-',
        { label: 'Welcome page', icon: 'rocket', onClick: () => setDialog('welcome') },
        { label: 'Documentation of biolgca', icon: 'external-link', description: 'On the web', onClick: () => window.open('https://biolgca.readthedocs.io', '_blank', 'noopener') },
      ]} />
    </div></header>`;
}
