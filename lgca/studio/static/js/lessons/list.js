// The list of lessons (Help > Lessons), and the lines that lead to it from the welcome page and the gallery.
import { html, useEffect, useState } from '../lib.js';
import { Button, Dialog, Note } from '../ui.js';
import { Icon } from '../icons.js';
import { setDialog } from '../app/actions.js';
import { finished, lesson, lessons, loadLessons, place, startedAt, startLesson } from './state.js';

/** The first lesson that is not finished; the first of all when every one is. */
const following = () => lessons.value?.find((item) => !finished.value[item.id]) ?? null;

function Card({ item, number, next }) {
  const open = lesson.value?.id === item.id, at = open ? place.value.index : startedAt(item.id), done = !!finished.value[item.id];
  const go = () => (open ? setDialog(null) : startLesson(item.id, { at }));
  return html`<li class=${`lesson-card ${next ? 'next' : ''} ${done ? 'finished' : ''}`}>
    <span class="lesson-number num">${done ? html`<${Icon} name="check" size=${16} />` : number}</span>
    <div class="lesson-words"><h3>${item.title}</h3><p>${item.summary}</p>
      <ul>${item.learn.map((text) => html`<li>${text}</li>`)}</ul></div>
    <div class="lesson-go"><span class="num">${item.minutes} minutes</span>
      ${at > 0 && html`<span class="lesson-at"><span class="progress"><i style=${{ width: `${(100 * at) / item.steps}%` }}></i></span></span>`}
      <${Button} kind=${next ? 'primary' : undefined} aria-label=${`${done && !at ? 'Repeat' : at ? 'Go on with' : 'Start'} “${item.title}”`} onClick=${go}>${at ? `Go on at step ${at + 1}` : done ? 'Repeat' : 'Start'}<//>
      ${at > 0 && !open && html`<button type="button" class="text-link" onClick=${() => startLesson(item.id)}>From the beginning</button>`}</div></li>`;
}

export function LessonsDialog() {
  const [error, setError] = useState(null);
  const load = () => { setError(null); loadLessons().catch(setError); };
  useEffect(load, []);
  const list = lessons.value || [], count = list.filter((item) => finished.value[item.id]).length, next = following();
  return html`<${Dialog} title="Lessons" width=${820} class="lessons" onClose=${() => setDialog(null)}>
    <p class="lead">Build real models with your own hands. Each lesson shows one step at a time and notices when you have done it.
      ${count > 0 && ` ${count === list.length ? `You have finished all ${count} lessons.` : `${count} of ${list.length} finished.`}`}</p>
    ${error && html`<${Note} level="error">The lessons could not be loaded: ${error.message} <button type="button" class="text-link" onClick=${load}>Try again</button><//>`}
    <ol class="lesson-list">${list.map((item, index) => html`<${Card} key=${item.id} item=${item} number=${index + 1} next=${item === next} />`)}</ol><//>`;
}

/** On the welcome page: the lessons first, for those who are new. */
export function LessonsLine({ onOpen, onStart }) {
  useEffect(() => { loadLessons().catch(() => {}); }, []);
  const next = following(), number = next ? lessons.value.indexOf(next) + 1 : 0;
  return html`<div class="lessons-line"><${Icon} name="graduation-cap" size=${20} />
    <div class="grow"><strong>${number > 1 ? 'Go on with the lessons' : 'New here? Learn by building'}</strong>
      <span>${next ? html`Lesson ${number}: ${next.title}, ${next.minutes} minutes. ${number === 1 ? 'Six lessons lead from the first cell to a rule of your own.' : ''}` : 'Six short lessons lead from the first cell to a rule of your own.'}</span></div>
    <${Button} onClick=${onOpen}>All lessons<//>${next && html`<${Button} kind="primary" onClick=${() => onStart(next.id)}>${number > 1 ? 'Go on' : 'Start lesson 1'}<//>`}</div>`;
}

/** Above the examples. */
export const LessonsHint = () => html`<div class="lessons-hint"><${Icon} name="graduation-cap" size=${16} /><span class="grow">Examples show finished models. The lessons show how to build one.</span>
  <button type="button" class="text-link" onClick=${() => setDialog('lessons')}>See the lessons</button></div>`;
