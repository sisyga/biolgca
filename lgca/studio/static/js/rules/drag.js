// Reordering by dragging the grip of a card. While a card moves, all cards fold to their first line, so
// that a long stack is easy to cross; the others make room. Escape puts the card back.
import { move } from './actions.js';

const EDGE = 48;

/** Start a drag from `pointerdown` on the grip of the card `id` in `list` (its children carry data-rule). */
export function grab(event, id, list) {
  if (event.button !== 0 || !event.isPrimary) return;
  const grip = event.currentTarget, scroller = list.closest('.scroll') || document.scrollingElement;
  const card = [...list.children].find((item) => item.dataset.rule === id), startY = event.clientY;
  const tip = grip.dataset.tip;
  let items = null, from = 0, to = 0, base = 0, startScroll = scroller.scrollTop, pointer = startY, frame = 0, done = false;
  grip.setPointerCapture(event.pointerId);

  function begin() {
    const before = card.getBoundingClientRect().top;
    list.classList.add('sorting'); card.classList.add('dragged'); grip.dataset.tip = '';  // no tooltip on the way
    items = [...list.children].filter((item) => item.dataset.rule).map((item) => ({ item, top: item.offsetTop, height: item.offsetHeight }));
    from = to = items.findIndex(({ item }) => item === card);
    base = before - card.getBoundingClientRect().top;  // the first line stays under the pointer although the cards folded
    startScroll = scroller.scrollTop;
    frame = requestAnimationFrame(tick);
  }
  function tick() {
    const box = scroller.getBoundingClientRect(), up = box.top + EDGE - pointer, down = pointer - (box.bottom - EDGE);
    if (up > 0) scroller.scrollTop -= Math.min(14, up / 3); else if (down > 0) scroller.scrollTop += Math.min(14, down / 3);
    place();
    frame = requestAnimationFrame(tick);
  }
  function place() {
    const own = items[from], shift = base + pointer - startY + scroller.scrollTop - startScroll, top = own.top + shift, gap = items.length > 1 ? Math.abs(items[1].top - items[0].top) - items[0].height : 8;
    card.style.transform = `translateY(${shift}px)`;
    to = from;
    items.forEach(({ item, top: other, height }, index) => {
      if (index === from) return;
      const middle = other + height / 2;
      const passed = index > from && top + own.height > middle ? -1 : index < from && top < middle ? 1 : 0;
      item.style.transform = passed ? `translateY(${passed * (own.height + gap)}px)` : '';
      to -= passed;
    });
  }
  function finish(cancel) {
    if (done) return;
    done = true;
    cancelAnimationFrame(frame);
    for (const [name, listener] of listeners) grip.removeEventListener(name, listener);
    document.removeEventListener('keydown', onKey, true);
    if (!items) return;
    grip.dataset.tip = tip;
    if (cancel) { to = from; items.forEach(({ item }) => { item.style.transform = ''; }); }
    const target = to === from ? items[from].top : to > from ? items[to].top + items[to].height - items[from].height : items[to].top;
    card.classList.add('settling');
    card.style.transform = `translateY(${target - items[from].top}px)`;
    setTimeout(() => {
      list.classList.add('still');
      items.forEach(({ item }) => { item.style.transform = ''; });
      card.classList.remove('dragged', 'settling'); list.classList.remove('sorting');
      if (to !== from) move(id, to);
      requestAnimationFrame(() => { list.classList.remove('still'); card.scrollIntoView({ block: 'nearest' }); });
    }, 150);
  }
  const onMove = (moved) => { pointer = moved.clientY; if (!items && Math.abs(pointer - startY) > 4) begin(); };
  const onKey = (key) => { if (key.key === 'Escape') { key.preventDefault(); key.stopPropagation(); finish(true); } };
  const listeners = [['pointermove', onMove], ['pointerup', () => finish(false)], ['pointercancel', () => finish(true)], ['lostpointercapture', () => finish(true)]];
  for (const [name, listener] of listeners) grip.addEventListener(name, listener);
  document.addEventListener('keydown', onKey, true);
}
