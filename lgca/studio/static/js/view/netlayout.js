// Where the nodes and links of the network view lie: plain geometry, without a page. All sizes are in CSS pixels.

export const RADIUS = 34;
const LINE = 23, CHAR = 6.7;

const width = (text) => Math.max(40, text.length * CHAR + 18);
/** Size of the words at a node: its name, and what it does by itself. */
export const words = (node) => ({ w: Math.max(width(node.name), ...node.does.map((item) => width(item.text))), h: 24 + node.does.length * LINE });

/** Usual places, as parts of the lattice view: fields above, cell types below; without fields, or with many types, a ring. */
function usual(nodes) {
  const fields = nodes.filter((node) => node.kind === 'field'), cells = nodes.filter((node) => node.kind === 'cells'), places = {};
  const row = (list, y, dip = 0) => list.forEach((node, i) => { const x = (i + 1) / (list.length + 1), n = list.length; places[node.id] = { x: n === 2 ? 0.22 + 0.56 * i : n > 2 ? 0.16 + (0.68 * i) / (n - 1) : x, y: y + (n > 2 && i % 2 ? dip : 0) }; });
  if (cells.length === 1 && !fields.length) places[cells[0].id] = { x: 0.5, y: 0.45 };
  else if (cells.length === 2 && !fields.length) row(cells, 0.4);
  else if (fields.length && cells.length <= 3) { row(fields, 0.27); row(cells, 0.62, 0.12); }
  else {
    const ring = [...cells, ...fields];
    ring.forEach((node, i) => { const turn = (2 * Math.PI * i) / ring.length - Math.PI / 2; places[node.id] = { x: 0.5 + 0.33 * Math.cos(turn), y: 0.47 + 0.27 * Math.sin(turn) }; });
  }
  return places;
}

/** Node id -> `{x, y, above}`: the middle of its disc; `above`: its words stand over it. */
export function arrange(nodes, frame, placed = {}) {
  const places = usual(nodes), all = {};
  for (const node of nodes) {
    const { x, y } = placed[node.id] ?? places[node.id], size = words(node), alone = nodes.length < 3 && !nodes.some((one) => one.kind !== node.kind);
    const at = { x: x * frame.width, y: y * frame.height, above: !alone && y < 0.4 };
    // the words stay inside, too
    at.x = Math.min(frame.width - size.w / 2 - 6, Math.max(size.w / 2 + 6, at.x));
    if (!placed[node.id]) at.y = at.above ? Math.max(at.y, RADIUS + size.h + 12) : Math.min(at.y, frame.height - RADIUS - size.h - 12);
    all[node.id] = { ...at, size };
  }
  return all;
}

const box = (x, y, w, h) => ({ x, y, w, h });
/** Rectangles that a label should not cover: the disc and the words of every node. */
const obstacles = (places) => Object.values(places).flatMap(({ x, y, above, size }) => [box(x, y, 2 * RADIUS + 8, 2 * RADIUS + 8), box(x, y + (above ? -1 : 1) * (RADIUS + 6 + size.h / 2), size.w, size.h)]);

/** Push `a` out of `b` (or both, if both may move) by the shorter way. */
function part(a, b, both) {
  const dx = a.x - b.x, dy = a.y - b.y, ox = (a.w + b.w) / 2 + 5 - Math.abs(dx), oy = (a.h + b.h) / 2 + 5 - Math.abs(dy);
  if (ox <= 0 || oy <= 0) return false;
  const share = both ? 0.5 : 1;
  if (oy <= ox) { const way = (dy < 0 ? -1 : 1) * oy * share; a.y += way; if (both) b.y -= way; } else { const way = (dx < 0 ? -1 : 1) * ox * share; a.x += way; if (both) b.x -= way; }
  return true;
}

/** The sides of a node, as directions, on which there is room for a loop: away from its words and from other nodes. */
function free(node, places) {
  const crowded = ([ux, uy]) => Math.max(-1, ...Object.values(places).filter((other) => other !== node).map((other) => ((other.x - node.x) * ux + (other.y - node.y) * uy) / (Math.hypot(other.x - node.x, other.y - node.y) || 1)));
  const sides = [[0, node.above ? 1 : -1], [1, 0], [-1, 0]].map((side, i) => ({ side, busy: crowded(side) - (i ? 0 : 0.5) })).sort((a, b) => a.busy - b.busy), open = sides.filter((one) => one.busy < 0.75);
  return (open.length ? open : sides.slice(0, 1)).map((one) => one.side);
}

/** Every link with its label's middle, its curve through it, and its head: `[{link, label, path, head}]`. */
export function links(net, places, frame) {
  const pairs = new Map();
  const turns = net.links.filter((link) => link.into);   // they act on another link: from a node to its label
  for (const link of net.links.filter((one) => !one.into)) { const key = [link.from, link.to].sort().join(' '); pairs.set(key, [...(pairs.get(key) ?? []), link]); }
  const labels = [];
  for (const list of pairs.values()) {
    const [first, second] = [list[0].from, list[0].to].sort().map((id) => places[id]);
    list.forEach((link, i) => {
      const w = width(link.text), h = 22;
      if (link.from === link.to) {   // loops on the free sides of the disc, further ones around the first
        const sides = free(first, places), [ux, uy] = sides[i] ?? sides[0], round = Math.max(0, i - sides.length + 1);
        const far = RADIUS + 46 + (ux ? w / 2 - 14 : 0) + 28 * round;
        labels.push({ link, loop: [ux, uy], ...box(first.x + ux * far, first.y + uy * far, w, h) }); return;
      }
      const dx = second.x - first.x, dy = second.y - first.y, length = Math.hypot(dx, dy) || 1, k = i - (list.length - 1) / 2;
      const upright = Math.abs(dy) > Math.abs(dx), away = (upright ? 70 : 46) * k + (list.length === 1 && !upright ? -26 : 0);
      labels.push({ link, ...box((first.x + second.x) / 2 - (dy / length) * away * Math.sign(upright ? 1 : dx || 1), (first.y + second.y) / 2 + (dx / length) * away * Math.sign(upright ? 1 : dx || 1), w, h) });
    });
  }
  const fixed = obstacles(places), beside = new Map(), all = Object.values(places);
  const middle = { x: all.reduce((sum, one) => sum + one.x, 0) / all.length, y: all.reduce((sum, one) => sum + one.y, 0) / all.length };
  for (const link of turns) {
    const from = places[link.from], on = labels.find((label) => label.link.kind === 'change' && label.link.from === link.to && label.link.to === link.into && label.link.rule === link.rule);
    const end = on ?? places[link.to], key = [link.from, ...[link.to, link.into].sort()].join(' '), k = beside.get(key) ?? 0; beside.set(key, k + 1);
    const dx = end.x - from.x, dy = end.y - from.y, length = Math.hypot(dx, dy) || 1, many = turns.filter((one) => one.from === link.from && [one.to, one.into].sort().join() === [link.to, link.into].sort().join()).length;
    let away = many > 1 ? 52 * (k - (many - 1) / 2) * 2 : link.from === link.into || link.from === link.to ? 36 : 14;
    if (many === 1 && ((from.x + end.x) / 2 - middle.x) * dy - ((from.y + end.y) / 2 - middle.y) * dx < 0) away = -away;   // on the outside
    labels.push({ link, on, ...box(from.x + dx * 0.55 + (dy / length) * away, from.y + dy * 0.55 - (dx / length) * away, width(link.text), 22) });
  }
  for (let round = 0; round < 60; round += 1) {
    let moved = false;
    labels.forEach((a, i) => {
      for (const b of labels.slice(i + 1)) moved = part(a, b, true) || moved;
      for (const b of fixed) moved = part(a, b, false) || moved;
      a.x = Math.min(frame.width - a.w / 2 - 4, Math.max(a.w / 2 + 4, a.x)); a.y = Math.min(frame.height - a.h / 2 - 4, Math.max(a.h / 2 + 4, a.y));
    });
    if (!moved) break;
  }
  return labels.map((label) => ({ link: label.link, label, ...(label.loop ? loop(label, places[label.link.from]) : curve(label, places[label.link.from], label.on ?? places[label.link.to])) }));
}

const f = (value) => value.toFixed(1);
/** The point at distance `far` from `node` towards `x, y`. */
function edge(node, x, y, far) { const length = Math.hypot(x - node.x, y - node.y) || 1; return [node.x + ((x - node.x) / length) * far, node.y + ((y - node.y) / length) * far]; }

/** How far the rim of a label is from its middle, towards `x, y`. */
function rim(label, x, y) { const dx = Math.abs(x - label.x) || 1e-6, dy = Math.abs(y - label.y) || 1e-6, length = Math.hypot(dx, dy); return length * Math.min((label.w / 2) / dx, (label.h / 2 + 1) / dy); }

/** A curve from a disc to a disc, or to the label of another link, through the middle of the label. */
function curve(label, from, to) {
  const cx = 2 * label.x - (from.x + to.x) / 2, cy = 2 * label.y - (from.y + to.y) / 2;
  const near = to.w ? rim(to, cx, cy) + 3 : RADIUS + 5;
  const [x0, y0] = edge(from, cx, cy, RADIUS + 5), [x1, y1] = edge(to, cx, cy, near + 9), [tx, ty] = edge(to, cx, cy, near);
  // the ends are not the middles of the discs any more: the control point moves along, so that the curve still meets the label
  const qx = 2 * label.x - (x0 + x1) / 2, qy = 2 * label.y - (y0 + y1) / 2;
  return { path: `M${f(x0)} ${f(y0)}Q${f(qx)} ${f(qy)} ${f(x1)} ${f(y1)}`, head: headAt(tx, ty, x1 - tx, y1 - ty, label.link.sign < 0) };
}
/** A loop from the disc through the label and back, on the side `label.loop` of the node. */
function loop(label, node) {
  const [ux, uy] = label.loop, vx = Math.abs(uy), vy = Math.abs(ux), at = (along, across) => [node.x + ux * along + vx * across, node.y + uy * along + vy * across];
  const high = Math.abs((label.x - node.x) * ux + (label.y - node.y) * uy), near = RADIUS * 0.75, wide = RADIUS * 0.8, top = (high - 0.25 * near) / 0.75, out = 60 + 0.16 * high;
  const p = (along, across) => at(along, across).map(f).join(' '), end = at(near + 9, wide + 5), tip = at(near + 1, wide - 1);
  return { path: `M${p(near + 2, -wide - 2)}C${p(top, -out)} ${p(top, out)} ${f(end[0])} ${f(end[1])}`, head: headAt(...tip, end[0] - tip[0], end[1] - tip[1], label.link.sign < 0) };
}
/** An arrow head with its tip at x, y that points against (dx, dy); a bar if there is less of it. */
function headAt(x, y, dx, dy, less) {
  const length = Math.hypot(dx, dy) || 1, ux = dx / length, uy = dy / length, at = (along, across) => `${f(x + ux * along - uy * across)} ${f(y + uy * along + ux * across)}`;
  return less ? `M${at(3, -8)}L${at(3, 8)}L${at(6.5, 8)}L${at(6.5, -8)}Z` : `M${at(0, 0)}L${at(11, -5.5)}L${at(9, 0)}L${at(11, 5.5)}Z`;
}
