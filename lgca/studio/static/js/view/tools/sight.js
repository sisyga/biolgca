// A brush needs a plane to draw on: a 3D lattice is cut open while one is in hand.
import { effect, untracked } from '../../lib.js';
import { info, view, setView } from '../../store.js';
import { painting } from './state.js';

let opened = false;
effect(() => {
  const lattice = info.value, open = painting.value;
  if (lattice) untracked(() => {
    if (open && lattice.dims.length === 3 && !view.value.cut) { opened = true; setView({ cut: { axis: 'y', at: Math.floor(lattice.dims[1] / 2) } }); }
    else if (!open && opened) { opened = false; setView({ cut: null }); }
  });
});
