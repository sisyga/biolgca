//! The cells of identity-based models: a table with one row per cell, and their traits.
//!
//! In a step, daughters are added to the end of the table; every division makes a *version* of the table, which
//! consists of the rows up to its end. Rows stay where they are until the step is over. Then the cells that are left
//! move, and the table is sorted by node and channel again. Nothing that a step did counts before that.
//!
//! The traits of the living cells move with the rows, so that a step reads them one after the other however many cells
//! there have been. Python has them by label, with those of all dead cells: they are brought there when it asks.

use crate::machine::LANE;
use crate::math;
use crate::sampling::{log_add, Rng};

/// A slot from which cells leave the lattice.
pub const OUT: u32 = u32::MAX;

/// Channels up to which the cells of a node are arranged with sums over all sets of channels; above, a Markov chain.
const MOST_OPTIONS: usize = 12;

/// Nodes for which such sums are calculated side by side.
const TOGETHER: usize = 8;

#[derive(Default)]
pub struct Trait {
    pub rows: Vec<f64>, // of the first version of the table
    labels: Vec<f64>,   // for every label, for living cells as of the last `sync`
    changed: usize,     // the first label whose value is not the one that Python knows
}

impl Trait {
    /// Brings the values of the living cells, whose labels are `label`, to the values by label.
    fn sync(&mut self, label: &[u32]) {
        for (&label, &value) in label.iter().zip(&self.rows) {
            keep(&mut self.labels, &mut self.changed, label, value);
        }
    }

    fn fetch(&mut self, label: &[u32]) {
        self.rows.clear();
        self.rows.extend(label.iter().map(|&label| self.labels[label as usize]));
    }
}

fn keep(labels: &mut [f64], changed: &mut usize, label: u32, value: f64) {
    let own = &mut labels[label as usize];
    if own.to_bits() != value.to_bits() {
        *own = value;
        *changed = (*changed).min(label as usize);
    }
}

/// What a step may change, to undo it.
#[derive(Default)]
pub struct Saved {
    table: (Vec<u32>, Vec<u32>, Vec<u8>),
    traits: Vec<Vec<f64>>,
    counts: (usize, usize, usize),
}

#[derive(Default)]
pub struct Population {
    pub nodes: usize,
    pub channels: usize,
    pub node: Vec<u32>,
    pub label: Vec<u32>,
    pub channel: Vec<u8>,     // of the rows of the first version
    pub mother: Vec<u32>,     // the row of the mother, of the rows behind the first version
    pub ends: Vec<usize>,     // of the versions
    orders: Vec<Vec<u32>>,    // rows by node, of the versions for which they were needed
    pub traits: Vec<Trait>,
    pub labels: usize,        // labels given so far, dead cells and label 0 included
    pub families: usize,      // the last family
    pub ancestors: Vec<u32>,  // of the families founded since Python asked
    founded: Vec<u32>,        // in this step
    pub destinations: Vec<u32>,
    slots: Vec<u32>,
    counts: Vec<u32>,
    targets: Vec<u32>, // of the rows, when the table is sorted
    spare: (Vec<u32>, Vec<u32>, Vec<u8>, Vec<f64>),
    arrangement: Arrangement,
}

impl Population {
    pub fn new(nodes: usize, channels: usize) -> Self {
        Population { nodes, channels, ends: vec![0], ..Default::default() }
    }

    /// The table in the order of nodes and channels; cells of one channel stay in the order in which they come.
    /// `count`: how many labels were given so far.
    pub fn set_table(&mut self, slots: &[u32], labels: &[u32], count: usize) {
        self.begin();
        for own in &mut self.traits {
            own.sync(&self.label);
            own.labels.resize(count, 0.0); // the new values come next
        }
        self.labels = count;
        self.node.clear();
        self.label.clear();
        self.label.extend_from_slice(labels);
        self.node.resize(labels.len(), 0);
        self.slots.clear();
        self.slots.extend_from_slice(slots);
        self.ends[0] = labels.len();
        self.sort(&[]);
        self.traits.iter_mut().for_each(|own| own.fetch(&self.label));
    }

    pub fn add_trait(&mut self) {
        self.traits.push(Trait { rows: vec![0.0; self.ends[0]], labels: vec![0.0; self.labels], changed: self.labels });
    }

    pub fn set_trait(&mut self, index: usize, values: &[f64]) {
        self.begin();
        let own = &mut self.traits[index];
        own.labels.clear();
        own.labels.extend_from_slice(values);
        own.changed = values.len();
        own.fetch(&self.label);
    }

    /// The first label whose trait has changed since the last call, and the values from it on.
    pub fn new_values(&mut self, index: usize) -> (usize, &[f64]) {
        self.begin();
        let own = &mut self.traits[index];
        own.sync(&self.label);
        let first = std::mem::replace(&mut own.changed, own.labels.len()).min(own.labels.len());
        (first, &own.labels[first..])
    }

    pub fn save(&self, to: &mut Saved) {
        let rows = self.ends[0];
        to.table.0.clear();
        to.table.0.extend_from_slice(&self.node[..rows]);
        to.table.1.clear();
        to.table.1.extend_from_slice(&self.label[..rows]);
        to.table.2.clone_from(&self.channel);
        to.traits.resize(self.traits.len(), vec![]);
        to.traits.iter_mut().zip(&self.traits).for_each(|(to, own)| to.clone_from(&own.rows));
        to.counts = (self.labels, self.families, self.ancestors.len());
    }

    pub fn restore(&mut self, from: &Saved) {
        (self.node, self.label, self.channel) = from.table.clone();
        self.ends[0] = self.node.len();
        self.begin();
        (self.labels, self.families) = (from.counts.0, from.counts.1);
        self.ancestors.truncate(from.counts.2);
        for (own, rows) in self.traits.iter_mut().zip(&from.traits) {
            own.rows.clone_from(rows);
            own.labels.truncate(self.labels);
        }
    }

    /// Forget what an unfinished step did.
    pub fn begin(&mut self) {
        self.ends.truncate(1);
        self.node.truncate(self.ends[0]);
        self.label.truncate(self.ends[0]);
        self.mother.clear();
        self.founded.clear();
        self.orders.iter_mut().for_each(Vec::clear);
    }

    pub fn len(&self, version: usize) -> usize {
        self.ends[version - 1]
    }

    /// The row of the mother in the version before, or the row itself.
    #[inline(always)]
    pub fn origin(&self, row: usize, version: usize) -> usize {
        if version > 1 && row >= self.ends[version - 2] { self.mother[row - self.ends[0]] as usize } else { row }
    }

    pub fn is_new(&self, row: usize, version: usize) -> bool {
        version > 1 && row >= self.ends[version - 2]
    }

    /// Rows of a version ordered by their nodes, for versions behind the first, whose rows are in this order.
    fn order(&mut self, version: usize) {
        if self.orders.len() < version {
            self.orders.resize(version, vec![]);
        }
        let end = self.ends[version - 1];
        if version == 1 || self.orders[version - 1].len() == end {
            return;
        }
        self.order(version - 1);
        let (before, after) = self.orders.split_at_mut(version - 1);
        let (order, node) = (&mut after[0], &self.node);
        order.clear();
        order.reserve(end);
        let mut new = self.ends[version - 2] as u32..end as u32; // sorted, see `divide`
        let mut merge = |row: u32| {
            while !new.is_empty() && node[new.start as usize] < node[row as usize] {
                order.extend(new.next());
            }
            order.push(row);
        };
        if version == 2 { (0..self.ends[0] as u32).for_each(merge) } else { before[version - 2].iter().for_each(|&row| merge(row)) }
        order.extend(new);
    }

    /// Calls `f(node, rows)` for every node that has selected cells.
    #[inline(always)]
    fn at_nodes(&mut self, version: usize, selected: &[f64], mut f: impl FnMut(usize, &mut [u32])) {
        self.order(version);
        let node = &self.node[..self.ends[version - 1]];
        let mut rows: Vec<u32> = Vec::with_capacity(64);
        let mut here = OUT;
        let each = |row: u32| {
            if selected[row as usize] == 0.0 {
                return;
            }
            let own = node[row as usize];
            if own != here {
                if !rows.is_empty() {
                    f(here as usize, &mut rows);
                    rows.clear();
                }
                here = own;
            }
            rows.push(row);
        };
        if version == 1 { (0..node.len() as u32).for_each(each) } else { self.orders[version - 1].iter().copied().for_each(each) }
        if !rows.is_empty() {
            f(here as usize, &mut rows);
        }
    }

    /// The selected cells divide: another version of the table. False if there are not enough labels.
    pub fn divide(&mut self, version: usize, selected: &[f64]) -> bool {
        let end = self.ends[version - 1];
        debug_assert_eq!(self.ends.len(), version);
        if version == 1 {
            for row in 0..end {
                if selected[row] != 0.0 {
                    self.node.push(self.node[row]);
                    self.mother.push(row as u32);
                }
            }
        } else {
            self.order(version); // so that the new rows are sorted by node, too
            for &row in &self.orders[version - 1] {
                if selected[row as usize] != 0.0 {
                    self.node.push(self.node[row as usize]);
                    self.mother.push(row);
                }
            }
        }
        let first = self.labels - self.ends[0];
        if self.node.len() >= OUT as usize - first {
            return false;
        }
        self.label.extend((self.label.len()..self.node.len()).map(|row| (first + row) as u32));
        self.ends.push(self.node.len());
        true
    }

    /// The selected cells found families of their own.
    pub fn found(&mut self, selected: &[f64], family: &[f64], out: &mut [f64]) {
        for ((o, &s), &f) in out.iter_mut().zip(selected).zip(family) {
            *o = if s != 0.0 {
                self.founded.push(f as u32);
                (self.families + self.founded.len()) as f64
            } else {
                f
            };
        }
    }

    pub fn tally(&self, version: usize, values: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        for (&node, &v) in self.node[..self.ends[version - 1]].iter().zip(values) {
            out[node as usize] += v;
        }
    }

    pub fn count(&self, version: usize, alive: &[f64], channel: &[f64], out: &mut [Vec<f64>]) {
        out.iter_mut().for_each(|o| o.fill(0.0));
        for ((&node, &a), &c) in self.node[..self.ends[version - 1]].iter().zip(alive).zip(channel) {
            if let Some(own) = out[c as usize].get_mut(node as usize) {
                *own += a;
            }
        }
    }

    /// At most `number` of the selected cells of every node.
    #[inline(always)]
    pub fn choose(&mut self, version: usize, selected: &[f64], number: &[f64], out: &mut [f64], rng: &mut Rng) {
        out.fill(0.0);
        self.at_nodes(version, selected, |node, rows| {
            let most = number[node].max(0.0) as usize;
            for &row in some_of(rows, most, rng) {
                out[row as usize] = 1.0;
            }
        });
    }

    /// Random free channels for the selected cells, one for each as long as there are any; `free` has a bit for each.
    #[inline(always)]
    pub fn place(&mut self, version: usize, selected: &[f64], free: &[f64], won: &mut [f64], channel: &mut [f64], rng: &mut Rng) {
        won.fill(0.0);
        channel.fill(0.0);
        let (mut options, mut count, mut known) = ([0u8; 64], 0, 0);
        self.at_nodes(version, selected, |node, rows| {
            let mut bits = free[node] as u64;
            if bits != known {
                (count, known) = (0, bits);
                while bits != 0 {
                    options[count] = bits.trailing_zeros() as u8;
                    count += 1;
                    bits &= bits - 1;
                }
            } // else they are still there, in another order, which does not matter
            for (k, &row) in some_of(rows, count, rng).iter().enumerate() {
                let other = k + rng.below(count - k);
                options.swap(k, other);
                won[row as usize] = 1.0;
                channel[row as usize] = options[k] as f64;
            }
        });
    }

    /// The selected cells of every node on different channels, `P ~ exp(sum of the scores)`; `scores[k]` holds those
    /// of the k-th channel for all cells.
    #[inline(always)]
    pub fn arrange(&mut self, version: usize, selected: &[f64], scores: &[&[f64]], sweeps: usize, out: &mut [f64], rng: &mut Rng) {
        out.fill(0.0);
        let mut arrangement = std::mem::take(&mut self.arrangement);
        arrangement.weigh(scores);
        self.at_nodes(version, selected, |_, rows| arrangement.draw(rows, scores, sweeps, out, rng));
        arrangement.finish(scores, out, rng);
        self.arrangement = arrangement;
    }

    /// The end of a step: labels and traits of the daughters, the new traits, and the cells that are left move.
    pub fn finish(&mut self, alive: Option<&[f64]>, channel: Option<&[f64]>, traits: &[(usize, &[f64])], propagate: bool) {
        let new = self.node.len() - self.ends[0];
        for (index, own) in self.traits.iter_mut().enumerate().filter(|_| new > 0) {
            if traits.iter().all(|&(other, _)| other != index) {
                for &mother in &self.mother {
                    own.rows.push(own.rows[mother as usize]);
                }
            }
            own.labels.resize(self.labels + new, 0.0);
            own.changed = own.changed.min(self.labels);
        }
        self.labels += new;
        self.families += self.founded.len();
        self.ancestors.append(&mut self.founded);
        let k = self.channels as u32;
        self.slots.clear();
        match channel {
            Some(channel) => self.slots.extend(self.node.iter().zip(channel).map(|(&n, &c)| n * k + c as u32)),
            None => self.slots.extend(self.node.iter().zip(&self.channel).map(|(&n, &c)| n * k + c as u32)),
        }
        if propagate {
            for slot in &mut self.slots {
                *slot = self.destinations[*slot as usize];
            }
        }
        if let Some(alive) = alive {
            for (slot, &a) in self.slots.iter_mut().zip(alive) {
                *slot |= if a == 0.0 { OUT } else { 0 };
            }
        }
        self.sort(traits);
    }

    /// The cells at their `slots`, sorted by them, with their traits; `traits` holds those that are not in `rows`.
    fn sort(&mut self, traits: &[(usize, &[f64])]) {
        let k = self.channels;
        self.counts.clear();
        self.counts.resize(self.nodes * k + 1, 0);
        for &slot in &self.slots {
            if slot != OUT {
                self.counts[slot as usize + 1] += 1;
            }
        }
        let mut total = 0;
        for count in &mut self.counts[1..] {
            let own = *count;
            *count = total; // counts[slot + 1]: where the cells of the slot begin
            total += own;
        }
        let (node, label, channel, values) = &mut self.spare;
        node.resize(total as usize, 0);
        label.resize(total as usize, 0);
        channel.resize(total as usize, 0);
        self.targets.resize(self.slots.len(), 0);
        for ((&slot, &own), target) in self.slots.iter().zip(&self.label).zip(&mut self.targets) {
            *target = total; // cells that are gone, behind the others
            if slot != OUT {
                let count = &mut self.counts[slot as usize + 1];
                let (at, here) = (*count as usize, slot / k as u32);
                (label[at], node[at], channel[at]) = (own, here, (slot - here * k as u32) as u8);
                *target = *count;
                *count += 1;
            }
        }
        for (index, own) in self.traits.iter_mut().enumerate() {
            let rows = traits.iter().find(|&&(other, _)| other == index).map_or(&own.rows[..], |&(_, rows)| rows);
            values.resize(total as usize + 1, 0.0);
            for (&target, &value) in self.targets.iter().zip(rows) {
                values[target as usize] = value;
            }
            values.truncate(total as usize);
            let gone = if (total as usize) < rows.len() { &self.targets[..] } else { &[] };
            for ((&target, &label), &value) in gone.iter().zip(&self.label).zip(rows) {
                if target == total {
                    keep(&mut own.labels, &mut own.changed, label, value);
                }
            }
            std::mem::swap(values, &mut own.rows);
        }
        std::mem::swap(node, &mut self.node);
        std::mem::swap(label, &mut self.label);
        std::mem::swap(channel, &mut self.channel);
        self.ends.truncate(1);
        self.ends[0] = total as usize;
        self.begin();
    }

    /// Cells per channel, and the number of nodes with at least one cell.
    pub fn measure(&self) -> (Vec<f64>, usize) {
        let mut totals = vec![0.0; self.channels];
        for &channel in &self.channel {
            totals[channel as usize] += 1.0;
        }
        let nodes = &self.node[..self.ends[0]];
        (totals, nodes.chunk_by(|a, b| a == b).count())
    }
}

/// At most `n` of the rows, chosen at random.
#[inline(always)]
fn some_of<'a>(rows: &'a mut [u32], n: usize, rng: &mut Rng) -> &'a [u32] {
    let len = rows.len();
    if n >= len {
        return rows;
    }
    for k in 0..n {
        let other = k + rng.below(len - k);
        rows.swap(k, other);
    }
    &rows[..n]
}

/// Draws the channels of the selected cells of a node, all different.
#[derive(Default)]
struct Arrangement {
    weights: Vec<f64>,   // cells times channels: `exp(score)`, relative to the best score of the cell
    bounds: Vec<f64>,    // their running sums over the channels
    left: Vec<Vec<u32>>, // rows of the nodes for `finish`, by the number of cells there
}

impl Arrangement {
    #[inline(always)]
    fn weigh(&mut self, scores: &[&[f64]]) {
        let options = scores.len();
        self.left.resize(options + 1, vec![]);
        self.weights.resize(scores[0].len() * options, 0.0);
        self.bounds.resize(self.weights.len(), 0.0);
        let blocks = self.weights.chunks_mut(LANE * options).zip(self.bounds.chunks_mut(LANE * options));
        for (block, (weights, bounds)) in blocks.enumerate() {
            let cells = bounds.len() / options;
            let own = |k: usize| &scores[k][block * LANE..][..cells];
            let (mut top, mut sums, mut now) = ([f64::NEG_INFINITY; LANE], [0.0; LANE], [0.0; LANE]);
            (0..options).for_each(|k| highest(&mut top, own(k)));
            for k in 0..options {
                for (((now, sum), &top), &score) in now.iter_mut().zip(&mut sums).zip(&top).zip(own(k)) {
                    *now = math::exp(score - top);
                    *sum += *now;
                }
                for cell in 0..cells {
                    (weights[cell * options + k], bounds[cell * options + k]) = (now[cell], sums[cell]);
                }
            }
        }
    }

    /// The channels of the cells at one node. Each cell draws one for itself; if they are all different, that is a draw
    /// from the distribution. If they are not after some attempts, the node waits for `finish`, or takes `chain`.
    #[inline(always)]
    fn draw(&mut self, rows: &[u32], scores: &[&[f64]], sweeps: usize, out: &mut [f64], rng: &mut Rng) {
        let options = scores.len();
        for _ in 0..if options > MOST_OPTIONS { 50 } else { 3 } {
            let mut taken = 0u64;
            for &row in rows {
                let bounds = &self.bounds[row as usize * options..][..options];
                let u = rng.uniform() * bounds[options - 1];
                let channel = bounds.iter().map(|&bound| (bound <= u) as usize).sum::<usize>();
                out[row as usize] = channel as f64;
                taken |= 1 << channel;
            }
            if taken.count_ones() as usize == rows.len() {
                return;
            }
        }
        if options > MOST_OPTIONS { chain(rows, scores, sweeps, out, rng) } else { self.left[rows.len()].extend_from_slice(rows) }
    }

    /// The nodes that are left, from the sums over all arrangements.
    #[inline(always)]
    fn finish(&mut self, scores: &[&[f64]], out: &mut [f64], rng: &mut Rng) {
        for cells in 2..self.left.len() {
            self.sum_up::<false>(cells, scores, out, rng);
            self.sum_up::<true>(cells, scores, out, rng);
        }
    }

    /// Nodes with this number of cells, `TOGETHER` at a time. `LOG`: with logarithms, for the nodes where the weights of
    /// all arrangements vanish. (With differences above 1e15, which leave no digits for the logarithm of 2, equally good
    /// arrangements on the same channels count as one.)
    #[inline(always)]
    fn sum_up<const LOG: bool>(&mut self, cells: usize, scores: &[&[f64]], out: &mut [f64], rng: &mut Rng) {
        let rows = std::mem::take(&mut self.left[cells]);
        if rows.is_empty() {
            return;
        }
        let options = scores.len();
        let (zero, one) = if LOG { (f64::NEG_INFINITY, 0.0) } else { (0.0, 1.0) };
        let times = |a: f64, b: f64| if LOG { a + b } else { a * b };
        let mut sets = vec![vec![]; cells + 1]; // of channels, by their size
        (0..1usize << options).filter(|s| s.count_ones() as usize <= cells).for_each(|s| sets[s.count_ones() as usize].push(s));
        let mut weights = vec![[0.0; TOGETHER]; cells * options];
        let mut sums = vec![[one; TOGETHER]; 1 << options]; // for a set, of all ways to put the first cells on it
        let mut values = vec![];
        for rows in rows.chunks(cells * TOGETHER) {
            for (cell, weights) in weights.chunks_exact_mut(options).enumerate() {
                for (node, row) in rows.iter().skip(cell).step_by(cells).map(|&row| row as usize).enumerate() {
                    let top = if LOG { scores.iter().fold(f64::NEG_INFINITY, |top, own| own[row].max(top)) } else { 0.0 };
                    for ((weight, &w), own) in weights.iter_mut().zip(&self.weights[row * options..]).zip(scores) {
                        weight[node] = if LOG { own[row] - top } else { w };
                    }
                }
                for &set in &sets[cell + 1] {
                    let mut sum = [zero; TOGETHER];
                    for k in members(set) {
                        for ((sum, &rest), &own) in sum.iter_mut().zip(&sums[set ^ 1 << k]).zip(&weights[k]) {
                            *sum = if LOG { log_add(*sum, rest + own) } else { *sum + rest * own };
                        }
                    }
                    sums[set] = sum;
                }
            }
            // the channels that are taken in the end, and then the cells from the last one on
            values.clear();
            values.extend(sets[cells].iter().map(|&set| sums[set]));
            let (places, totals) = pick::<LOG>(&mut values, rng);
            let mut taken = places.map(|place| sets[cells][place]);
            for cell in (0..cells).rev() {
                values.clear();
                values.resize(options, [zero; TOGETHER]);
                for (node, &set) in taken.iter().enumerate() {
                    for k in members(set) {
                        values[k][node] = times(sums[set ^ 1 << k][node], weights[cell * options + k][node]);
                    }
                }
                let (places, _) = pick::<LOG>(&mut values, rng);
                for ((set, channel), rows) in taken.iter_mut().zip(places).zip(rows.chunks_exact(cells)) {
                    // without any possible arrangement, still different channels
                    let channel = if *set >> channel & 1 == 1 { channel } else { set.trailing_zeros() as usize };
                    out[rows[cell] as usize] = channel as f64;
                    *set ^= 1 << channel;
                }
            }
            for (rows, _) in rows.chunks_exact(cells).zip(totals).filter(|&(_, total)| !LOG && total < 1e-250) {
                self.left[cells].extend_from_slice(rows);
            }
        }
    }
}

/// As `BoltzmannReorientationOperator._arrange`: pairs of channels swap what they hold, from a random start on.
#[inline(never)]
fn chain(rows: &[u32], scores: &[&[f64]], sweeps: usize, out: &mut [f64], rng: &mut Rng) {
    let (options, cells) = (scores.len(), rows.len());
    let mut content: Vec<usize> = (0..options).collect(); // cells, or numbers from `cells` on: empty
    rng.choose(&mut content, options);
    let score = |cell: usize, channel: usize| if cell < cells { scores[channel][rows[cell] as usize] } else { 0.0 };
    let mut rounds = content.clone();
    for _ in 0..sweeps {
        rng.choose(&mut rounds, options);
        for &round in &rounds {
            for (a, b) in (0..options).map(|a| (a, (round + options - a) % options)).filter(|(a, b)| a < b) {
                let (x, y) = (content[a], content[b]);
                if x >= cells && y >= cells {
                    continue;
                }
                let loss = score(x, a) + score(y, b) - score(x, b) - score(y, a);
                if rng.uniform() * (1.0 + math::exp(loss.min(700.0))) < 1.0 {
                    content.swap(a, b);
                }
            }
        }
    }
    for (channel, &cell) in content.iter().enumerate().filter(|(_, &cell)| cell < cells) {
        out[rows[cell] as usize] = channel as f64;
    }
}

/// The channels in a set.
#[inline(always)]
fn members(mut set: usize) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        let k = set.trailing_zeros() as usize;
        set &= set.wrapping_sub(1);
        (k < usize::BITS as usize).then_some(k)
    })
}

#[inline(always)]
fn highest(top: &mut [f64], values: &[f64]) {
    top.iter_mut().zip(values).for_each(|(top, &v)| *top = if v > *top { v } else { *top });
}

/// For every node one of the options with these weights, or logarithms of weights, and the sum of the weights.
#[inline(always)]
fn pick<const LOG: bool>(weights: &mut [[f64; TOGETHER]], rng: &mut Rng) -> ([usize; TOGETHER], [f64; TOGETHER]) {
    if LOG {
        let mut top = [f64::NEG_INFINITY; TOGETHER];
        weights.iter().for_each(|weight| highest(&mut top, weight));
        weights.iter_mut().for_each(|weight| weight.iter_mut().zip(&top).for_each(|(w, top)| *w = math::exp(*w - top)));
    }
    let (mut totals, mut sums, mut places) = ([0.0; TOGETHER], [0.0; TOGETHER], [0; TOGETHER]);
    weights.iter().for_each(|weight| totals.iter_mut().zip(weight).for_each(|(total, w)| *total += w));
    let bounds = totals.map(|total| rng.uniform() * total); // below the total, unless that is 0
    for weight in weights.iter() {
        for node in 0..TOGETHER {
            sums[node] += weight[node];
            places[node] += (sums[node] <= bounds[node]) as usize;
        }
    }
    (places.map(|place| place.min(weights.len() - 1)), totals)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(nodes: usize, channels: usize, slots: &[u32]) -> Population {
        let mut p = Population::new(nodes, channels);
        let labels: Vec<u32> = (1..=slots.len() as u32).collect();
        p.set_table(slots, &labels, slots.len() + 1);
        p
    }

    #[test]
    fn versions_keep_the_rows_and_sort_the_nodes() {
        let mut p = table(4, 2, &[0, 1, 4, 5, 6]);
        assert_eq!(p.node, [0, 0, 2, 2, 3]);
        p.divide(1, &[1.0, 0.0, 0.0, 1.0, 1.0]);
        assert_eq!((p.len(1), p.len(2)), (5, 8));
        assert_eq!(p.label[5..], [6, 7, 8]);
        p.divide(2, &[0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0]);
        assert_eq!(p.mother, [0, 3, 4, 5, 7]);
        p.order(3);
        let nodes: Vec<u32> = p.orders[2].iter().map(|&row| p.node[row as usize]).collect();
        assert!(nodes.is_sorted() && nodes.len() == 10);
        assert_eq!(p.origin(9, 3), 7);
        assert_eq!(p.origin(5, 3), 5);
        assert_eq!(p.origin(5, 2), 0);
    }

    #[test]
    fn a_step_gives_labels_traits_and_places() {
        let mut p = table(3, 2, &[0, 3, 4]);
        p.add_trait();
        p.set_trait(0, &[0.0, 0.1, 0.2, 0.3]);
        p.destinations = vec![2, 3, 4, 5, OUT, 1]; // the cell at slot 4 leaves
        p.divide(1, &[0.0, 1.0, 0.0]);
        p.finish(Some(&[1.0, 0.0, 1.0, 1.0]), Some(&[0.0, 1.0, 0.0, 0.0]), &[(0, &[0.1, 0.2, 0.3, 0.5])], true);
        // left: label 1 (slot 0 -> 2) and the daughter, label 4, in channel 0 of node 1 (slot 2 -> 4)
        assert_eq!((p.label.clone(), p.node.clone(), p.channel.clone()), (vec![1, 4], vec![1, 2], vec![0, 0]));
        assert_eq!((p.traits[0].rows.clone(), p.labels), (vec![0.1, 0.5], 5));
        assert_eq!(p.new_values(0), (4, &[0.5][..]));
        // another step, which is undone
        let mut saved = Saved::default();
        p.save(&mut saved);
        p.divide(1, &[1.0, 1.0]);
        p.finish(Some(&[0.0, 1.0, 1.0, 1.0]), Some(&[0.0, 0.0, 0.0, 1.0]), &[(0, &[0.9, 0.8, 0.7, 0.6])], false);
        assert_eq!((p.label.clone(), p.traits[0].rows.clone()), (vec![5, 4, 6], vec![0.7, 0.8, 0.6]));
        p.restore(&saved);
        assert_eq!((p.label.clone(), p.labels), (vec![1, 4], 5));
        assert_eq!(p.new_values(0), (1, &[0.1, 0.2, 0.3, 0.5][..]));
    }

    /// Compares the draws for a node with an enumeration.
    fn arrangements(scores: &[f64], options: usize, way: fn(&mut Arrangement, &[&[f64]], &[u32], &mut [f64], &mut Rng)) {
        let cells = scores.len() / options;
        let by_channel: Vec<Vec<f64>> = (0..options).map(|k| (0..cells).map(|a| scores[a * options + k]).collect()).collect();
        let by_channel: Vec<&[f64]> = by_channel.iter().map(|own| &own[..]).collect();
        let (mut a, mut rng) = (Arrangement::default(), Rng::new(1, 2, 3, 4));
        a.weigh(&by_channel);
        let rows: Vec<u32> = (0..cells as u32).collect();
        let mut seen = std::collections::HashMap::new();
        let draws = 200_000;
        for _ in 0..draws {
            let mut out = vec![0.0; cells];
            way(&mut a, &by_channel, &rows, &mut out, &mut rng);
            *seen.entry(out.iter().map(|&k| k as usize).collect::<Vec<_>>()).or_insert(0usize) += 1;
        }
        let mut all = vec![vec![]];
        for _ in 0..cells {
            all = all.into_iter().flat_map(|own: Vec<usize>| (0..options).filter(|k| !own.contains(k)).map(|k| {
                let mut longer = own.clone();
                longer.push(k);
                longer
            }).collect::<Vec<_>>()).collect();
        }
        let score = |own: &Vec<usize>| own.iter().enumerate().map(|(a, &k)| scores[a * options + k]).sum::<f64>();
        let top = all.iter().map(score).fold(f64::MIN, f64::max);
        let total: f64 = all.iter().map(|own| (score(own) - top).exp()).sum();
        for own in &all {
            let p = (score(own) - top).exp() / total;
            let error = (p * (1.0 - p) / draws as f64).sqrt() + 1e-9;
            let found = *seen.get(own).unwrap_or(&0) as f64 / draws as f64;
            assert!((found - p).abs() < 5.0 * error, "{own:?}: {found} instead of {p}");
        }
    }

    #[test]
    fn arrangements_follow_their_weights() {
        let whole = |a: &mut Arrangement, scores: &[&[f64]], rows: &[u32], out: &mut [f64], rng: &mut Rng| {
            a.draw(rows, scores, 0, out, rng);
            a.finish(scores, out, rng);
        };
        let sums = |a: &mut Arrangement, scores: &[&[f64]], rows: &[u32], out: &mut [f64], rng: &mut Rng| {
            a.left[rows.len()].extend_from_slice(rows);
            a.finish(scores, out, rng);
        };
        let mild = [0.5, -1.0, 0.3, 1.2, 0.0, 0.7, -0.4, 0.2, 1.0, 0.1, 0.6, -2.0];
        arrangements(&mild, 4, whole);
        arrangements(&mild, 4, sums);
        arrangements(&mild, 4, |_, scores, rows, out, rng| chain(rows, scores, 60, out, rng));
        let never = f64::NEG_INFINITY;
        for hard in [[0.0, 900.0, 900.5, -30.0, 899.0, 900.0], [never, 0.0, 1.0, 0.5, never, 0.0], [7.0; 6],
                [1e300, 0.0, -1e300, 1e300, -1e300, 0.0], [-1e300, 1e300, 1e300, 0.0, 1.0, 1e300]] {
            arrangements(&hard, 3, whole);
        }
        arrangements(&[0.4, 0.0, -0.5], 3, whole);
    }
}
