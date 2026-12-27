//! The cells of identity-based models: a table with one row per cell, and traits by label.
//!
//! In a step, daughters are added to the end of the table; every division makes a *version* of the table, which
//! consists of the rows up to its end. Rows stay where they are until the step is over. Then the cells that are left
//! move, and the table is sorted by node and channel again. Nothing that a step did counts before that.

use crate::math;
use crate::sampling::{log_add, Rng};

/// A slot from which cells leave the lattice.
pub const OUT: u32 = u32::MAX;

/// Terms of the sums over all arrangements of a node's cells up to which they are used; above, a Markov chain.
const MOST_TERMS: usize = 4000;

#[derive(Default, Clone)]
pub struct Population {
    pub nodes: usize,
    pub channels: usize,
    pub node: Vec<u32>,
    pub label: Vec<u32>,
    pub channel: Vec<u8>,     // of the rows of the first version
    pub mother: Vec<u32>,     // the row of the mother, of the rows behind the first version
    pub ends: Vec<usize>,     // of the versions
    orders: Vec<Vec<u32>>,    // rows by node, of the versions for which they were needed
    pub traits: Vec<Vec<f64>>,
    pub changed: Vec<usize>,  // for every trait, the first label whose value is not the one that Python knows
    pub labels: usize,        // labels given so far, dead cells and label 0 included
    pub families: usize,      // the last family
    pub ancestors: Vec<u32>,  // of the families founded since Python asked
    founded: Vec<u32>,        // in this step
    pub destinations: Vec<u32>,
    slots: Vec<u32>,
    counts: Vec<u32>,
    spare: (Vec<u32>, Vec<u32>, Vec<u8>),
}

impl Population {
    pub fn new(nodes: usize, channels: usize) -> Self {
        Population { nodes, channels, ends: vec![0], ..Default::default() }
    }

    /// The table in the order of nodes and channels; cells of one channel stay in the order in which they come.
    /// `count`: how many labels were given so far.
    pub fn set_table(&mut self, slots: &[u32], labels: &[u32], count: usize) {
        self.labels = count;
        self.traits.iter_mut().for_each(|values| values.resize(count, 0.0)); // the new values come next
        self.node.clear();
        self.label.clear();
        self.label.extend_from_slice(labels);
        self.node.resize(labels.len(), 0);
        self.slots.clear();
        self.slots.extend_from_slice(slots);
        self.ends[0] = labels.len();
        self.begin();
        self.sort();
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

    /// Rows of a version ordered by their nodes.
    fn order(&mut self, version: usize) {
        if self.orders.len() < version {
            self.orders.resize(version, vec![]);
        }
        let end = self.ends[version - 1];
        if self.orders[version - 1].len() == end {
            return;
        }
        if version == 1 {
            self.orders[0] = (0..end as u32).collect();
            return;
        }
        self.order(version - 1);
        let (before, after) = self.orders.split_at_mut(version - 1);
        let (old, order, node) = (&before[version - 2], &mut after[0], &self.node);
        order.clear();
        order.reserve(end);
        let mut new = self.ends[version - 2] as u32..end as u32; // sorted, see `divide`
        let mut next = new.next();
        for &row in old {
            while let Some(n) = next.filter(|&n| node[n as usize] < node[row as usize]) {
                order.push(n);
                next = new.next();
            }
            order.push(row);
        }
        order.extend(next);
        order.extend(new);
    }

    /// Calls `f(node, rows)` for every node that has selected cells.
    fn at_nodes(&mut self, version: usize, selected: &[f64], mut f: impl FnMut(usize, &mut Vec<u32>)) {
        self.order(version);
        let (order, node) = (&self.orders[version - 1], &self.node);
        let mut rows: Vec<u32> = Vec::with_capacity(64);
        let mut here = OUT;
        for &row in order {
            if selected[row as usize] == 0.0 {
                continue;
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
        }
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
        if first + self.node.len() >= OUT as usize {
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
    pub fn place(&mut self, version: usize, selected: &[f64], free: &[f64], won: &mut [f64], channel: &mut [f64], rng: &mut Rng) {
        won.fill(0.0);
        channel.fill(0.0);
        self.at_nodes(version, selected, |node, rows| {
            let mut bits = free[node] as u64;
            let (mut options, mut count) = ([0u8; 64], 0);
            while bits != 0 {
                options[count] = bits.trailing_zeros() as u8;
                count += 1;
                bits &= bits - 1;
            }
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
    pub fn arrange(&mut self, version: usize, selected: &[f64], scores: &[&[f64]], sweeps: usize, out: &mut [f64], rng: &mut Rng) {
        out.fill(0.0);
        let mut arrangement = Arrangement::new(scores.len(), sweeps);
        self.at_nodes(version, selected, |_, rows| {
            arrangement.scores.clear();
            for &row in rows.iter() {
                arrangement.scores.extend(scores.iter().map(|own| own[row as usize]));
            }
            arrangement.draw(rows.len(), rng);
            for (&row, &channel) in rows.iter().zip(&arrangement.channels) {
                out[row as usize] = channel as f64;
            }
        });
    }

    /// The end of a step: labels and traits of the daughters, the new traits, and the cells that are left move.
    pub fn finish(&mut self, alive: Option<&[f64]>, channel: Option<&[f64]>, traits: &[(usize, &[f64])], propagate: bool) {
        let (first, end) = (self.ends[0], *self.ends.last().unwrap());
        let labels = self.labels + end - first;
        if end > first {
            for (values, changed) in self.traits.iter_mut().zip(&mut self.changed) {
                values.reserve(end - first);
                for &mother in &self.mother {
                    values.push(values[self.label[mother as usize] as usize]);
                }
                *changed = (*changed).min(self.labels);
            }
        }
        for &(index, new) in traits {
            let (values, changed) = (&mut self.traits[index], &mut self.changed[index]);
            for (&label, &value) in self.label.iter().zip(new) {
                let own = &mut values[label as usize];
                if own.to_bits() != value.to_bits() {
                    *own = value;
                    *changed = (*changed).min(label as usize);
                }
            }
        }
        self.labels = labels;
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
                if a == 0.0 {
                    *slot = OUT;
                }
            }
        }
        self.sort();
    }

    /// The cells at their `slots`, sorted by them.
    fn sort(&mut self) {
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
        let (node, label, channel) = &mut self.spare;
        node.resize(total as usize, 0);
        label.resize(total as usize, 0);
        channel.resize(total as usize, 0);
        for (&slot, &own) in self.slots.iter().zip(&self.label) {
            if slot != OUT {
                let count = &mut self.counts[slot as usize + 1];
                let at = *count as usize;
                *count += 1;
                let here = slot / k as u32;
                (label[at], node[at], channel[at]) = (own, here, (slot - here * k as u32) as u8);
            }
        }
        std::mem::swap(node, &mut self.node);
        std::mem::swap(label, &mut self.label);
        std::mem::swap(channel, &mut self.channel);
        self.ends.clear();
        self.ends.push(total as usize);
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

/// Draws the channels of the labelled cells of a node, all different.
struct Arrangement {
    options: usize,
    sweeps: usize,
    scores: Vec<f64>, // cells times channels
    channels: Vec<usize>,
    weights: Vec<f64>,
    sums: Vec<f64>, // for every set of channels, of all ways to put the first cells on them
    sets: Vec<Vec<u32>>, // by their size
    pairs: Vec<Vec<(usize, usize)>>,
}

impl Arrangement {
    fn new(options: usize, sweeps: usize) -> Self {
        let exact = options <= 12;
        let sets = if exact {
            (0..=options as u32).map(|n| (0..1u32 << options).filter(|s| s.count_ones() == n).collect()).collect()
        } else {
            vec![]
        };
        let pairs = (0..options).map(|r| (0..options).filter_map(|a| {
            let b = (r + options - a) % options;
            (a < b).then_some((a, b))
        }).collect()).collect();
        Arrangement { options, sweeps, scores: vec![], channels: vec![], weights: vec![], sums: vec![], sets, pairs }
    }

    fn draw(&mut self, cells: usize, rng: &mut Rng) {
        let options = self.options;
        self.channels.clear();
        if cells == 1 {
            let top = self.scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let total: f64 = self.scores.iter_mut().map(|s| { *s = math::exp(*s - top); *s }).sum();
            self.channels.push(pick(self.scores.iter().cloned(), rng.uniform() * total));
            return;
        }
        let terms = if self.sets.is_empty() { usize::MAX } else { (1..=cells).map(|n| self.sets[n].len() * n).sum() };
        if terms > MOST_TERMS {
            return self.chain(cells, rng);
        }
        // the best scores of the cells set the scale; far apart, the sums are done with logarithms
        self.weights.clear();
        let mut spread = 0.0;
        for own in self.scores.chunks_exact(options) {
            let top = own.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let low = own.iter().cloned().fold(f64::INFINITY, f64::min);
            spread += top - low;
            self.weights.extend(own.iter().map(|s| s - top));
        }
        let logarithms = spread > 600.0;
        if !logarithms {
            self.weights.iter_mut().for_each(|w| *w = math::exp(*w));
        }
        self.sums.resize(1 << options, 0.0);
        self.sums[0] = if logarithms { 0.0 } else { 1.0 };
        for n in 1..=cells {
            let own = &self.weights[(n - 1) * options..n * options];
            for &set in &self.sets[n] {
                let (mut left, mut sum) = (set, if logarithms { f64::NEG_INFINITY } else { 0.0 });
                while left != 0 {
                    let k = left.trailing_zeros();
                    left &= left - 1;
                    let rest = self.sums[(set ^ 1 << k) as usize];
                    if logarithms {
                        sum = log_add(sum, rest + own[k as usize]);
                    } else {
                        sum += rest * own[k as usize];
                    }
                }
                self.sums[set as usize] = sum;
            }
        }
        // the channels that are taken in the end, and then the cells from the last one on
        let all = &self.sets[cells];
        let sums = &self.sums;
        let choose = |terms: &mut dyn Iterator<Item = f64>, values: &mut Vec<f64>, rng: &mut Rng| {
            values.clear();
            values.extend(terms);
            if logarithms {
                let top = values.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                values.iter_mut().for_each(|v| *v = math::exp(*v - top));
            }
            let total: f64 = values.iter().sum();
            pick(values.iter().cloned(), rng.uniform() * total)
        };
        let mut values = vec![];
        let mut set = all[choose(&mut all.iter().map(|&s| sums[s as usize]), &mut values, rng)];
        self.channels.resize(cells, 0);
        for n in (1..=cells).rev() {
            let own = &self.weights[(n - 1) * options..n * options];
            let members = |k: &u32| set >> k & 1 == 1;
            let k = choose(&mut (0..options as u32).filter(members).map(|k| {
                let rest = sums[(set ^ 1 << k) as usize];
                if logarithms { rest + own[k as usize] } else { rest * own[k as usize] }
            }), &mut values, rng);
            let channel = (0..options as u32).filter(members).nth(k).unwrap();
            self.channels[n - 1] = channel as usize;
            set ^= 1 << channel;
        }
    }

    /// As `BoltzmannReorientationOperator._arrange`: pairs of channels swap what they hold, from a random start on.
    fn chain(&mut self, cells: usize, rng: &mut Rng) {
        let options = self.options;
        let mut content: Vec<usize> = (0..options).collect(); // cells, or numbers from `cells` on: empty
        rng.choose(&mut content, options);
        let score = |cell: usize, channel: usize| if cell < cells { self.scores[cell * options + channel] } else { 0.0 };
        let mut rounds: Vec<usize> = (0..options).collect();
        for _ in 0..self.sweeps {
            rng.choose(&mut rounds, options);
            for &round in &rounds {
                for &(a, b) in &self.pairs[round] {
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
        self.channels.resize(cells, 0);
        for (channel, &cell) in content.iter().enumerate() {
            if cell < cells {
                self.channels[cell] = channel;
            }
        }
    }
}

/// The first place at which the running sum of the weights is above `u`; never one with weight 0.
#[inline(always)]
fn pick(weights: impl Iterator<Item = f64>, mut u: f64) -> usize {
    let mut last = 0;
    for (k, weight) in weights.enumerate() {
        if weight > 0.0 {
            last = k;
            if u < weight {
                return k;
            }
            u -= weight;
        }
    }
    last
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
        p.traits = vec![vec![0.0, 0.1, 0.2, 0.3]];
        p.changed = vec![4];
        p.destinations = vec![2, 3, 4, 5, OUT, 1]; // the cell at slot 4 leaves
        p.divide(1, &[0.0, 1.0, 0.0]);
        p.finish(Some(&[1.0, 0.0, 1.0, 1.0]), Some(&[0.0, 1.0, 0.0, 0.0]), &[(0, &[0.1, 0.2, 0.3, 0.5])], true);
        // left: label 1 (slot 0 -> 2) and the daughter, label 4, in channel 0 of node 1 (slot 2 -> 4)
        assert_eq!((p.label.clone(), p.node.clone(), p.channel.clone()), (vec![1, 4], vec![1, 2], vec![0, 0]));
        assert_eq!((p.traits[0].clone(), p.changed[0], p.labels), (vec![0.0, 0.1, 0.2, 0.3, 0.5], 4, 5));
    }

    fn arrangements(scores: &[f64], options: usize, sweeps: usize, exact: bool) {
        let cells = scores.len() / options;
        let (mut a, mut rng) = (Arrangement::new(options, sweeps), Rng::new(1, 2, 3, 4));
        let mut seen = std::collections::HashMap::new();
        let draws = 200_000;
        for _ in 0..draws {
            a.scores = scores.to_vec();
            if exact { a.draw(cells, &mut rng) } else { a.chain(cells, &mut rng) }
            *seen.entry(a.channels.clone()).or_insert(0usize) += 1;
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
        let scores = [0.5, -1.0, 0.3, 1.2, 0.0, 0.7, -0.4, 0.2, 1.0, 0.1, 0.6, -2.0];
        arrangements(&scores, 4, 0, true);
        arrangements(&scores, 4, 60, false);
        arrangements(&[0.0, 900.0, 900.5, -30.0, 899.0, 900.0], 3, 0, true);
        arrangements(&[0.4, 0.0, -0.5], 3, 0, true);
    }
}
