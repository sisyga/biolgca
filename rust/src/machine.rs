//! Runs recorded programs.
//!
//! A program works on *lanes*: the values of one quantity at `LANE` neighbouring nodes. It consists of stages.
//! A stage goes through the lattice block by block and keeps everything it computes for a block in registers;
//! what an earlier stage has computed for the neighbours it reads from arrays with one value per node ("globals"), and
//! what needs the values of the whole lattice happens between two stages. `lgca/fast/program.py` writes the programs
//! and names the codes used here. In identity-based models, whose cells are in a table (`population.rs`), a stage may
//! also go through the cells.
//!
//! The threads of a `Team` share the blocks of a stage, `CHUNK` nodes at a time. Every block has random numbers of its
//! own, and sums over the lattice are added up by chunks, so that the number of threads does not change the result.
//!
//! Blocks in which all channels are empty, or all full, run a shorter version of the code (`shortcut.rs`).

use crate::math;
use crate::population::Population;
use crate::sampling::{log_add, Rng};
use crate::team::{Parts, Team};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub const LANE: usize = 128;
/// Nodes, or cells, that a thread takes at a time: whole blocks.
pub const CHUNK: usize = 16 * LANE;
/// Cells that a channel may hold, so that sums over a node and its neighbours stay exact and fit.
pub const MOST: f64 = (i32::MAX / 256) as f64;
/// The guard that fails when a channel would hold more, or when labels or whole numbers (`lgca/fast/program.py`) no
/// longer fit into the numbers used here.
pub const TOO_MANY: i32 = i32::MAX;

#[cfg(feature = "profile")]
thread_local! {
    /// Nanoseconds and calls per operation, of the thread that owns the team.
    pub static PROFILE: std::cell::RefCell<Vec<(u64, u64)>> = std::cell::RefCell::new(vec![(0, 0); 100]);
}

pub enum Cells {
    One(Vec<u8>),   // with volume exclusion: 0 or 1
    Many(Vec<i32>), // without
}

/// A piece of a table: `len` nodes from `to` on get the values of the nodes from `from` on.
#[derive(Clone, Copy)]
pub struct Run {
    pub to: usize,
    pub from: usize,
    pub len: usize,
}

impl Run {
    /// The part for `len` nodes from `start` on: where it begins, counted from `start`, its first source, and its length.
    #[inline(always)]
    fn within(&self, start: usize, len: usize) -> (usize, usize, usize) {
        let (first, end) = (self.to.max(start), (self.to + self.len).min(start + len));
        (first - start, self.from + (first - self.to), end.saturating_sub(first))
    }
}

/// The neighbour of every node in every direction, as runs; nodes without a neighbour are in none.
pub struct Table {
    directions: Vec<Vec<Run>>, // in the order of the nodes
    first: Vec<Vec<u32>>,      // for every block, the first run that does not end before it
}

impl Table {
    /// None if a node has two neighbours in one direction.
    pub fn new(mut directions: Vec<Vec<Run>>, nodes: usize) -> Option<Self> {
        for runs in &mut directions {
            runs.retain(|r| r.len > 0);
            runs.sort_by_key(|r| r.to);
            if runs.windows(2).any(|pair| pair[0].to + pair[0].len > pair[1].to) {
                return None;
            }
        }
        let first = directions.iter().map(|runs| {
            (0..nodes.div_ceil(LANE)).map(|block| runs.partition_point(|r| r.to + r.len <= block * LANE) as u32).collect()
        }).collect();
        Some(Table { directions, first })
    }

    pub fn directions(&self) -> usize {
        self.directions.len()
    }
}

/// Where the cells of a channel come from in the propagation.
#[derive(Default)]
pub struct Move {
    layers: Vec<Vec<(usize, Run)>>, // (channel of origin, run); the runs of a layer are in order and do not overlap
    covered: bool,                  // one layer gives every node a cell
}

impl Move {
    pub fn new(mut runs: Vec<(usize, Run)>, nodes: usize) -> Self {
        runs.retain(|(_, r)| r.len > 0);
        runs.sort_by_key(|(_, r)| r.to);
        let mut layers: Vec<Vec<(usize, Run)>> = vec![];
        for run in runs {
            match layers.iter_mut().find(|layer| layer.last().is_none_or(|(_, r)| r.to + r.len <= run.1.to)) {
                Some(layer) => layer.push(run),
                None => layers.push(vec![run]),
            }
        }
        let covered = layers.len() == 1 && layers[0].iter().map(|(_, r)| r.len).sum::<usize>() == nodes;
        Move { layers, covered }
    }
}

/// A weighted sum over the neighbours, with a weight for every direction.
pub struct Sum {
    pub table: usize,
    pub weights: Vec<f64>,
}

/// The global of a result that nobody needs.
pub const NOWHERE: usize = usize::MAX;

pub struct Between {
    /// 1 sum, 2 maximum, 3 minimum over all nodes or cells; for the cells of every node 4: count, 5 tally, 6 choose,
    /// 7 place, 8 arrange, 9 divide, 10 found (see `Population`)
    pub code: i32,
    pub table: usize, // what `inputs` has one value for: 0 the nodes, else a version of the cells
    pub inputs: Vec<usize>,
    pub outputs: Vec<usize>,
    pub weights: Vec<f64>,
    pub stream: u64, // of random numbers, one for every draw of the rule
}

pub struct Stage {
    pub before: Vec<Between>,
    pub code: Vec<i32>,
    pub over: usize,        // 0: goes through the nodes, else through a version of the table of cells
    pub stores: Vec<usize>, // the globals that it writes
    pub short: [Option<Vec<i32>>; 2], // the code for blocks with empty and with full channels, if it is shorter
}

/// What a program leaves in the table of cells: globals with a value for every cell of the last version.
pub struct Finish {
    pub version: usize,
    pub alive: Option<usize>,
    pub channel: Option<usize>,
    pub traits: Vec<(usize, usize)>, // trait, global
}

pub struct Program {
    pub stages: Vec<Stage>,
    pub constants: Vec<f64>, // the first registers hold these
    pub registers: usize,
    pub known: Vec<f64>, // and the registers behind the others these, for the short versions of the code
    pub sums: Vec<Sum>,
    pub commits: Vec<(usize, usize)>, // globals that become the fields of the next step
    pub finish: Option<Finish>,
    pub moves: bool, // whether it writes the cells of all channels
}

pub struct Machine {
    pub nodes: usize,
    pub channels: usize,
    pub cells: Cells,
    next: Cells,
    pub population: Option<Population>, // instead of `cells`
    pub globals: Vec<Vec<f64>>,
    pub sizes: Vec<usize>, // of the globals: 1, `nodes`, or 0 for a value per cell of any version of the table
    pub tables: Vec<Table>,
    pub moves: Vec<Move>, // for every channel
    pub programs: Vec<Program>,
    kinds: Vec<u8>, // of the blocks: MIXED, EMPTY or FULL
    workers: Vec<Worker>,
}

/// What a thread needs for itself.
#[derive(Default)]
struct Worker {
    registers: Vec<f64>,
    scratch: Scratch,
    prepared: Option<usize>, // the program whose constants are in the registers
}

impl Worker {
    fn prepare(&mut self, program: usize, p: &Program) {
        if self.prepared != Some(program) {
            let size = p.registers + p.known.len();
            self.registers.resize(self.registers.len().max(size * LANE), 0.0);
            let mut lanes = self.registers.chunks_exact_mut(LANE);
            lanes.by_ref().zip(&p.constants).for_each(|(lane, &value)| lane.fill(value));
            let lanes = self.registers[p.registers * LANE..].chunks_exact_mut(LANE);
            lanes.zip(&p.known).for_each(|(lane, &value)| lane.fill(value));
            self.prepared = Some(program);
        }
    }
}

const MIXED: u8 = 0;
const EMPTY: u8 = 1;
const FULL: u8 = 2;

/// Runs `work` compiled for processors with wider registers, if this is one; as `stencil::widest`.
#[inline(always)]
pub fn wide<R>(work: impl FnOnce() -> R) -> R {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,bmi1,bmi2,popcnt")]
        unsafe fn with_avx2<R>(work: impl FnOnce() -> R) -> R {
            work()
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("bmi2") {
            return unsafe { with_avx2(work) };
        }
    }
    work()
}

impl Machine {
    pub fn new(nodes: usize, channels: usize, exclusion: bool) -> Self {
        let empty = || if exclusion { Cells::One(vec![0; nodes * channels]) } else { Cells::Many(vec![0; nodes * channels]) };
        Machine {
            nodes, channels, cells: empty(), next: empty(), population: None, globals: vec![], sizes: vec![], tables: vec![], moves: vec![],
            programs: vec![], kinds: vec![MIXED; nodes.div_ceil(LANE)], workers: vec![],
        }
    }

    /// The cells of an identity-based model are in a table.
    pub fn with_population(nodes: usize, channels: usize) -> Self {
        let mut machine = Machine::new(nodes, 0, true);
        machine.population = Some(Population::new(nodes, channels));
        machine
    }

    /// What a global has values for, see `sizes`.
    pub fn size(&self, global: usize) -> Option<usize> {
        self.sizes.get(global).copied()
    }

    /// The next program writes its constants into the registers again.
    pub fn forget_constants(&mut self) {
        self.workers.iter_mut().for_each(|worker| worker.prepared = None);
    }

    /// One time step. If a guard finds a case for which the program was not recorded, its number is returned and
    /// nothing has changed.
    pub fn step(&mut self, program: usize, seed: u64, step: u64, propagate: bool, team: &Team) -> Option<i32> {
        let p = &self.programs[program];
        if self.workers.len() < team.size() {
            self.workers.resize_with(team.size(), Worker::default);
        }
        if let Some(population) = &mut self.population {
            population.begin();
        }
        let mut sorted = !p.stages.iter().any(|stage| stage.short.iter().any(Option::is_some)); // no need for `kinds`
        for (index, stage) in p.stages.iter().enumerate() {
            for work in &stage.before {
                if !between(work, &mut self.globals, &mut self.population, team, &|chunk| Rng::new(seed, step, WORKS + work.stream, chunk)) {
                    return Some(TOO_MANY);
                }
            }
            let mut entries = self.nodes;
            if stage.over > 0 {
                entries = self.population.as_ref().map_or(0, |p| p.len(stage.over));
                for &at in &stage.stores {
                    self.globals[at].resize(entries, 0.0);
                }
            }
            if stage.code.is_empty() {
                continue;
            }
            let globals: Vec<Parts<f64>> = self.globals.iter_mut().map(|own| Parts::of(own)).collect();
            let (kinds, workers) = (Parts::of(&mut self.kinds), Parts::of(&mut self.workers));
            let sort = !std::mem::replace(&mut sorted, true);
            let pass = Pass {
                nodes: self.nodes, channels: self.channels, step: step as f64, random: (seed, step), cells: &self.cells, globals: &globals, tables: &self.tables,
                sums: &p.sums, population: self.population.as_ref(), version: stage.over, fixed: p.registers,
                next: match &mut self.next {
                    Cells::One(next) => Next::One(Parts::of(next)),
                    Cells::Many(next) => Next::Many(Parts::of(next)),
                },
            };
            let failed = AtomicU64::new(u64::MAX); // the first block in which a guard failed, and the guard
            team.each(entries.div_ceil(CHUNK), &|thread, chunk| {
                // the chunks before that one have all begun, and they go on: they may have failed earlier
                if failed.load(Relaxed) >> 32 < (chunk * CHUNK / LANE) as u64 {
                    return;
                }
                let worker = &mut unsafe { workers.write(thread, 1) }[0];
                worker.prepare(program, p);
                wide(#[inline(always)] || {
                    for start in (chunk * CHUNK..entries.min((chunk + 1) * CHUNK)).step_by(LANE) {
                        let (block, width) = (start / LANE, LANE.min(entries - start));
                        let mut code = &stage.code;
                        if stage.over == 0 {
                            let kind = &mut unsafe { kinds.write(block, 1) }[0];
                            if sort {
                                *kind = pass.kind(start, width);
                            }
                            if *kind != MIXED {
                                code = stage.short[(*kind - EMPTY) as usize].as_ref().unwrap_or(code);
                            }
                        }
                        let mut rng = Rng::new(seed, step, index as u64, block as u64);
                        let mut run = Block { pass: &pass, registers: worker.registers.as_mut_ptr(), start, width, scratch: &mut worker.scratch };
                        if let Some(guard) = run.execute(code, &mut rng) {
                            failed.fetch_min((block as u64) << 32 | guard as u64, Relaxed);
                            return;
                        }
                    }
                });
            });
            let failed = failed.into_inner();
            if failed != u64::MAX {
                return Some(failed as u32 as i32);
            }
        }
        for &(from, to) in &p.commits {
            self.globals.swap(from, to); // nobody reads the old values any more
        }
        if let Some(population) = &mut self.population {
            if let Some(finish) = &p.finish {
                let global = |at: usize| &self.globals[at][..];
                let traits: Vec<_> = finish.traits.iter().map(|&(own, at)| (own, global(at))).collect();
                if propagate || finish.version > 1 || finish.alive.is_some() || finish.channel.is_some() || !traits.is_empty() {
                    population.finish(finish.alive.map(global), finish.channel.map(global), &traits, propagate, team);
                }
            }
            return None;
        }
        if propagate {
            // from the present cells if the program does not write any
            match if p.moves { (&self.next, &mut self.cells) } else { (&self.cells, &mut self.next) } {
                (Cells::One(from), Cells::One(to)) => propagation(from, to, &self.moves, self.nodes, team),
                (Cells::Many(from), Cells::Many(to)) => propagation(from, to, &self.moves, self.nodes, team),
                _ => unreachable!(),
            }
        }
        if propagate != p.moves {
            std::mem::swap(&mut self.next, &mut self.cells);
        }
        None
    }

    /// Cells per channel, and the number of nodes with at least one cell.
    pub fn measure(&self) -> (Vec<f64>, usize) {
        if let Some(population) = &self.population {
            return population.measure();
        }
        match &self.cells {
            Cells::One(cells) => measure(cells, self.nodes),
            Cells::Many(cells) => measure(cells, self.nodes),
        }
    }
}

fn measure<T: Copy + Into<f64> + PartialOrd + Default>(cells: &[T], nodes: usize) -> (Vec<f64>, usize) {
    let mut occupied = vec![0u8; nodes];
    let totals = cells.chunks_exact(nodes).map(|channel| {
        for (o, &c) in occupied.iter_mut().zip(channel) {
            *o |= (c > T::default()) as u8;
        }
        channel.iter().map(|&c| -> f64 { c.into() }).sum()
    }).collect();
    (totals, occupied.iter().map(|&o| o as usize).sum())
}

fn propagation<T: Copy + Default + std::ops::AddAssign + Send + Sync>(from: &[T], to: &mut [T], moves: &[Move], nodes: usize, team: &Team) {
    let to = Parts::of(to);
    team.each(nodes.div_ceil(CHUNK), &|_, chunk| {
        let start = chunk * CHUNK;
        let len = CHUNK.min(nodes - start);
        for (k, channel) in moves.iter().enumerate() {
            let own = unsafe { to.write(k * nodes + start, len) };
            if !channel.covered {
                own.fill(T::default()); // some nodes get no cell, or cells from two sides
            }
            for layer in &channel.layers {
                let first = layer.partition_point(|(_, r)| r.to + r.len <= start);
                for (origin, run) in layer[first..].iter().take_while(|(_, r)| r.to < start + len) {
                    let (at, source, count) = run.within(start, len);
                    let (own, source) = (&mut own[at..at + count], &from[origin * nodes + source..][..count]);
                    if channel.covered {
                        own.copy_from_slice(source);
                    } else {
                        own.iter_mut().zip(source).for_each(|(a, &b)| *a += b);
                    }
                }
            }
        }
    });
}

/// Up to this many channels, all sets of channels are listed.
const SMALL: usize = 12;

/// `subsets()[len][n]`: the sets of `n` out of `len` things.
pub fn subsets() -> &'static Vec<Vec<Vec<u16>>> {
    static SUBSETS: std::sync::OnceLock<Vec<Vec<Vec<u16>>>> = std::sync::OnceLock::new();
    SUBSETS.get_or_init(|| {
        (0..=SMALL).map(|len| {
            (0..=len).map(|n| (0..1u32 << len).filter(|s| s.count_ones() as usize == n).map(|s| s as u16).collect()).collect()
        }).collect()
    })
}

/// The `k`-th lowest bits of `mask` for the bits `k` of `ranks`.
#[inline(always)]
fn deposit(mut ranks: u64, mut mask: u64) -> u64 {
    let mut found = 0;
    while ranks != 0 {
        let lowest = mask & mask.wrapping_neg();
        found |= lowest & (ranks & 1).wrapping_neg();
        mask ^= lowest;
        ranks >>= 1;
    }
    found
}

/// The bits of 1.0.
const ONE: u64 = 0x3FF0000000000000;

/// A whole number from 0 to 2^51 as an integer, without the checks of `as`, which cost more than the rest.
#[inline(always)]
fn whole(v: f64) -> u64 {
    (v + 4503599627370496.0).to_bits() & 0xFFFFFFFFFFFFF
}

/// As NumPy's: what is not a number stays.
#[inline(always)]
fn smallest(a: f64, b: f64) -> f64 {
    if a.is_nan() || a < b { a } else { b }
}

#[inline(always)]
fn largest(a: f64, b: f64) -> f64 {
    if a.is_nan() || a > b { a } else { b }
}

/// `a % b` of Python, with the sign of `b`.
#[inline(always)]
fn remainder(a: f64, b: f64) -> f64 {
    let rest = a % b;
    if rest == 0.0 {
        0.0f64.copysign(b)
    } else if (rest < 0.0) != (b < 0.0) {
        rest + b
    } else {
        rest
    }
}

/// `a // b` of Python, which fits the remainder: 1 // 0.1 is 9.
#[inline(always)]
fn floor_divide(a: f64, b: f64) -> f64 {
    if b == 0.0 {
        return a / b;
    }
    let rest = a % b;
    let quotient = (a - rest) / b - if rest != 0.0 && (rest < 0.0) != (b < 0.0) { 1.0 } else { 0.0 };
    let below = quotient.floor();
    if quotient == 0.0 {
        0.0f64.copysign(a / b)
    } else if quotient - below > 0.5 {
        below + 1.0
    } else {
        below
    }
}

/// The streams of random numbers of the works, and of draws with one of their own, lie behind those of the stages.
const WORKS: u64 = 1 << 20;
const DRAWS: u64 = 1 << 21;

/// The random numbers for every chunk of a work.
pub type Streams<'a> = dyn Fn(u64) -> Rng + Sync + 'a;

/// Does the work; false if the labels are used up.
fn between(work: &Between, globals: &mut [Vec<f64>], population: &mut Option<Population>, team: &Team, rng: &Streams) -> bool {
    if work.code >= 4 {
        return with_cells(work, globals, population.as_mut().expect("a table of cells"), team, rng);
    }
    let entries = if work.table == 0 { usize::MAX } else { population.as_ref().map_or(0, |p| p.len(work.table)) };
    let input = &globals[work.inputs[0]];
    let input = &input[..entries.min(input.len())];
    let (start, fold): (f64, fn(f64, f64) -> f64) = match work.code {
        1 => (0.0, |a, b| a + b),
        2 => (f64::NEG_INFINITY, largest),
        _ => (f64::INFINITY, smallest),
    };
    let mut parts = vec![start; input.len().div_ceil(CHUNK)];
    let own = Parts::of(&mut parts);
    team.each(own.len(), &|_, chunk| {
        let values = input[chunk * CHUNK..].iter().take(CHUNK).copied();
        // written out, so that the compiler knows the function
        let part = match work.code {
            1 => values.fold(start, |a, b| a + b),
            2 => values.fold(start, largest),
            _ => values.fold(start, smallest),
        };
        unsafe { own.write(chunk, 1)[0] = part };
    });
    globals[work.outputs[0]][0] = parts.into_iter().fold(start, fold);
    true
}

/// What a step does with the cells of every node together; false if there are no labels left for daughters.
fn with_cells(work: &Between, globals: &mut [Vec<f64>], population: &mut Population, team: &Team, rng: &Streams) -> bool {
    let (version, cells) = (work.table, population.len(work.table));
    let mut out: Vec<Vec<f64>> = work.outputs.iter().map(|&at| if at == NOWHERE { vec![] } else { std::mem::take(&mut globals[at]) }).collect();
    let input = |k: usize| &globals[work.inputs[k]][..];
    if work.code >= 6 {
        out.iter_mut().for_each(|o| o.resize(cells, 0.0));
    }
    match work.code {
        4 => population.count(version, &input(0)[..cells], &input(1)[..cells], &mut out, team),
        5 => population.tally(version, &input(0)[..cells], &mut out[0], team),
        6 => population.choose(version, &input(0)[..cells], input(1), &mut out[0], team, rng),
        7 => {
            let (won, channel) = out.split_at_mut(1);
            population.place(version, &input(0)[..cells], input(1), &mut won[0], &mut channel[0], team, rng)
        }
        8 => {
            let scores: Vec<&[f64]> = (1..work.inputs.len()).map(|k| &input(k)[..cells]).collect();
            population.arrange(version, &input(0)[..cells], &scores, work.weights[0] as usize, &mut out[0], team, rng)
        }
        9 => return population.divide(version, &input(0)[..cells]),
        _ => population.found(&input(0)[..cells], &input(1)[..cells], &mut out[0]),
    }
    for (&at, own) in work.outputs.iter().zip(out) {
        if at != NOWHERE {
            globals[at] = own;
        }
    }
    true
}

#[derive(Default)]
struct Scratch {
    order: Vec<usize>,
    sums: Vec<f64>,
    values: Vec<f64>,
    drawn: Vec<f64>,
    taken: Vec<bool>,
    table: Vec<[f64; LANE]>,
    weights: Vec<[f64; LANE]>,
}

/// The cells after the stages.
enum Next {
    One(Parts<u8>),
    Many(Parts<i32>),
}

/// What all blocks of a stage have in common. Each writes the parts of `globals` and `next` for its own entries only;
/// from the globals that the stage writes, it reads nothing else (`check` in lib.rs).
struct Pass<'a> {
    nodes: usize,
    channels: usize,
    step: f64,
    random: (u64, u64), // the seed and the step, for streams of random numbers
    cells: &'a Cells,
    next: Next,
    globals: &'a [Parts<f64>],
    tables: &'a [Table],
    sums: &'a [Sum],
    population: Option<&'a Population>,
    version: usize,
    fixed: usize, // the registers from this one on hold one number each
}

impl Pass<'_> {
    /// Whether all channels of these nodes are empty, or all full.
    #[inline(always)]
    fn kind(&self, start: usize, width: usize) -> u8 {
        let channels = (0..self.channels).map(|channel| channel * self.nodes + start);
        match self.cells {
            Cells::One(cells) => {
                let first = cells.get(start).copied().unwrap_or(0);
                for from in channels {
                    if cells[from..from + width].iter().fold(0, |other, &c| other | (c ^ first)) != 0 {
                        return MIXED;
                    }
                }
                if first == 0 { EMPTY } else { FULL }
            }
            Cells::Many(cells) => {
                for from in channels {
                    if cells[from..from + width].iter().fold(0, |any, &c| any | c) != 0 {
                        return MIXED;
                    }
                }
                EMPTY
            }
        }
    }
}

struct Block<'a> {
    pass: &'a Pass<'a>,
    registers: *mut f64,
    start: usize,
    width: usize,
    scratch: &'a mut Scratch,
}

/// The result of an operation without random numbers on these numbers.
pub fn evaluate(operation: i32, operands: &[f64]) -> f64 {
    let mut registers: Vec<f64> = std::iter::once(0.0).chain(operands.iter().copied()).flat_map(|value| [value; LANE]).collect();
    let mut code = vec![operation, 1, operands.len() as i32, 0];
    code.extend(1..=operands.len() as i32);
    let pass = Pass {
        nodes: 0, channels: 0, step: 0.0, random: (0, 0), cells: &Cells::One(vec![]), next: Next::One(Parts::of(&mut [])), globals: &[], tables: &[], sums: &[],
        population: None, version: 0, fixed: usize::MAX,
    };
    let mut block = Block { pass: &pass, registers: registers.as_mut_ptr(), start: 0, width: LANE, scratch: &mut Scratch::default() };
    block.execute(&code, &mut Rng::new(0, 0, 0, 0));
    registers[0]
}

impl Block<'_> {
    /// A register to read.
    #[inline(always)]
    fn get(&self, register: i32) -> &'static [f64; LANE] {
        // the program never writes a register in the instruction that reads it (program.py frees the
        // registers of the operands only after those of the results are taken), and `Program` was checked
        // to stay within `registers`
        unsafe { &*(self.registers.add(register as usize * LANE) as *const [f64; LANE]) }
    }

    /// A register to write.
    #[inline(always)]
    #[allow(clippy::mut_from_ref)]
    fn set(&self, register: i32) -> &'static mut [f64; LANE] {
        unsafe { &mut *(self.registers.add(register as usize * LANE) as *mut [f64; LANE]) }
    }

    #[inline(always)]
    fn one(&self, out: i32, a: i32, f: impl Fn(f64) -> f64) {
        for (o, &a) in self.set(out).iter_mut().zip(self.get(a)) {
            *o = f(a);
        }
    }

    #[inline(always)]
    fn two(&self, out: i32, a: i32, b: i32, f: impl Fn(f64, f64) -> f64) {
        let (o, a, b) = (self.set(out), self.get(a), self.get(b));
        for i in 0..LANE {
            o[i] = f(a[i], b[i]);
        }
    }

    /// The number of the guard that failed, if one did.
    #[inline(always)]
    fn execute(&mut self, code: &[i32], rng: &mut Rng) -> Option<i32> {
        let mut at = 0;
        let mut tries = 0;
        while at < code.len() {
            let (operation, outs, ins) = (code[at], code[at + 1] as usize, code[at + 2] as usize);
            let out = &code[at + 3..at + 3 + outs];
            let input = &code[at + 3 + outs..at + 3 + outs + ins];
            at += 3 + outs + ins;
            let number = |b: bool| if b { 1.0 } else { 0.0 };
            let flags = |bits: u64| f64::from_bits(bits); // 1.0 and 0.0 have the bits of ONE and none
            #[cfg(feature = "profile")]
            let started = std::time::Instant::now();
            match operation {
                // ---- cells and globals; the index stands among the inputs
                0 => {
                    let lane = self.set(out[0]);
                    let first = input[0] as usize * self.pass.nodes + self.start;
                    match self.pass.cells {
                        Cells::One(c) => for (o, &c) in lane.iter_mut().zip(&c[first..first + self.width]) { *o = c as f64 },
                        Cells::Many(c) => for (o, &c) in lane.iter_mut().zip(&c[first..first + self.width]) { *o = c as f64 },
                    }
                }
                1 => {
                    let values = &self.pass.globals[input[0] as usize];
                    if values.len() == 1 {
                        self.set(out[0]).fill(unsafe { values.read(0, 1) }[0]);
                    } else {
                        self.set(out[0])[..self.width].copy_from_slice(unsafe { values.read(self.start, self.width) });
                    }
                }
                2 => {
                    let lane = self.get(input[1]);
                    let values = unsafe { self.pass.globals[input[0] as usize].write(self.start, self.width) };
                    values.copy_from_slice(&lane[..self.width]);
                }
                3 => {
                    let lane = self.get(input[1]);
                    let first = input[0] as usize * self.pass.nodes + self.start;
                    let fixed = input[1] as usize >= self.pass.fixed;
                    match &self.pass.next {
                        Next::One(cells) => {
                            let cells = unsafe { cells.write(first, self.width) };
                            if fixed { cells.fill(whole(lane[0]) as u8) } else { for (c, &v) in cells.iter_mut().zip(lane) { *c = whole(v) as u8 } }
                        }
                        Next::Many(cells) => {
                            if lane[..self.width].iter().any(|&v| v > MOST) {
                                return Some(TOO_MANY);
                            }
                            for (c, &v) in unsafe { cells.write(first, self.width) }.iter_mut().zip(lane) { *c = whole(v) as i32 }
                        }
                    }
                }
                4 => {
                    // the bits but for the sign: 0 for 0.0 and -0.0
                    if self.get(input[1])[..self.width].iter().fold(0, |all, v| all | (v.to_bits() << 1)) != 0 {
                        return Some(input[0]);
                    }
                }
                5 => self.set(out[0]).fill(self.pass.step),
                6..=9 => self.of_cells(operation, out[0], input[0]),
                // ---- one operand
                10 => self.one(out[0], input[0], |a| -a),
                11 => self.one(out[0], input[0], math::exp),
                12 => self.one(out[0], input[0], math::ln),
                13 => self.one(out[0], input[0], math::ln_1p),
                14 => self.one(out[0], input[0], math::exp_m1),
                15 => self.one(out[0], input[0], math::tanh),
                16 => self.one(out[0], input[0], f64::sqrt),
                17 => self.one(out[0], input[0], f64::abs),
                18 => self.one(out[0], input[0], f64::floor),
                19 => self.one(out[0], input[0], f64::ceil),
                20 => self.one(out[0], input[0], f64::round_ties_even),
                21 => self.one(out[0], input[0], f64::sin),
                22 => self.one(out[0], input[0], f64::cos),
                23 => self.one(out[0], input[0], |a| flags(a.to_bits() ^ ONE)),
                24 => self.one(out[0], input[0], |a| number(a.is_finite())),
                25 => self.one(out[0], input[0], |a| number(a.is_nan())),
                26 => self.one(out[0], input[0], |a| if a > 0.0 { 1.0 } else if a < 0.0 { -1.0 } else { a }),
                27 => self.one(out[0], input[0], f64::trunc),
                28 => self.one(out[0], input[0], |a| number(a != 0.0)),
                // ---- two operands
                40 => self.two(out[0], input[0], input[1], |a, b| a + b),
                41 => self.two(out[0], input[0], input[1], |a, b| a - b),
                42 => self.two(out[0], input[0], input[1], |a, b| a * b),
                43 => self.two(out[0], input[0], input[1], |a, b| a / b),
                44 => self.two(out[0], input[0], input[1], smallest),
                45 => self.two(out[0], input[0], input[1], largest),
                46 => self.two(out[0], input[0], input[1], f64::powf),
                47 => self.two(out[0], input[0], input[1], |a, b| number(a < b)),
                48 => self.two(out[0], input[0], input[1], |a, b| number(a <= b)),
                49 => self.two(out[0], input[0], input[1], |a, b| number(a == b)),
                50 => self.two(out[0], input[0], input[1], |a, b| number(a != b)),
                51 => self.two(out[0], input[0], input[1], |a, b| flags(a.to_bits() & b.to_bits())),
                52 => self.two(out[0], input[0], input[1], |a, b| flags(a.to_bits() | b.to_bits())),
                53 => self.two(out[0], input[0], input[1], floor_divide),
                54 => self.two(out[0], input[0], input[1], remainder),
                55 => self.two(out[0], input[0], input[1], log_add),
                56 => self.two(out[0], input[0], input[1], f64::atan2),
                // ---- more
                60 => {
                    let (o, c, a, b) = (self.set(out[0]), self.get(input[0]), self.get(input[1]), self.get(input[2]));
                    for i in 0..LANE {
                        o[i] = if c[i] != 0.0 { a[i] } else { b[i] };
                    }
                }
                61 => {
                    let o = self.set(out[0]);
                    *o = *self.get(input[0]);
                    for &a in &input[1..] {
                        for (o, &a) in o.iter_mut().zip(self.get(a)) {
                            *o += a;
                        }
                    }
                }
                62 => {
                    let (o, index, last) = (self.set(out[0]), self.get(input[0]), input.len() as f64 - 2.0);
                    for i in 0..LANE {
                        // (outside the block, the index may be anything)
                        let k = index[i].max(0.0).min(last) as usize;
                        o[i] = self.get(input[1 + k])[i];
                    }
                }
                96 => self.neighbours(out[0], input[0], &self.pass.sums[input[1] as usize]),
                // ---- draws
                80 => rng.fill(self.set(out[0])),
                81 => {
                    // for all entries, if one needs it: the lane together takes less time than a few alone
                    if input.first().is_none_or(|&mask| self.get(mask)[..self.width].iter().any(|&m| m != 0.0)) {
                        rng.fill_normal(self.set(out[0]));
                    } else {
                        self.set(out[0]).fill(0.0);
                    }
                }
                94 => self.where_needed(out[0], input.first(), |_| -math::ln(1.0 - rng.uniform())),
                95 => {
                    let shape = self.get(input[0]);
                    self.where_needed(out[0], input.get(1), |i| rng.gamma(shape[i]));
                }
                93 => self.categorical(out[0], input, rng),
                97 => {
                    let (seed, step) = self.pass.random;
                    *rng = Rng::new(seed, step, DRAWS + input[0] as u64, (self.start / LANE) as u64);
                }
                91 => {
                    self.set(out[0]).fill(f64::NAN);
                    *self.set(out[1]) = *self.get(input[0]);
                    tries = 0;
                }
                92 => {
                    // entries that lie between the bounds are done, for the others the code since 91 runs again
                    let (o, pending) = (self.set(input[1]), self.set(input[2]));
                    let (new, low, high) = (self.get(input[3]), self.get(input[4]), self.get(input[5]));
                    let mut again = false;
                    for i in 0..self.width {
                        if pending[i] != 0.0 {
                            if new[i] >= low[i] && new[i] <= high[i] {
                                (o[i], pending[i]) = (new[i], 0.0);
                            } else {
                                again = true;
                            }
                        }
                    }
                    tries += 1;
                    if again && tries < 100 {
                        at -= 3 + outs + ins + input[0] as usize;
                    }
                }
                82 => self.binomial(out[0], input[0], input[1], rng),
                83 => {
                    let mean = self.get(input[0]);
                    for (o, &mean) in self.set(out[0]).iter_mut().zip(&mean[..self.width]) {
                        *o = if mean > 0.0 { rng.poisson(mean) } else { 0.0 };
                    }
                }
                90 => {
                    let (good, bad, number) = (self.get(input[0]), self.get(input[1]), self.get(input[2]));
                    let o = self.set(out[0]);
                    for i in 0..self.width {
                        o[i] = rng.hypergeometric(good[i], bad[i], number[i]);
                    }
                }
                88 => self.boltzmann(out, input, rng),
                84 | 85 if out.len() <= SMALL => self.choose(operation == 85, out, input, rng),
                84..=89 => self.place(operation, out, input, rng),
                _ => unreachable!("operation {operation}"),
            }
            #[cfg(feature = "profile")]
            PROFILE.with(|p| {
                let mut p = p.borrow_mut();
                p[operation as usize].0 += started.elapsed().as_nanos() as u64;
                p[operation as usize].1 += 1;
            });
        }
        None
    }

    /// A weighted sum over the neighbours.
    #[inline(always)]
    fn neighbours(&self, out: i32, source: i32, sum: &Sum) {
        let (o, table, block) = (self.set(out), &self.pass.tables[sum.table], self.start / LANE);
        let source = unsafe { self.pass.globals[source as usize].read(0, self.pass.nodes) };
        o.fill(0.0);
        for ((runs, first), &weight) in table.directions.iter().zip(&table.first).zip(&sum.weights) {
            if weight == 0.0 {
                continue;
            }
            for run in &runs[first[block] as usize..] {
                if run.to >= self.start + self.width {
                    break;
                }
                let (at, from, len) = run.within(self.start, self.width);
                for (o, &v) in o[at..at + len].iter_mut().zip(&source[from..from + len]) {
                    *o += weight * v;
                }
            }
        }
    }

    /// What the table of cells holds: 6 its columns, 7 a trait; 8 the value of the node, 9 that of the row before a division.
    #[inline(always)]
    fn of_cells(&self, operation: i32, out: i32, index: i32) {
        let (lane, population) = (&mut self.set(out)[..self.width], self.pass.population.expect("a table of cells"));
        let rows = self.start..self.start + self.width;
        match (operation, index) {
            (6, 0) => for (o, &c) in lane.iter_mut().zip(&population.channel[rows]) { *o = c as f64 },
            (6, 1) => for (o, &l) in lane.iter_mut().zip(&population.label[rows]) { *o = l as f64 },
            (6, 2) => for (o, &n) in lane.iter_mut().zip(&population.node[rows]) { *o = n as f64 },
            (6, _) => for (o, row) in lane.iter_mut().zip(rows) { *o = population.is_new(row, self.pass.version) as u8 as f64 },
            (7, _) => lane.copy_from_slice(&population.traits[index as usize].rows[rows]),
            (8, _) => {
                let values = unsafe { self.pass.globals[index as usize].read(0, self.pass.nodes) };
                for (o, &n) in lane.iter_mut().zip(&population.node[rows]) {
                    *o = values[n as usize];
                }
            }
            _ => {
                let values = &self.pass.globals[index as usize];
                let values = unsafe { values.read(0, values.len()) };
                for (o, row) in lane.iter_mut().zip(rows) {
                    *o = values[population.origin(row, self.pass.version)];
                }
            }
        }
    }

    /// A draw for every entry, or for those that the mask selects; 0 for the others.
    #[inline(always)]
    fn where_needed(&self, out: i32, mask: Option<&i32>, mut draw: impl FnMut(usize) -> f64) {
        let o = self.set(out);
        match mask {
            None => for (i, o) in o[..self.width].iter_mut().enumerate() { *o = draw(i) },
            Some(&mask) => for (i, (o, &m)) in o[..self.width].iter_mut().zip(self.get(mask)).enumerate() {
                *o = if m != 0.0 { draw(i) } else { 0.0 };
            }
        }
    }

    /// One of several options with `P(k) ~ exp(score of k)`; the first operand is the mask of the entries that need one.
    #[inline(always)]
    fn categorical(&mut self, out: i32, input: &[i32], rng: &mut Rng) {
        let (mask, scores) = (self.get(input[0]), &input[1..]);
        let o = self.set(out);
        o.fill(0.0);
        if mask[..self.width].iter().all(|&m| m == 0.0) {
            return;
        }
        let mut top = *self.get(scores[0]);
        for &score in &scores[1..] {
            for (t, &s) in top.iter_mut().zip(self.get(score)) {
                *t = if s > *t { s } else { *t };
            }
        }
        let mut sums = std::mem::take(&mut self.scratch.weights);
        sums.resize(scores.len(), [0.0; LANE]);
        let mut total = [0.0; LANE];
        for (sum, &score) in sums.iter_mut().zip(scores) {
            for (((sum, total), &s), &t) in sum.iter_mut().zip(&mut total).zip(self.get(score)).zip(&top) {
                *total += math::exp(s - t);
                *sum = *total;
            }
        }
        let mut u = [0.0; LANE];
        rng.fill(&mut u);
        for (u, &t) in u.iter_mut().zip(&total) {
            *u *= t;
        }
        for sum in &sums[..scores.len() - 1] {
            for ((o, &sum), &u) in o.iter_mut().zip(sum).zip(&u) {
                *o += if sum <= u { 1.0 } else { 0.0 };
            }
        }
        self.scratch.weights = sums;
    }

    #[inline(always)]
    fn binomial(&self, out: i32, number: i32, p: i32, rng: &mut Rng) {
        let (o, n, p) = (self.set(out), self.get(number), self.get(p));
        for i in 0..self.width {
            o[i] = if n[i] == 0.0 { 0.0 } else if n[i] == 1.0 { (rng.uniform() < p[i]) as u8 as f64 } else { rng.binomial(n[i] as u64, p[i]) as f64 };
        }
    }

    /// At most one cell per channel: `P(s) ~ exp(sum of the scores of the occupied channels)`.
    ///
    /// As `Rng::occupation`, but the sums of the weights are computed for all nodes of the block at once.
    #[inline(always)]
    fn boltzmann(&mut self, out: &[i32], input: &[i32], rng: &mut Rng) {
        let len = out.len();
        let registers = self.registers;
        let at = |register: i32, i: usize| unsafe { *registers.add(register as usize * LANE + i) };
        let put = |register: i32, i: usize, value: f64| unsafe { *registers.add(register as usize * LANE + i) = value };
        let lane = |register: i32| unsafe { &*(registers.add(register as usize * LANE) as *const [f64; LANE]) };
        let number = lane(input[0]);
        let (mut busy, mut most) = (0, 0);
        for i in 0..self.width {
            let n = number[i] as usize;
            if n > 0 && n < len {
                busy += 1;
                most = most.max(n);
            }
        }
        let (mut top, mut low) = ([f64::NEG_INFINITY; LANE], [f64::INFINITY; LANE]);
        if busy > 0 {
            for &score in &input[1..] {
                for ((t, l), &s) in top.iter_mut().zip(&mut low).zip(lane(score)) {
                    *t = if s > *t { s } else { *t };
                    *l = if s < *l { s } else { *l };
                }
            }
        }
        let Scratch { sums, values, taken, table, weights, .. } = &mut *self.scratch;
        let together = busy * 8 > LANE;
        let row = most + 1;
        if together {
            weights.resize(len, [0.0; LANE]);
            table.resize(((len + 1) * row).max(table.len()), [0.0; LANE]);
            for (weight, &score) in weights.iter_mut().zip(&input[1..]) {
                for ((w, &s), &t) in weight.iter_mut().zip(lane(score)).zip(&top) {
                    *w = math::exp(s - t);
                }
            }
            table[len * row] = [1.0; LANE];
            for m in 1..=most {
                table[len * row + m] = [0.0; LANE];
            }
            for k in (0..len).rev() {
                let (head, tail) = table.split_at_mut((k + 1) * row);
                let (here, after) = (&mut head[k * row..], &tail[..row]);
                here[0] = [1.0; LANE];
                for m in 1..=most {
                    let (sum, stay, take, weight) = (&mut here[m], &after[m], &after[m - 1], &weights[k]);
                    for i in 0..LANE {
                        sum[i] = stay[i] + weight[i] * take[i];
                    }
                }
            }
        }
        values.resize(len, 0.0);
        taken.resize(len, false);
        for &o in out {
            for i in 0..LANE {
                put(o, i, 0.0);
            }
        }
        for i in 0..self.width {
            let mut left = number[i] as usize;
            if left == 0 {
                continue;
            }
            if left >= len {
                for &o in out {
                    put(o, i, 1.0);
                }
            } else if together && top[i] - low[i] <= 600.0 / left as f64 {
                for k in 0..len {
                    let chosen = rng.uniform() * table[k * row + left][i] < weights[k][i] * table[(k + 1) * row + left - 1][i];
                    if chosen {
                        put(out[k], i, 1.0);
                        left -= 1;
                        if left == 0 {
                            break;
                        }
                    }
                }
            } else {
                for k in 0..len {
                    values[k] = at(input[1 + k], i);
                }
                rng.occupation(left, values, sums, taken);
                for k in 0..len {
                    put(out[k], i, taken[k] as u8 as f64);
                }
            }
        }
    }

    /// `n` channels of all, or of the candidates, with sets of channels as the bits of a number.
    #[inline(always)]
    fn choose(&mut self, among: bool, out: &[i32], input: &[i32], rng: &mut Rng) {
        let len = out.len();
        let number = self.get(input[0]);
        if number[..self.width].iter().fold(0, |all, n| all | n.to_bits()) == 0 {
            for &o in out {
                self.set(o).fill(0.0); // no cells in the whole block
            }
            return;
        }
        let mut free = [0u64; LANE];
        for (k, &candidate) in input[1..].iter().enumerate() {
            for (free, c) in free.iter_mut().zip(self.get(candidate)) {
                *free |= (c.to_bits() & 1 << 52) >> (52 - k); // 1.0 has this bit, 0.0 has not
            }
        }
        let mut taken = [0u64; LANE];
        for i in 0..self.width {
            let n = number[i] as usize;
            if n == 0 {
                continue;
            }
            let all = if among { free[i].count_ones() as usize } else { len };
            taken[i] = if n >= all {
                if among { free[i] } else { (1 << len) - 1 }
            } else {
                let subsets = &subsets()[all][n];
                let ranks = subsets[rng.below(subsets.len())] as u64;
                if among { deposit(ranks, free[i]) } else { ranks }
            };
        }
        for (k, &o) in out.iter().enumerate() {
            for (o, &taken) in self.set(o).iter_mut().zip(&taken) {
                *o = f64::from_bits((taken >> k & 1).wrapping_neg() & ONE);
            }
        }
    }

    /// The draws that put `n` cells (the first operand) of every node on channels, one result per channel.
    #[inline(always)]
    fn place(&mut self, operation: i32, out: &[i32], input: &[i32], rng: &mut Rng) {
        let len = out.len();
        let number = self.get(input[0]);
        for &o in out {
            self.set(o)[..self.width].fill(0.0);
        }
        let Scratch { order, values, drawn, .. } = &mut *self.scratch;
        values.resize(len, 0.0);
        drawn.resize(len, 0.0);
        let registers = self.registers;
        let at = |register: i32, i: usize| unsafe { *registers.add(register as usize * LANE + i) };
        let put = |register: i32, i: usize, value: f64| unsafe { *registers.add(register as usize * LANE + i) = value };
        for i in 0..self.width {
            let n = number[i] as usize;
            if n == 0 {
                continue;
            }
            match operation {
                84 => { // at most one cell per channel, all states alike
                    order.clear();
                    order.extend(0..len);
                    rng.choose(order, n);
                    for &k in order.iter().take(n) {
                        put(out[k], i, 1.0);
                    }
                }
                85 => { // n of the candidates
                    order.clear();
                    order.extend((0..len).filter(|&k| at(input[1 + k], i) != 0.0));
                    rng.choose(order, n);
                    for &k in order.iter().take(n) {
                        put(out[k], i, 1.0);
                    }
                }
                86 => { // every cell on any channel
                    if n <= 4 * len {
                        for _ in 0..n {
                            let k = rng.below(len);
                            put(out[k], i, at(out[k], i) + 1.0);
                        }
                        continue;
                    }
                    values.fill(1.0 / len as f64);
                    drawn.fill(0.0);
                    rng.multinomial(n as u64, values, drawn);
                    for k in 0..len {
                        put(out[k], i, drawn[k]);
                    }
                }
                87 | 89 => { // probabilities, or scores, of the channels
                    for k in 0..len {
                        values[k] = at(input[1 + k], i);
                    }
                    if operation == 89 {
                        let top = values.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                        for v in values.iter_mut() {
                            *v = math::exp(*v - top);
                        }
                    }
                    drawn.fill(0.0);
                    rng.multinomial(n as u64, values, drawn);
                    for k in 0..len {
                        put(out[k], i, drawn[k]);
                    }
                }
                _ => unreachable!(),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn division_rounds_down_as_in_numpy() {
        let inf = f64::INFINITY;
        for (a, b, wanted) in [(1.0, 0.1, 9.0), (-1.0, 0.1, -10.0), (7.0, -2.0, -4.0), (6.0, 2.0, 3.0), (1.0, -inf, -1.0), (-1.0, 0.0, -inf)] {
            assert_eq!(floor_divide(a, b), wanted, "{a} // {b}");
        }
        assert!(floor_divide(inf, 1.0).is_nan() && floor_divide(0.0, 0.0).is_nan());
    }

    /// Two cells come to node 1, none to node 0: as many values as nodes, but not one for each.
    #[test]
    fn cells_that_meet_in_a_channel_add_up() {
        let mut m = Machine::new(2, 1, false);
        m.cells = Cells::Many(vec![3, 4]);
        m.moves = vec![Move::new(vec![(0, Run { to: 1, from: 0, len: 1 }), (0, Run { to: 1, from: 1, len: 1 })], 2)];
        m.programs.push(Program { stages: vec![], constants: vec![], registers: 0, known: vec![], sums: vec![], commits: vec![], finish: None, moves: false });
        assert!(m.step(0, 1, 1, true, &Team::alone()).is_none());
        assert!(matches!(&m.cells, Cells::Many(cells) if cells == &[0, 7]));
    }
}
