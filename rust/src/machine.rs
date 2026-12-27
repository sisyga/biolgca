//! Runs recorded programs.
//!
//! A program works on *lanes*: the values of one quantity at `LANE` neighbouring nodes. It consists of stages.
//! A stage goes through the lattice block by block and keeps everything it computes for a block in registers;
//! what needs the values of neighbours or of the whole lattice happens between two stages, on arrays with one
//! value per node ("globals"). `lgca/fast/program.py` writes the programs and names the codes used here.

use crate::math;
use crate::sampling::{log_add, Rng};

pub const LANE: usize = 128;
/// Cells that a channel may hold, so that sums over a node and its neighbours stay exact and fit.
pub const MOST: f64 = (i32::MAX / 256) as f64;
/// The guard that fails when a channel would hold more.
pub const TOO_MANY: i32 = i32::MAX;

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

/// The neighbour of every node in every direction, as runs; nodes without a neighbour are in none.
pub struct Table {
    pub directions: Vec<Vec<Run>>,
}

pub struct Between {
    pub code: i32,     // 0: weighted sum over the neighbours, 1 sum, 2 maximum, 3 minimum over the lattice
    pub table: usize,
    pub input: usize,
    pub output: usize,
    pub weights: Vec<f64>,
}

pub struct Stage {
    pub before: Vec<Between>,
    pub code: Vec<i32>,
}

pub struct Program {
    pub stages: Vec<Stage>,
    pub constants: Vec<f64>, // the first registers hold these
    pub registers: usize,
    pub commits: Vec<(usize, usize)>, // globals that become the fields of the next step
}

pub struct Machine {
    pub nodes: usize,
    pub channels: usize,
    pub cells: Cells,
    next: Cells,
    pub globals: Vec<Vec<f64>>,
    pub tables: Vec<Table>,
    pub moves: Vec<Vec<(usize, Run)>>, // for every channel: (channel of origin, run)
    pub programs: Vec<Program>,
    registers: Vec<f64>,
    prepared: usize, // the program whose constants are in the registers
}

impl Machine {
    pub fn new(nodes: usize, channels: usize, exclusion: bool) -> Self {
        let empty = || if exclusion { Cells::One(vec![0; nodes * channels]) } else { Cells::Many(vec![0; nodes * channels]) };
        Machine {
            nodes, channels, cells: empty(), next: empty(), globals: vec![], tables: vec![], moves: vec![],
            programs: vec![], registers: vec![], prepared: usize::MAX,
        }
    }

    /// The next program writes its constants into the registers again.
    pub fn forget_constants(&mut self) {
        self.prepared = usize::MAX;
    }

    /// One time step. If a guard finds a case for which the program was not recorded, its number is returned and
    /// nothing has changed.
    pub fn step(&mut self, program: usize, seed: u64, step: u64, propagate: bool) -> Option<i32> {
        let p = &self.programs[program];
        self.registers.resize(self.registers.len().max(p.registers * LANE), 0.0);
        if self.prepared != program {
            for (lane, &value) in self.registers.chunks_exact_mut(LANE).zip(&p.constants) {
                lane.fill(value);
            }
            self.prepared = program;
        }
        let mut scratch = Scratch::default();
        for (index, stage) in p.stages.iter().enumerate() {
            for work in &stage.before {
                between(work, &mut self.globals, &self.tables);
            }
            for block in 0..self.nodes.div_ceil(LANE) {
                let start = block * LANE;
                let mut rng = Rng::new(seed, step, index as u64, block as u64);
                let mut run = Block {
                    registers: self.registers.as_mut_ptr(), start, width: LANE.min(self.nodes - start), nodes: self.nodes,
                    step: step as f64, cells: &self.cells, next: &mut self.next, globals: &mut self.globals, scratch: &mut scratch,
                };
                if let Some(guard) = run.execute(&stage.code, &mut rng) {
                    return Some(guard);
                }
            }
        }
        for &(from, to) in &p.commits {
            if from != to {
                let (a, b) = pair(&mut self.globals, from, to);
                b.copy_from_slice(a);
            }
        }
        if propagate {
            match (&self.next, &mut self.cells) {
                (Cells::One(from), Cells::One(to)) => propagation(from, to, &self.moves, self.nodes),
                (Cells::Many(from), Cells::Many(to)) => propagation(from, to, &self.moves, self.nodes),
                _ => unreachable!(),
            }
        } else {
            std::mem::swap(&mut self.next, &mut self.cells);
        }
        None
    }

    /// Cells per channel, and the number of nodes with at least one cell.
    pub fn measure(&self) -> (Vec<f64>, usize) {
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

fn propagation<T: Copy + Default + std::ops::AddAssign>(from: &[T], to: &mut [T], moves: &[Vec<(usize, Run)>], nodes: usize) {
    for (channel, runs) in to.chunks_exact_mut(nodes).zip(moves) {
        let covered: usize = runs.iter().map(|(_, r)| r.len).sum();
        if covered != nodes {
            channel.fill(T::default()); // some nodes get no cell, or cells from two sides
            for &(origin, run) in runs {
                let source = &from[origin * nodes + run.from..][..run.len];
                for (a, &b) in channel[run.to..run.to + run.len].iter_mut().zip(source) {
                    *a += b;
                }
            }
        } else {
            for &(origin, run) in runs {
                channel[run.to..run.to + run.len].copy_from_slice(&from[origin * nodes + run.from..][..run.len]);
            }
        }
    }
}

fn pair(globals: &mut [Vec<f64>], from: usize, to: usize) -> (&[f64], &mut [f64]) {
    if from < to {
        let (a, b) = globals.split_at_mut(to);
        (&a[from], &mut b[0])
    } else {
        let (a, b) = globals.split_at_mut(from);
        (&b[0], &mut a[to])
    }
}

fn between(work: &Between, globals: &mut [Vec<f64>], tables: &[Table]) {
    let (input, output) = pair(globals, work.input, work.output);
    match work.code {
        0 => {
            output.fill(0.0);
            for (runs, &weight) in tables[work.table].directions.iter().zip(&work.weights) {
                if weight == 0.0 {
                    continue;
                }
                for run in runs {
                    let source = &input[run.from..run.from + run.len];
                    for (a, &b) in output[run.to..run.to + run.len].iter_mut().zip(source) {
                        *a += weight * b;
                    }
                }
            }
        }
        1 => output[0] = input.iter().sum(),
        2 => output[0] = input.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
        _ => output[0] = input.iter().cloned().fold(f64::INFINITY, f64::min),
    }
}

#[derive(Default)]
struct Scratch {
    order: Vec<usize>,
    sums: Vec<f64>,
    values: Vec<f64>,
    drawn: Vec<f64>,
    taken: Vec<bool>,
}

struct Block<'a> {
    registers: *mut f64,
    start: usize,
    width: usize,
    nodes: usize,
    step: f64,
    cells: &'a Cells,
    next: &'a mut Cells,
    globals: &'a mut [Vec<f64>],
    scratch: &'a mut Scratch,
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
    fn execute(&mut self, code: &[i32], rng: &mut Rng) -> Option<i32> {
        let mut at = 0;
        while at < code.len() {
            let (operation, outs, ins) = (code[at], code[at + 1] as usize, code[at + 2] as usize);
            let out = &code[at + 3..at + 3 + outs];
            let input = &code[at + 3 + outs..at + 3 + outs + ins];
            at += 3 + outs + ins;
            let number = |b: bool| b as u8 as f64;
            match operation {
                // ---- cells and globals; the index stands among the inputs
                0 => {
                    let lane = self.set(out[0]);
                    let first = input[0] as usize * self.nodes + self.start;
                    match self.cells {
                        Cells::One(c) => for (o, &c) in lane.iter_mut().zip(&c[first..first + self.width]) { *o = c as f64 },
                        Cells::Many(c) => for (o, &c) in lane.iter_mut().zip(&c[first..first + self.width]) { *o = c as f64 },
                    }
                }
                1 => {
                    let values = &self.globals[input[0] as usize];
                    if values.len() == 1 {
                        self.set(out[0]).fill(values[0]);
                    } else {
                        self.set(out[0])[..self.width].copy_from_slice(&values[self.start..self.start + self.width]);
                    }
                }
                2 => {
                    let lane = self.get(input[1]);
                    self.globals[input[0] as usize][self.start..self.start + self.width].copy_from_slice(&lane[..self.width]);
                }
                3 => {
                    let lane = self.get(input[1]);
                    let first = input[0] as usize * self.nodes + self.start;
                    match self.next {
                        Cells::One(c) => for (c, &v) in c[first..first + self.width].iter_mut().zip(lane) { *c = v as u8 },
                        Cells::Many(c) => {
                            if lane[..self.width].iter().any(|&v| v > MOST) {
                                return Some(TOO_MANY);
                            }
                            for (c, &v) in c[first..first + self.width].iter_mut().zip(lane) { *c = v as i32 }
                        }
                    }
                }
                4 => {
                    if self.get(input[1])[..self.width].iter().any(|&v| v != 0.0) {
                        return Some(input[0]);
                    }
                }
                5 => self.set(out[0]).fill(self.step),
                // ---- one operand
                10 => self.one(out[0], input[0], |a| -a),
                11 => self.one(out[0], input[0], math::exp),
                12 => self.one(out[0], input[0], f64::ln),
                13 => self.one(out[0], input[0], f64::ln_1p),
                14 => self.one(out[0], input[0], f64::exp_m1),
                15 => self.one(out[0], input[0], math::tanh),
                16 => self.one(out[0], input[0], f64::sqrt),
                17 => self.one(out[0], input[0], f64::abs),
                18 => self.one(out[0], input[0], f64::floor),
                19 => self.one(out[0], input[0], f64::ceil),
                20 => self.one(out[0], input[0], f64::round_ties_even),
                21 => self.one(out[0], input[0], f64::sin),
                22 => self.one(out[0], input[0], f64::cos),
                23 => self.one(out[0], input[0], |a| number(a == 0.0)),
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
                44 => self.two(out[0], input[0], input[1], |a, b| if a.is_nan() || a < b { a } else { b }),
                45 => self.two(out[0], input[0], input[1], |a, b| if a.is_nan() || a > b { a } else { b }),
                46 => self.two(out[0], input[0], input[1], f64::powf),
                47 => self.two(out[0], input[0], input[1], |a, b| number(a < b)),
                48 => self.two(out[0], input[0], input[1], |a, b| number(a <= b)),
                49 => self.two(out[0], input[0], input[1], |a, b| number(a == b)),
                50 => self.two(out[0], input[0], input[1], |a, b| number(a != b)),
                51 => self.two(out[0], input[0], input[1], |a, b| number((a != 0.0) & (b != 0.0))),
                52 => self.two(out[0], input[0], input[1], |a, b| number((a != 0.0) | (b != 0.0))),
                53 => self.two(out[0], input[0], input[1], |a, b| (a / b).floor()),
                54 => self.two(out[0], input[0], input[1], |a, b| { let r = a % b; if r != 0.0 && (r < 0.0) != (b < 0.0) { r + b } else { r } }),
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
                // ---- draws
                80 => for o in &mut self.set(out[0])[..self.width] { *o = rng.uniform() },
                81 => for o in &mut self.set(out[0])[..self.width] { *o = rng.normal() },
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
                84..=89 => self.place(operation, out, input, rng),
                _ => unreachable!("operation {operation}"),
            }
        }
        None
    }

    #[inline(always)]
    fn binomial(&self, out: i32, number: i32, p: i32, rng: &mut Rng) {
        let (o, n, p) = (self.set(out), self.get(number), self.get(p));
        for i in 0..self.width {
            o[i] = if n[i] == 0.0 { 0.0 } else if n[i] == 1.0 { (rng.uniform() < p[i]) as u8 as f64 } else { rng.binomial(n[i] as u64, p[i]) as f64 };
        }
    }

    /// The draws that put `n` cells (the first operand) of every node on channels, one result per channel.
    fn place(&mut self, operation: i32, out: &[i32], input: &[i32], rng: &mut Rng) {
        let len = out.len();
        let number = self.get(input[0]);
        for &o in out {
            self.set(o)[..self.width].fill(0.0);
        }
        let Scratch { order, sums, values, drawn, taken } = &mut *self.scratch;
        values.resize(len, 0.0);
        drawn.resize(len, 0.0);
        taken.resize(len, false);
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
                _ => { // at most one cell per channel, by the scores of the channels
                    for k in 0..len {
                        values[k] = at(input[1 + k], i);
                    }
                    rng.occupation(n, values, sums, taken);
                    for k in 0..len {
                        put(out[k], i, taken[k] as u8 as f64);
                    }
                }
            }
        }
    }
}
