//! The compiled core of biolgca: a small machine that runs recorded rules node by node (`lgca/fast`).

mod field;
mod machine;
mod math;
mod multigrid;
mod population;
mod runge_kutta;
mod sampling;
mod shortcut;
mod solver;
mod stencil;
mod team;

use machine::{Between, Cells, Finish, Machine, Move, Program, Run, Stage, Sum, Table, CHUNK, LANE, MOST, NOWHERE, TOO_MANY};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use shortcut::Shortcut;
use team::Team;

fn wrong(message: &str) -> PyErr {
    PyValueError::new_err(message.to_string())
}

/// The cells and fields of one lattice, and the programs recorded for it.
#[pyclass] // the threads of the Studio server take turns with it
struct Core(Machine);

/// The number of the interface between this package and `lgca/fast`: raised with every change of what they exchange.
const INTERFACE: u32 = 4;

/// More would not fit into the memory anyway; the number of lanes times their width has to stay within `usize`.
const MOST_REGISTERS: usize = 1 << 20;

type Works = Vec<(i32, usize, Vec<usize>, Vec<Option<usize>>, Vec<f64>, u32)>;

#[pymethods]
impl Core {
    /// `identity`: the cells have labels and traits; a table holds them, and there are no numbers of cells per channel.
    #[new]
    #[pyo3(signature = (nodes, channels, exclusion, identity=false))]
    fn new(nodes: usize, channels: usize, exclusion: bool, identity: bool) -> PyResult<Self> {
        let slots = nodes.checked_mul(channels).filter(|_| nodes > 0);
        if slots.is_none_or(|slots| identity && (slots >= population::OUT as usize || channels > 256)) {
            return Err(wrong("the lattice is empty or too large"));
        }
        Ok(Core(if identity { Machine::with_population(nodes, channels) } else { Machine::new(nodes, channels, exclusion) }))
    }

    // ---- cells with labels and traits

    /// The cells: their slots, `node * channels + channel`, and labels; `labels`: how many labels were given so far,
    /// label 0 included.
    fn set_table(&mut self, slots: PyReadonlyArray1<i64>, label: PyReadonlyArray1<i64>, labels: usize, families: usize) -> PyResult<()> {
        let population = self.population()?;
        let (slots, label) = (slots.as_slice()?, label.as_slice()?);
        let most = population.nodes * population.channels;
        if slots.len() != label.len() || labels >= population::OUT as usize
            || slots.iter().any(|&s| s < 0 || s as usize >= most) || label.iter().any(|&l| l < 0 || l as usize >= labels) {
            return Err(wrong("wrong slots or labels"));
        }
        let small = |values: &[i64]| -> Vec<u32> { values.iter().map(|&v| v as u32).collect() };
        population.set_table(&small(slots), &small(label), labels);
        population.families = families;
        population.ancestors.clear();
        Ok(())
    }

    /// The slots and labels of the cells, in the order of their slots.
    #[allow(clippy::type_complexity)]
    fn table<'py>(&mut self, py: Python<'py>) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>)> {
        let p = self.population()?;
        p.begin();
        let slots: Vec<i64> = p.node.iter().zip(&p.channel).map(|(&n, &c)| n as i64 * p.channels as i64 + c as i64).collect();
        let labels: Vec<i64> = p.label.iter().map(|&l| l as i64).collect();
        Ok((slots.into_pyarray(py), labels.into_pyarray(py)))
    }

    /// How many labels and families there have been.
    fn counters(&mut self) -> PyResult<(usize, usize)> {
        let p = self.population()?;
        Ok((p.labels, p.families))
    }

    /// The families from which those descend that were founded since the last call.
    fn new_ancestors<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let ancestors: Vec<i64> = std::mem::take(&mut self.population()?.ancestors).iter().map(|&f| f as i64).collect();
        Ok(ancestors.into_pyarray(py))
    }

    /// A trait, with a value for every label.
    fn add_trait(&mut self) -> PyResult<usize> {
        let p = self.population()?;
        p.add_trait();
        Ok(p.traits.len() - 1)
    }

    fn set_trait(&mut self, index: usize, values: PyReadonlyArray1<f64>) -> PyResult<()> {
        let (values, p) = (values.as_slice()?, self.population()?);
        if index >= p.traits.len() || values.len() != p.labels {
            return Err(wrong("a trait needs one value per label"));
        }
        p.set_trait(index, values);
        Ok(())
    }

    /// The first label whose trait has changed since the last call, and the values from it on.
    fn new_values<'py>(&mut self, py: Python<'py>, index: usize) -> PyResult<(usize, Bound<'py, PyArray1<f64>>)> {
        let p = self.population()?;
        if index >= p.traits.len() {
            return Err(wrong("wrong trait"));
        }
        let (first, values) = p.new_values(index);
        Ok((first, PyArray1::from_slice(py, values)))
    }

    /// Propagation: the slot to which the cells of every slot move, -1 if they leave the lattice.
    fn set_destinations(&mut self, slots: PyReadonlyArray1<i64>) -> PyResult<()> {
        let (slots, p) = (slots.as_slice()?, self.population()?);
        let most = p.nodes * p.channels;
        if slots.len() != most || slots.iter().any(|&s| s < -1 || s >= most as i64) {
            return Err(wrong("wrong slots"));
        }
        p.destinations = slots.iter().map(|&s| if s < 0 { population::OUT } else { s as u32 }).collect();
        Ok(())
    }

    // ---- cells without

    /// Cells as one row per channel, `nodes` numbers each.
    fn set_cells(&mut self, cells: PyReadonlyArray1<i64>) -> PyResult<()> {
        let cells = cells.as_slice()?;
        if cells.len() != self.0.nodes * self.0.channels || self.0.population.is_some() {
            return Err(wrong("wrong number of channels"));
        }
        match &mut self.0.cells {
            Cells::One(own) => own.iter_mut().zip(cells).for_each(|(a, &b)| *a = b as u8),
            Cells::Many(own) => {
                if cells.iter().any(|&c| c < 0 || c as f64 > MOST) {
                    return Err(wrong("a channel holds too many cells, or fewer than none"));
                }
                own.iter_mut().zip(cells).for_each(|(a, &b)| *a = b as i32)
            }
        }
        Ok(())
    }

    fn set_flags(&mut self, cells: PyReadonlyArray1<u8>) -> PyResult<()> {
        let cells = cells.as_slice()?;
        match &mut self.0.cells {
            Cells::One(own) if own.len() == cells.len() => own.copy_from_slice(cells),
            _ => return Err(wrong("wrong number of channels")),
        }
        Ok(())
    }

    fn cells<'py>(&self, py: Python<'py>) -> Py<PyAny> {
        match &self.0.cells {
            Cells::One(own) => PyArray1::from_slice(py, own).into_any().unbind(),
            Cells::Many(own) => PyArray1::from_slice(py, own).into_any().unbind(),
        }
    }

    fn measure<'py>(&self, py: Python<'py>) -> (Bound<'py, PyArray1<f64>>, usize) {
        let (totals, occupied) = self.0.measure();
        (totals.into_pyarray(py), occupied)
    }

    /// A new array with one value per node, or with a single value; or (0) with a value per cell of a version of the table.
    fn add_global(&mut self, size: usize) -> PyResult<usize> {
        if size > 1 && size != self.0.nodes {
            return Err(wrong("wrong number of nodes"));
        }
        self.0.globals.push(vec![0.0; size]);
        self.0.sizes.push(size);
        Ok(self.0.globals.len() - 1)
    }

    fn set_global(&mut self, index: usize, values: PyReadonlyArray1<f64>) -> PyResult<()> {
        let values = values.as_slice()?;
        match self.0.globals.get_mut(index) {
            Some(own) if own.len() == values.len() => own.copy_from_slice(values),
            _ => return Err(wrong("wrong global")),
        }
        Ok(())
    }

    fn global_values<'py>(&self, py: Python<'py>, index: usize) -> PyResult<Bound<'py, PyArray1<f64>>> {
        self.0.globals.get(index).map(|g| PyArray1::from_slice(py, g)).ok_or_else(|| wrong("wrong global"))
    }

    /// Neighbours: rows (direction, to, from, length).
    fn add_table(&mut self, directions: usize, runs: PyReadonlyArray2<i64>) -> PyResult<usize> {
        if runs.as_array().ncols() != 4 {
            return Err(wrong("wrong runs"));
        }
        let mut table = vec![vec![]; directions];
        for row in runs.as_array().rows() {
            let run = self.run(row[1], row[2], row[3])?;
            table.get_mut(row[0] as usize).ok_or_else(|| wrong("wrong direction"))?.push(run);
        }
        self.0.tables.push(Table::new(table, self.0.nodes).ok_or_else(|| wrong("two neighbours in one direction"))?);
        Ok(self.0.tables.len() - 1)
    }

    /// Propagation: rows (channel, to, channel of origin, from, length).
    fn set_moves(&mut self, runs: PyReadonlyArray2<i64>) -> PyResult<()> {
        if runs.as_array().ncols() != 5 {
            return Err(wrong("wrong runs"));
        }
        let mut moves = vec![vec![]; self.0.channels];
        for row in runs.as_array().rows() {
            let run = self.run(row[1], row[3], row[4])?;
            if row[2] < 0 || row[2] as usize >= self.0.channels {
                return Err(wrong("wrong channel"));
            }
            moves.get_mut(row[0] as usize).ok_or_else(|| wrong("wrong channel"))?.push((row[2] as usize, run));
        }
        self.0.moves = moves.into_iter().map(|runs| Move::new(runs, self.0.nodes)).collect();
        Ok(())
    }

    /// `instead_of`: the number of a program that is not needed any more. `stages`: for every stage the work before it,
    /// `(code, table, inputs, outputs, weights, stream of random numbers)`, its code, and what it goes through. `sums`: the sums over neighbours
    /// that the code asks for by their number, `(table, weights)`. `finish`: what the program leaves in the table of
    /// cells, `(version, alive, channel, traits)`.
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn add_program(&mut self, stages: Vec<(Works, PyReadonlyArray1<i32>, usize)>, constants: Vec<f64>,
                   registers: usize, commits: Vec<(usize, usize)>, sums: Vec<(usize, Vec<f64>)>, instead_of: Option<usize>,
                   finish: Option<(usize, Option<usize>, Option<usize>, Vec<(usize, usize)>)>) -> PyResult<usize> {
        if constants.len() > registers || registers > MOST_REGISTERS {
            return Err(wrong("wrong number of registers"));
        }
        let m = &self.0;
        let sums: Vec<Sum> = sums.into_iter().map(|(table, weights)| Sum { table, weights }).collect();
        if sums.iter().any(|sum| m.tables.get(sum.table).is_none_or(|t| t.directions() != sum.weights.len())) {
            return Err(wrong("a sum over the neighbours does not fit the lattice"));
        }
        let (mut checked, mut moves, mut versions) = (vec![], false, 1);
        // the cells of identity-based models are in a table, where empty nodes cost nothing
        let mut shortcuts = if m.population.is_some() { vec![] } else { vec![Shortcut::new(0.0)] };
        if matches!(m.cells, Cells::One(_)) && !shortcuts.is_empty() {
            shortcuts.push(Shortcut::new(1.0));
        }
        let mut known = vec![];
        // for every global with a value per cell, the version of the table for which it was written last
        let mut filled = vec![0; m.globals.len()];
        for (before, code, over) in stages {
            let mut works = vec![];
            for (kind, table, inputs, outputs, weights, stream) in before {
                let outputs: Vec<usize> = outputs.into_iter().map(|o| o.unwrap_or(NOWHERE)).collect();
                versions += (kind == 9) as usize;
                let work = Between { code: kind, table, inputs, outputs, weights, stream: stream as u64 };
                if !fits(&work, m, versions - (kind == 9) as usize, &filled) {
                    return Err(wrong("a step between two stages does not fit the lattice"));
                }
                for &at in work.outputs.iter().filter(|&&at| kind >= 6 && at != NOWHERE) {
                    filled[at] = table;
                }
                works.push(work);
            }
            let code = code.as_slice()?.to_vec();
            let mut stores = vec![];
            if over >= 1 && (over > versions || m.population.is_none()) {
                return Err(wrong("wrong version of the table of cells"));
            }
            check(&code, m, &sums, constants.len()..registers, over, &filled, &mut stores).ok_or_else(|| wrong("malformed program"))?;
            for &at in stores.iter().filter(|_| over > 0) {
                filled[at] = over;
            }
            moves |= over == 0 && writes_cells(&code);
            let mut short = [None, None];
            for (short, shortcut) in short.iter_mut().zip(&mut shortcuts) {
                *short = shortcut.stage(&code, &constants, registers, &mut known);
            }
            checked.push(Stage { before: works, code, over, stores, short });
        }
        if commits.iter().any(|&(a, b)| m.size(a) != Some(m.nodes) || m.size(b) != Some(m.nodes)) {
            return Err(wrong("wrong global"));
        }
        let mut ends: Vec<usize> = commits.iter().flat_map(|&(a, b)| [a, b]).collect();
        ends.sort();
        if ends.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(wrong("a global takes part in the end of a step twice"));
        }
        if finish.is_some() != m.population.is_some() {
            return Err(wrong("wrong end of a step"));
        }
        let finish = finish.map(|(version, alive, channel, traits)| Finish { version, alive, channel, traits });
        if let Some(finish) = &finish {
            let traits = m.population.as_ref().map_or(0, |p| p.traits.len());
            if finish.version != versions || versions > 1 && finish.channel.is_none() || finish.traits.iter().any(|&(t, _)| t >= traits) || [finish.alive, finish.channel].into_iter()
                .flatten().chain(finish.traits.iter().map(|&(_, g)| g)).any(|g| m.size(g) != Some(0) || filled[g] != versions) {
                return Err(wrong("wrong end of a step of cells"));
            }
        }
        let program = Program { stages: checked, constants, registers, known, sums, commits, finish, moves };
        self.0.forget_constants();
        match instead_of {
            Some(index) if index < self.0.programs.len() => {
                self.0.programs[index] = program;
                Ok(index)
            }
            _ => {
                self.0.programs.push(program);
                Ok(self.0.programs.len() - 1)
            }
        }
    }

    /// Up to `steps` time steps with one program: how many were made, and the guard that stopped the run or -1. After a
    /// tenth of a second it returns, too, so that Python can deal with signals; other threads run in the meantime.
    /// `threads`: how many threads share the work, which does not change the result.
    #[pyo3(signature = (program, seed, first, steps, propagate, threads=1))]
    #[allow(clippy::too_many_arguments)]
    fn run_program(&mut self, py: Python<'_>, program: usize, seed: u64, first: u64, steps: u64, propagate: bool, threads: usize) -> PyResult<(u64, i32)> {
        let machine = &mut self.0;
        let ready = match &machine.population {
            Some(p) => p.destinations.len() == p.nodes * p.channels,
            None => machine.moves.len() == machine.channels,
        };
        if program >= machine.programs.len() || propagate && !ready {
            return Err(wrong("wrong program"));
        }
        let most = machine.nodes.max(machine.population.as_ref().map_or(0, |p| p.len(1))).div_ceil(CHUNK);
        py.detach(|| Team::with(threads.min(most), |team| {
            let started = std::time::Instant::now();
            for done in 0..steps {
                if let Some(guard) = machine.step(program, seed, first + done, propagate, team) {
                    return Ok((done, guard));
                }
                if started.elapsed().as_millis() > 100 {
                    return Ok((done + 1, -1));
                }
            }
            Ok((steps, -1))
        }))
    }
}

impl Core {
    fn run(&self, to: i64, from: i64, len: i64) -> PyResult<Run> {
        let nodes = self.0.nodes as i64;
        if to < 0 || from < 0 || len < 0 || len > nodes || to > nodes - len || from > nodes - len {
            return Err(wrong("a run leaves the lattice"));
        }
        Ok(Run { to: to as usize, from: from as usize, len: len as usize })
    }

    fn population(&mut self) -> PyResult<&mut population::Population> {
        self.0.population.as_mut().ok_or_else(|| wrong("the cells of this model have no labels"))
    }
}

/// Whether the globals that a step between two stages reads and writes are there, and different ones, of the right kind.
fn fits(work: &Between, m: &Machine, versions: usize, filled: &[usize]) -> bool {
    let (inputs, outputs) = (&work.inputs[..], &work.outputs[..]);
    let per_node = |g: usize| m.size(g) == Some(m.nodes);
    let per_cell = |g: usize| m.size(g) == Some(0) && filled[g] == work.table;
    if inputs.iter().any(|g| outputs.contains(g)) || work.table > if m.population.is_some() { versions } else { 0 } {
        return false;
    }
    let channels = m.population.as_ref().map_or(0, |p| p.channels);
    let nodes_out = |number: usize| outputs.len() == number && outputs.iter().all(|&g| g == NOWHERE || per_node(g));
    let cells_out = |number: usize| outputs.len() == number && outputs.iter().all(|&g| g == NOWHERE || m.size(g) == Some(0));
    match (work.code, inputs) {
        (1..=3, &[a]) => outputs.len() == 1 && m.size(outputs[0]) == Some(1) && if work.table > 0 { per_cell(a) } else { per_node(a) },
        _ if work.table == 0 => false,
        (4, &[a, b]) => per_cell(a) && per_cell(b) && nodes_out(channels),
        (5, &[a]) => per_cell(a) && nodes_out(1) && outputs[0] != NOWHERE,
        (6, &[a, b]) => per_cell(a) && per_node(b) && cells_out(1),
        (7, &[a, b]) => per_cell(a) && per_node(b) && cells_out(2),
        (8, _) => (2..=65).contains(&inputs.len()) && inputs.iter().all(|&g| per_cell(g)) && cells_out(1) && work.weights.len() == 1,
        (9, &[a]) => per_cell(a) && outputs.is_empty() && work.table == versions,
        (10, &[a, b]) => per_cell(a) && per_cell(b) && cells_out(1),
        _ => false,
    }
}

fn writes_cells(code: &[i32]) -> bool {
    let mut at = 0;
    while at < code.len() {
        if code[at] == 3 {
            return true;
        }
        at += 3 + (code[at + 1] + code[at + 2]) as usize;
    }
    false
}

/// Every instruction is known, has the operands it needs and stays within the registers and arrays; it writes only to
/// the registers in `free`, those behind the constants. The globals that the code writes are added to `stores`; it does
/// not read values of theirs that belong to other nodes or cells, because their blocks may run at the same time.
fn check(code: &[i32], machine: &Machine, sums: &[Sum], free: std::ops::Range<usize>, over: usize, filled: &[usize], stores: &mut Vec<usize>) -> Option<()> {
    let mut at = 0;
    let mut elsewhere = vec![]; // the globals that are read at other entries
    let mut loops = vec![]; // where the code that may be repeated begins
    while at < code.len() {
        let (operation, outs, ins) = (code[at], usize::try_from(*code.get(at + 1)?).ok()?, usize::try_from(*code.get(at + 2)?).ok()?);
        let operands = code.get(at + 3..at + 3 + outs + ins)?;
        at += 3 + outs + ins;
        let (out, mut input) = operands.split_at(outs);
        let index = input.first().copied().unwrap_or(-1);
        let shape = match operation {
            0 | 1 => outs == 1 && ins == 1,
            5 => outs == 1 && ins == 0,
            2 | 3 => outs == 0 && ins == 2,
            96 => over == 0 && outs == 1 && ins == 2,
            6..=9 => over > 0 && outs == 1 && ins == 1,
            4 => outs == 0 && ins == 2,
            10..=28 => outs == 1 && ins == 1,
            40..=56 => outs == 1 && ins == 2,
            60 => outs == 1 && ins == 3,
            61 => outs == 1 && ins >= 1,
            62 => outs == 1 && ins >= 2,
            80 => outs == 1 && ins == 0,
            81 | 94 => outs == 1 && ins <= 1,
            95 => outs == 1 && (1..=2).contains(&ins),
            93 => outs == 1 && (2..=257).contains(&ins),
            91 => outs == 2 && ins == 1,
            92 => outs == 0 && ins == 6,
            82 => outs == 1 && ins == 2,
            83 => outs == 1 && ins == 1,
            90 => outs == 1 && ins == 3,
            97 => outs == 0 && ins == 1,
            84 | 86 => (1..=512).contains(&outs) && ins == 1,
            88 => (1..=64).contains(&outs) && ins == outs + 1,
            85 | 87 | 89 => (1..=512).contains(&outs) && ins == outs + 1,
            _ => false,
        };
        let size = usize::try_from(index).ok().and_then(|g| machine.size(g));
        let version = || filled[index as usize]; // of the cells for which the global has values
        let traits = machine.population.as_ref().map_or(0, |p| p.traits.len());
        let known = match operation {
            0 | 3 => over == 0 && (0..machine.channels as i32).contains(&index),
            1 => size == Some(1) || if over > 0 { size == Some(0) && version() == over } else { size == Some(machine.nodes) },
            2 => size == Some(if over > 0 { 0 } else { machine.nodes }),
            6 => (0..4).contains(&index) && (index > 0 || over == 1),
            7 => over == 1 && usize::try_from(index).is_ok_and(|t| t < traits),
            8 => size == Some(machine.nodes),
            96 => size == Some(machine.nodes) && input.get(1).is_some_and(|&k| (0..sums.len() as i32).contains(&k)),
            9 => size == Some(0) && (version() == over || version() + 1 == over),
            97 => index >= 0,
            91 => loops.is_empty(), // one count of the repetitions
            92 => loops.pop().is_some_and(|start: usize| (at - 3 - outs - ins).checked_sub(start) == usize::try_from(index).ok()),
            _ => true,
        };
        match operation {
            2 => stores.push(index as usize),
            8 | 9 | 96 => elsewhere.push(index as usize),
            91 => loops.push(at),
            _ => (),
        }
        if operation < 5 || (6..=9).contains(&operation) || operation == 92 {
            input = &input[1.min(ins)..];
        } else if matches!(operation, 96 | 97) {
            input = &[];
        }
        let written = if operation == 92 { &input[..input.len().min(2)] } else { out };
        let read = if operation == 92 { &input[written.len()..] } else { input };
        let inside = |r: &i32| usize::try_from(*r).is_ok_and(|r| r < free.end);
        let one_each = |(k, r): (usize, &i32)| usize::try_from(*r).is_ok_and(|r| free.contains(&r)) && !read.contains(r) && !written[..k].contains(r);
        if !(shape && known && read.iter().all(inside) && written.iter().enumerate().all(one_each)) {
            return None;
        }
    }
    (loops.is_empty() && !elsewhere.iter().any(|global| stores.contains(global))).then_some(())
}

/// `(x, iterations, converged)` for the matrix (CSR) times x = right, from `start`.
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn conjugate_gradients<'py>(py: Python<'py>, starts: PyReadonlyArray1<i32>, columns: PyReadonlyArray1<i32>, values: PyReadonlyArray1<f64>,
                            inverse_diagonal: PyReadonlyArray1<f64>, right: PyReadonlyArray1<f64>, start: PyReadonlyArray1<f64>,
                            tolerance: f64, most: usize) -> PyResult<(Bound<'py, PyArray1<f64>>, usize, bool)> {
    let matrix = solver::Matrix { starts: starts.as_slice()?, columns: columns.as_slice()?, values: values.as_slice()? };
    let (inverse, right, mut x) = (inverse_diagonal.as_slice()?, right.as_slice()?, start.as_slice()?.to_vec());
    if !matrix.fits(right.len()) || inverse.len() != right.len() || x.len() != right.len() {
        return Err(wrong("the matrix does not fit the vectors"));
    }
    let (count, converged) = solver::conjugate_gradients(&matrix, inverse, right, &mut x, tolerance, most);
    Ok((x.into_pyarray(py), count, converged))
}

/// How many threads can run at the same time: the processors that the system allows this process to use.
#[pyfunction]
fn cores() -> usize {
    if cfg!(target_family = "wasm") { 1 } else { std::thread::available_parallelism().map_or(1, |n| n.get()) }
}

#[cfg(feature = "profile")]
#[pyfunction]
fn profile() -> Vec<(u64, u64)> {
    machine::PROFILE.with(|p| std::mem::replace(&mut *p.borrow_mut(), vec![(0, 0); 100]))
}

#[pymodule]
fn lgca_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("LANE", LANE)?;
    m.add("TOO_MANY", TOO_MANY)?;
    m.add("INTERFACE", INTERFACE)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(cores, m)?)?;
    m.add_function(wrap_pyfunction!(conjugate_gradients, m)?)?;
    #[cfg(feature = "profile")]
    m.add_function(wrap_pyfunction!(profile, m)?)?;
    m.add_function(wrap_pyfunction!(field::exchange, m)?)?;
    m.add_class::<field::FieldSolver>()?;
    m.add_class::<field::Snapshot>()?;
    m.add_class::<Core>()
}
