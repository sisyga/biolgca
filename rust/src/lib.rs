//! The compiled core of biolgca: a small machine that runs recorded rules node by node (`lgca/fast`).

mod field;
mod machine;
mod math;
mod multigrid;
mod runge_kutta;
mod sampling;
mod solver;
mod stencil;

use machine::{Between, Cells, Machine, Program, Run, Stage, Table, LANE, MOST, TOO_MANY};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn wrong(message: &str) -> PyErr {
    PyValueError::new_err(message.to_string())
}

/// The cells and fields of one lattice, and the programs recorded for it.
#[pyclass] // the threads of the Studio server take turns with it
struct Core(Machine);

#[pymethods]
impl Core {
    #[new]
    fn new(nodes: usize, channels: usize, exclusion: bool) -> Self {
        Core(Machine::new(nodes, channels, exclusion))
    }

    /// Cells as one row per channel, `nodes` numbers each.
    fn set_cells(&mut self, cells: PyReadonlyArray1<i64>) -> PyResult<()> {
        let cells = cells.as_slice()?;
        if cells.len() != self.0.nodes * self.0.channels {
            return Err(wrong("wrong number of channels"));
        }
        match &mut self.0.cells {
            Cells::One(own) => own.iter_mut().zip(cells).for_each(|(a, &b)| *a = b as u8),
            Cells::Many(own) => {
                if cells.iter().any(|&c| c as f64 > MOST) {
                    return Err(wrong("a channel holds too many cells"));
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

    /// A new array with one value per node, or with a single value.
    fn add_global(&mut self, size: usize) -> PyResult<usize> {
        if size != 1 && size != self.0.nodes {
            return Err(wrong("wrong number of nodes"));
        }
        self.0.globals.push(vec![0.0; size]);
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
        let mut table = Table { directions: vec![vec![]; directions] };
        for row in runs.as_array().rows() {
            let run = self.run(row[1], row[2], row[3])?;
            table.directions.get_mut(row[0] as usize).ok_or_else(|| wrong("wrong direction"))?.push(run);
        }
        self.0.tables.push(table);
        Ok(self.0.tables.len() - 1)
    }

    /// Propagation: rows (channel, to, channel of origin, from, length).
    fn set_moves(&mut self, runs: PyReadonlyArray2<i64>) -> PyResult<()> {
        let mut moves = vec![vec![]; self.0.channels];
        for row in runs.as_array().rows() {
            let run = self.run(row[1], row[3], row[4])?;
            if row[2] < 0 || row[2] as usize >= self.0.channels {
                return Err(wrong("wrong channel"));
            }
            moves.get_mut(row[0] as usize).ok_or_else(|| wrong("wrong channel"))?.push((row[2] as usize, run));
        }
        self.0.moves = moves;
        Ok(())
    }

    /// `instead_of`: the number of a program that is not needed any more. `stages`: for every stage the work before it, `(code, table, input, output, weights)`, and its code.
    #[allow(clippy::type_complexity)]
    fn add_program(&mut self, stages: Vec<(Vec<(i32, usize, usize, usize, Vec<f64>)>, PyReadonlyArray1<i32>)>, constants: Vec<f64>,
                   registers: usize, commits: Vec<(usize, usize)>, instead_of: Option<usize>) -> PyResult<usize> {
        if constants.len() > registers {
            return Err(wrong("too few registers"));
        }
        let m = &self.0;
        let mut checked = vec![];
        for (before, code) in stages {
            let mut works = vec![];
            for (kind, table, input, output, weights) in before {
                let size = |g: usize| m.globals.get(g).map(|g| g.len()).unwrap_or(0);
                let fits = size(input) == m.nodes && input != output && if kind == 0 {
                    size(output) == m.nodes && m.tables.get(table).is_some_and(|t| t.directions.len() == weights.len())
                } else {
                    size(output) == 1
                };
                if !fits {
                    return Err(wrong("a step between two stages does not fit the lattice"));
                }
                works.push(Between { code: kind, table, input, output, weights });
            }
            let code = code.as_slice()?.to_vec();
            check(&code, m, registers).ok_or_else(|| wrong("malformed program"))?;
            checked.push(Stage { before: works, code });
        }
        if commits.iter().any(|&(a, b)| a >= m.globals.len() || b >= m.globals.len() || m.globals[a].len() != m.globals[b].len()) {
            return Err(wrong("wrong global"));
        }
        let program = Program { stages: checked, constants, registers, commits };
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

    /// Up to `steps` time steps with one program: how many were made, and the guard that stopped the run or -1.
    fn run_program(&mut self, program: usize, seed: u64, first: u64, steps: u64, propagate: bool) -> PyResult<(u64, i32)> {
        if program >= self.0.programs.len() || propagate && self.0.moves.len() != self.0.channels {
            return Err(wrong("wrong program"));
        }
        for done in 0..steps {
            if let Some(guard) = self.0.step(program, seed, first + done, propagate) {
                return Ok((done, guard));
            }
        }
        Ok((steps, -1))
    }
}

impl Core {
    fn run(&self, to: i64, from: i64, len: i64) -> PyResult<Run> {
        let nodes = self.0.nodes as i64;
        if to < 0 || from < 0 || len < 0 || to + len > nodes || from + len > nodes {
            return Err(wrong("a run leaves the lattice"));
        }
        Ok(Run { to: to as usize, from: from as usize, len: len as usize })
    }
}

/// Every instruction is known, has the operands it needs and stays within the registers and arrays.
fn check(code: &[i32], machine: &Machine, registers: usize) -> Option<()> {
    let mut at = 0;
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
            4 => outs == 0 && ins == 2,
            10..=28 => outs == 1 && ins == 1,
            40..=56 => outs == 1 && ins == 2,
            60 => outs == 1 && ins == 3,
            61 => outs == 1 && ins >= 1,
            80 | 81 => outs == 1 && ins == 0,
            82 => outs == 1 && ins == 2,
            83 => outs == 1 && ins == 1,
            90 => outs == 1 && ins == 3,
            84 | 86 => (1..=512).contains(&outs) && ins == 1,
            88 => (1..=64).contains(&outs) && ins == outs + 1,
            85 | 87 | 89 => (1..=512).contains(&outs) && ins == outs + 1,
            _ => false,
        };
        let known = match operation {
            0 | 3 => (0..machine.channels as i32).contains(&index),
            1 => usize::try_from(index).is_ok_and(|g| g < machine.globals.len()),
            2 => usize::try_from(index).is_ok_and(|g| machine.globals.get(g).is_some_and(|g| g.len() == machine.nodes)),
            _ => true,
        };
        if operation < 5 {
            input = &input[1.min(ins)..];
        }
        let inside = |r: &i32| usize::try_from(*r).is_ok_and(|r| r < registers);
        if !(shape && known && out.iter().all(inside) && input.iter().all(inside) && out.iter().all(|o| !input.contains(o))) {
            return None;
        }
    }
    Some(())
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

#[cfg(feature = "profile")]
#[pyfunction]
fn profile() -> Vec<(u64, u64)> {
    machine::PROFILE.with(|p| std::mem::replace(&mut *p.borrow_mut(), vec![(0, 0); 100]))
}

#[pymodule]
fn lgca_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("LANE", LANE)?;
    m.add("TOO_MANY", TOO_MANY)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(conjugate_gradients, m)?)?;
    #[cfg(feature = "profile")]
    m.add_function(wrap_pyfunction!(profile, m)?)?;
    m.add_function(wrap_pyfunction!(field::exchange, m)?)?;
    m.add_class::<field::FieldSolver>()?;
    m.add_class::<field::Snapshot>()?;
    m.add_class::<Core>()
}
