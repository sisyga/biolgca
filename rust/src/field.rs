//! Fields with an equation (the `pde` operator, `lgca/fields.py`): one implicit step, or the steady state.
//!
//! A `FieldSolver` belongs to one operator. Python gives it the matrix of the equation, which `fields.py` assembles,
//! and the numbers of the globals of a `Core` that hold the field and what the cells add and take up
//! (`lgca/fast/fields.py`). It solves the same discrete equation as `PDEOperator`, to the same tolerances. It has no
//! errors of its own: where it cannot go on it says so, and `PDEOperator` repeats the step and explains what is wrong.

use numpy::PyReadonlyArray1;
use pyo3::prelude::*;

use crate::machine::Machine;
use crate::multigrid::Multigrid;
use crate::runge_kutta::{self, Stages, RK23, RK45};
use crate::solver::{self, Chain, Chebyshev, Space};
use crate::team::Team;
use crate::stencil::{dot, largest, total, usable, widest, Stencil};
use crate::{wrong, Core};

// of Newton's method, as in fields.py
const MIN_STEP: f64 = 1.0 / (1u64 << 60) as f64;
const SHORT_STEP: f64 = 1.0 / 1024.0;
const ARMIJO: f64 = 1e-4;
const ETA_MAX: f64 = 0.1;
const ROUNDING: f64 = 32.0 * f64::EPSILON;
const HELD: f64 = 0.1; // see `scale`
const SETTLED: f64 = 1e-12; // a correction that is lost in the rounding of the field, relative to its largest value
/// The first correction is solved to this fraction of the residual: the next one corrects it anyway.
const ETA_FIRST: f64 = 1e-3;
/// If an iteration of the Chebyshev method reduces the residual by less than this factor (its logarithm), multigrid
/// takes less time.
const SLOW: f64 = 0.25;

/// How the linear systems are solved.
enum Method {
    Nodes,       // no transport: every node has an equation of its own
    Line(Chain), // elimination
    Lattice { wanted: Option<Iteration>, used: Iteration, chebyshev: Option<Box<Chebyshev>>, multigrid: Option<Box<Multigrid>> },
}

#[derive(Clone, Copy, PartialEq)]
enum Iteration {
    Gradients, // conjugate gradients with the diagonal as preconditioner
    Chebyshev,
    Multigrid,
    Stabilized, // for a matrix that is not symmetric, as a flow makes it
}

/// Uptake by the cells that saturates: `w c^n / (K^n + c^n)` per node.
struct Hill<'a> {
    weights: &'a [f64],
    k: f64,
    n: f64,
}

/// Reactions, as a program in a machine of their own: from the field to their production and loss rate.
struct Reaction<'a> {
    machine: &'a mut Machine,
    program: usize,
    step: u64,
    field: usize,
    made: usize,
    lost: usize,
}

impl Reaction<'_> {
    /// Leaves production and loss rate in the machine; false if they are not finite or negative.
    fn evaluate(&mut self, c: &[f64]) -> bool {
        self.machine.globals[self.field].copy_from_slice(c);
        self.machine.step(self.program, 0, self.step, false, &Team::alone()).is_none()
            && usable(&self.machine.globals[self.made]) && usable(&self.machine.globals[self.lost])
    }
}

/// The equation `F(c) = base c + scale (L + sum r_k(c)) c - right - scale p(c) = 0` of a step or a steady state.
struct Equation<'a, 'm> {
    matrix: &'a Stencil<f64>,
    base: &'a [f64],
    around: &'a [f64],
    scale: f64,
    right: &'a [f64],
    loss: &'a [f64],
    hills: &'a [Hill<'a>],
    reaction: Option<&'a mut Reaction<'m>>,
}

/// The equation at some c.
#[derive(Default)]
struct Point {
    c: Vec<f64>,
    f: Vec<f64>,
    lost: Vec<f64>,     // the total loss rate
    slope: Vec<f64>,    // L and the derivative of the saturating uptake
    made: Vec<f64>,     // production and loss rate of the reactions
    reacted: Vec<f64>,
    norm: f64,
    rounding: bool,     // f is as small as rounding makes it
}

impl Point {
    fn new(size: usize) -> Self {
        let zeros = || vec![0.0; size];
        Point { c: zeros(), f: zeros(), lost: zeros(), slope: zeros(), made: zeros(), reacted: zeros(), norm: 0.0, rounding: false }
    }
}

/// `c^(n-1) / (K^n + c^n)`, and `K^n / (K^n + c^n)`; `power(y)` is `y^(n-1)`, taken of numbers up to 1 only.
#[inline(always)]
fn hill(c: f64, k: f64, power: impl Fn(f64) -> f64) -> (f64, f64) {
    let small = c <= k;
    let y = if small { c / k } else { k / c };
    let last = power(y);
    let whole = last * y;
    let share = 1.0 / (1.0 + whole);
    if small { (last * share / k, share) } else { (share / c, whole * share) }
}

impl Hill<'_> {
    /// Adds the loss rate at `c`, and to `slope` the derivative of the uptake if that is wanted.
    #[inline(always)]
    fn add<const SLOPE: bool>(&self, c: &[f64], lost: &mut [f64], slope: &mut [f64]) {
        let (k, n) = (self.k, self.n);
        let nodes = c.iter().zip(self.weights).zip(lost.iter_mut().zip(slope));
        macro_rules! add {
            ($power:expr) => {
                for ((&c, &w), (l, s)) in nodes {
                    let (rate, rest) = hill(c, k, $power);
                    *l += w * rate;
                    if SLOPE {
                        *s += w * n * rate * rest;
                    }
                }
            };
        }
        if n == 1.0 {
            for ((&c, &w), (l, s)) in nodes {
                let rate = 1.0 / (k + c);
                *l += w * rate;
                if SLOPE {
                    *s += w * rate * (k * rate);
                }
            }
        } else if n == 2.0 {
            add!(#[inline(always)] |y| y)
        } else if n == 3.0 {
            add!(#[inline(always)] |y| y * y)
        } else if n == 4.0 {
            add!(#[inline(always)] |y| y * y * y)
        } else {
            for ((&c, &w), (l, s)) in nodes {
                if w > 0.0 { // powers take time
                    let (rate, rest) = hill(c, k, |y| y.powf(n - 1.0));
                    *l += w * rate;
                    if SLOPE {
                        *s += w * n * rate * rest;
                    }
                }
            }
        }
    }
}

impl Equation<'_, '_> {
    /// Everything at `p.c`; false if something is not a finite number.
    fn evaluate(&mut self, p: &mut Point) -> bool {
        self.matrix.apply(self.base, &p.c, &mut p.f);
        p.lost.copy_from_slice(self.loss);
        p.slope.copy_from_slice(self.loss);
        for term in self.hills {
            widest(#[inline(always)] || term.add::<true>(&p.c, &mut p.lost, &mut p.slope));
        }
        if let Some(reaction) = &mut self.reaction {
            if !reaction.evaluate(&p.c) {
                return false;
            }
            p.made.copy_from_slice(&reaction.machine.globals[reaction.made]);
            p.reacted.copy_from_slice(&reaction.machine.globals[reaction.lost]);
            for (l, &r) in p.lost.iter_mut().zip(&p.reacted) {
                *l += r;
            }
        }
        let scale = self.scale;
        p.rounding = widest(#[inline(always)] || {
            let mut above = 0u64;
            for (((((f, &c), &lost), &made), &right), &base) in
                p.f.iter_mut().zip(&p.c).zip(&p.lost).zip(&p.made).zip(self.right).zip(self.base) {
                let (transport, loss, source) = (*f, scale * lost * c, right + scale * made);
                *f = transport + loss - source;
                above |= !(f.abs() <= ROUNDING * ((2.0 * base * c - transport).abs() + loss + source.abs())) as u64;
            }
            above == 0
        });
        p.norm = dot(&p.f, &p.f).sqrt();
        p.norm.is_finite()
    }

    /// The derivative `d` of the loss per node, floored where a reaction enhances itself (`_FieldEquation.derivative`
    /// says why). `anti`: 1 where F falls as c rises. None if a reaction fails, else whether the floor is active.
    fn derivative(&mut self, p: &Point, d: &mut [f64], anti: &mut [f64], shifted: &mut Vec<f64>) -> Option<bool> {
        d.copy_from_slice(&p.slope);
        let Some(reaction) = &mut self.reaction else { return Some(false) };
        let typical = p.c.iter().cloned().fold(0.0, f64::max);
        let least = if typical > 0.0 { 1e-3 * typical } else { 1.0 };
        let relative = f64::EPSILON.sqrt();
        shifted.clear();
        shifted.extend(p.c.iter().map(|&c| c + relative * c.max(least)));
        if !reaction.evaluate(shifted) {
            return None;
        }
        let (made, lost) = (&reaction.machine.globals[reaction.made], &reaction.machine.globals[reaction.lost]);
        let mut active = false;
        for i in 0..d.len() {
            let (c, rate) = (p.c[i], p.reacted[i]);
            let step = relative * c.max(least);
            let made_slope = (made[i] - p.made[i]) / step;
            let lost_slope = rate + c * ((lost[i] - rate) / step);
            let slope = lost_slope - made_slope;
            let floored = (made_slope > 0.0 || lost_slope < 0.0) && slope < rate;
            let margin = (self.base[i] - self.around[i]).max(0.0) / self.scale;
            anti[i] = (floored && margin + d[i] + slope <= 0.0) as u64 as f64;
            active |= floored;
            d[i] += if floored { rate } else { slope };
        }
        Some(active)
    }

    /// What the cells take up in total if the field is `shift` higher.
    fn uptake(&self, c: &[f64], shift: f64, spare: &mut (Vec<f64>, Vec<f64>, Vec<f64>)) -> f64 {
        let (shifted, lost, slope) = spare;
        shifted.clear();
        shifted.extend(c.iter().map(|&c| (c + shift).max(0.0)));
        lost.clear();
        lost.extend_from_slice(self.loss);
        slope.resize(c.len(), 0.0);
        for term in self.hills {
            widest(#[inline(always)] || term.add::<false>(shifted, lost, slope));
        }
        self.scale * dot(shifted, lost)
    }

    /// Shift c until uptake and production balance in total (`PDEOperator._balance`), for a steady field that only
    /// the cells remove; None if they do not for any shift.
    fn balance(&self, c: &mut [f64], rtol: f64, spare: &mut (Vec<f64>, Vec<f64>, Vec<f64>)) -> Option<()> {
        let goal = total(self.right);
        let mut excess = |shift: f64| self.uptake(c, shift, spare) - goal;
        let now = excess(0.0);
        if now.abs() <= rtol * goal {
            return Some(());
        }
        let (mut low, mut high, mut below, mut above);
        if now > 0.0 {
            low = -c.iter().cloned().fold(f64::INFINITY, f64::min);
            (high, above) = (0.0, now);
            below = excess(low);
            if below >= 0.0 {
                c.iter_mut().for_each(|c| *c = (*c + low).max(0.0));
                return Some(());
            }
        } else {
            (low, below) = (0.0, now);
            let top = self.base.iter().cloned().fold(f64::MIN_POSITIVE, f64::max);
            high = c.iter().cloned().fold(0.0, f64::max).max(self.right.iter().cloned().fold(0.0, f64::max) / top).max(1e-12);
            above = excess(high);
            for _ in 0..200 {
                if above >= 0.0 {
                    break;
                }
                (low, below) = (high, above);
                high *= 2.0;
                above = excess(high);
            }
            if !(above >= 0.0) {
                return None;
            }
        }
        // the start of the iteration only, so a rough answer will do: regula falsi (Illinois)
        let mut shift = high;
        let mut side = 0;
        for _ in 0..60 {
            shift = low + (high - low) * below / (below - above);
            let now = excess(shift);
            if now.abs() <= 1e-4 * goal || !(high - low > 1e-12 * high.abs()) {
                break;
            }
            if now < 0.0 {
                (low, below) = (shift, now);
                above *= if side == -1 { 0.5 } else { 1.0 };
                side = -1;
            } else {
                (high, above) = (shift, now);
                below *= if side == 1 { 0.5 } else { 1.0 };
                side = 1;
            }
        }
        c.iter_mut().for_each(|c| *c = (*c + shift).max(0.0));
        shift.is_finite().then_some(())
    }
}

/// The change of a field in time, `production + p(c) - (L + sum r_k(c)) c - matrix c`, for the explicit methods.
struct Change<'a, 'm> {
    matrix: &'a Stencil<f64>,
    base: &'a [f64],
    production: &'a [f64],
    loss: &'a [f64],
    hills: Vec<Hill<'a>>,
    reaction: Option<Reaction<'m>>,
    here: &'a mut Point,
}

impl Change<'_, '_> {
    /// What the reactions make at c, in `here.made`, and the total loss rate, in `here.lost`; false if a reaction
    /// fails. The stages of a method go slightly below 0, where uptake and reactions take c for 0.
    fn rates(&mut self, c: &[f64]) -> bool {
        let Point { c: positive, lost, slope, made, .. } = &mut *self.here;
        lost.copy_from_slice(self.loss);
        if !self.hills.is_empty() || self.reaction.is_some() {
            positive.iter_mut().zip(c).for_each(|(p, &c)| *p = c.max(0.0));
        }
        for term in &self.hills {
            widest(#[inline(always)] || term.add::<false>(positive, lost, slope));
        }
        if let Some(reaction) = &mut self.reaction {
            if !reaction.evaluate(positive) {
                return false;
            }
            made.copy_from_slice(&reaction.machine.globals[reaction.made]);
            for (l, &r) in lost.iter_mut().zip(&reaction.machine.globals[reaction.lost]) {
                *l += r;
            }
        }
        true
    }

    fn evaluate(&mut self, c: &[f64], out: &mut [f64]) -> bool {
        if !self.rates(c) {
            return false;
        }
        let (made, lost, base, production) = (&self.here.made[..], &self.here.lost[..], self.base, self.production);
        assert!([made.len(), lost.len(), base.len(), production.len()] == [out.len(); 4]);
        widest(#[inline(always)] || self.matrix.sweep(c, out, #[inline(always)] |i, own, around, _| unsafe {
            around + (production.get_unchecked(i) + made.get_unchecked(i))
                - (base.get_unchecked(i) + lost.get_unchecked(i)) * own
        }));
        true
    }
}

/// What a solution took, for the statistics of the operator.
#[derive(Default, Clone, Copy)]
struct Report {
    linear: usize, // iterations of the longest linear solve
    newton: usize, // of Newton's method
    halvings: usize,
    floored: usize,
}

struct Work {
    space: Space,
    diagonal: Vec<f64>,
    right: Vec<f64>,
    loss: Vec<f64>,
    production: Vec<f64>,
    here: Point,
    there: Point,
    delta: Vec<f64>,
    estimate: Vec<f64>,
    d: Vec<f64>,
    anti: Vec<f64>,
    steps: Vec<f64>,
    stages: Stages,
    spare: (Vec<f64>, Vec<f64>, Vec<f64>),
}

#[pyclass]
pub struct FieldSolver {
    dims: Vec<usize>,
    matrix: Stencil<f64>,
    base: Vec<f64>,   // the diagonal of the matrix without cells
    around: Vec<f64>, // the sum of the other entries of every row, or column where that differs
    source: Vec<f64>, // production per step, whatever the cells do
    method: Method,
    implicit: bool,
    substeps: usize,
    singular: bool,   // a steady field that only the cells remove
    rtol: f64,
    most: usize,
    work: Option<Box<Work>>,
}

/// How to integrate a field by an explicit method.
struct Explicit {
    coarse: bool, // RK23 instead of RK45
    absolute: Option<f64>, // the tolerance
    largest: f64, // the largest value that the field has had
    most: usize, // evaluations
}

/// The terms of an equation that the globals of a core hold.
struct Given<'a> {
    start: &'a [f64],
    production: Option<&'a [f64]>,
    loss: Option<&'a [f64]>,
    hills: Vec<Hill<'a>>,
    reaction: Option<Reaction<'a>>,
}

impl Method {
    /// Get ready for a matrix with this diagonal; false if it is singular.
    fn prepare(&mut self, matrix: &Stencil<f64>, dims: &[usize], around: &[f64], diagonal: &[f64]) -> bool {
        match self {
            Method::Nodes => diagonal.iter().all(|&d| d > 0.0),
            Method::Line(_) => true,
            Method::Lattice { wanted, used, chebyshev, multigrid } => {
                *used = wanted.unwrap_or_else(|| {
                    let rate = chebyshev.get_or_insert_with(|| Box::new(Chebyshev::new(matrix, around))).prepare(diagonal, around);
                    if rate > SLOW { Iteration::Chebyshev } else { Iteration::Multigrid }
                });
                *used != Iteration::Multigrid
                    || multigrid.get_or_insert_with(|| Box::new(Multigrid::new(matrix.rows(), dims))).prepare(diagonal)
            }
        }
    }

    /// Improve x, whose residual is in `space.r`, until the norm of the residual is below `limit`: the number of
    /// iterations.
    fn solve(&mut self, matrix: &Stencil<f64>, around: &[f64], diagonal: &[f64], x: &mut [f64], space: &mut Space, limit: f64) -> Option<usize> {
        let count = match self {
            Method::Nodes => {
                for ((x, &r), &d) in x.iter_mut().zip(&space.r).zip(diagonal) {
                    *x += r / d;
                }
                return Some(0);
            }
            Method::Line(chain) => {
                if !chain.solve(diagonal, &mut space.r) {
                    return None;
                }
                for (x, &r) in x.iter_mut().zip(&space.r) {
                    *x += r;
                }
                return Some(0);
            }
            Method::Lattice { used, chebyshev, multigrid, .. } => match (used, chebyshev, multigrid) {
                (Iteration::Chebyshev, Some(own), _) => own.solve(matrix, diagonal, x, space, limit)?,
                (Iteration::Multigrid, _, Some(own)) => solver::multigrid(matrix, diagonal, own, x, space, limit, 200)?,
                (Iteration::Stabilized, ..) => solver::stabilized(matrix, diagonal, x, space, limit, 500)?,
                _ => solver::jacobi(matrix, diagonal, x, space, limit, 10 * diagonal.len())?,
            },
        };
        // the uniform shift that balances production and loss in total: it can only reduce the error, and what the
        // iteration leaves of the residual does not add up over the steps
        let excess = total(diagonal) - total(around);
        if excess > 0.0 {
            let shift = total(&space.r) / excess;
            x.iter_mut().for_each(|x| *x += shift);
        }
        Some(count)
    }

    fn name(&self) -> &'static str {
        match self {
            Method::Lattice { used: Iteration::Gradients, .. } => "cg",
            Method::Lattice { used: Iteration::Chebyshev, .. } => "chebyshev",
            Method::Lattice { used: Iteration::Multigrid, .. } => "multigrid",
            Method::Lattice { used: Iteration::Stabilized, .. } => "bicgstab",
            _ => "direct",
        }
    }
}

impl FieldSolver {
    /// `run` with the memory for the vectors of a solution.
    fn working<R>(&mut self, run: impl FnOnce(&mut Self, &mut Work) -> R) -> R {
        let size = self.matrix.size;
        let mut work = self.work.take().unwrap_or_else(|| {
            let zeros = || vec![0.0; size];
            Box::new(Work {
                space: Space::new(size), diagonal: zeros(), right: zeros(), loss: zeros(), production: zeros(),
                here: Point::new(size), there: Point::new(size), delta: zeros(), estimate: zeros(), d: zeros(),
                anti: zeros(), steps: vec![], stages: Default::default(), spare: Default::default(),
            })
        });
        let result = run(self, &mut work);
        self.work = Some(work);
        result
    }

    /// Put the sources into `work`, and the field at the start into `out`; false if they are of no use.
    fn start(&self, given: &Given, out: &mut [f64], work: &mut Work) -> bool {
        if !given.production.into_iter().chain(given.loss).chain(given.hills.iter().map(|h| h.weights)).all(usable) {
            return false;
        }
        match given.production {
            Some(own) => work.production.iter_mut().zip(own).zip(&self.source).for_each(|((p, &a), &b)| *p = a + b),
            None => work.production.copy_from_slice(&self.source),
        }
        match given.loss {
            Some(own) => work.loss.copy_from_slice(own),
            None => work.loss.fill(0.0),
        }
        out.copy_from_slice(given.start);
        largest(out).is_finite()
    }

    /// The field after an implicit step, or in the steady state, in `out`; None if this solver cannot find it.
    fn advance(&mut self, given: Given, out: &mut [f64], work: &mut Work) -> Option<Report> {
        let scale = if self.implicit { 1.0 / self.substeps as f64 } else { 1.0 };
        if !self.start(&given, out, work) {
            return None;
        }
        if !self.implicit {
            out.iter_mut().for_each(|c| *c = c.max(0.0));
        }
        // saturating uptake takes nothing where there are no cells
        let hills: Vec<Hill> = given.hills.into_iter().filter(|h| h.weights.iter().any(|&w| w > 0.0)).collect();
        let linear = hills.is_empty() && given.reaction.is_none();
        let mut report = Report::default();
        let unused = !work.loss.iter().any(|&l| l > 0.0);
        if self.singular && given.reaction.is_some() || self.singular && unused && linear {
            return None;
        }
        if self.singular && unused && !(total(&work.production) < hills.iter().map(|h| total(h.weights)).sum::<f64>()) {
            return None; // the cells cannot take up what is produced
        }
        let mut reaction = given.reaction;
        if linear {
            for ((d, &b), &l) in work.diagonal.iter_mut().zip(&self.base).zip(&work.loss) {
                *d = b + scale * l;
            }
            if !self.method.prepare(&self.matrix, &self.dims, &self.around, &work.diagonal) {
                return None;
            }
        }
        for _ in 0..if self.implicit { self.substeps } else { 1 } {
            if self.implicit {
                for ((r, &c), &p) in work.right.iter_mut().zip(out.iter()).zip(&work.production) {
                    *r = c + scale * p;
                }
            } else {
                work.right.copy_from_slice(&work.production);
            }
            if linear {
                self.linear(out, work, &mut report)?;
            } else {
                let right = std::mem::take(&mut work.right);
                let loss = std::mem::take(&mut work.loss);
                let mut equation = Equation {
                    matrix: &self.matrix, base: &self.base, around: &self.around, scale, right: &right, loss: &loss,
                    hills: &hills, reaction: reaction.as_mut(),
                };
                let done = Newton {
                    method: &mut self.method, dims: &self.dims, rtol: self.rtol, most: self.most, singular: self.singular,
                    steady: !self.implicit,
                }.solve(&mut equation, out, work, &mut report);
                (work.right, work.loss) = (right, loss);
                done?;
            }
            out.iter_mut().for_each(|c| *c = c.max(0.0));
        }
        Some(report)
    }

    /// The field after a step in `out`, by an explicit method (`PDEOperator._explicit`); `matrix` is that of the steady
    /// state. Returns the number of evaluations.
    fn integrate(&mut self, given: Given, out: &mut Vec<f64>, work: &mut Work, how: &mut Explicit) -> Option<usize> {
        if !self.start(&given, out, work) {
            return None;
        }
        let Work { production, loss, here, stages, .. } = work;
        let hills = given.hills.into_iter().filter(|h| h.weights.iter().any(|&w| w > 0.0)).collect();
        here.made.fill(0.0); // in case there are no reactions
        let mut change = Change {
            matrix: &self.matrix, base: &self.base, production, loss, hills, reaction: given.reaction, here,
        };
        let absolute = match how.absolute {
            Some(absolute) => absolute,
            None => {
                // follows the field to small values, but not one that dies out (`PDEOperator._default_atol`)
                if !change.rates(out) {
                    return None;
                }
                let (made, lost) = (&change.here.made, &change.here.lost);
                for i in 0..out.len() {
                    let first = (out[i] + production[i] + made[i]) / (1.0 + self.base[i] + lost[i]); // a Jacobi step
                    how.largest = how.largest.max(out[i]).max(first);
                }
                if how.largest > 0.0 && how.largest.is_finite() { 1e-6f64.min((1e-5 * how.largest).max(1e-300)) } else { 1e-6 }
            }
        };
        let pair = if how.coarse { &RK23 } else { &RK45 };
        let count = runge_kutta::integrate(pair, |c, out| change.evaluate(c, out), out, self.rtol.max(100.0 * f64::EPSILON),
                                           absolute, how.most, stages)?;
        if count > how.most || out.iter().any(|&c| !(c >= -absolute)) {
            return None;
        }
        out.iter_mut().for_each(|c| *c = c.max(0.0));
        Some(count)
    }

    /// The linear problem with the diagonal and right side in `work`, starting from `c` (`PDEOperator._iterate`).
    fn linear(&mut self, c: &mut [f64], work: &mut Work, report: &mut Report) -> Option<()> {
        let Work { space, diagonal, right, spare, .. } = work;
        self.matrix.residual(diagonal, c, right, &mut space.r);
        let bound = dot(right, right).sqrt();
        let mut limit = self.rtol * bound;
        if self.implicit && !matches!(self.method, Method::Nodes) {
            let size = dot(&space.r, &space.r).sqrt();
            if size <= 1e-14 * bound {
                return Some(()); // rounding
            }
            // relative to the change in the step, but never looser than relative to the field
            limit = if size > bound { (self.rtol * bound).max(size * self.rtol.min(1e-14)) } else { self.rtol * size };
        } else if matches!(self.method, Method::Lattice { .. }) {
            limit = self.rtol * scale(&self.matrix, diagonal, right, (&mut spare.0, &mut spare.1));
        }
        if bound == 0.0 {
            c.fill(0.0);
            return Some(());
        }
        let count = self.method.solve(&self.matrix, &self.around, diagonal, c, space, limit)?;
        report.linear = report.linear.max(count);
        Some(())
    }
}

/// The norm that a tolerance for `matrix x = right` is relative to: that of the right side, but where strong rates at a few
/// nodes dominate it, e.g. of a reaction that holds the field at a value there, that of what these nodes leave of it for
/// the others (`PDEOperator._iterate`).
fn scale(matrix: &Stencil<f64>, diagonal: &[f64], right: &[f64], (own, rest): (&mut Vec<f64>, &mut Vec<f64>)) -> f64 {
    let size = dot(right, right).sqrt();
    own.clear();
    own.extend(right.iter().zip(diagonal).map(|(&r, &d)| r / d));
    rest.resize(right.len(), 0.0);
    matrix.residual(diagonal, own, right, rest);
    let left = dot(rest, rest).sqrt();
    if left < HELD * size { left } else { size }
}

/// Newton's method for an `Equation`, as `PDEOperator._newton`, where it is described.
struct Newton<'a> {
    method: &'a mut Method,
    dims: &'a [usize],
    rtol: f64,
    most: usize,
    singular: bool,
    steady: bool,
}

impl Newton<'_> {
    fn solve(&mut self, equation: &mut Equation, c: &mut [f64], work: &mut Work, report: &mut Report) -> Option<()> {
        let Work { space, diagonal, here, there, delta, estimate, d, anti, steps, spare, .. } = work;
        let apart = matches!(self.method, Method::Nodes);
        let lattice = self.steady && matches!(self.method, Method::Lattice { .. });
        if equation.reaction.is_none() && !equation.right.iter().any(|&r| r != 0.0) {
            c.fill(0.0); // nothing produces the field
            return Some(());
        }
        if equation.reaction.is_none() {
            for point in [&mut *here, &mut *there] {
                point.made.fill(0.0);
            }
        }
        for (h, &c) in here.c.iter_mut().zip(c.iter()) {
            *h = c.max(0.0);
        }
        // Newton's matrix is singular at c = 0: long steps must not end there
        let mut degenerate = false;
        if self.singular {
            equation.balance(&mut here.c, self.rtol, spare)?;
            degenerate = !equation.loss.iter().any(|&l| l > 0.0) && equation.hills.iter().all(|h| h.n > 1.0);
        }
        if !equation.evaluate(here) {
            return None;
        }
        let lowest = self.rtol * here.c.iter().cloned().fold(0.0, f64::max);
        let mut eta = ETA_FIRST;
        let mut iteration = 0;
        estimate.fill(0.0);
        while !here.rounding {
            if iteration == self.most {
                return None; // it may converge slowly, or not at all: `PDEOperator` finds out
            }
            iteration += 1;
            let floored = equation.derivative(here, d, anti, &mut spare.0)?;
            report.floored += floored as usize;
            for ((o, &b), &d) in diagonal.iter_mut().zip(equation.base).zip(d.iter()) {
                *o = b + equation.scale * d;
            }
            if !self.method.prepare(equation.matrix, self.dims, equation.around, diagonal) {
                return None;
            }
            let size = if lattice { scale(equation.matrix, diagonal, &here.f, (&mut spare.1, &mut spare.2)) } else { here.norm };
            // the correction, from the estimate of it
            for (d, &e) in delta.iter_mut().zip(estimate.iter()) {
                *d = -e;
            }
            equation.matrix.apply(diagonal, delta, &mut space.r);
            for (r, &f) in space.r.iter_mut().zip(&here.f) {
                *r = -f - *r;
            }
            let count = self.method.solve(equation.matrix, equation.around, diagonal, delta, space, eta * size)?;
            report.linear = report.linear.max(count);
            if equation.reaction.is_none() && largest(delta) <= SETTLED * here.c.iter().cloned().fold(0.0, f64::max) {
                break; // the start solves the equation, as where nothing has changed since the last step
            }
            let slack = apart.then(|| 0.1 * self.rtol * here.c.iter().cloned().fold(0.0, f64::max));
            let anti = floored.then_some(&anti[..]);
            let (step, halvings) = self.search(equation, here, there, delta, diagonal, slack, anti, degenerate, steps, spare)?;
            report.halvings += halvings;
            if there.rounding {
                std::mem::swap(here, there);
                break;
            }
            let most = there.c.iter().cloned().fold(0.0, f64::max).max(lowest);
            estimate.fill(0.0);
            space.r.copy_from_slice(&there.f);
            let size = if lattice { scale(equation.matrix, diagonal, &there.f, (&mut spare.1, &mut spare.2)) } else { there.norm };
            let count = self.method.solve(equation.matrix, equation.around, diagonal, estimate, space, ETA_MAX * size)?;
            report.linear = report.linear.max(count);
            let error = largest(estimate);
            if !error.is_finite() {
                return None;
            }
            // the next correction: as accurate as the residual falls, and half the tolerance suffices
            let fall = if here.norm > 0.0 { 0.9 * (there.norm / here.norm).powi(2) } else { 0.0 };
            eta = fall.max(if error > 0.0 { 0.5 * self.rtol * most / error } else { ETA_MAX }).min(ETA_MAX);
            // where a short step does not change the residual, it is at rounding, and the estimate holds as well
            let still = !apart && step <= SHORT_STEP && there.norm >= (1.0 - 1e-6) * here.norm;
            std::mem::swap(here, there);
            if (step == 1.0 || still) && error <= self.rtol * most {
                for (c, &e) in here.c.iter_mut().zip(estimate.iter()) {
                    *c -= e; // known, so why not use it
                }
                break;
            }
        }
        report.newton = report.newton.max(iteration);
        c.copy_from_slice(&here.c);
        Some(())
    }

    /// The line search from `here` along `delta` (`PDEOperator._line_search`), which leaves its result in `there`:
    /// the length of the step (the shortest of the nodes), 1 for the full one, and the number of halvings.
    #[allow(clippy::too_many_arguments)]
    fn search(&self, equation: &mut Equation, here: &Point, there: &mut Point, delta: &[f64], diagonal: &[f64], slack: Option<f64>,
              anti: Option<&[f64]>, degenerate: bool, steps: &mut Vec<f64>,
              spare: &mut (Vec<f64>, Vec<f64>, Vec<f64>)) -> Option<(f64, usize)> {
        let mut halvings = 0;
        if let Some(slack) = slack { // every node with a step of its own
            steps.clear();
            steps.resize(delta.len(), 1.0);
            for ((t, &c), &d) in there.c.iter_mut().zip(&here.c).zip(delta) {
                *t = (c + d).max(0.0);
            }
            loop {
                if !equation.evaluate(there) {
                    return None;
                }
                let mut failed = false;
                for i in 0..delta.len() {
                    let c = here.c[i];
                    let size = (2.0 * equation.base[i] * c - equation.base[i] * c).abs() + equation.scale * here.lost[i] * c
                        + (equation.right[i] + equation.scale * here.made[i]).abs();
                    let enough = ((1.0 - ARMIJO * steps[i]) * here.f[i].abs()).max((ROUNDING * size).max(slack * diagonal[i]));
                    if there.f[i].abs() > enough && steps[i] > MIN_STEP && anti.is_none_or(|a| a[i] == 0.0) {
                        steps[i] *= 0.5;
                        there.c[i] = (c + steps[i] * delta[i]).max(0.0);
                        failed = true;
                    }
                }
                if !failed {
                    return Some((steps.iter().cloned().fold(1.0, f64::min), halvings));
                }
                halvings += 1;
            }
        }
        let trust = anti.is_some_and(|a| a.iter().any(|&a| a > 0.0));
        let (mut step, mut best) = (1.0, (f64::INFINITY, 0.0));
        loop {
            let usable = self.go(equation, here, there, delta, step, degenerate, spare)?;
            if usable && (trust && step == 1.0 || there.norm <= (1.0 - ARMIJO * step) * here.norm) {
                return Some((step, halvings));
            }
            if usable && there.norm < best.0 {
                best = (there.norm, step);
            }
            if step <= MIN_STEP || step <= SHORT_STEP && usable && there.norm <= (1.0 + 1e-6) * here.norm {
                // no step decreases |F|: the best one
                if best.0.is_infinite() {
                    return None;
                }
                if best.1 != step {
                    self.go(equation, here, there, delta, best.1, degenerate, spare)?;
                }
                return Some((best.1, halvings));
            }
            step *= 0.5;
            halvings += 1;
        }
    }

    /// The iterate `step` along `delta` in `there`, and whether its residual is finite.
    #[allow(clippy::too_many_arguments)]
    fn go(&self, equation: &mut Equation, here: &Point, there: &mut Point, delta: &[f64], step: f64, degenerate: bool,
          spare: &mut (Vec<f64>, Vec<f64>, Vec<f64>)) -> Option<bool> {
        for ((t, &c), &d) in there.c.iter_mut().zip(&here.c).zip(delta) {
            *t = (c + step * d).max(0.0);
        }
        let mut usable = equation.evaluate(there);
        if usable && degenerate && total(&there.f) < -0.5 * total(equation.right) {
            equation.balance(&mut there.c, self.rtol, spare)?;
            usable = equation.evaluate(there);
        }
        Some(usable)
    }
}

#[pymethods]
impl FieldSolver {
    /// The matrix is given in rows (CSR), in the order of the nodes in the core, in which the first of `dims` runs
    /// fastest. An implicit step solves `(matrix + dt L) c = c_old + dt (source + production)` with `dt = 1 /
    /// substeps`, a steady field `(matrix + L) c = source + production`. `iteration`: "cg", "chebyshev",
    /// "multigrid" or "auto"; "bicgstab" for a matrix that is not symmetric.
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(dims: Vec<usize>, starts: PyReadonlyArray1<i32>, columns: PyReadonlyArray1<i32>, values: PyReadonlyArray1<f64>,
           source: PyReadonlyArray1<f64>, implicit: bool, substeps: usize, singular: bool, rtol: f64, most: usize,
           iteration: &str) -> PyResult<Self> {
        let (size, source) = (source.len()?, source.as_slice()?.to_vec());
        let matrix = solver::Matrix { starts: starts.as_slice()?, columns: columns.as_slice()?, values: values.as_slice()? };
        if !matrix.fits(size) || dims.iter().product::<usize>() != size || size == 0 || substeps == 0 {
            return Err(wrong("the matrix does not fit the lattice"));
        }
        let mut base = vec![0.0; size];
        let rows: Vec<Vec<(usize, f64)>> = (0..size).map(|node| {
            let mut row = std::collections::BTreeMap::new();
            for at in matrix.starts[node] as usize..matrix.starts[node + 1] as usize {
                let (to, value) = (matrix.columns[at] as usize, matrix.values[at]);
                if to == node {
                    base[node] += value;
                } else if value != 0.0 {
                    *row.entry(to).or_insert(0.0) -= value;
                }
            }
            row.into_iter().collect()
        }).collect();
        if rows.iter().flatten().any(|&(_, w)| !(w > 0.0 && w.is_finite())) {
            return Err(wrong("not the matrix of a field equation"));
        }
        let symmetric = iteration != "bicgstab";
        let mut around = vec![0.0; size];
        for (node, row) in rows.iter().enumerate() {
            for &(to, w) in row {
                around[if symmetric { node } else { to }] += w; // what a flow takes from a node, others get
            }
        }
        let method = if rows.iter().all(|row| row.is_empty()) {
            Method::Nodes
        } else if let Some(chain) = (symmetric && dims.len() == 1).then(|| Chain::new(&rows)).flatten() {
            Method::Line(chain)
        } else {
            let wanted = match iteration {
                "cg" => Some(Iteration::Gradients),
                "multigrid" => Some(Iteration::Multigrid),
                "chebyshev" => Some(Iteration::Chebyshev),
                "bicgstab" => Some(Iteration::Stabilized),
                _ => None,
            };
            Method::Lattice { wanted, used: Iteration::Gradients, chebyshev: None, multigrid: None }
        };
        Ok(FieldSolver {
            dims, matrix: Stencil::new(&rows), base, around, source, method, implicit, substeps, singular, rtol, most, work: None,
        })
    }

    /// One implicit step of the field that `sources` names, or its steady state. Returns the largest value of the new field
    /// and what the solution took, `(largest, method, linear iterations, Newton iterations, halvings, floored
    /// iterations)`, or None if `PDEOperator` has to solve it. `step` is for the reactions; `scale`: the largest value
    /// that the field had, against which negative ones are measured.
    fn solve(&mut self, core: PyRefMut<Core>, sources: Sources, step: u64, scale: f64)
             -> PyResult<Option<(f64, &'static str, usize, usize, usize, usize)>> {
        let least = if self.implicit { -1e-12 * scale } else { f64::NEG_INFINITY };
        let result = self.with(core, sources, step, least, |own, given, out| own.working(|own, work| own.advance(given, out, work)))?;
        Ok(result.map(|(top, r)| (top, self.method.name(), r.linear, r.newton, r.halvings, r.floored)))
    }

    /// One step of a field by an explicit method, RK23 (`coarse`) or RK45, with the absolute tolerance `absolute`, or one
    /// that follows from `largest`, the largest value that the field has had. Returns the largest value of the new field, the number
    /// of evaluations and the new `largest`, or None if `PDEOperator` has to do it, also after `most` evaluations.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (core, sources, step, scale, coarse, absolute, largest, most))]
    fn integrate_explicitly(&mut self, core: PyRefMut<Core>, sources: Sources, step: u64, scale: f64, coarse: bool,
                            absolute: Option<f64>, largest: f64, most: usize) -> PyResult<Option<(f64, usize, f64)>> {
        let mut how = Explicit { coarse, absolute, largest, most };
        let result = self.with(core, sources, step, -1e-12 * scale, |own, given, out| {
            own.working(|own, work| own.integrate(given, out, work, &mut how))
        })?;
        Ok(result.map(|(top, count)| (top, count, how.largest)))
    }
}

/// The globals of a core that hold a field, its new values, production, loss rate, and the weights of saturating uptake,
/// with K and n; and the reactions: a core of their own, their program, there the globals of the field, of the
/// production and of the loss rate, and which globals of the first core to copy to which of this one.
type Sources<'py> = (usize, usize, Option<usize>, Option<usize>, Vec<(usize, f64, f64)>,
                     Option<(PyRefMut<'py, Core>, usize, usize, usize, usize, Vec<(usize, usize)>)>);

impl FieldSolver {
    /// Let `run` compute the new values of the field, and store them in the global for them if it succeeds: their largest
    /// one, and what `run` returns. It does not run for values below `least`.
    fn with<R>(&mut self, mut core: PyRefMut<Core>, sources: Sources, step: u64, least: f64,
               run: impl FnOnce(&mut Self, Given, &mut Vec<f64>) -> Option<R>) -> PyResult<Option<(f64, R)>> {
        let (field, out, production, loss, hills, mut reaction) = sources;
        let size = self.matrix.size;
        let globals = &mut core.0.globals;
        let fits = |at: usize| globals.get(at).is_some_and(|g| g.len() == size);
        if !([field, out].into_iter().chain(production).chain(loss).chain(hills.iter().map(|h| h.0)).all(fits) && field != out
            && ![production, loss].contains(&Some(out)) && hills.iter().all(|h| h.0 != out)) {
            return Err(wrong("wrong global"));
        }
        if let Some((own, program, c, made, lost, copies)) = &mut reaction {
            let own = &mut own.0;
            if own.nodes != size || own.channels != 0 || *program >= own.programs.len() || made == lost
                || [*c, *made, *lost].into_iter().chain(copies.iter().map(|&(_, to)| to))
                    .any(|at| own.globals.get(at).is_none_or(|g| g.len() != size))
                || !copies.iter().all(|&(from, _)| fits(from)) {
                return Err(wrong("wrong reaction"));
            }
            for &mut (from, to) in copies {
                own.globals[to].copy_from_slice(&globals[from]);
            }
        }
        let mut result = std::mem::take(&mut globals[out]);
        let start = &globals[field];
        let (low, high) = start.iter().fold((0.0, 0.0), |(low, high): (f64, f64), &c| (low.min(c), high.max(c)));
        let done = if low < least.min(-1e-12 * high) && least.is_finite() {
            None
        } else {
            let given = Given {
                start, production: production.map(|at| &globals[at][..]), loss: loss.map(|at| &globals[at][..]),
                hills: hills.iter().map(|&(at, k, n)| Hill { weights: &globals[at], k, n }).collect(),
                reaction: reaction.as_mut().map(|(own, program, field, made, lost, _)| Reaction {
                    machine: &mut own.0, program: *program, step, field: *field, made: *made, lost: *lost,
                }),
            };
            run(self, given, &mut result)
        };
        let top = largest(&result);
        globals[out] = result;
        Ok(done.filter(|_| top.is_finite()).map(|done| (top, done)))
    }
}

/// The cells and some globals of a core, to go back to if a step fails.
#[pyclass]
#[derive(Default)]
pub struct Snapshot {
    flags: Vec<u8>,
    counts: Vec<i32>,
    globals: Vec<(usize, Vec<f64>)>,
    population: crate::population::Saved,
}

#[pymethods]
impl Snapshot {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    fn take(&mut self, core: PyRef<Core>, globals: Vec<usize>) -> PyResult<()> {
        use crate::machine::Cells;
        if let Some(population) = &core.0.population {
            population.save(&mut self.population);
        }
        match &core.0.cells {
            Cells::One(cells) => self.flags.clone_from(cells),
            Cells::Many(cells) => self.counts.clone_from(cells),
        }
        self.globals.resize(globals.len(), (0, vec![]));
        for (own, at) in self.globals.iter_mut().zip(globals) {
            own.0 = at;
            own.1.clone_from(core.0.globals.get(at).ok_or_else(|| wrong("wrong global"))?);
        }
        Ok(())
    }

    fn restore(&self, mut core: PyRefMut<Core>) {
        use crate::machine::Cells;
        if let Some(population) = &mut core.0.population {
            population.restore(&self.population);
        }
        match &mut core.0.cells {
            Cells::One(cells) => cells.clone_from(&self.flags),
            Cells::Many(cells) => cells.clone_from(&self.counts),
        }
        for (at, values) in &self.globals {
            core.0.globals[*at].clone_from(values);
        }
    }
}

/// Exchange two globals of a core: the new values of a field and the old ones.
#[pyfunction]
pub fn exchange(mut core: PyRefMut<Core>, one: usize, other: usize) -> PyResult<()> {
    let globals = &mut core.0.globals;
    if one >= globals.len() || other >= globals.len() || globals[one].len() != globals[other].len() {
        return Err(wrong("wrong global"));
    }
    globals.swap(one, other);
    Ok(())
}
