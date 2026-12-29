//! Solvers for the linear systems of field equations: conjugate gradients for a sparse matrix, as
//! `scipy.sparse.linalg.cg` with a diagonal preconditioner, and for a `Stencil`, also with a multigrid cycle; and
//! elimination on a line of nodes.

use crate::multigrid::Multigrid;
use crate::stencil::{dot, highest, widest, Stencil};

/// A sparse matrix in rows (CSR).
pub struct Matrix<'a> {
    pub starts: &'a [i32],
    pub columns: &'a [i32],
    pub values: &'a [f64],
}

impl Matrix<'_> {
    /// Whether all rows and columns exist, so that `times` stays inside.
    pub fn fits(&self, size: usize) -> bool {
        self.starts.len() == size + 1 && self.columns.len() == self.values.len()
            && self.starts[0] == 0 && self.starts[size] as usize == self.values.len()
            && self.starts.windows(2).all(|w| w[0] <= w[1])
            && self.columns.iter().all(|&c| c >= 0 && (c as usize) < size)
    }

    fn times(&self, x: &[f64], out: &mut [f64]) {
        for (row, o) in out.iter_mut().enumerate() {
            let own = self.starts[row] as usize..self.starts[row + 1] as usize;
            *o = self.columns[own.clone()].iter().zip(&self.values[own]).map(|(&c, v)| v * x[c as usize]).sum();
        }
    }
}

/// Improves `x` until the residual is below `tolerance` times that of `x = 0`; the number of iterations, and whether
/// that was reached within `most` of them.
pub fn conjugate_gradients(matrix: &Matrix, inverse: &[f64], right: &[f64], x: &mut [f64], tolerance: f64, most: usize) -> (usize, bool) {
    let size = right.len();
    let limit = tolerance * dot(right, right).sqrt();
    if limit == 0.0 {
        x.fill(0.0);
        return (0, true);
    }
    let (mut r, mut z, mut p, mut q) = (vec![0.0; size], vec![0.0; size], vec![0.0; size], vec![0.0; size]);
    matrix.times(x, &mut r);
    r.iter_mut().zip(right).for_each(|(r, b)| *r = b - *r);
    let mut before = 0.0;
    for count in 0..most {
        if dot(&r, &r).sqrt() < limit {
            return (count, true);
        }
        for ((z, r), d) in z.iter_mut().zip(&r).zip(inverse) {
            *z = r * d;
        }
        let rho = dot(&r, &z);
        let beta = if count == 0 { 0.0 } else { rho / before };
        for (p, z) in p.iter_mut().zip(&z) {
            *p = z + beta * *p;
        }
        matrix.times(&p, &mut q);
        let alpha = rho / dot(&p, &q);
        for ((x, r), (p, q)) in x.iter_mut().zip(r.iter_mut()).zip(p.iter().zip(&q)) {
            *x += alpha * p;
            *r -= alpha * q;
        }
        before = rho;
    }
    (most, dot(&r, &r).sqrt() < limit)
}

// ------------------------------------------------------------------- the same for a `Stencil`

/// Working space of the iterations.
#[derive(Default)]
pub struct Space {
    pub r: Vec<f64>, // the residual
    p: Vec<f64>,
    q: Vec<f64>,
    z: Vec<f64>,
    inverse: Vec<f64>,
}

impl Space {
    pub fn new(size: usize) -> Self {
        let zeros = || vec![0.0; size];
        Space { r: zeros(), p: zeros(), q: zeros(), z: zeros(), inverse: zeros() }
    }
}

/// The Chebyshev iteration, for matrices whose diagonal is clearly larger than the rest of every row: a field that
/// spreads over a few nodes per step.
///
/// The spectrum of such a matrix is known well enough to need no scalar products. An iteration goes through memory
/// once, and in single precision; the residual is computed again in double precision after some of them, and what is
/// left solved for in the same way.
pub struct Chebyshev {
    stencil: Stencil<f32>,
    top: f64, // the largest eigenvalue for the diagonal `around`
    first: f64,
    ratio: f64, // of the half width of the spectrum to its middle
    condition: f64,
    inverse: Vec<f32>,
    right: Vec<f32>,
    x: Vec<f32>,
    y: Vec<f32>,
}

impl Chebyshev {
    pub fn new(matrix: &Stencil<f64>, around: &[f64]) -> Self {
        let zeros = || vec![0.0; matrix.size];
        Chebyshev {
            stencil: Stencil::new(&matrix.rows()), top: highest(matrix, around), first: 0.0, ratio: 1.0, condition: f64::INFINITY,
            inverse: zeros(), right: zeros(), x: zeros(), y: zeros(),
        }
    }

    /// Take the diagonal of the matrix; the factor by which an iteration reduces the residual, as its logarithm.
    #[inline(never)]
    pub fn prepare(&mut self, diagonal: &[f64], around: &[f64]) -> f64 {
        let share = widest(#[inline(always)] || {
            let mut parts = [0.0f64; 8];
            let (d, a, i) = (diagonal.chunks_exact(8), around.chunks_exact(8), self.inverse.chunks_exact_mut(8));
            for ((d, &a), i) in d.remainder().iter().zip(a.remainder()).zip(i.into_remainder()) {
                *i = (1.0 / d) as f32;
                parts[0] = parts[0].max(a / d);
            }
            for ((d, a), i) in d.zip(a).zip(self.inverse.chunks_exact_mut(8)) {
                for k in 0..8 {
                    let inverse = 1.0 / d[k];
                    i[k] = inverse as f32;
                    let share = a[k] * inverse;
                    parts[k] = if share > parts[k] { share } else { parts[k] };
                }
            }
            parts.iter().cloned().fold(0.0, f64::max)
        });
        // the eigenvalues of 1 - W / around are between 0 and top, so those of (diagonal - W) / diagonal between:
        let (low, high) = (1.0 - share, 1.0 + (self.top - 1.0) * share);
        self.first = 2.0 / (high + low);
        self.ratio = (high - low) / (high + low);
        self.condition = high / low;
        if low > 0.0 { (1.0 / self.ratio).acosh() } else { 0.0 }
    }

    /// Improves `x`, whose residual is in `space.r`, until the norm of the residual is below `limit`: the number of
    /// iterations, or None if they do not converge as they should.
    #[inline(never)]
    pub fn solve(&mut self, matrix: &Stencil<f64>, diagonal: &[f64], x: &mut [f64], space: &mut Space, limit: f64) -> Option<usize> {
        let Space { r, z, .. } = space;
        let rate = (1.0 / self.ratio).acosh();
        let mut size = dot(r, r).sqrt();
        let mut iterations = 0;
        while !(size < limit) {
            // what single precision can do at a time
            let floor = (4.0 * f32::EPSILON as f64 * self.condition).max(1e-6);
            let (wanted, mut fall) = (0.8 * limit / size, 0.8 * limit / size);
            if wanted < floor {
                let parts = (wanted.ln() / floor.ln()).ceil();
                fall = wanted.powf(1.0 / parts);
            }
            let count = ((1.0 / fall).acosh() / rate).ceil().max(1.0) as usize;
            iterations += count;
            let before = size;
            size = widest(#[inline(always)] || {
                for (own, &r) in self.right.iter_mut().zip(r.iter()) {
                    *own = (r / before) as f32;
                }
                self.iterate(count);
                for ((z, x), &y) in z.iter_mut().zip(x.iter_mut()).zip(&self.y) {
                    *z = y as f64 * before;
                    *x += *z;
                }
                matrix.sweep(z, r, #[inline(always)] |i, z, around, r| unsafe { r - (*diagonal.get_unchecked(i) * z - around) });
                dot(r, r).sqrt()
            });
            if !(size < limit || size <= 0.9 * before) {
                return None;
            }
        }
        Some(iterations)
    }

    /// `count` iterations for `A y = right` from 0.
    #[inline(always)]
    fn iterate(&mut self, count: usize) {
        let (first, inverse, right) = (self.first as f32, &self.inverse[..], &self.right[..]);
        assert!(inverse.len() == self.stencil.size && right.len() == self.stencil.size);
        for ((y, &b), &i) in self.y.iter_mut().zip(right).zip(inverse) {
            *y = first * i * b;
        }
        self.x.fill(0.0);
        let mut omega = 2.0;
        for _ in 1..count {
            omega = 1.0 / (1.0 - 0.25 * self.ratio * self.ratio * omega);
            let omega = omega as f32;
            self.stencil.sweep(&self.y, &mut self.x, #[inline(always)] |i, y, around, x| unsafe {
                x + omega * (y + first * (*inverse.get_unchecked(i) * (*right.get_unchecked(i) + around) - y) - x)
            });
            std::mem::swap(&mut self.x, &mut self.y);
        }
    }
}

/// Improves `x`, whose residual is in `space.r`, until the norm of the residual is below `limit`: the number of
/// iterations, or None if that takes more than `most` or numbers overflow.
#[inline(never)]
pub fn jacobi(matrix: &Stencil<f64>, diagonal: &[f64], x: &mut [f64], space: &mut Space, limit: f64, most: usize) -> Option<usize> {
    widest(#[inline(always)] || any_jacobi(matrix, diagonal, x, space, limit, most))
}

#[inline(always)]
fn any_jacobi(matrix: &Stencil<f64>, diagonal: &[f64], x: &mut [f64], space: &mut Space, limit: f64, most: usize) -> Option<usize> {
    let Space { r, p, q, inverse, .. } = space;
    let mut size = dot(r, r).sqrt();
    if size < limit {
        return Some(0);
    }
    for (i, &d) in inverse.iter_mut().zip(diagonal) {
        *i = 1.0 / d;
    }
    for ((p, &r), &i) in p.iter_mut().zip(r.iter()).zip(inverse.iter()) {
        *p = i * r;
    }
    let mut rho = dot(r, p);
    for count in 1..=most {
        matrix.apply(diagonal, p, q);
        let alpha = rho / dot(p, q);
        if !(alpha > 0.0 && alpha.is_finite()) {
            return None;
        }
        let new;
        (size, new) = descend(alpha, x, r, p, q, inverse);
        if size < limit {
            return Some(count);
        }
        let beta = new / rho;
        for ((p, &r), &i) in p.iter_mut().zip(r.iter()).zip(inverse.iter()) {
            *p = i * r + beta * *p;
        }
        rho = new;
    }
    None
}

/// `x += alpha p` and `r -= alpha q`; the norm of r, and r · (inverse r).
#[inline(always)]
fn descend(alpha: f64, x: &mut [f64], r: &mut [f64], p: &[f64], q: &[f64], inverse: &[f64]) -> (f64, f64) {
    const PARTS: usize = 8;
    let (mut size, mut rho) = ([0.0; PARTS], [0.0; PARTS]);
    let whole = r.len() / PARTS * PARTS;
    let mut at = 0;
    while at < whole {
        let part = at..at + PARTS;
        let x: &mut [f64; PARTS] = (&mut x[part.clone()]).try_into().unwrap();
        let r: &mut [f64; PARTS] = (&mut r[part.clone()]).try_into().unwrap();
        let p: &[f64; PARTS] = p[part.clone()].try_into().unwrap();
        let q: &[f64; PARTS] = q[part.clone()].try_into().unwrap();
        let i: &[f64; PARTS] = inverse[part].try_into().unwrap();
        for k in 0..PARTS {
            x[k] += alpha * p[k];
            r[k] -= alpha * q[k];
            size[k] += r[k] * r[k];
            rho[k] += r[k] * r[k] * i[k];
        }
        at += PARTS;
    }
    for k in whole..r.len() {
        x[k] += alpha * p[k];
        r[k] -= alpha * q[k];
        size[0] += r[k] * r[k];
        rho[0] += r[k] * r[k] * inverse[k];
    }
    (size.iter().sum::<f64>().sqrt(), rho.iter().sum())
}

/// As `jacobi`, preconditioned by a multigrid cycle that was prepared for the matrix.
#[inline(never)]
pub fn multigrid(matrix: &Stencil<f64>, diagonal: &[f64], cycle: &mut Multigrid, x: &mut [f64], space: &mut Space,
                 limit: f64, most: usize) -> Option<usize> {
    widest(#[inline(always)] || any_multigrid(matrix, diagonal, cycle, x, space, limit, most))
}

#[inline(always)]
fn any_multigrid(matrix: &Stencil<f64>, diagonal: &[f64], cycle: &mut Multigrid, x: &mut [f64], space: &mut Space,
                 limit: f64, most: usize) -> Option<usize> {
    let Space { r, p, q, z, .. } = space;
    let mut size = dot(r, r).sqrt();
    if size < limit {
        return Some(0);
    }
    cycle.cycle(r, z, size);
    p.copy_from_slice(z);
    let mut rho = dot(r, z);
    for count in 1..=most {
        matrix.apply(diagonal, p, q);
        let alpha = rho / dot(p, q);
        if !(alpha > 0.0 && alpha.is_finite()) {
            return None;
        }
        for (((x, r), &p), &q) in x.iter_mut().zip(r.iter_mut()).zip(p.iter()).zip(q.iter()) {
            *x += alpha * p;
            *r -= alpha * q;
        }
        size = dot(r, r).sqrt();
        if size < limit {
            return Some(count);
        }
        cycle.cycle(r, z, size);
        // the change of r is -alpha q: this form allows for the rounding of the cycle (flexible iteration)
        let beta = -alpha * dot(z, q) / rho;
        rho = dot(r, z);
        for (p, &z) in p.iter_mut().zip(z.iter()) {
            *p = z + beta * *p;
        }
    }
    None
}

/// As `jacobi`, for a matrix that is not symmetric (BiCGSTAB). The residual that the iteration carries along may part
/// from the true one: that is computed at the end, and None the answer if it is too large.
#[inline(never)]
pub fn stabilized(matrix: &Stencil<f64>, diagonal: &[f64], x: &mut [f64], space: &mut Space, limit: f64, most: usize) -> Option<usize> {
    widest(#[inline(always)] || any_stabilized(matrix, diagonal, x, space, limit, most))
}

#[inline(always)]
fn any_stabilized(matrix: &Stencil<f64>, diagonal: &[f64], x: &mut [f64], space: &mut Space, limit: f64, most: usize) -> Option<usize> {
    let Space { r, p, q, z, inverse } = space;
    let nodes = r.len();
    let mut size = dot(r, r).sqrt();
    if size < limit {
        return Some(0);
    }
    for (i, &d) in inverse.iter_mut().zip(diagonal) {
        *i = 1.0 / d;
    }
    let start = r.clone();
    let (mut change, mut t) = (vec![0.0; nodes], vec![0.0; nodes]);
    p.copy_from_slice(r);
    let mut rho = dot(r, r);
    for count in 1..=most {
        z.iter_mut().zip(p.iter()).zip(inverse.iter()).for_each(|((z, &p), &i)| *z = i * p);
        matrix.apply(diagonal, z, q);
        let alpha = rho / dot(&start, q);
        if !alpha.is_finite() || alpha == 0.0 {
            return None;
        }
        for (((c, r), &z), &q) in change.iter_mut().zip(r.iter_mut()).zip(z.iter()).zip(q.iter()) {
            *c += alpha * z;
            *r -= alpha * q;
        }
        z.iter_mut().zip(r.iter()).zip(inverse.iter()).for_each(|((z, &r), &i)| *z = i * r);
        matrix.apply(diagonal, z, &mut t);
        let square = dot(&t, &t);
        let omega = if square > 0.0 { dot(&t, r) / square } else { 0.0 };
        for (((c, r), &z), &t) in change.iter_mut().zip(r.iter_mut()).zip(z.iter()).zip(t.iter()) {
            *c += omega * z;
            *r -= omega * t;
        }
        size = dot(r, r).sqrt();
        if size < limit {
            matrix.residual(diagonal, &change, &start, r);
            if !(dot(r, r).sqrt() < 2.0 * limit) {
                return None;
            }
            x.iter_mut().zip(&change).for_each(|(x, &c)| *x += c);
            return Some(count);
        }
        let new = dot(&start, r);
        let beta = new / rho * (alpha / omega);
        if !beta.is_finite() || new == 0.0 {
            return None;
        }
        for ((p, &r), &q) in p.iter_mut().zip(r.iter()).zip(q.iter()) {
            *p = r + beta * (*p - omega * q);
        }
        rho = new;
    }
    None
}

/// The entries of a symmetric matrix that couples every node with the one before and the one after it, in a line or a ring.
pub struct Chain {
    before: Vec<f64>, // weight to the node before; that of the first closes the ring
    factor: Vec<f64>,
    other: Vec<f64>,
}

impl Chain {
    pub fn new(rows: &[Vec<(usize, f64)>]) -> Option<Self> {
        let size = rows.len();
        let mut before = vec![0.0; size];
        for (node, row) in rows.iter().enumerate() {
            for &(to, weight) in row {
                if (to + 1) % size == node {
                    before[node] = weight;
                } else if (node + 1) % size != to {
                    return None;
                }
            }
        }
        (size > 3).then(|| Chain { before, factor: vec![0.0; size], other: vec![0.0; size] })
    }

    /// `x` becomes the solution for the right side `x`; false if the matrix is singular.
    pub fn solve(&mut self, diagonal: &[f64], x: &mut [f64]) -> bool {
        let (size, ring) = (x.len(), self.before[0]);
        // the matrix of the ring is that of the line, without flux at the ends, plus ring (e_0 - e_n)(e_0 - e_n)'
        let mut last = 0.0;
        for i in 0..size {
            let end = if i == 0 || i == size - 1 { ring } else { 0.0 };
            let weight = if i == 0 { 0.0 } else { self.before[i] };
            let pivot = diagonal[i] - end - weight * weight * last;
            if !(pivot > 1e-14 * diagonal[i]) {
                return false;
            }
            last = 1.0 / pivot;
            self.factor[i] = last;
        }
        self.substitute(x);
        if ring != 0.0 {
            let mut other = std::mem::take(&mut self.other);
            other.fill(0.0);
            (other[0], other[size - 1]) = (1.0, -1.0);
            self.substitute(&mut other);
            let share = ring * (x[0] - x[size - 1]) / (1.0 + ring * (other[0] - other[size - 1]));
            for (x, &o) in x.iter_mut().zip(&other) {
                *x -= share * o;
            }
            self.other = other;
        }
        true
    }

    fn substitute(&self, x: &mut [f64]) {
        for i in 1..x.len() {
            x[i] += self.before[i] * self.factor[i - 1] * x[i - 1];
        }
        let last = x.len() - 1;
        x[last] *= self.factor[last];
        for i in (0..last).rev() {
            x[i] = (x[i] + self.before[i + 1] * x[i + 1]) * self.factor[i];
        }
    }
}
