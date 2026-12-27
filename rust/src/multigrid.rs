//! One multigrid cycle as a preconditioner of conjugate gradients, for fields that spread far in a step.
//!
//! Conjugate gradients carry information one node per iteration, so their number grows with the distance over which
//! a field changes. Here blocks of 2 nodes per axis become the nodes of a coarser lattice, and so on, until a few are
//! left. The equation of a block is the sum of those of its nodes, with half the weights between blocks: a value per
//! block makes its gradients twice as steep as they are (Braess 1995, Computing 55:379-393). A Chebyshev polynomial
//! smooths the error on every lattice. The cycle works in single precision; the iteration around it, in double
//! precision, corrects that.

use crate::stencil::{highest, widest, Real, Stencil};

/// Of the weights between blocks.
const STIFFNESS: f64 = 0.5;
/// The smoother damps the upper part of the spectrum, down to this fraction of the largest eigenvalue.
const SMOOTHED: f64 = 0.25;
/// Lattices of up to this many nodes per axis are solved directly.
const COARSEST: usize = 3;

struct Level {
    line: usize,           // nodes along the first axis, which runs fastest
    lines: Vec<usize>,     // for every line along it, the line of the next lattice that it becomes part of
    stencil: Stencil<f32>,
    around: Vec<f64>,      // the sum of the weights of every node
    excess: Vec<f64>,      // what the diagonal has above that
    diagonal: Vec<f32>,
    inverse: Vec<f32>,
    steps: [f32; 2],       // of the smoother
    x: Vec<f32>,
    y: Vec<f32>,
    right: Vec<f32>,
}

pub struct Multigrid {
    levels: Vec<Level>,
    last: Vec<Vec<(usize, f64)>>, // the rows of the coarsest lattice
    around: Vec<f64>,
    excess: Vec<f64>,
    factor: Vec<f64>, // its Cholesky factor
}

fn sums(rows: &[Vec<(usize, f64)>]) -> Vec<f64> {
    rows.iter().map(|row| row.iter().map(|&(_, w)| w).sum()).collect()
}

impl Multigrid {
    /// For the weights `rows` on a lattice with `dims` nodes per axis, of which the first runs fastest.
    pub fn new(rows: Vec<Vec<(usize, f64)>>, dims: &[usize]) -> Self {
        let (mut rows, mut dims) = (rows, dims.to_vec());
        let mut levels = vec![];
        while dims.iter().any(|&d| d > COARSEST) {
            let next: Vec<usize> = dims.iter().map(|&d| (d / 2).max(1)).collect();
            let parent = |node: usize| {
                let (mut rest, mut place, mut stride) = (node, 0, 1);
                for (&d, &n) in dims.iter().zip(&next) {
                    place += (rest % d / 2).min(n - 1) * stride;
                    rest /= d;
                    stride *= n;
                }
                place
            };
            let mut coarse = vec![std::collections::BTreeMap::new(); next.iter().product()];
            for (node, row) in rows.iter().enumerate() {
                let own = parent(node);
                for &(to, weight) in row {
                    if parent(to) != own {
                        *coarse[own].entry(parent(to)).or_insert(0.0) += STIFFNESS * weight;
                    }
                }
            }
            let (size, around) = (rows.len(), sums(&rows));
            // two steps of the Chebyshev iteration
            let high = highest(&Stencil::new(&rows), &around);
            let (middle, half) = ((1.0 + SMOOTHED) * high / 2.0, (1.0 - SMOOTHED) * high / 2.0);
            let steps = [1.0 / middle, 1.0 / (1.0 - (half / middle).powi(2) / 2.0)].map(|v| v as f32);
            levels.push(Level {
                line: dims[0], lines: (0..size / dims[0]).map(|line| parent(line * dims[0]) / next[0]).collect(),
                stencil: Stencil::new(&rows), around, steps, excess: vec![0.0; size], diagonal: vec![0.0; size],
                inverse: vec![0.0; size], x: vec![0.0; size], y: vec![0.0; size], right: vec![0.0; size],
            });
            rows = coarse.into_iter().map(|row| row.into_iter().collect()).collect();
            dims = next;
        }
        let size = rows.len();
        Multigrid { levels, around: sums(&rows), last: rows, excess: vec![0.0; size], factor: vec![0.0; size * size] }
    }

    /// Take the diagonal of the matrix; false if the matrix is singular.
    #[inline(never)]
    pub fn prepare(&mut self, diagonal: &[f64]) -> bool {
        widest(#[inline(always)] || self.collect(diagonal));
        self.factorize()
    }

    #[inline(always)]
    fn collect(&mut self, diagonal: &[f64]) {
        for k in 0..self.levels.len() {
            let (here, after) = self.levels.split_at_mut(k + 1);
            let level = &mut here[k];
            if k == 0 {
                for ((e, &d), &a) in level.excess.iter_mut().zip(diagonal).zip(&level.around) {
                    *e = if d > a { d - a } else { 0.0 };
                }
            }
            for (((d, i), &e), &a) in level.diagonal.iter_mut().zip(&mut level.inverse).zip(&level.excess).zip(&level.around) {
                *d = (e + a) as f32;
                *i = (1.0 / (e + a)) as f32;
            }
            let coarse = after.first_mut().map(|l| &mut l.excess).unwrap_or(&mut self.excess);
            restrict(level.line, &level.lines, &level.excess, coarse);
        }
    }

    fn factorize(&mut self) -> bool {
        let n = self.last.len();
        let f = &mut self.factor;
        f.fill(0.0);
        for (i, row) in self.last.iter().enumerate() {
            f[i * n + i] = self.around[i] + self.excess[i];
            for &(j, weight) in row {
                f[i * n + j] = -weight;
            }
        }
        for j in 0..n {
            for k in 0..j {
                for i in j..n {
                    f[i * n + j] -= f[i * n + k] * f[j * n + k];
                }
            }
            let pivot = f[j * n + j];
            if !(pivot > 1e-14 * (self.around[j] + self.excess[j])) || !pivot.is_finite() {
                return false;
            }
            let root = pivot.sqrt();
            for i in j..n {
                f[i * n + j] /= root;
            }
        }
        true
    }

    /// `z` near the solution of `A z = r`, where `size` is the norm of r.
    #[inline(never)]
    pub fn cycle(&mut self, r: &[f64], z: &mut [f64], size: f64) {
        widest(#[inline(always)] || self.run(r, z, size))
    }

    #[inline(always)]
    fn run(&mut self, r: &[f64], z: &mut [f64], size: f64) {
        // residuals fall by many orders of magnitude, further than single precision reaches
        let unit = 1.0 / size;
        for (own, &r) in self.levels[0].right.iter_mut().zip(r) {
            *own = (r * unit) as f32;
        }
        let count = self.levels.len();
        for k in 0..count {
            let (here, after) = self.levels.split_at_mut(k + 1);
            let level = &mut here[k];
            let [first, second] = level.steps;
            for ((y, &b), &i) in level.y.iter_mut().zip(&level.right).zip(&level.inverse) {
                *y = first * i * b;
            }
            level.x.fill(0.0);
            level.step(first, second);
            level.stencil.residual(&level.diagonal, &level.x, &level.right, &mut level.y);
            if let Some(next) = after.first_mut() {
                restrict(level.line, &level.lines, &level.y, &mut next.right);
            } else {
                restrict(level.line, &level.lines, &level.y, &mut self.excess); // `prepare` writes it again
            }
        }
        let n = self.last.len();
        let (f, x) = (&self.factor, &mut self.excess);
        for i in 0..n {
            x[i] = (0..i).fold(x[i], |sum, k| sum - f[i * n + k] * x[k]) / f[i * n + i];
        }
        for i in (0..n).rev() {
            x[i] = (i + 1..n).fold(x[i], |sum, k| sum - f[k * n + i] * x[k]) / f[i * n + i];
        }
        for k in (0..count).rev() {
            let (here, after) = self.levels.split_at_mut(k + 1);
            let level = &mut here[k];
            if let Some(next) = after.first() {
                prolong(level.line, &level.lines, &next.x, &mut level.x);
            } else {
                prolong(level.line, &level.lines, &self.excess, &mut level.x);
            }
            let [first, second] = level.steps;
            let (inverse, right) = (&level.inverse[..], &level.right[..]);
            assert!(inverse.len() == level.stencil.size && right.len() == level.stencil.size);
            level.stencil.sweep(&level.x, &mut level.y, #[inline(always)] |i, x, around, _| unsafe {
                x + first * (*inverse.get_unchecked(i) * (*right.get_unchecked(i) + around) - x)
            });
            level.step(first, second);
        }
        for (z, &x) in z.iter_mut().zip(&self.levels[0].x) {
            *z = x as f64 * size;
        }
    }
}

impl Level {
    /// The second step of the Chebyshev iteration for `A x = right`, from x and y, the values before and after the
    /// first; leaves the result in x.
    #[inline(always)]
    fn step(&mut self, first: f32, second: f32) {
        let (inverse, right) = (&self.inverse[..], &self.right[..]);
        assert!(inverse.len() == self.stencil.size && right.len() == self.stencil.size);
        self.stencil.sweep(&self.y, &mut self.x, #[inline(always)] |i, y, around, x| unsafe {
            x + second * (y + first * (*inverse.get_unchecked(i) * (*right.get_unchecked(i) + around) - y) - x)
        });
    }
}

/// The sums over the blocks.
#[inline(always)]
fn restrict<A: Real, B: Real>(line: usize, lines: &[usize], fine: &[A], coarse: &mut [B]) {
    coarse.fill(B::default());
    let half = (line / 2).max(1);
    for (own, &to) in fine.chunks_exact(line).zip(lines) {
        let sums = &mut coarse[to * half..][..half];
        for (sum, pair) in sums.iter_mut().zip(own.chunks_exact(2)) {
            *sum += B::of((pair[0] + pair[1]).wide());
        }
        if line % 2 == 1 {
            sums[half - 1] += B::of(own[line - 1].wide());
        }
    }
}

/// Every node gets the value of its block added.
#[inline(always)]
fn prolong<A: Real, B: Real>(line: usize, lines: &[usize], coarse: &[A], fine: &mut [B]) {
    let half = (line / 2).max(1);
    for (own, &from) in fine.chunks_exact_mut(line).zip(lines) {
        let values = &coarse[from * half..][..half];
        for (pair, &value) in own.chunks_exact_mut(2).zip(values) {
            let value = B::of(value.wide());
            pair[0] += value;
            pair[1] += value;
        }
        if line % 2 == 1 {
            own[line - 1] += B::of(values[half - 1].wide());
        }
    }
}
