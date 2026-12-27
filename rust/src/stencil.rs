//! Matrices of field equations: the same few entries at most nodes.
//!
//! `lgca/fields.py` builds the matrix of an equation, with its geometry and boundary conditions, as rows of a sparse
//! matrix. Most rows are alike, so a `Stencil` keeps them as pieces: ranges of nodes whose neighbours lie at the
//! same distances in memory and have the same weights. A product then needs no list of columns and runs in SIMD.

use std::ops::{Add, AddAssign, Div, Mul, Sub, SubAssign};

/// f64, and f32 for the multigrid cycle, which need not be accurate.
pub trait Real: Copy + Default + PartialOrd + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self>
    + Div<Output = Self> + AddAssign + SubAssign {
    fn of(value: f64) -> Self;
    fn wide(self) -> f64;
}

impl Real for f64 {
    #[inline(always)]
    fn of(value: f64) -> Self { value }
    #[inline(always)]
    fn wide(self) -> f64 { self }
}

impl Real for f32 {
    #[inline(always)]
    fn of(value: f64) -> Self { value as f32 }
    #[inline(always)]
    fn wide(self) -> f64 { self as f64 }
}

/// Runs `work` compiled for the widest registers that the processor has, where it is written as
/// `widest(#[inline(always)] || ...)` and calls only functions that are inlined.
#[inline(always)]
pub fn widest<R>(work: impl FnOnce() -> R) -> R {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2")]
        unsafe fn with_avx2<R>(work: impl FnOnce() -> R) -> R {
            work()
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { with_avx2(work) };
        }
    }
    work()
}

/// Nodes computed at a time.
const WIDTH: usize = 16;

/// Nodes whose neighbours lie at the same distances and have the same weights.
struct Pattern<T> {
    offsets: Vec<isize>,
    weights: Vec<T>,
    alike: bool,                // all weights are the same
    ranges: Vec<(usize, usize)>, // from, to; at least WIDTH nodes each
    others: Vec<u32>,           // nodes one by one, e.g. those at a side
}

/// The entries of a symmetric matrix off its diagonal, with the opposite sign: `(A x)_i = d_i x_i - sum w x_j`.
/// The diagonal `d` is not part of it, as the cells change it in every step.
pub struct Stencil<T> {
    pub size: usize,
    patterns: Vec<Pattern<T>>,
}

impl<T: Real> Stencil<T> {
    /// From the rows `(neighbour, weight)` of every node.
    pub fn new(rows: &[Vec<(usize, f64)>]) -> Self {
        assert!(rows.iter().flatten().all(|&(to, _)| to < rows.len()));
        let pattern = |node: usize| -> Vec<(isize, u64)> {
            rows[node].iter().map(|&(to, w)| (to as isize - node as isize, w.to_bits())).collect()
        };
        let mut known = std::collections::HashMap::new();
        let mut patterns: Vec<Pattern<T>> = vec![];
        let mut node = 0;
        while node < rows.len() {
            let own = pattern(node);
            let end = (node + 1..rows.len()).find(|&other| pattern(other) != own).unwrap_or(rows.len());
            let index = *known.entry(own.clone()).or_insert_with(|| {
                patterns.push(Pattern {
                    offsets: own.iter().map(|p| p.0).collect(), weights: rows[node].iter().map(|&(_, w)| T::of(w)).collect(),
                    alike: own.windows(2).all(|w| w[0].1 == w[1].1), ranges: vec![], others: vec![],
                });
                patterns.len() - 1
            });
            if end - node >= WIDTH {
                patterns[index].ranges.push((node, end));
            } else {
                patterns[index].others.extend((node..end).map(|n| n as u32));
            }
            node = end;
        }
        Stencil { size: rows.len(), patterns }
    }

    /// `out = diagonal x - neighbours`.
    #[inline(never)]
    pub fn apply(&self, diagonal: &[T], x: &[T], out: &mut [T]) {
        assert_eq!(diagonal.len(), self.size);
        widest(#[inline(always)] || self.sweep(x, out, #[inline(always)] |i, own, around, _| unsafe {
            *diagonal.get_unchecked(i) * own - around
        }));
    }

    /// `out = right - (diagonal x - neighbours)`.
    #[inline(never)]
    pub fn residual(&self, diagonal: &[T], x: &[T], right: &[T], out: &mut [T]) {
        assert!(right.len() == self.size && diagonal.len() == self.size);
        widest(#[inline(always)] || self.sweep(x, out, #[inline(always)] |i, own, around, _| unsafe {
            *right.get_unchecked(i) - (*diagonal.get_unchecked(i) * own - around)
        }));
    }

    /// `out[i] = put(i, x[i], weighted sum of x over the neighbours, out[i])` at every node, in any order.
    #[inline(always)]
    pub fn sweep(&self, x: &[T], out: &mut [T], put: impl Fn(usize, T, T, T) -> T) {
        // with these lengths every access below is inside: `new` checked the neighbours of every node
        assert!(x.len() == self.size && out.len() == self.size);
        for pattern in &self.patterns {
            unsafe {
                match pattern.offsets.len() {
                    2 => pattern.sweep::<2>(x, out, &put),
                    3 => pattern.sweep::<3>(x, out, &put),
                    4 => pattern.sweep::<4>(x, out, &put),
                    5 => pattern.sweep::<5>(x, out, &put),
                    6 => pattern.sweep::<6>(x, out, &put),
                    26 => pattern.sweep::<26>(x, out, &put),
                    _ => pattern.any_sweep(x, out, &put),
                }
            }
        }
    }

    /// The rows that `new` was given.
    pub fn rows(&self) -> Vec<Vec<(usize, f64)>> {
        let mut rows = vec![vec![]; self.size];
        for pattern in &self.patterns {
            let nodes = pattern.ranges.iter().flat_map(|&(from, to)| from..to).chain(pattern.others.iter().map(|&n| n as usize));
            for node in nodes {
                rows[node] = pattern.offsets.iter().zip(&pattern.weights)
                    .map(|(&offset, &weight)| ((node as isize + offset) as usize, weight.wide())).collect();
            }
        }
        rows
    }
}

impl<T: Real> Pattern<T> {
    /// `Stencil::sweep` for the nodes of this pattern, which has N neighbours.
    #[inline(always)]
    unsafe fn sweep<const N: usize>(&self, x: &[T], out: &mut [T], put: &impl Fn(usize, T, T, T) -> T) {
        let offsets: &[isize; N] = self.offsets[..].try_into().unwrap();
        let weights: &[T; N] = self.weights[..].try_into().unwrap();
        let (from, to) = (x.as_ptr(), out.as_mut_ptr());
        for &(start, end) in &self.ranges {
            // the last nodes are computed together, some of them again, from what was there before
            let tail = end - WIDTH;
            let before = *(to.add(tail) as *const [T; WIDTH]);
            let mut i = start;
            loop {
                let mut sum = [T::default(); WIDTH];
                if self.alike {
                    for &offset in offsets {
                        let around = &*(from.offset(i as isize + offset) as *const [T; WIDTH]);
                        for (s, &v) in sum.iter_mut().zip(around) {
                            *s += v;
                        }
                    }
                    for s in &mut sum {
                        *s = *s * weights[0];
                    }
                } else {
                    for (&offset, &weight) in offsets.iter().zip(weights) {
                        let around = &*(from.offset(i as isize + offset) as *const [T; WIDTH]);
                        for (s, &v) in sum.iter_mut().zip(around) {
                            *s += weight * v;
                        }
                    }
                }
                let own = &*(from.add(i) as *const [T; WIDTH]);
                let made = &mut *(to.add(i) as *mut [T; WIDTH]);
                let old = if i == tail { before } else { *made };
                for k in 0..WIDTH {
                    made[k] = put(i + k, own[k], sum[k], old[k]);
                }
                if i == tail {
                    break;
                }
                i = (i + WIDTH).min(tail);
            }
        }
        for &node in &self.others {
            let i = node as usize;
            let mut sum = T::default();
            for k in 0..N {
                sum += weights[k] * *from.offset(i as isize + offsets[k]);
            }
            *to.add(i) = put(i, *from.add(i), sum, *to.add(i));
        }
    }

    /// The same for any number of neighbours.
    #[inline(always)]
    unsafe fn any_sweep(&self, x: &[T], out: &mut [T], put: &impl Fn(usize, T, T, T) -> T) {
        for i in self.ranges.iter().flat_map(|&(from, to)| from..to).chain(self.others.iter().map(|&n| n as usize)) {
            let mut sum = T::default();
            for (&offset, &weight) in self.offsets.iter().zip(&self.weights) {
                sum += weight * *x.as_ptr().offset(i as isize + offset);
            }
            *out.get_unchecked_mut(i) = put(i, *x.get_unchecked(i), sum, *out.get_unchecked(i));
        }
    }
}

/// The largest eigenvalue of `1 - W / around` for the weights W and their sums `around`, by power iteration, with some
/// reserve. All others are at least 0, and what the cells add to the diagonal lowers it.
pub fn highest(stencil: &Stencil<f64>, around: &[f64]) -> f64 {
    let mut state = 1u32;
    let mut x: Vec<f64> = around.iter().map(|_| {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 8) as f64 / (1 << 23) as f64 - 1.0
    }).collect();
    let mut y = vec![0.0; x.len()];
    let mut top = 0.0;
    for _ in 0..40 {
        stencil.apply(around, &x, &mut y);
        for (y, &a) in y.iter_mut().zip(around) {
            *y = if a > 0.0 { *y / a } else { 0.0 };
        }
        let norm = dot(&y, &y).sqrt();
        top = norm / dot(&x, &x).sqrt().max(1e-300);
        for (x, &y) in x.iter_mut().zip(&y) {
            *x = y / norm.max(1e-300);
        }
    }
    if top.is_finite() { (1.05 * top).clamp(1.0, 2.0) } else { 2.0 }
}

const PARTS: usize = 8;

/// The sum of `term(a[i], b[i])`, in the same order on every processor.
#[inline(always)]
fn sum(a: &[f64], b: &[f64], term: impl Fn(f64, f64) -> f64) -> f64 {
    let mut parts = [0.0f64; PARTS];
    let (heads, tails) = (a.chunks_exact(PARTS), b.chunks_exact(PARTS));
    let rest: f64 = heads.remainder().iter().zip(tails.remainder()).map(|(&x, &y)| term(x, y)).sum();
    for (x, y) in heads.zip(tails) {
        for k in 0..PARTS {
            parts[k] += term(x[k], y[k]);
        }
    }
    parts.iter().sum::<f64>() + rest
}

/// The scalar product.
#[inline(never)]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    widest(#[inline(always)] || sum(a, b, #[inline(always)] |x, y| x * y))
}

/// The sum of all entries.
#[inline(never)]
pub fn total(a: &[f64]) -> f64 {
    widest(#[inline(always)] || sum(a, a, #[inline(always)] |x, _| x))
}

/// The largest absolute value; not finite if an entry is not.
#[inline(never)]
#[allow(clippy::eq_op)]
pub fn largest(a: &[f64]) -> f64 {
    widest(#[inline(always)] || {
        let mut parts = [0.0f64; PARTS];
        let mut odd = [0.0f64; PARTS]; // x - x is NaN for what is not finite
        let heads = a.chunks_exact(PARTS);
        for &x in heads.remainder() {
            parts[0] = if x.abs() > parts[0] { x.abs() } else { parts[0] };
            odd[0] += x - x;
        }
        for x in heads {
            for k in 0..PARTS {
                parts[k] = if x[k].abs() > parts[k] { x[k].abs() } else { parts[k] };
                odd[k] += x[k] - x[k];
            }
        }
        parts.iter().cloned().fold(0.0, f64::max) + odd.iter().sum::<f64>()
    })
}

/// Whether all values are finite and none is negative.
#[inline(never)]
pub fn usable(a: &[f64]) -> bool {
    widest(#[inline(always)] || {
        let mut bad = [0u64; PARTS];
        let heads = a.chunks_exact(PARTS);
        let rest = heads.remainder().iter().all(|&v| (0.0..f64::INFINITY).contains(&v));
        for part in heads {
            for (bad, &v) in bad.iter_mut().zip(part) {
                *bad |= !((v >= 0.0) & (v < f64::INFINITY)) as u64;
            }
        }
        rest && bad.iter().all(|&b| b == 0)
    })
}
