//! The explicit Runge-Kutta methods of `scipy.integrate.solve_ivp` over a time of 1, with its step control.
//!
//! The same pairs of formulas, first step, norm and rules for the next step: the solution and the number of
//! evaluations agree with SciPy's to rounding.

use crate::stencil::{dot, widest};

/// A pair of formulas: the stages, and the weights of the estimated error.
pub struct Pair {
    stages: &'static [&'static [f64]], // the last one gives the new values
    error: &'static [f64],
    order: i32, // of the estimate
}

/// Bogacki and Shampine, order 3(2).
pub const RK23: Pair = Pair {
    stages: &[&[1.0 / 2.0], &[0.0, 3.0 / 4.0], &[2.0 / 9.0, 1.0 / 3.0, 4.0 / 9.0]],
    error: &[5.0 / 72.0, -1.0 / 12.0, -1.0 / 9.0, 1.0 / 8.0],
    order: 2,
};

/// Dormand and Prince, order 5(4).
pub const RK45: Pair = Pair {
    stages: &[
        &[1.0 / 5.0],
        &[3.0 / 40.0, 9.0 / 40.0],
        &[44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0],
        &[19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0],
        &[9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0],
        &[35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0],
    ],
    error: &[-71.0 / 57600.0, 0.0, 71.0 / 16695.0, -71.0 / 1920.0, 17253.0 / 339200.0, -22.0 / 525.0, 1.0 / 40.0],
    order: 4,
};

/// The values of the stages.
#[derive(Default)]
pub struct Stages {
    slopes: Vec<Vec<f64>>,
    next: Vec<f64>,
    error: Vec<f64>,
}

/// `out = y + h (weights · slopes)`.
fn combine(out: &mut [f64], y: &[f64], h: f64, weights: &[f64], slopes: &[Vec<f64>]) {
    let mut used: Vec<(f64, &[f64])> = vec![];
    for (&weight, slope) in weights.iter().zip(slopes) {
        if weight != 0.0 {
            used.push((h * weight, slope));
        }
    }
    widest(#[inline(always)] || match used.len() {
        1 => add::<1>(out, y, &used),
        2 => add::<2>(out, y, &used),
        3 => add::<3>(out, y, &used),
        4 => add::<4>(out, y, &used),
        5 => add::<5>(out, y, &used),
        6 => add::<6>(out, y, &used),
        _ => unreachable!("the methods have up to six slopes with a weight"),
    });
}

#[inline(always)]
fn add<const N: usize>(out: &mut [f64], y: &[f64], used: &[(f64, &[f64])]) {
    let (nodes, y) = (out.len(), &y[..out.len()]);
    let weights: [f64; N] = std::array::from_fn(|k| used[k].0);
    let slopes: [&[f64]; N] = std::array::from_fn(|k| &used[k].1[..nodes]);
    for i in 0..nodes {
        let mut sum = 0.0;
        for k in 0..N {
            sum += weights[k] * unsafe { slopes[k].get_unchecked(i) }; // of length `nodes`
        }
        out[i] = y[i] + sum;
    }
}

/// The root of the mean square of `x / (absolute + relative |y|)`, with the larger of |y| and |other|.
fn size(x: &[f64], y: &[f64], other: &[f64], absolute: f64, relative: f64, scaled: &mut Vec<f64>) -> f64 {
    scaled.clear();
    scaled.resize(x.len(), 0.0);
    widest(#[inline(always)] || {
        for (((s, &x), &y), &other) in scaled.iter_mut().zip(x).zip(y).zip(other) {
            let (y, other) = (y.abs(), other.abs());
            *s = x / (absolute + relative * if other > y { other } else { y });
        }
    });
    (dot(scaled, scaled) / x.len() as f64).sqrt()
}

/// Integrate `y' = slope(y)` over a time of 1. `slope` returns false if it fails. The number of evaluations; None if the
/// steps get too small, a number overflows, or it takes more than `most` evaluations.
pub fn integrate(pair: &Pair, mut slope: impl FnMut(&[f64], &mut [f64]) -> bool, y: &mut Vec<f64>, relative: f64,
                 absolute: f64, most: usize, work: &mut Stages) -> Option<usize> {
    let (nodes, last) = (y.len(), pair.stages.len());
    let Stages { slopes, next, error } = work;
    slopes.resize_with(last + 1, Vec::new);
    slopes.iter_mut().for_each(|s| s.resize(nodes, 0.0));
    next.resize(nodes, 0.0);
    let exponent = -1.0 / (pair.order as f64 + 1.0);
    let zero = vec![0.0; nodes];

    // the first step (Hairer, Norsett and Wanner, II.4)
    if !slope(y, &mut slopes[0]) {
        return None;
    }
    let d0 = size(y, y, y, absolute, relative, error);
    let d1 = size(&slopes[0], y, y, absolute, relative, error);
    let h0 = if d0 < 1e-5 || d1 < 1e-5 { 1e-6 } else { (0.01 * d0 / d1).min(1.0) };
    combine(next, y, h0, &[1.0], slopes);
    if !slope(next, &mut slopes[1]) {
        return None;
    }
    let (first, second) = slopes.split_at_mut(1);
    second[0].iter_mut().zip(&first[0]).for_each(|(b, &a)| *b -= a);
    let d2 = size(&second[0], y, y, absolute, relative, error) / h0;
    let h1 = if d1 <= 1e-15 && d2 <= 1e-15 { (h0 * 1e-3).max(1e-6) } else { (0.01 / d1.max(d2)).powf(-exponent) };
    let mut wanted = (100.0 * h0).min(h1).min(1.0);
    let mut evaluations = 2;

    let mut t = 0.0f64;
    while t < 1.0 {
        let least = 10.0 * (f64::from_bits(t.to_bits() + 1) - t); // of the next larger number
        wanted = wanted.max(least);
        let mut rejected = false;
        loop {
            if !(wanted >= least) || evaluations > most {
                return None;
            }
            let end = (t + wanted).min(1.0);
            let h = end - t;
            for (stage, weights) in pair.stages.iter().enumerate() {
                combine(next, y, h, weights, slopes);
                if !slope(next, &mut slopes[stage + 1]) {
                    return None;
                }
            }
            evaluations += last;
            combine(error, &zero, h, pair.error, slopes);
            let mut scaled = std::mem::take(&mut slopes[1]); // no longer needed
            let excess = size(error, y, next, absolute, relative, &mut scaled);
            slopes[1] = scaled;
            if excess < 1.0 {
                let factor = if excess == 0.0 { 10.0 } else { (0.9 * excess.powf(exponent)).min(10.0) };
                wanted = h * if rejected { factor.min(1.0) } else { factor };
                t = end;
                std::mem::swap(y, next);
                slopes.swap(0, last);
                break;
            }
            wanted = h * (0.9 * excess.powf(exponent)).max(0.2); // (also where the error is not a number)
            rejected = true;
        }
    }
    Some(evaluations)
}
