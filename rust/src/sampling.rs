//! Random numbers and the draws that a rule can ask for at one node.

use crate::math;

#[inline(always)]
pub fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

const STREAMS: usize = 8;
const READY: usize = 32;

/// Eight generators xoshiro256++ side by side, which the compiler turns into SIMD code. Every step, stage and block
/// of nodes has generators of its own.
pub struct Rng {
    state: [[u64; STREAMS]; 4],
    ready: [f64; READY],
    used: usize,
}

impl Rng {
    pub fn new(seed: u64, step: u64, stage: u64, block: u64) -> Self {
        let a = mix(seed ^ 0x9E3779B97F4A7C15);
        let b = mix(a.wrapping_add(step.wrapping_mul(0xD1342543DE82EF95)));
        let mut z = mix(b.wrapping_add((stage << 40) ^ block).wrapping_mul(0x9E3779B97F4A7C15));
        let mut state = [[0; STREAMS]; 4];
        for word in state.iter_mut().flatten() {
            z = z.wrapping_add(0x9E3779B97F4A7C15);
            *word = mix(z);
        }
        Rng { state, ready: [0.0; READY], used: READY }
    }

    /// Numbers in [0, 1), as many as fit into whole groups of eight.
    #[inline(always)]
    pub fn fill(&mut self, out: &mut [f64]) {
        let [mut s0, mut s1, mut s2, mut s3] = self.state;
        for group in out.chunks_exact_mut(STREAMS) {
            for k in 0..STREAMS {
                let sum = s0[k].wrapping_add(s3[k]);
                let bits = ((sum << 23) | (sum >> 41)).wrapping_add(s0[k]);
                let t = s1[k] << 17;
                s2[k] ^= s0[k];
                s3[k] ^= s1[k];
                s1[k] ^= s2[k];
                s0[k] ^= s3[k];
                s2[k] ^= t;
                s3[k] = (s3[k] << 45) | (s3[k] >> 19);
                group[k] = f64::from_bits((bits >> 12) | 0x3FF0000000000000) - 1.0;
            }
        }
        self.state = [s0, s1, s2, s3];
    }

    /// In [0, 1).
    #[inline(always)]
    pub fn uniform(&mut self) -> f64 {
        if self.used == READY {
            self.refill();
        }
        let value = self.ready[self.used];
        self.used += 1;
        value
    }

    #[inline(never)]
    fn refill(&mut self) {
        let mut ready = [0.0; READY];
        self.fill(&mut ready);
        self.ready = ready;
        self.used = 0;
    }

    /// 0, ..., n - 1, all alike.
    #[inline(always)]
    pub fn below(&mut self, n: usize) -> usize {
        // the 52 bits behind the point of the uniform number, times n
        (((self.uniform() + 1.0).to_bits() & 0xFFFFFFFFFFFFF) as u128 * n as u128 >> 52) as usize
    }

    pub fn normal(&mut self) -> f64 {
        math::normals(self.uniform(), self.uniform()).0
    }

    /// Normal numbers for a whole lane.
    #[inline(always)]
    pub fn fill_normal<const N: usize>(&mut self, out: &mut [f64; N]) {
        self.fill(out);
        let (first, second) = out.split_at_mut(N / 2);
        for (a, b) in first.iter_mut().zip(second) {
            (*a, *b) = math::normals(*a, *b);
        }
    }

    /// Of this shape and scale 1 (Marsaglia and Tsang 2000).
    pub fn gamma(&mut self, shape: f64) -> f64 {
        if !(shape > 0.0) {
            return if shape == 0.0 { 0.0 } else { f64::NAN };
        }
        if shape == f64::INFINITY {
            return shape;
        }
        if shape < 1.0 {
            let u = 1.0 - self.uniform();
            return self.gamma(shape + 1.0) * math::exp(math::ln(u) / shape);
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.normal();
            let root = 1.0 + c * x;
            let v = root * root * root;
            if v > 0.0 && math::ln(1.0 - self.uniform()) < 0.5 * x * x + d - d * v + d * math::ln(v) {
                return d * v;
            }
        }
    }

    pub fn binomial(&mut self, n: u64, p: f64) -> u64 {
        if n == 0 || !(p > 0.0) {
            return 0;
        }
        if p >= 1.0 {
            return n;
        }
        if n <= 12 {
            return (0..n).map(|_| (self.uniform() < p) as u64).sum();
        }
        if p > 0.5 {
            return n - self.binomial(n, 1.0 - p);
        }
        // of many uniform numbers between 0 and 1, how many are below p? The one in the middle decides about half of them
        let middle = n / 2 + 1;
        if n as f64 * p > 200.0 {
            let (below, above) = (self.gamma(middle as f64), self.gamma((n + 1 - middle) as f64));
            let x = below / (below + above);
            return if x < p { middle + self.binomial(n - middle, (p - x) / (1.0 - x)) } else { self.binomial(middle - 1, p / x) };
        }
        // parts with a mean of at most 16, each by inversion of its distribution
        let part = ((16.0 / p) as u64).clamp(1, n);
        let (mut left, mut total) = (n, 0);
        while left > 0 {
            let m = part.min(left);
            left -= m;
            let ratio = p / (1.0 - p);
            let mut weight = math::exp(m as f64 * math::ln_1p(-p));
            let (mut u, mut k) = (self.uniform(), 0u64);
            while u >= weight && k < m {
                u -= weight;
                k += 1;
                weight *= ratio * (m - k + 1) as f64 / k as f64;
            }
            total += k;
        }
        total
    }

    pub fn poisson(&mut self, mean: f64) -> f64 {
        if mean == f64::INFINITY {
            return mean;
        }
        if mean > 200.0 {
            // the time of one of the last events that are expected, and the events before or after it (Ahrens and Dieter 1974)
            let event = (0.875 * mean).floor();
            let time = self.gamma(event);
            return if time < mean { event + self.poisson(mean - time) } else { self.binomial(event as u64 - 1, mean / time) as f64 };
        }
        let (mut left, mut total) = (mean, 0u64);
        while left > 0.0 {
            let part = left.min(16.0);
            left -= part;
            let limit = math::exp(-part);
            let mut product = self.uniform();
            while product > limit {
                total += 1;
                product *= self.uniform();
            }
        }
        total as f64
    }

    /// How many of `number` things drawn from `good + bad` ones are good.
    pub fn hypergeometric(&mut self, good: f64, bad: f64, number: f64) -> f64 {
        let (mut good, mut all, mut found) = (good, good + bad, 0.0);
        if !(all < f64::INFINITY) {
            return f64::NAN;
        }
        if number * 2.0 > all {
            return good - self.hypergeometric(good, bad, all - number); // those that are left
        }
        for _ in 0..number as u64 {
            if self.uniform() * all < good {
                good -= 1.0;
                found += 1.0;
            }
            all -= 1.0;
        }
        found
    }

    /// `n` of the channels in `order`, moved to its front.
    #[inline(always)]
    pub fn choose(&mut self, order: &mut [usize], n: usize) {
        let len = order.len();
        for k in 0..n.min(len.saturating_sub(1)) {
            let other = k + self.below(len - k);
            order.swap(k, other);
        }
    }

    /// `n` cells on channels with the probabilities `p`, added to `out`.
    pub fn multinomial(&mut self, n: u64, p: &[f64], out: &mut [f64]) {
        let last = p.len() - 1;
        if n <= 2 * p.len() as u64 {
            let total: f64 = p.iter().sum();
            for _ in 0..n {
                let mut u = self.uniform() * total;
                let mut k = 0;
                while k < last && u >= p[k] {
                    u -= p[k];
                    k += 1;
                }
                while k > 0 && p[k] == 0.0 {
                    k -= 1; // rounding must not choose a channel of probability 0
                }
                out[k] += 1.0;
            }
            return;
        }
        let (mut left, mut rest) = (n, p.iter().sum::<f64>());
        for k in 0..last {
            if left == 0 {
                return;
            }
            let here = if rest > 0.0 { self.binomial(left, (p[k] / rest).min(1.0)) } else { 0 };
            out[k] += here as f64;
            left -= here;
            rest -= p[k];
        }
        out[last] += left as f64;
    }

    /// `n` occupied channels with `P(s) ~ exp(sum of the scores of the occupied channels)`.
    ///
    /// `sums[i][m]` is the summed weight of all ways to put `m` cells into the channels from `i` on.
    pub fn occupation(&mut self, n: usize, scores: &[f64], sums: &mut Vec<f64>, taken: &mut [bool]) {
        let len = scores.len();
        taken.fill(false);
        if n == 0 {
            return;
        }
        if n >= len {
            taken.fill(true);
            return;
        }
        let top = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let low = scores.iter().cloned().fold(f64::INFINITY, f64::min);
        let row = n + 1;
        sums.clear();
        if top - low > 600.0 / n as f64 {
            return self.occupation_of_extremes(n, scores, sums, taken);
        }
        sums.resize((len + 1) * row, 0.0);
        let mut weight = [0.0f64; 64];
        for (w, s) in weight.iter_mut().zip(scores) {
            *w = math::exp(s - top);
        }
        sums[len * row] = 1.0;
        for i in (0..len).rev() {
            let (head, tail) = sums.split_at_mut((i + 1) * row);
            let (here, after) = (&mut head[i * row..], &tail[..row]);
            here[0] = 1.0;
            for m in 1..=n.min(len - i) {
                here[m] = after[m] + weight[i] * after[m - 1];
            }
        }
        let mut left = n;
        for i in 0..len {
            if left == 0 {
                return;
            }
            if self.uniform() * sums[i * row + left] < weight[i] * sums[(i + 1) * row + left - 1] {
                taken[i] = true;
                left -= 1;
            }
        }
    }

    /// The same with logarithms, for scores so far apart that their exponentials vanish.
    fn occupation_of_extremes(&mut self, n: usize, scores: &[f64], sums: &mut Vec<f64>, taken: &mut [bool]) {
        let (len, row) = (scores.len(), n + 1);
        sums.resize((len + 1) * row, f64::NEG_INFINITY);
        sums[len * row] = 0.0;
        for i in (0..len).rev() {
            sums[i * row] = 0.0;
            for m in 1..=n.min(len - i) {
                sums[i * row + m] = log_add(sums[(i + 1) * row + m], scores[i] + sums[(i + 1) * row + m - 1]);
            }
        }
        let mut left = n;
        for i in 0..len {
            if left == 0 {
                return;
            }
            let p = math::exp(scores[i] + sums[(i + 1) * row + left - 1] - sums[i * row + left]);
            if left == len - i || self.uniform() < p {
                taken[i] = true;
                left -= 1;
            }
        }
    }
}

pub fn log_add(a: f64, b: f64) -> f64 {
    let (low, high) = if a < b { (a, b) } else { (b, a) };
    if high == f64::NEG_INFINITY || high == f64::INFINITY || low == f64::NEG_INFINITY {
        return if a.is_nan() || b.is_nan() { f64::NAN } else { high };
    }
    high + math::ln_1p(math::exp(low - high))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn occupation_follows_the_boltzmann_weights() {
        for scores in [[0.3, -1.0, 0.8, 0.0], [0.0, 400.0, 401.0, 399.5]] {
            let mut rng = Rng::new(1, 2, 3, 4);
            let (mut sums, mut taken, mut seen) = (Vec::new(), [false; 4], [0usize; 16]);
            for _ in 0..200_000 {
                rng.occupation(2, &scores, &mut sums, &mut taken);
                seen[taken.iter().enumerate().map(|(i, &t)| (t as usize) << i).sum::<usize>()] += 1;
            }
            let top: f64 = (0..16usize).filter(|s| s.count_ones() == 2).map(|s| score(s, &scores)).fold(f64::MIN, f64::max);
            let total: f64 = (0..16usize).filter(|s| s.count_ones() == 2).map(|s| (score(s, &scores) - top).exp()).sum();
            for s in (0..16usize).filter(|s| s.count_ones() == 2) {
                let p = (score(s, &scores) - top).exp() / total;
                let error = (p * (1.0 - p) / 200_000.0).sqrt() + 1e-9;
                assert!((seen[s] as f64 / 200_000.0 - p).abs() < 4.5 * error, "{s} {p}");
            }
        }
    }

    fn score(state: usize, scores: &[f64]) -> f64 {
        scores.iter().enumerate().filter(|(i, _)| state >> i & 1 == 1).map(|(_, s)| s).sum()
    }

    #[test]
    fn binomial_and_poisson_have_the_right_moments() {
        let mut rng = Rng::new(5, 0, 0, 0);
        for (n, p) in [(7u64, 0.3), (40, 0.05), (300, 0.4), (5000, 0.9), (1 << 40, 1e-9), (1 << 52, 0.3)] {
            let draws: Vec<f64> = (0..100_000).map(|_| rng.binomial(n, p) as f64).collect();
            check(&draws, n as f64 * p, n as f64 * p * (1.0 - p));
        }
        for shape in [0.3, 1.0, 7.5, 1e6] {
            let draws: Vec<f64> = (0..100_000).map(|_| rng.gamma(shape)).collect();
            check(&draws, shape, shape);
        }
        for mean in [0.2, 5.0, 70.0, 230.0, 1e12] {
            let draws: Vec<f64> = (0..100_000).map(|_| rng.poisson(mean)).collect();
            check(&draws, mean, mean);
        }
        for (good, bad, number) in [(3.0, 5.0, 2.0), (30.0, 10.0, 25.0), (2.0, 90.0, 60.0)] {
            let draws: Vec<f64> = (0..100_000).map(|_| rng.hypergeometric(good, bad, number)).collect();
            let (all, p) = (good + bad, good / (good + bad));
            check(&draws, number * p, number * p * (1.0 - p) * (all - number) / (all - 1.0));
        }
        let mut lane = [0.0; 1 << 17];
        rng.fill_normal(&mut lane);
        check(&lane, 0.0, 1.0);
        // numbers without end give no endless loop
        assert_eq!((rng.gamma(f64::INFINITY), rng.poisson(f64::INFINITY)), (f64::INFINITY, f64::INFINITY));
        assert!(rng.hypergeometric(f64::INFINITY, 1.0, f64::INFINITY).is_nan());
    }

    /// Whole distributions: those that are put together from others, against the sum over their parts.
    #[test]
    fn large_numbers_have_the_right_distribution() {
        let mut rng = Rng::new(6, 0, 0, 0);
        let draws = 200_000;
        let (n, p) = (900u64, 0.3); // P(k) of the binomial distribution, and of the Poisson distribution with this mean
        let mean = n as f64 * p;
        let start = |log: f64| if log > -700.0 { log.exp() } else { 0.0 };
        let (mut a, mut b) = (start(n as f64 * (1.0 - p).ln()), start(-mean));
        let (mut below, mut expected) = ([0.0; 2], vec![]);
        for k in 0..n {
            below = [below[0] + a, below[1] + b];
            expected.push(below);
            a *= (n - k) as f64 / (k + 1) as f64 * p / (1.0 - p);
            b *= mean / (k + 1) as f64;
        }
        let counts: [Vec<f64>; 2] = [(0..draws).map(|_| rng.binomial(n, p) as f64).collect(), (0..draws).map(|_| rng.poisson(mean)).collect()];
        for (which, own) in counts.iter().enumerate() {
            for k in [225, 245, 260, 270, 280, 300, 320] {
                let (wanted, found) = (expected[k][which], own.iter().filter(|&&v| v <= k as f64).count() as f64 / draws as f64);
                let error = (wanted * (1.0 - wanted) / draws as f64).sqrt();
                assert!((found - wanted).abs() < 4.5 * error + 1e-6, "{which}: P(at most {k}) {found} instead of {wanted}");
            }
        }
    }

    fn check(draws: &[f64], mean: f64, variance: f64) {
        let n = draws.len() as f64;
        let m = draws.iter().sum::<f64>() / n;
        let v = draws.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / n;
        assert!((m - mean).abs() < 4.5 * (variance / n).sqrt(), "mean {m} instead of {mean}");
        assert!((v / variance - 1.0).abs() < 0.04, "variance {v} instead of {variance}");
    }
}
