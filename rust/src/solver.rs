//! Conjugate gradients for the fields with an equation, as `scipy.sparse.linalg.cg` with a diagonal preconditioner.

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

fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut parts = [0.0; 4];
    let (heads, tails) = (a.chunks_exact(4), b.chunks_exact(4));
    let rest: f64 = heads.remainder().iter().zip(tails.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in heads.zip(tails) {
        for k in 0..4 {
            parts[k] += x[k] * y[k];
        }
    }
    parts.iter().sum::<f64>() + rest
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
