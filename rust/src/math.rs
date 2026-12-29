//! Elementary functions of whole lanes, written so that the compiler turns them into SIMD code.
//!
//! Those of the standard library come from the C library of the platform and differ in the last digit. These give the
//! same numbers everywhere, so that a seed gives the same run.

/// exp(x) to about one unit in the last place; subnormal below -708, infinity above 709.78.
#[inline(always)]
pub fn exp(x: f64) -> f64 {
    const SHIFT: f64 = 6755399441055744.0; // 1.5 * 2^52: adding it rounds to a whole number
    let t = x.clamp(-746.0, 710.0);
    let k = (t * std::f64::consts::LOG2_E + SHIFT) - SHIFT;
    let r = (t - k * 6.93147180369123816490e-01) - k * 1.90821492927058770002e-10;
    let mut p = 1.0 / 6227020800.0;
    p = p * r + 1.0 / 479001600.0;
    p = p * r + 1.0 / 39916800.0;
    p = p * r + 1.0 / 3628800.0;
    p = p * r + 1.0 / 362880.0;
    p = p * r + 1.0 / 40320.0;
    p = p * r + 1.0 / 5040.0;
    p = p * r + 1.0 / 720.0;
    p = p * r + 1.0 / 120.0;
    p = p * r + 1.0 / 24.0;
    p = p * r + 1.0 / 6.0;
    p = p * r + 0.5;
    p = p * r + 1.0;
    p = p * r + 1.0;
    // 2^k in two factors, so that no exponent leaves its range
    scale(p, k) + if x.is_nan() { f64::NAN } else { 0.0 }
}

#[inline(always)]
fn scale(p: f64, k: f64) -> f64 {
    const SHIFT: f64 = 6755399441055744.0;
    let one = (k * 0.5 + SHIFT) - SHIFT; // floor() is a function call on old processors
    let two = k - one;
    p * power(one) * power(two)
}

/// 2^k for a whole number k between -1022 and 1023.
#[inline(always)]
fn power(k: f64) -> f64 {
    // k + 1023 + 2^52 holds the biased exponent in its lowest bits
    f64::from_bits((k + 1023.0 + 4503599627370496.0).to_bits() << 52)
}

/// tanh(x), absolute error about 1e-16.
#[inline(always)]
pub fn tanh(x: f64) -> f64 {
    let e = exp(2.0 * x.clamp(-20.0, 20.0));
    let y = (e - 1.0) / (e + 1.0);
    if x.is_nan() { x } else { y }
}

/// ln(x) for a normal number x > 0, to about one unit in the last place; the series is that of fdlibm (e_log.c).
#[inline(always)]
fn ln_of_normal(x: f64) -> f64 {
    const ROOT: u64 = 0x3FE6A09E667F3BCD; // the bits of the square root of 1/2
    let bits = x.to_bits().wrapping_add(0x3FF0000000000000 - ROOT);
    // x = m 2^k with m from the root of 1/2 to that of 2
    let k = f64::from_bits(bits >> 52 | 0x4330000000000000) - (4503599627370496.0 + 1023.0);
    let f = f64::from_bits((bits & 0xFFFFFFFFFFFFF) + ROOT) - 1.0;
    let s = f / (2.0 + f);
    let (z, half) = (s * s, 0.5 * f * f);
    let w = z * z;
    let even = w * (3.999999999940941908e-01 + w * (2.222219843214978396e-01 + w * 1.531383769920937332e-01));
    let odd = z * (6.666666666666735130e-01 + w * (2.857142874366239149e-01
        + w * (1.818357216161805012e-01 + w * 1.479819860511658591e-01)));
    k * 6.93147180369123816490e-01 - ((half - (s * (half + even + odd) + k * 1.90821492927058770002e-10)) - f)
}

/// ln(x), to about one unit in the last place.
#[inline(always)]
pub fn ln(x: f64) -> f64 {
    if x >= f64::MIN_POSITIVE && x < f64::INFINITY { ln_of_normal(x) } else { x.ln() }
}

/// ln(1 + x), also for small x (Kahan's correction of the rounding of 1 + x).
#[inline(always)]
pub fn ln_1p(x: f64) -> f64 {
    let y = 1.0 + x;
    if y == 1.0 || y == f64::INFINITY { x } else { ln(y) * (x / (y - 1.0)) }
}

/// exp(x) - 1, also for small x.
#[inline(always)]
pub fn exp_m1(x: f64) -> f64 {
    let y = exp(x);
    if y == 1.0 { x } else if y == f64::INFINITY || y < 1e-17 { y - 1.0 } else { (y - 1.0) * (x / ln(y)) }
}

/// Two independent normal numbers from two uniform ones in [0, 1) (Box and Muller).
#[inline(always)]
pub fn normals(u: f64, v: f64) -> (f64, f64) {
    let r = (-2.0 * ln_of_normal(1.0 - u)).sqrt();
    // sine and cosine of the angle 2 pi v, from the nearest multiple of a right angle on (series of fdlibm, k_sin.c, k_cos.c)
    const SHIFT: f64 = 6755399441055744.0;
    let quarter = (4.0 * v + SHIFT) - SHIFT;
    let x = 2.0 * std::f64::consts::PI * (v - 0.25 * quarter);
    let z = x * x;
    let sine = x + x * z * (-1.66666666666666324348e-01 + z * (8.33333333332248946124e-03 + z * (-1.98412698298579493134e-04
        + z * (2.75573137070700676789e-06 + z * (-2.50507602534068634195e-08 + z * 1.58969099521155010221e-10)))));
    let cosine = 1.0 - (0.5 * z - z * z * (4.16666666666666019037e-02 + z * (-1.38888888888741095749e-03
        + z * (2.48015872894767294178e-05 + z * (-2.75573143513906633035e-07 + z * (2.08757232129817482790e-09
        + z * -1.13596475577881948265e-11))))));
    let odd = quarter == 1.0 || quarter == 3.0;
    let (c, s) = if odd { (sine, cosine) } else { (cosine, sine) };
    let c = if quarter == 1.0 || quarter == 2.0 { -c } else { c };
    let s = if quarter == 2.0 || quarter == 3.0 { -s } else { s };
    (r * c, r * s)
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    #[test]
    fn logarithms_and_normal_numbers_agree_with_the_standard_library() {
        let close = |a: f64, b: f64, x: f64| assert!((a - b).abs() <= 6e-16 * b.abs().max(1e-300), "{a} instead of {b} for {x}");
        for i in 1..200_000 {
            let x = i as f64 * 0.000_317;
            for x in [x, 1.0 / x, x * 1e-9, x * 1e200, 1.0 - x * 1e-3] {
                if x > 0.0 {
                    close(super::ln(x), x.ln(), x);
                }
                close(super::ln_1p(x), x.ln_1p(), x);
                close(super::exp_m1(x.min(700.0)), x.min(700.0).exp_m1(), x);
            }
            let (u, v) = (i as f64 / 200_000.0, (i * 7919 % 200_000) as f64 / 200_000.0);
            let (a, b) = super::normals(u, v);
            let r = (-2.0 * (1.0 - u).ln()).sqrt();
            assert!((a - r * (2.0 * PI * v).cos()).abs() < 3e-15 && (b - r * (2.0 * PI * v).sin()).abs() < 3e-15, "{u} {v}");
        }
        assert_eq!((super::ln(0.0), super::ln(1.0), super::ln(f64::INFINITY)), (f64::NEG_INFINITY, 0.0, f64::INFINITY));
        assert!(super::ln(-1.0).is_nan() && super::ln(f64::NAN).is_nan() && super::ln_1p(-1.5).is_nan());
        assert_eq!((super::ln_1p(-1.0), super::ln_1p(f64::INFINITY)), (f64::NEG_INFINITY, f64::INFINITY));
        assert_eq!((super::exp_m1(-800.0), super::exp_m1(800.0), super::exp_m1(0.0)), (-1.0, f64::INFINITY, 0.0));
        assert_eq!(super::normals(0.0, 0.3), (0.0, 0.0));
    }

    #[test]
    fn exp_and_tanh_agree_with_the_standard_library() {
        for i in -72000..71000 {
            let x = i as f64 * 0.00997;
            if x < 709.0 && x > -708.0 {
                assert!((super::exp(x) / x.exp() - 1.0).abs() < 1e-15, "exp({x})");
            }
            let y = x * 0.02;
            assert!((super::tanh(y) - y.tanh()).abs() < 6e-16, "tanh({y})");
        }
        assert_eq!(super::exp(f64::NEG_INFINITY), 0.0);
        assert_eq!(super::exp(f64::INFINITY), f64::INFINITY);
        assert!(super::exp(f64::NAN).is_nan());
    }
}
