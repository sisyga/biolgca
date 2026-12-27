//! Elementary functions of whole lanes, written so that the compiler turns them into SIMD code.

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

#[cfg(test)]
mod tests {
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
