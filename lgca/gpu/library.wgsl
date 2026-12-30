// Functions that the programs written by translate.py use. All numbers are single precision.

fn inf() -> f32 { return bitcast<f32>(params[P]); }   // from a buffer: a shader must not name it
fn is_finite(a: f32) -> bool { return (bitcast<u32>(a) & 0x7f800000u) != 0x7f800000u; }
fn is_nan(a: f32) -> bool { return (bitcast<u32>(a) & 0x7fffffffu) > 0x7f800000u; }
fn flag(b: bool) -> f32 { return select(0.0, 1.0, b); }

// ---- elementary functions, also where the built-in ones are rough
fn ln(x: f32) -> f32 { return select(log(x), -inf(), x == 0.0); }
fn ln_1p(x: f32) -> f32 {
  if (abs(x) > 0.3) { return ln(1.0 + x); }
  let s = x / (2.0 + x); let z = s * s;
  return 2.0 * s * (1.0 + z * (1.0 / 3.0 + z * (0.2 + z * (1.0 / 7.0 + z * (1.0 / 9.0 + z / 11.0)))));
}
fn exp_m1(x: f32) -> f32 {
  if (abs(x) > 0.5) { return exp(x) - 1.0; }
  return x * (1.0 + x / 2.0 * (1.0 + x / 3.0 * (1.0 + x / 4.0 * (1.0 + x / 5.0 * (1.0 + x / 6.0 * (1.0 + x / 7.0 * (1.0 + x / 8.0)))))));
}
// some cards give tanh and the cosine a little above 1, and rules check that their probabilities are not
fn tanh_(x: f32) -> f32 { return select(clamp(tanh(clamp(x, -15.0, 15.0)), -1.0, 1.0), x, abs(x) < 1e-3); }
fn exp_(x: f32) -> f32 { let r = exp(x); return select(min(r, 1.0), max(r, 1.0), x > 0.0); }
fn sine(x: f32) -> f32 { return clamp(sin(x), -1.0, 1.0); }
fn cosine(x: f32) -> f32 { return clamp(cos(x), -1.0, 1.0); }
fn sign_(x: f32) -> f32 { return select(select(x, -1.0, x < 0.0), 1.0, x > 0.0); }
fn power(a: f32, b: f32) -> f32 {
  if (b == 0.0 || a == 1.0) { return 1.0; }
  if (b == 1.0) { return a; }
  if (b == 2.0) { return a * a; }
  if (a == 0.0) { return select(inf(), 0.0, b > 0.0); }
  if (b == trunc(b) && abs(b) <= 16.0) {
    var r = 1.0; for (var k = 0; k < i32(abs(b)); k++) { r *= a; }
    return select(r, 1.0 / r, b < 0.0);
  }
  if (a > 0.0) { return pow(a, b); }
  if (b != trunc(b)) { return inf() - inf(); }
  let odd = b * 0.5 != trunc(b * 0.5);
  return select(1.0, -1.0, odd) * pow(-a, b);
}
fn floor_divide(a: f32, b: f32) -> f32 {
  if (b == 0.0) { return a / b; }
  var q = floor(a / b);
  let r = fma(-q, b, a);
  if (r != 0.0 && (r < 0.0) != (b < 0.0)) { q -= 1.0; }
  else if (abs(r) >= abs(b)) { q += 1.0; }
  return q;
}
fn remainder(a: f32, b: f32) -> f32 { return fma(-floor_divide(a, b), b, a); }
fn log_add(a: f32, b: f32) -> f32 {
  let high = max(a, b); let low = min(a, b);
  if (low < -3.4e38 || high > 3.4e38) { return high; }
  return high + ln_1p(exp(low - high));
}

/// `c^(n-1) / (k^n + c^n)`, and `k^n / (k^n + c^n)`, with powers of numbers up to 1 only.
fn hill(c: f32, k: f32, n: f32) -> vec2f {
  if (c <= k) { let last = power(c / k, n - 1.0); let share = 1.0 / (1.0 + last * c / k); return vec2f(last * share / k, share); }
  let whole = power(k / c, n); let share = 1.0 / (1.0 + whole);
  return vec2f(share / c, whole * share);
}

// ---- random numbers: xoshiro128++ (Blackman and Vigna), one generator per node, stage and step; seeded with pcg4d
// (Jarzynski and Olano 2020), twice, because numbers that differ in the highest bits alone give related results once
var<private> rng: vec4u;
fn pcg4d(seed: vec4u) -> vec4u {
  var v = seed * 1664525u + 1013904223u;
  v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
  v ^= v >> vec4u(16u);
  v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
  return v;
}
fn start_rng(node: u32, stage: u32, step: u32) {
  rng = pcg4d(pcg4d(vec4u(node, step, stage, params[P + 1u])) ^ vec4u(params[P + 2u], 0u, 0u, 0u));
  rng.x |= u32(all(rng == vec4u(0u)));
}
fn bits() -> u32 {
  let sum = rng.x + rng.w;
  let result = ((sum << 7u) | (sum >> 25u)) + rng.x;
  let t = rng.y << 9u;
  rng.z ^= rng.x; rng.w ^= rng.y; rng.y ^= rng.z; rng.x ^= rng.w; rng.z ^= t;
  rng.w = (rng.w << 11u) | (rng.w >> 21u);
  return result;
}
/// In [0, 1); fine steps near 0, so that rare events keep their probability.
fn uniform_() -> f32 { return min(f32(bits()) * 2.3283064365386963e-10, 0.99999994); }
/// In (0, 1].
fn positive() -> f32 { return (f32(bits()) + 1.0) * 2.3283064365386963e-10; }
/// 0, ..., n - 1 for n up to 65536.
fn below(n: u32) -> u32 { let x = bits(); return ((x >> 16u) * n + (((x & 0xffffu) * n) >> 16u)) >> 16u; }
fn normal() -> f32 { let r = sqrt(-2.0 * log(positive())); return r * cos(6.283185307 * uniform_()); }
fn exponential() -> f32 { return -log(positive()); }

fn gamma(shape0: f32) -> f32 {   // Marsaglia and Tsang 2000
  if (!(shape0 > 0.0)) { return select(inf() - inf(), 0.0, shape0 == 0.0); }
  if (!is_finite(shape0)) { return shape0; }
  var boost = 1.0; var shape = shape0;
  if (shape < 1.0) { boost = exp(log(positive()) / shape); shape += 1.0; }
  let d = shape - 1.0 / 3.0; let c = 1.0 / sqrt(9.0 * d);
  for (var tries = 0; tries < 200; tries++) {
    let x = normal(); let t = c * x;
    if (t <= -1.0) { continue; }
    let v = (1.0 + t) * (1.0 + t) * (1.0 + t);
    if (log(positive()) < 0.5 * x * x + d * (1.0 - v) + 3.0 * d * ln_1p(t)) { return boost * d * v; }
  }
  return boost * d;
}

// Probabilities of the binomial and Poisson distributions without cancellation (Loader 2000)
fn deviance(x: f32, mean: f32) -> f32 {   // x ln(x / mean) + mean - x
  let t = (x - mean) / mean;
  if (abs(t) < 0.1) { return mean * t * t * (0.5 + t * (-1.0 / 6.0 + t * (1.0 / 12.0 + t * (-0.05 + t * (1.0 / 30.0 - t / 42.0))))); }
  if (x == 0.0) { return mean; }
  return x * log(x / mean) + mean - x;
}
fn stirling(k: f32) -> f32 {   // ln k! - ln(sqrt(2 pi k) (k / e)^k)
  if (k < 1.0) { return 0.0; }
  if (k < 9.0) {
    let t = array<f32, 9>(0.0, 0.0810614668, 0.0413406960, 0.0276779257, 0.0207906721, 0.0166446912, 0.0138761288, 0.0118967100, 0.0104112653);
    return t[u32(k)];
  }
  let z = 1.0 / (k * k);
  return (1.0 / 12.0 - z * (1.0 / 360.0 - z / 1260.0)) / k;
}
fn log_binomial(k: f32, n: f32, p: f32, q: f32) -> f32 {
  if (k == 0.0) { return n * ln_1p(-p); }
  if (k == n) { return n * log(p); }
  return stirling(n) - stirling(k) - stirling(n - k) - deviance(k, n * p) - deviance(n - k, n * q)
    + 0.5 * log(n / (6.283185307 * k * (n - k)));
}
fn log_poisson(k: f32, mean: f32) -> f32 {
  if (k == 0.0) { return -mean; }
  return -stirling(k) - deviance(k, mean) - 0.5 * log(6.283185307 * k);
}

fn binomial(n: f32, p0: f32) -> f32 {
  if (!(n > 0.0) || !(p0 > 0.0)) { return 0.0; }
  if (p0 >= 1.0) { return n; }
  if (n <= 12.0) {
    var k = 0.0; for (var i = 0; i < i32(n); i++) { k += flag(uniform_() < p0); }
    return k;
  }
  let flip = p0 > 0.5; let p = select(p0, 1.0 - p0, flip); let q = 1.0 - p;
  var k = 0.0;
  if (n * p < 10.0) {   // the gaps between successes
    let scale = 1.0 / ln_1p(-p); var at = 0.0;
    loop {
      at += floor(log(positive()) * scale) + 1.0;
      if (!(at <= n)) { break; }
      k += 1.0;
    }
  } else {   // Hoermann 1993, BTRS
    let s = sqrt(n * p * q); let b = 1.15 + 2.53 * s; let a = -0.0873 + 0.0248 * b + 0.01 * p;
    let c = n * p + 0.5; let limit = 0.92 - 4.2 / b; let alpha = (2.83 + 5.1 / b) * s;
    k = floor(c);
    var top = 0.0; var x = floor((n + 1.0) * p); var line = 0.0;   // first the largest probability: in the loop, to have the code once
    for (var tries = 0; tries <= 200; tries++) {
      if (tries > 0) {
        let u = uniform_() - 0.5; let v = positive(); let us = 0.5 - abs(u);
        x = floor((2.0 * a / us + b) * u + c);
        if (us >= 0.07 && v <= limit) { k = x; break; }
        if (!(x >= 0.0) || x > n) { continue; }
        line = log(v * alpha / (a / (us * us) + b)) + top;
      }
      let own = log_binomial(x, n, p, q);
      if (tries == 0) { top = own; } else if (line <= own) { k = x; break; }
    }
  }
  return select(k, n - k, flip);
}

fn poisson(mean: f32) -> f32 {
  if (!(mean > 0.0)) { return 0.0; }
  if (!is_finite(mean)) { return mean; }
  if (mean < 10.0) {
    let limit = exp(-mean); var product = positive(); var k = 0.0;
    while (product > limit) { k += 1.0; product *= positive(); }
    return k;
  }
  let b = 0.931 + 2.53 * sqrt(mean); let a = -0.059 + 0.02483 * b;   // Hoermann 1993, PTRS
  let scale = 1.1239 + 1.1328 / (b - 3.4); let limit = 0.9277 - 3.6224 / (b - 2.0);
  for (var tries = 0; tries < 200; tries++) {
    let u = uniform_() - 0.5; let v = positive(); let us = 0.5 - abs(u);
    let k = floor((2.0 * a / us + b) * u + mean + 0.43);
    if (us >= 0.07 && v <= limit) { return k; }
    if (!(k >= 0.0) || (us < 0.013 && v > us)) { continue; }
    if (log(v * scale / (a / (us * us) + b)) <= log_poisson(k, mean)) { return k; }
  }
  return floor(mean);
}

/// How many of `number` things drawn from `good + bad` ones are good.
fn hypergeometric(good0: f32, bad: f32, number0: f32) -> f32 {
  var good = good0; var all_ = good + bad;
  let rest = number0 * 2.0 > all_;
  let number = select(number0, all_ - number0, rest);
  var found = 0.0;
  for (var i = 0.0; i < number; i += 1.0) {
    if (uniform_() * all_ < good) { good -= 1.0; found += 1.0; }
    all_ -= 1.0;
  }
  return select(found, good0 - found, rest);
}

/// `n` of the channels whose bits are set, all choices alike.
fn choose(n0: f32, candidates: u32) -> u32 {
  var free = countOneBits(candidates); var n = min(u32(max(n0, 0.0)), free);
  if (n == 0u) { return 0u; }
  if (n == free) { return candidates; }
  // the fewer of the taken and the empty ones are drawn one after the other
  let empty = 2u * n > free; if (empty) { n = free - n; }
  var left = candidates;
  for (var i = 0u; i < n; i++) {
    var skip = below(free - i); var rest = left;
    while (skip > 0u) { rest &= rest - 1u; skip--; }
    left ^= rest & (~rest + 1u);
  }
  return select(candidates ^ left, left, empty);
}
