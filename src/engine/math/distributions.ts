/**
 * Pure TypeScript statistical distributions and special functions.
 * Designed for high-precision p-value computation (matching R's pt, pf, pchisq, pnorm)
 * inside browser Web Workers with zero external runtime dependencies.
 */

const LANCZOS_G = 7;
const LANCZOS_COEFFS = [
  0.99999999999980993,
  676.5203681218851,
  -1259.1392167224028,
  771.32342877765313,
  -176.61502916214059,
  12.507343278686905,
  -0.13857109526572012,
  9.9843695780195716e-6,
  1.5056327351493116e-7,
];

const MAX_ITER = 500;
const EPS = 3e-15;
const FPMIN = 1e-300;

/** Natural logarithm of the Gamma function via Lanczos approximation. */
export function logGamma(z: number): number {
  if (!Number.isFinite(z)) return NaN;
  if (z <= 0 && Number.isInteger(z)) return Infinity;

  if (z < 0.5) {
    return Math.log(Math.PI / Math.sin(Math.PI * z)) - logGamma(1 - z);
  }

  const shifted = z - 1;
  let acc = LANCZOS_COEFFS[0];
  for (let i = 1; i < LANCZOS_COEFFS.length; i++) {
    acc += LANCZOS_COEFFS[i] / (shifted + i);
  }
  const t = shifted + LANCZOS_G + 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (shifted + 0.5) * Math.log(t) - t + Math.log(acc);
}

function gammaSeries(a: number, x: number): number {
  const gln = logGamma(a);
  let ap = a;
  let del = 1 / a;
  let sum = del;
  for (let n = 1; n <= MAX_ITER; n++) {
    ap += 1;
    del *= x / ap;
    sum += del;
    if (Math.abs(del) < Math.abs(sum) * EPS) {
      break;
    }
  }
  return sum * Math.exp(-x + a * Math.log(x) - gln);
}

function gammaContinuedFraction(a: number, x: number): number {
  const gln = logGamma(a);
  let b = x + 1 - a;
  let c = 1 / FPMIN;
  let d = Math.abs(b) < FPMIN ? 1 / FPMIN : 1 / b;
  let h = d;
  for (let i = 1; i <= MAX_ITER; i++) {
    const an = -i * (i - a);
    b += 2;
    d = an * d + b;
    if (Math.abs(d) < FPMIN) d = FPMIN;
    c = b + an / c;
    if (Math.abs(c) < FPMIN) c = FPMIN;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) <= EPS) {
      break;
    }
  }
  return Math.exp(-x + a * Math.log(x) - gln) * h;
}

/** Regularized lower incomplete gamma function P(a, x). */
export function regLowerGamma(a: number, x: number): number {
  if (a <= 0 || Number.isNaN(a) || Number.isNaN(x)) return NaN;
  if (x <= 0) return 0;
  if (!Number.isFinite(x)) return 1;
  if (x < a + 1) {
    return Math.min(1, Math.max(0, gammaSeries(a, x)));
  }
  return Math.min(1, Math.max(0, 1 - gammaContinuedFraction(a, x)));
}

/** Regularized upper incomplete gamma function Q(a, x) = 1 - P(a, x). */
export function regUpperGamma(a: number, x: number): number {
  if (a <= 0 || Number.isNaN(a) || Number.isNaN(x)) return NaN;
  if (x <= 0) return 1;
  if (!Number.isFinite(x)) return 0;
  if (x < a + 1) {
    return Math.min(1, Math.max(0, 1 - gammaSeries(a, x)));
  }
  return Math.min(1, Math.max(0, gammaContinuedFraction(a, x)));
}

function betaContinuedFraction(a: number, b: number, x: number): number {
  const qab = a + b;
  const qap = a + 1;
  const qam = a - 1;
  let c = 1;
  let d = 1 - (qab * x) / qap;
  if (Math.abs(d) < FPMIN) d = FPMIN;
  d = 1 / d;
  let h = d;

  for (let m = 1; m <= MAX_ITER; m++) {
    const m2 = 2 * m;
    let aa = (m * (b - m) * x) / ((qam + m2) * (a + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < FPMIN) d = FPMIN;
    c = 1 + aa / c;
    if (Math.abs(c) < FPMIN) c = FPMIN;
    d = 1 / d;
    h *= d * c;

    aa = (-(a + m) * (qab + m) * x) / ((a + m2) * (qap + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < FPMIN) d = FPMIN;
    c = 1 + aa / c;
    if (Math.abs(c) < FPMIN) c = FPMIN;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) <= EPS) {
      break;
    }
  }
  return h;
}

/** Regularized incomplete beta function I_x(a, b). */
export function regIncompleteBeta(x: number, a: number, b: number): number {
  if (a <= 0 || b <= 0 || Number.isNaN(x) || Number.isNaN(a) || Number.isNaN(b)) {
    return NaN;
  }
  if (x <= 0) return 0;
  if (x >= 1) return 1;

  const bt = Math.exp(
    logGamma(a + b) -
      logGamma(a) -
      logGamma(b) +
      a * Math.log(x) +
      b * Math.log(1 - x),
  );

  if (x < (a + 1) / (a + b + 2)) {
    return Math.min(1, Math.max(0, (bt * betaContinuedFraction(a, b, x)) / a));
  }
  return Math.min(
    1,
    Math.max(0, 1 - (bt * betaContinuedFraction(b, a, 1 - x)) / b),
  );
}

/** Standard normal CDF (or survival function when lowerTail = false). */
export function pnorm(z: number, lowerTail = true): number {
  if (Number.isNaN(z)) return NaN;
  if (z === -Infinity) return lowerTail ? 0 : 1;
  if (z === Infinity) return lowerTail ? 1 : 0;
  if (z === 0) return 0.5;

  const tail = 0.5 * regUpperGamma(0.5, 0.5 * z * z);
  const cdf = z > 0 ? 1 - tail : tail;
  return lowerTail ? cdf : 1 - cdf;
}

/** Chi-square CDF (or upper-tail p-value when lowerTail = false). */
export function pchisq(x: number, df: number, lowerTail = true): number {
  if (df <= 0 || Number.isNaN(x) || Number.isNaN(df)) return NaN;
  if (x <= 0) return lowerTail ? 0 : 1;
  if (!Number.isFinite(x)) return lowerTail ? 1 : 0;
  return lowerTail ? regLowerGamma(df / 2, x / 2) : regUpperGamma(df / 2, x / 2);
}

/** Student's t CDF (or upper-tail probability when lowerTail = false). */
export function pt(t: number, df: number, lowerTail = true): number {
  if (df <= 0 || Number.isNaN(t) || Number.isNaN(df)) return NaN;
  if (t === -Infinity) return lowerTail ? 0 : 1;
  if (t === Infinity) return lowerTail ? 1 : 0;
  if (t === 0) return 0.5;

  const x = df / (df + t * t);
  const halfTwoTail = 0.5 * regIncompleteBeta(x, df / 2, 0.5);
  const cdf = t > 0 ? 1 - halfTwoTail : halfTwoTail;
  return lowerTail ? cdf : 1 - cdf;
}

/** Two-sided p-value for a Student's t-statistic, avoiding cancellation in extreme tails. */
export function twoSidedTPValue(t: number, df: number): number {
  if (df <= 0 || Number.isNaN(t) || Number.isNaN(df)) return NaN;
  if (!Number.isFinite(t)) return 0;
  if (t === 0) return 1;
  const x = df / (df + t * t);
  return Math.min(1, Math.max(0, regIncompleteBeta(x, df / 2, 0.5)));
}

/** F-distribution CDF (or upper-tail p-value when lowerTail = false). */
export function pf(f: number, df1: number, df2: number, lowerTail = true): number {
  if (df1 <= 0 || df2 <= 0 || Number.isNaN(f) || Number.isNaN(df1) || Number.isNaN(df2)) {
    return NaN;
  }
  if (f <= 0) return lowerTail ? 0 : 1;
  if (!Number.isFinite(f)) return lowerTail ? 1 : 0;

  if (lowerTail) {
    const x = (df1 * f) / (df1 * f + df2);
    return regIncompleteBeta(x, df1 / 2, df2 / 2);
  }
  const oneMinusX = df2 / (df2 + df1 * f);
  return regIncompleteBeta(oneMinusX, df2 / 2, df1 / 2);
}
