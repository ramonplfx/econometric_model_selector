/**
 * R-standard Gaussian log-likelihood and information criteria for linear models.
 *
 * Conventions (matching R's stats::logLik, stats::AIC, stats::BIC, and MuMIn/ARDL AICc):
 *   kParams = kCoef + 1 (estimated regression coefficients including intercept, plus sigma^2)
 *   logLik  = -n/2 * (ln(2*pi) + 1 + ln(RSS / n))
 *   AIC     = -2 * logLik + 2 * kParams
 *   BIC     = -2 * logLik + ln(n) * kParams
 *   AICc    = AIC + (2 * kParams * (kParams + 1)) / (n - kParams - 1)
 */

const TWO_PI = 2 * Math.PI;

export function logLikelihoodGaussian(n: number, rss: number): number {
  if (n <= 0 || rss < 0 || Number.isNaN(rss)) return NaN;
  if (rss === 0) return Infinity;
  return -0.5 * n * (Math.log(TWO_PI) + 1 + Math.log(rss / n));
}

export function aicR(n: number, rss: number, kCoef: number): number {
  const ll = logLikelihoodGaussian(n, rss);
  if (!Number.isFinite(ll)) return NaN;
  const kParams = kCoef + 1;
  return -2 * ll + 2 * kParams;
}

export function bicR(n: number, rss: number, kCoef: number): number {
  const ll = logLikelihoodGaussian(n, rss);
  if (!Number.isFinite(ll)) return NaN;
  const kParams = kCoef + 1;
  return -2 * ll + Math.log(n) * kParams;
}

export function aiccR(n: number, rss: number, kCoef: number): number {
  const aic = aicR(n, rss, kCoef);
  if (!Number.isFinite(aic)) return NaN;
  const kParams = kCoef + 1;
  const denom = n - kParams - 1;
  if (denom <= 0) return Infinity;
  return aic + (2 * kParams * (kParams + 1)) / denom;
}

export function totalSumOfSquares(y: Float64Array, hasIntercept = true): number {
  const n = y.length;
  if (n === 0) return NaN;
  if (!hasIntercept) {
    let sumSq = 0;
    for (let i = 0; i < n; i++) {
      sumSq += y[i] * y[i];
    }
    return sumSq;
  }
  let mean = 0;
  for (let i = 0; i < n; i++) {
    mean += y[i];
  }
  mean /= n;

  let tss = 0;
  for (let i = 0; i < n; i++) {
    const d = y[i] - mean;
    tss += d * d;
  }
  return tss;
}

export function rSquared(rss: number, tss: number): number {
  if (tss <= 0 || Number.isNaN(rss) || Number.isNaN(tss)) return NaN;
  return 1 - rss / tss;
}

export function adjRSquared(
  r2: number,
  n: number,
  kCoef: number,
  hasIntercept = true,
): number {
  if (Number.isNaN(r2) || n <= kCoef) return NaN;
  const dfInt = hasIntercept ? 1 : 0;
  return 1 - ((1 - r2) * (n - dfInt)) / (n - kCoef);
}
