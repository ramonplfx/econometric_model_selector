export interface AcfLagPoint {
  lag: number;
  acf: number;
  ciUpper: number;
  ciLower: number;
}

/**
 * Computes sample autocorrelation function (ACF) for lags 1..maxLag
 * with asymptotic 95% white-noise bands (+/- 1.96 / sqrt(n)).
 */
export function computeResidualAcf(
  residuals: readonly number[],
  requestedMaxLag = 12,
): AcfLagPoint[] {
  const n = residuals.length;
  if (n < 4) return [];

  let mean = 0;
  for (let i = 0; i < n; i++) mean += residuals[i];
  mean /= n;

  let denom = 0;
  for (let i = 0; i < n; i++) {
    const d = residuals[i] - mean;
    denom += d * d;
  }
  if (denom <= 0) return [];

  const maxLag = Math.max(1, Math.min(requestedMaxLag, Math.floor(n / 3)));
  const ci = 1.96 / Math.sqrt(n);
  const points: AcfLagPoint[] = [];

  for (let lag = 1; lag <= maxLag; lag++) {
    let num = 0;
    for (let t = lag; t < n; t++) {
      num += (residuals[t] - mean) * (residuals[t - lag] - mean);
    }
    points.push({
      lag,
      acf: num / denom,
      ciUpper: ci,
      ciLower: -ci,
    });
  }

  return points;
}
