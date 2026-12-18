import { fitOls } from '../math/olsCore';
import type { AdfScreeningItem } from '../types';

/**
 * MacKinnon (2010) response-surface coefficients for ADF tau2 (intercept, no trend, N=1).
 * cv(T) = betaInf + beta1 / T + beta2 / T^2
 */
const MACKINNON_TAU2 = {
  p01: [-3.43035, -6.5393, -16.786],
  p05: [-2.86154, -2.8903, -4.234],
  p10: [-2.56677, -1.5384, -2.809],
} as const;

function mackinnonCritical(coeffs: readonly [number, number, number], tEff: number): number {
  return coeffs[0] + coeffs[1] / tEff + coeffs[2] / (tEff * tEff);
}

export interface AdfResult {
  statistic: number;
  critical1Pct: number;
  critical5Pct: number;
  critical10Pct: number;
  lagUsed: number;
  bic: number;
}

/**
 * Runs an Augmented Dickey-Fuller regression with intercept (urca::ur.df type = "drift"):
 *   Delta z_t = mu + gamma * z_{t-1} + sum_{j=1}^p delta_j * Delta z_{t-j} + e_t
 */
export function adfTestDrift(series: Float64Array, fixedLag?: number): AdfResult {
  const clean: number[] = [];
  for (let i = 0; i < series.length; i++) {
    if (Number.isFinite(series[i])) clean.push(series[i]);
  }
  const n = clean.length;
  if (n < 12) {
    return {
      statistic: NaN,
      critical1Pct: NaN,
      critical5Pct: NaN,
      critical10Pct: NaN,
      lagUsed: 0,
      bic: NaN,
    };
  }

  // First differences dz[t] = clean[t] - clean[t-1] for t = 1..n-1 (length n-1)
  const dz = new Float64Array(n - 1);
  for (let t = 1; t < n; t++) {
    dz[t - 1] = clean[t] - clean[t - 1];
  }

  const maxAutoLag = Math.max(
    0,
    Math.min(
      Math.floor(4 * Math.pow(n / 100, 0.25)),
      Math.floor((n - 8) / 3),
    ),
  );
  const candidateLags =
    fixedLag !== undefined
      ? [fixedLag]
      : Array.from({ length: maxAutoLag + 1 }, (_, i) => i);

  // Use a common sample for lag selection (truncated by maxLagUsed) so BIC is comparable.
  const maxL = candidateLags[candidateLags.length - 1];
  const tEffCommon = n - 1 - maxL;

  let best: AdfResult | null = null;
  for (const p of candidateLags) {
    const startIdx = fixedLag !== undefined ? p : maxL;
    const len = fixedLag !== undefined ? n - 1 - p : tEffCommon;
    if (len <= p + 4) continue;

    const yTarget = new Float64Array(len);
    const zLag1 = new Float64Array(len);
    const cols: Float64Array[] = [zLag1];
    const names = ['z_lag1'];

    for (let i = 0; i < len; i++) {
      const dzIdx = startIdx + i;
      yTarget[i] = dz[dzIdx];
      // z_{t-1} corresponds to clean[dzIdx] since dz[dzIdx] = clean[dzIdx + 1] - clean[dzIdx]
      zLag1[i] = clean[dzIdx];
    }

    for (let lag = 1; lag <= p; lag++) {
      const lagCol = new Float64Array(len);
      for (let i = 0; i < len; i++) {
        lagCol[i] = dz[startIdx + i - lag];
      }
      cols.push(lagCol);
      names.push(`dz_lag${lag}`);
    }

    const fit = fitOls(cols, yTarget, names, true);
    if (fit.isRankDeficient) continue;

    const tStat = fit.coefficients[1].tStat;
    const cv1 = mackinnonCritical(MACKINNON_TAU2.p01, len);
    const cv5 = mackinnonCritical(MACKINNON_TAU2.p05, len);
    const cv10 = mackinnonCritical(MACKINNON_TAU2.p10, len);

    if (!best || fit.bic < best.bic) {
      best = {
        statistic: tStat,
        critical1Pct: cv1,
        critical5Pct: cv5,
        critical10Pct: cv10,
        lagUsed: p,
        bic: fit.bic,
      };
    }
  }

  return (
    best ?? {
      statistic: NaN,
      critical1Pct: NaN,
      critical5Pct: NaN,
      critical10Pct: NaN,
      lagUsed: 0,
      bic: NaN,
    }
  );
}

/**
 * Screens first differences of all ARDL variables to detect potential I(2) series
 * (where Delta z fails to reject a unit root at 5%), preventing invalid PSS Bounds conclusions.
 */
export function screenVariablesForI2(
  variables: readonly string[],
  extractSeries: (variable: string, lag: number, indices: number[]) => Float64Array,
  indices: number[],
): AdfScreeningItem[] {
  const uniqueVars = Array.from(new Set(variables));
  return uniqueVars.map((variable) => {
    const raw = extractSeries(variable, 0, indices);
    const diff = new Float64Array(Math.max(0, raw.length - 1));
    for (let i = 1; i < raw.length; i++) {
      diff[i - 1] = raw[i] - raw[i - 1];
    }
    const adf = adfTestDrift(diff);
    const potentialI2 =
      Number.isFinite(adf.statistic) &&
      Number.isFinite(adf.critical5Pct) &&
      adf.statistic > adf.critical5Pct;

    return {
      variable,
      diffStatistic: adf.statistic,
      diffCritical1Pct: adf.critical1Pct,
      diffCritical5Pct: adf.critical5Pct,
      diffCritical10Pct: adf.critical10Pct,
      lagUsed: adf.lagUsed,
      potentialI2,
    };
  });
}
