import { pf, twoSidedTPValue } from './distributions';
import {
  adjRSquared,
  aicR,
  aiccR,
  bicR,
  logLikelihoodGaussian,
  rSquared,
  totalSumOfSquares,
} from './informationCriteria';
import { solveQrOls } from './qr';

export interface CoefficientEstimate {
  name: string;
  estimate: number;
  stdError: number;
  tStat: number;
  pValue: number;
}

export interface OlsFitResult {
  n: number;
  kCoef: number;
  dfModel: number;
  dfResidual: number;
  isRankDeficient: boolean;
  coefficients: CoefficientEstimate[];
  fitted: Float64Array;
  residuals: Float64Array;
  rss: number;
  tss: number;
  sigma: number;
  r2: number;
  adjR2: number;
  fStatistic: number;
  fPValue: number;
  logLik: number;
  aic: number;
  bic: number;
  aicc: number;
  /** (X'X)^(-1) * sigma^2 in column order (row-major kCoef x kCoef). */
  vcov: Float64Array | null;
}

/**
 * Fits an OLS regression on regressor columns (automatically prepending an intercept
 * column unless `includeIntercept` is false).
 */
export function fitOls(
  regressorColumns: readonly Float64Array[],
  y: Float64Array,
  regressorNames: readonly string[],
  includeIntercept = true,
): OlsFitResult {
  if (regressorColumns.length !== regressorNames.length) {
    throw new Error('regressorColumns and regressorNames must have identical length.');
  }
  const n = y.length;
  const cols: Float64Array[] = [];
  const names: string[] = [];

  if (includeIntercept) {
    const ones = new Float64Array(n);
    ones.fill(1);
    cols.push(ones);
    names.push('(Intercept)');
  }

  for (let i = 0; i < regressorColumns.length; i++) {
    cols.push(regressorColumns[i]);
    names.push(regressorNames[i]);
  }

  const qr = solveQrOls(cols, y);
  const kCoef = cols.length;
  const dfInt = includeIntercept ? 1 : 0;
  const dfModel = kCoef - dfInt;

  if (qr.isRankDeficient || !qr.xtxInv || qr.dfResidual <= 0) {
    return {
      n,
      kCoef,
      dfModel,
      dfResidual: qr.dfResidual,
      isRankDeficient: true,
      coefficients: names.map((name) => ({
        name,
        estimate: NaN,
        stdError: NaN,
        tStat: NaN,
        pValue: NaN,
      })),
      fitted: qr.fitted,
      residuals: qr.residuals,
      rss: NaN,
      tss: NaN,
      sigma: NaN,
      r2: NaN,
      adjR2: NaN,
      fStatistic: NaN,
      fPValue: NaN,
      logLik: NaN,
      aic: NaN,
      bic: NaN,
      aicc: NaN,
      vcov: null,
    };
  }

  const sigma = Math.sqrt(qr.sigma2);
  const vcov = new Float64Array(kCoef * kCoef);
  for (let i = 0; i < vcov.length; i++) {
    vcov[i] = qr.xtxInv[i] * qr.sigma2;
  }

  const coefficients: CoefficientEstimate[] = names.map((name, idx) => {
    const estimate = qr.coefficients[idx];
    const variance = vcov[idx * kCoef + idx];
    const stdError = variance >= 0 ? Math.sqrt(variance) : NaN;
    const tStat = stdError > 0 ? estimate / stdError : NaN;
    const pValue = Number.isFinite(tStat) ? twoSidedTPValue(tStat, qr.dfResidual) : NaN;
    return { name, estimate, stdError, tStat, pValue };
  });

  const tss = totalSumOfSquares(y, includeIntercept);
  const r2 = rSquared(qr.rss, tss);
  const adjR2 = adjRSquared(r2, n, kCoef, includeIntercept);

  let fStatistic = NaN;
  let fPValue = NaN;
  if (dfModel > 0 && qr.rss > 0 && tss > qr.rss) {
    const msm = (tss - qr.rss) / dfModel;
    const mse = qr.rss / qr.dfResidual;
    fStatistic = msm / mse;
    fPValue = pf(fStatistic, dfModel, qr.dfResidual, false);
  } else if (dfModel > 0 && tss === qr.rss) {
    fStatistic = 0;
    fPValue = 1;
  }

  return {
    n,
    kCoef,
    dfModel,
    dfResidual: qr.dfResidual,
    isRankDeficient: false,
    coefficients,
    fitted: qr.fitted,
    residuals: qr.residuals,
    rss: qr.rss,
    tss,
    sigma,
    r2,
    adjR2,
    fStatistic,
    fPValue,
    logLik: logLikelihoodGaussian(n, qr.rss),
    aic: aicR(n, qr.rss, kCoef),
    bic: bicR(n, qr.rss, kCoef),
    aicc: aiccR(n, qr.rss, kCoef),
    vcov,
  };
}
