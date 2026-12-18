import { pchisq, pf, pnorm } from '../math/distributions';
import { fitOls, type OlsFitResult } from '../math/olsCore';
import { solveQrOls } from '../math/qr';
import type { DiagnosticReport } from '../types';

export function breuschGodfreyTest(
  regressorColumns: readonly Float64Array[],
  residuals: Float64Array,
  rssOrig: number,
  order: number,
): DiagnosticReport['breuschGodfrey'] {
  const n = residuals.length;
  const effectiveOrder = Math.max(1, Math.floor(order));

  const lagCols: Float64Array[] = [];
  const lagNames: string[] = [];
  for (let lag = 1; lag <= effectiveOrder; lag++) {
    const col = new Float64Array(n);
    // R's lmtest::bgtest(..., fill = 0) sets pre-sample lagged residuals to 0.
    for (let t = lag; t < n; t++) {
      col[t] = residuals[t - lag];
    }
    lagCols.push(col);
    lagNames.push(`e_lag${lag}`);
  }

  const auxCols = [...regressorColumns, ...lagCols];
  const auxNames = [
    ...regressorColumns.map((_, idx) => `x${idx}`),
    ...lagNames,
  ];
  const auxFit = fitOls(auxCols, residuals, auxNames, true);

  if (auxFit.isRankDeficient || rssOrig <= 0 || auxFit.dfResidual <= 0) {
    return {
      order: effectiveOrder,
      statistic: NaN,
      pValue: NaN,
      fStatistic: NaN,
      fPValue: NaN,
    };
  }

  const r2Aux = Math.max(0, 1 - auxFit.rss / rssOrig);
  const chisqStat = n * r2Aux;
  const pValue = pchisq(chisqStat, effectiveOrder, false);

  const fStat =
    ((rssOrig - auxFit.rss) / effectiveOrder) / (auxFit.rss / auxFit.dfResidual);
  const fPValue = pf(fStat, effectiveOrder, auxFit.dfResidual, false);

  return {
    order: effectiveOrder,
    statistic: chisqStat,
    pValue,
    fStatistic: fStat,
    fPValue,
  };
}

export function durbinWatsonTest(
  regressorColumns: readonly Float64Array[],
  residuals: Float64Array,
  hasLaggedDependent: boolean,
): DiagnosticReport['durbinWatson'] {
  const n = residuals.length;
  if (n < 3) {
    return {
      statistic: NaN,
      pValue: NaN,
      laggedDependentWarning: hasLaggedDependent,
    };
  }

  let num = 0;
  let den = residuals[0] * residuals[0];
  for (let t = 1; t < n; t++) {
    const diff = residuals[t] - residuals[t - 1];
    num += diff * diff;
    den += residuals[t] * residuals[t];
  }
  const dwStat = den > 0 ? num / den : NaN;

  // Normal approximation matching lmtest::dwtest(..., exact = FALSE, alternative = "greater")
  let pValue = NaN;
  const ones = new Float64Array(n).fill(1);
  const cols = [ones, ...regressorColumns];
  const k = cols.length;
  const df = n - k;

  if (df > 2 && Number.isFinite(dwStat)) {
    const qr = solveQrOls(cols, residuals);
    if (!qr.isRankDeficient && qr.xtxInv) {
      // Compute AX for each column j where A is the DW differencing matrix.
      const axCols: Float64Array[] = cols.map((col) => {
        const ax = new Float64Array(n);
        ax[0] = col[0] - col[1];
        for (let i = 1; i < n - 1; i++) {
          ax[i] = -col[i - 1] + 2 * col[i] - col[i + 1];
        }
        ax[n - 1] = -col[n - 2] + col[n - 1];
        return ax;
      });

      // X'AX and X'A^2X (k x k matrices)
      const xax = new Float64Array(k * k);
      const xa2x = new Float64Array(k * k);
      for (let i = 0; i < k; i++) {
        for (let j = i; j < k; j++) {
          let sum1 = 0;
          let sum2 = 0;
          const ci = cols[i];
          const axi = axCols[i];
          const axj = axCols[j];
          for (let r = 0; r < n; r++) {
            sum1 += ci[r] * axj[r];
            sum2 += axi[r] * axj[r];
          }
          xax[i * k + j] = sum1;
          xax[j * k + i] = sum1;
          xa2x[i * k + j] = sum2;
          xa2x[j * k + i] = sum2;
        }
      }

      // Compute P = (X'X)^(-1) * (X'AX) and Q = (X'X)^(-1) * (X'A^2X)
      const xtxInv = qr.xtxInv;
      const pMat = new Float64Array(k * k);
      let trP = 0;
      let trQ = 0;

      for (let i = 0; i < k; i++) {
        for (let j = 0; j < k; j++) {
          let sumP = 0;
          for (let m = 0; m < k; m++) {
            sumP += xtxInv[i * k + m] * xax[m * k + j];
          }
          pMat[i * k + j] = sumP;
          if (i === j) {
            trP += sumP;
            let sumQ = 0;
            for (let m = 0; m < k; m++) {
              sumQ += xtxInv[i * k + m] * xa2x[m * k + j];
            }
            trQ += sumQ;
          }
        }
      }

      let trP2 = 0;
      for (let i = 0; i < k; i++) {
        for (let m = 0; m < k; m++) {
          trP2 += pMat[i * k + m] * pMat[m * k + i];
        }
      }

      const trA = 2 * (n - 1);
      const trA2 = 6 * n - 8;
      const trMA = trA - trP;
      const trMAMA = trA2 - 2 * trQ + trP2;

      const meanDw = trMA / df;
      const varDw = (2 * (trMAMA - (trMA * trMA) / df)) / (df * (df + 2));
      if (varDw > 0) {
        const z = (dwStat - meanDw) / Math.sqrt(varDw);
        pValue = pnorm(z, true);
      }
    }
  }

  return {
    statistic: dwStat,
    pValue,
    laggedDependentWarning: hasLaggedDependent,
  };
}

export function breuschPaganTest(
  regressorColumns: readonly Float64Array[],
  residuals: Float64Array,
): DiagnosticReport['breuschPagan'] {
  const n = residuals.length;
  const df = regressorColumns.length;
  if (df === 0 || n <= df + 1) {
    return { statistic: NaN, df, pValue: NaN };
  }

  const sq = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    sq[i] = residuals[i] * residuals[i];
  }

  const names = regressorColumns.map((_, idx) => `x${idx}`);
  const fit = fitOls(regressorColumns, sq, names, true);
  if (fit.isRankDeficient || !Number.isFinite(fit.r2)) {
    return { statistic: NaN, df, pValue: NaN };
  }

  // Studentized Koenker version matching lmtest::bptest(..., studentize = TRUE)
  const stat = n * fit.r2;
  const pValue = pchisq(stat, df, false);
  return { statistic: stat, df, pValue };
}

export function jarqueBeraTest(
  residuals: Float64Array,
): DiagnosticReport['jarqueBera'] {
  const n = residuals.length;
  if (n < 4) {
    return { statistic: NaN, pValue: NaN, skewness: NaN, excessKurtosis: NaN };
  }

  let mean = 0;
  for (let i = 0; i < n; i++) {
    mean += residuals[i];
  }
  mean /= n;

  let m2 = 0;
  let m3 = 0;
  let m4 = 0;
  for (let i = 0; i < n; i++) {
    const d = residuals[i] - mean;
    const d2 = d * d;
    m2 += d2;
    m3 += d2 * d;
    m4 += d2 * d2;
  }
  m2 /= n;
  m3 /= n;
  m4 /= n;

  if (m2 <= 0) {
    return { statistic: NaN, pValue: NaN, skewness: NaN, excessKurtosis: NaN };
  }

  const skewness = m3 / Math.pow(m2, 1.5);
  const excessKurtosis = m4 / (m2 * m2) - 3;
  const statistic = (n / 6) * (skewness * skewness + (excessKurtosis * excessKurtosis) / 4);
  const pValue = pchisq(statistic, 2, false);

  return { statistic, pValue, skewness, excessKurtosis };
}

export function resetTest(
  regressorColumns: readonly Float64Array[],
  y: Float64Array,
  fitted: Float64Array,
  rssOrig: number,
  kCoef: number,
): DiagnosticReport['reset'] {
  const n = y.length;
  const df1 = 2; // powers 2 and 3 matching lmtest::resettest default
  const df2 = n - kCoef - df1;
  if (df2 <= 0 || rssOrig <= 0) {
    return { statistic: NaN, df1, df2, pValue: NaN };
  }

  // Standardize fitted values before raising to powers 2 and 3 for numerical conditioning;
  // invariant for the nested F-test since powers of (a*y_hat + b) span the same column space.
  let mean = 0;
  for (let i = 0; i < n; i++) mean += fitted[i];
  mean /= n;
  let varSum = 0;
  for (let i = 0; i < n; i++) {
    const d = fitted[i] - mean;
    varSum += d * d;
  }
  const sd = Math.sqrt(varSum / n);
  if (sd <= 0) {
    return { statistic: NaN, df1, df2, pValue: NaN };
  }

  const pow2 = new Float64Array(n);
  const pow3 = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const z = (fitted[i] - mean) / sd;
    pow2[i] = z * z;
    pow3[i] = pow2[i] * z;
  }

  const augCols = [...regressorColumns, pow2, pow3];
  const augNames = [...regressorColumns.map((_, idx) => `x${idx}`), 'yhat2', 'yhat3'];
  const augFit = fitOls(augCols, y, augNames, true);
  if (augFit.isRankDeficient || augFit.rss <= 0) {
    return { statistic: NaN, df1, df2, pValue: NaN };
  }

  const fStat = ((rssOrig - augFit.rss) / df1) / (augFit.rss / augFit.dfResidual);
  const pValue = pf(fStat, df1, augFit.dfResidual, false);

  return {
    statistic: fStat,
    df1,
    df2: augFit.dfResidual,
    pValue,
  };
}

export function computeVifs(regressorColumns: readonly Float64Array[]): {
  vifs: number[];
  maxVif: number | null;
} {
  const m = regressorColumns.length;
  if (m < 2) {
    return { vifs: [], maxVif: null };
  }

  const vifs: number[] = [];
  for (let j = 0; j < m; j++) {
    const otherCols: Float64Array[] = [];
    const otherNames: string[] = [];
    for (let k = 0; k < m; k++) {
      if (k !== j) {
        otherCols.push(regressorColumns[k]);
        otherNames.push(`x${k}`);
      }
    }
    const auxFit = fitOls(otherCols, regressorColumns[j], otherNames, true);
    if (auxFit.isRankDeficient || !Number.isFinite(auxFit.r2)) {
      vifs.push(Infinity);
    } else if (auxFit.r2 >= 1 - 1e-15) {
      vifs.push(Infinity);
    } else {
      vifs.push(1 / (1 - auxFit.r2));
    }
  }

  const maxVif = vifs.reduce((acc, v) => (v > acc ? v : acc), -Infinity);
  return { vifs, maxVif: Number.isFinite(maxVif) ? maxVif : Infinity };
}

export function computeDiagnostics(
  regressorColumns: readonly Float64Array[],
  y: Float64Array,
  fit: OlsFitResult,
  bgOrder: number,
  hasLaggedDependent: boolean,
): DiagnosticReport {
  const { vifs, maxVif } = computeVifs(regressorColumns);
  return {
    fTest: {
      statistic: fit.fStatistic,
      df1: fit.dfModel,
      df2: fit.dfResidual,
      pValue: fit.fPValue,
    },
    breuschGodfrey: breuschGodfreyTest(regressorColumns, fit.residuals, fit.rss, bgOrder),
    durbinWatson: durbinWatsonTest(regressorColumns, fit.residuals, hasLaggedDependent),
    breuschPagan: breuschPaganTest(regressorColumns, fit.residuals),
    jarqueBera: jarqueBeraTest(fit.residuals),
    reset: resetTest(regressorColumns, y, fit.fitted, fit.rss, fit.kCoef),
    maxVif,
    vifs,
  };
}
