import { describe, expect, it } from 'vitest';
import rRef from '../__fixtures__/r_reference.json';
import { fitOls } from '../math/olsCore';
import { adfTestDrift } from './adfScreening';
import { computeDiagnostics } from './diagnostics';

describe('diagnostics vs R 4.2.1 (lmtest, tseries, car, urca)', () => {
  const { y, x1, x2 } = rRef.series;
  const n = y.length;
  // Common effective sample idx = 4..48 (0-based 3..47)
  const sliceLen = n - 3;
  const yTrain = new Float64Array(sliceLen);
  const yLag1 = new Float64Array(sliceLen);
  const x1Curr = new Float64Array(sliceLen);
  const x1Lag1 = new Float64Array(sliceLen);
  const x2Curr = new Float64Array(sliceLen);
  const x2Lag2 = new Float64Array(sliceLen);

  for (let i = 0; i < sliceLen; i++) {
    const t = i + 3;
    yTrain[i] = y[t];
    yLag1[i] = y[t - 1];
    x1Curr[i] = x1[t];
    x1Lag1[i] = x1[t - 1];
    x2Curr[i] = x2[t];
    x2Lag2[i] = x2[t - 2];
  }

  const cols = [yLag1, x1Curr, x1Lag1, x2Curr, x2Lag2];
  const names = ['y_lag1', 'x1', 'x1_lag1', 'x2', 'x2_lag2'];

  it('reproduces R lm(), AIC, BIC, BG(1 & 4), DW, BP, JB, RESET, and VIF', () => {
    const fit = fitOls(cols, yTrain, names, true);
    expect(fit.isRankDeficient).toBe(false);
    expect(fit.n).toBe(rRef.ols.n);

    fit.coefficients.forEach((c, idx) => {
      expect(c.estimate).toBeCloseTo(rRef.ols.coef[idx], 8);
      expect(c.stdError).toBeCloseTo(rRef.ols.se[idx], 8);
      expect(c.pValue).toBeCloseTo(rRef.ols.p[idx], 7);
    });

    expect(fit.r2).toBeCloseTo(rRef.ols.r2, 10);
    expect(fit.adjR2).toBeCloseTo(rRef.ols.adjR2, 10);
    expect(fit.aic).toBeCloseTo(rRef.ols.aic, 9);
    expect(fit.bic).toBeCloseTo(rRef.ols.bic, 9);

    const diag1 = computeDiagnostics(cols, yTrain, fit, 1, true);
    expect(diag1.breuschGodfrey.statistic).toBeCloseTo(rRef.ols.bg1_chisq.stat, 8);
    expect(diag1.breuschGodfrey.pValue).toBeCloseTo(rRef.ols.bg1_chisq.p, 8);
    expect(diag1.breuschGodfrey.fStatistic).toBeCloseTo(rRef.ols.bg1_f.stat, 8);
    expect(diag1.breuschGodfrey.fPValue).toBeCloseTo(rRef.ols.bg1_f.p, 8);

    expect(diag1.durbinWatson.statistic).toBeCloseTo(rRef.ols.dw_approx.stat, 9);
    expect(diag1.durbinWatson.pValue).toBeCloseTo(rRef.ols.dw_approx.p, 8);
    expect(diag1.durbinWatson.laggedDependentWarning).toBe(true);

    expect(diag1.breuschPagan.statistic).toBeCloseTo(rRef.ols.bp.stat, 8);
    expect(diag1.breuschPagan.pValue).toBeCloseTo(rRef.ols.bp.p, 8);

    expect(diag1.jarqueBera.statistic).toBeCloseTo(rRef.ols.jb.stat, 8);
    expect(diag1.jarqueBera.pValue).toBeCloseTo(rRef.ols.jb.p, 8);

    expect(diag1.reset.statistic).toBeCloseTo(rRef.ols.reset.stat, 7);
    expect(diag1.reset.pValue).toBeCloseTo(rRef.ols.reset.p, 7);

    expect(diag1.maxVif).toBeCloseTo(rRef.ols.maxVif, 7);
    diag1.vifs.forEach((v, idx) => {
      expect(v).toBeCloseTo(rRef.ols.vifs[idx], 7);
    });

    const diag4 = computeDiagnostics(cols, yTrain, fit, 4, true);
    expect(diag4.breuschGodfrey.statistic).toBeCloseTo(rRef.ols.bg4_chisq.stat, 8);
    expect(diag4.breuschGodfrey.pValue).toBeCloseTo(rRef.ols.bg4_chisq.p, 8);
  });

  it('reproduces urca::ur.df(diff(y), type = "drift", lags = 1) tau2 statistic', () => {
    const dy = new Float64Array(y.length - 1);
    for (let i = 1; i < y.length; i++) {
      dy[i - 1] = y[i] - y[i - 1];
    }
    const adf = adfTestDrift(dy, 1);
    expect(adf.statistic).toBeCloseTo(rRef.adf_dy_tau2, 8);
  });
});
