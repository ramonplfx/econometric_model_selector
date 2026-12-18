import { describe, expect, it } from 'vitest';
import { computeResidualAcf } from '../engine/diagnostics/acf';
import {
  DEFAULT_HARD_FILTERS,
  DEFAULT_SCORING_WEIGHTS,
  evaluateAndRankModels,
} from '../engine/scoring/scoringEngine';
import type { CandidateModelResult, EstimationRunResult } from '../engine/types';
import { buildModelDetailCsv, buildRankedSummaryCsv } from './csvExport';

function sampleModel(family: 'ols' | 'ardl'): CandidateModelResult {
  const isArdl = family === 'ardl';
  return {
    id: 1,
    family,
    objective: isArdl ? 'long_run' : undefined,
    searchMethod: 'exhaustive',
    formula: isArdl ? 'y ~ ARDL(1, 0) [x1]' : 'y ~ x1',
    variables: ['x1'],
    lagOrders: isArdl ? [1, 0] : undefined,
    nTrain: 10,
    nTest: 2,
    kCoef: 2,
    coefficients: [
      { name: '(Intercept)', estimate: 1.0, stdError: 0.2, tStat: 5.0, pValue: 0.001 },
      { name: 'x1', estimate: 0.5, stdError: 0.1, tStat: 5.0, pValue: 0.001 },
    ],
    fitStats: {
      r2: 0.92,
      adjR2: 0.91,
      sigma: 0.15,
      logLik: 12.3,
      aic: -18.6,
      bic: -17.7,
      aicc: -15.6,
    },
    diagnostics: {
      fTest: { statistic: 90, df1: 1, df2: 8, pValue: 1e-5 },
      breuschGodfrey: { order: 1, statistic: 0.2, pValue: 0.65, fStatistic: 0.2, fPValue: 0.65 },
      durbinWatson: { statistic: 2.05, pValue: 0.55, laggedDependentWarning: isArdl },
      breuschPagan: { statistic: 0.4, df: 1, pValue: 0.52 },
      jarqueBera: { statistic: 0.3, pValue: 0.86, skewness: 0.1, excessKurtosis: -0.2 },
      reset: { statistic: 0.5, df1: 2, df2: 6, pValue: 0.62 },
      maxVif: null,
      vifs: [],
    },
    forecast: {
      horizon: 2,
      mode: 'static',
      rmse: 0.18,
      mae: 0.15,
      mape: 1.5,
      actual: [10, 11],
      predicted: [10.1, 10.8],
      dates: ['2024-01-01', '2024-02-01'],
    },
    uecm: isArdl
      ? {
          formula: 'd(y) ~ L(y, 1) + x1',
          speedOfAdjustment: {
            name: 'L(y, 1)',
            estimate: -0.45,
            stdError: 0.1,
            tStat: -4.5,
            pValue: 0.002,
          },
          levelTerms: [],
        }
      : undefined,
    longRunMultipliers: isArdl
      ? [{ variable: 'x1', estimate: 1.1, stdError: 0.15, tStat: 7.3, pValue: 0.0001 }]
      : undefined,
    boundsTest: isArdl
      ? {
          case: 3,
          alpha: 0.05,
          fStatistic: 8.5,
          df1: 2,
          df2: 7,
          lowerBoundI0: 4.94,
          upperBoundI1: 5.73,
          classification: 'cointegrated',
        }
      : undefined,
    equilibriumValid: isArdl ? true : undefined,
    observed: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    fitted: [1.1, 2.0, 2.9, 4.1, 5.0, 6.0, 7.1, 7.9, 9.0, 10.1],
    residuals: [-0.1, 0, 0.1, -0.1, 0, 0, -0.1, 0.1, 0, -0.1],
  };
}

describe('csvExport and residual ACF', () => {
  it('exports ranked summary CSV without Bounds columns for OLS and with Bounds columns for ARDL long-run', () => {
    const olsRun: EstimationRunResult = {
      family: 'ols',
      searchMethod: 'exhaustive',
      nTrain: 10,
      nTest: 2,
      skippedCollinearCount: 0,
      models: [sampleModel('ols')],
    };
    const olsRanked = evaluateAndRankModels(olsRun, DEFAULT_HARD_FILTERS, DEFAULT_SCORING_WEIGHTS);
    const olsCsv = buildRankedSummaryCsv(olsRun, olsRanked);
    expect(olsCsv.split('\r\n')[0]).not.toContain('Bounds_F');
    expect(olsCsv).toContain('y ~ x1');

    const ardlRun: EstimationRunResult = {
      family: 'ardl',
      objective: 'long_run',
      searchMethod: 'exhaustive',
      nTrain: 10,
      nTest: 2,
      skippedCollinearCount: 0,
      models: [sampleModel('ardl')],
    };
    const ardlRanked = evaluateAndRankModels(ardlRun, DEFAULT_HARD_FILTERS, DEFAULT_SCORING_WEIGHTS);
    const ardlCsv = buildRankedSummaryCsv(ardlRun, ardlRanked);
    expect(ardlCsv.split('\r\n')[0]).toContain('Bounds_F');
    expect(ardlCsv).toContain('cointegrated');

    const detailCsv = buildModelDetailCsv(ardlRanked.mainRanked[0], ardlRun);
    expect(detailCsv).toContain('PSS_BOUNDS_TEST');
    expect(detailCsv).toContain('LONG_RUN_MULTIPLIERS');
    expect(detailCsv).toContain('SERIES_OBSERVED_FITTED_RESIDUALS');
  });

  it('computes bounded residual ACF points with 95% confidence bands', () => {
    const acf = computeResidualAcf([0.1, -0.2, 0.15, -0.1, 0.05, -0.05, 0.2, -0.1, 0.05, -0.1, 0.1, -0.1]);
    expect(acf.length).toBe(4);
    expect(acf[0].lag).toBe(1);
    expect(Math.abs(acf[0].acf)).toBeLessThanOrEqual(1);
    expect(acf[0].ciUpper).toBeCloseTo(1.96 / Math.sqrt(12), 10);
  });
});
