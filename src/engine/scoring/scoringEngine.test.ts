import { describe, expect, it } from 'vitest';
import {
  DEFAULT_HARD_FILTERS,
  DEFAULT_SCORING_WEIGHTS,
  evaluateAndRankModels,
} from './scoringEngine';
import type { CandidateModelResult, EstimationRunResult } from '../types';

function makeCandidate(
  id: number,
  aic: number,
  bgP: number,
  rmse: number,
  boundsClass?: 'cointegrated' | 'inconclusive' | 'no_cointegration',
  ecmEst = -0.5,
  ecmP = 0.001,
): CandidateModelResult {
  const isLongRun = boundsClass !== undefined;
  return {
    id,
    family: isLongRun ? 'ardl' : 'ols',
    objective: isLongRun ? 'long_run' : undefined,
    searchMethod: 'exhaustive',
    formula: `y ~ m${id}`,
    variables: ['x1'],
    nTrain: 50,
    nTest: 5,
    kCoef: 3,
    coefficients: [
      { name: '(Intercept)', estimate: 1, stdError: 0.2, tStat: 5, pValue: 0.001 },
      { name: 'x1', estimate: 0.8, stdError: 0.1, tStat: 8, pValue: 0.001 },
      { name: 'x2', estimate: 0.1, stdError: 0.2, tStat: 0.5, pValue: 0.6 },
    ],
    fitStats: {
      r2: 0.9,
      adjR2: 0.89,
      sigma: 0.2,
      logLik: -10,
      aic,
      bic: aic + 5,
      aicc: aic + 1,
    },
    diagnostics: {
      fTest: { statistic: 40, df1: 2, df2: 47, pValue: 1e-8 },
      breuschGodfrey: { order: 1, statistic: 0.5, pValue: bgP, fStatistic: 0.5, fPValue: bgP },
      durbinWatson: { statistic: 2.0, pValue: 0.5, laggedDependentWarning: isLongRun },
      breuschPagan: { statistic: 1.0, df: 2, pValue: 0.6 },
      jarqueBera: { statistic: 0.8, pValue: 0.7, skewness: 0, excessKurtosis: 0 },
      reset: { statistic: 0.4, df1: 2, df2: 45, pValue: 0.65 },
      maxVif: 1.5,
      vifs: [1.5, 1.5],
    },
    forecast: {
      horizon: 5,
      mode: 'static',
      rmse,
      mae: rmse * 0.8,
      mape: 2.0,
      actual: [1, 2, 3, 4, 5],
      predicted: [1, 2, 3, 4, 5],
    },
    uecm: isLongRun
      ? {
          formula: 'd(y) ~ ...',
          speedOfAdjustment: {
            name: 'L(y, 1)',
            estimate: ecmEst,
            stdError: 0.1,
            tStat: ecmEst / 0.1,
            pValue: ecmP,
          },
          levelTerms: [],
        }
      : undefined,
    boundsTest: isLongRun
      ? {
          case: 3,
          alpha: 0.05,
          fStatistic: boundsClass === 'cointegrated' ? 7.0 : boundsClass === 'inconclusive' ? 4.1 : 2.0,
          df1: 2,
          df2: 45,
          lowerBoundI0: 3.79,
          upperBoundI1: 4.85,
          classification: boundsClass,
        }
      : undefined,
    observed: [],
    fitted: [],
    residuals: [],
  };
}

describe('hard filters and live composite scoring', () => {
  it('enforces hard filters before normalizing scores and re-ranks instantly on weight shifts', () => {
    const run: EstimationRunResult = {
      family: 'ols',
      searchMethod: 'exhaustive',
      nTrain: 50,
      nTest: 5,
      skippedCollinearCount: 0,
      models: [
        makeCandidate(1, 10, 0.4, 0.8), // best AIC, worse forecast
        makeCandidate(2, 20, 0.4, 0.2), // worse AIC, best forecast
        makeCandidate(3, 1, 0.005, 0.01), // fails BG autocorrelation -> must NOT enter ranking or skew min-max
      ],
    };

    const icHeavy = evaluateAndRankModels(run, DEFAULT_HARD_FILTERS, {
      ...DEFAULT_SCORING_WEIGHTS,
      icWeight: 90,
      sigWeight: 0,
      diagWeight: 0,
      forecastWeight: 10,
    });
    expect(icHeavy.mainRanked.length).toBe(2);
    expect(icHeavy.failedRestrictions.length).toBe(1);
    expect(icHeavy.mainRanked[0].model.id).toBe(1);
    // Model 1 must get ic subscore = 1.0 (not skewed by disqualified Model 3 AIC=1)
    expect(icHeavy.mainRanked[0].subScores.ic).toBeCloseTo(1.0, 10);

    // Re-rank purely in memory favoring forecast performance
    const fcstHeavy = evaluateAndRankModels(run, DEFAULT_HARD_FILTERS, {
      ...DEFAULT_SCORING_WEIGHTS,
      icWeight: 10,
      sigWeight: 0,
      diagWeight: 0,
      forecastWeight: 90,
    });
    expect(fcstHeavy.mainRanked[0].model.id).toBe(2);
  });

  it('separates inconclusive and non-cointegrated ARDL models from main long-run ranking', () => {
    const run: EstimationRunResult = {
      family: 'ardl',
      objective: 'long_run',
      searchMethod: 'exhaustive',
      nTrain: 50,
      nTest: 5,
      skippedCollinearCount: 0,
      models: [
        makeCandidate(1, 15, 0.4, 0.3, 'cointegrated'),
        makeCandidate(2, 10, 0.4, 0.2, 'inconclusive'),
        makeCandidate(3, 8, 0.4, 0.1, 'no_cointegration'),
        makeCandidate(4, 12, 0.01, 0.2, 'cointegrated'), // cointegrated but fails BG residual diagnostic!
      ],
    };

    const res = evaluateAndRankModels(run, DEFAULT_HARD_FILTERS, DEFAULT_SCORING_WEIGHTS);
    expect(res.mainRanked.map((m) => m.model.id)).toEqual([1]);
    expect(res.inconclusive.map((m) => m.model.id)).toEqual([2]);
    expect(res.noCointegration.map((m) => m.model.id)).toEqual([3]);
    expect(res.failedRestrictions.map((m) => m.model.id)).toEqual([4]);
  });
});
