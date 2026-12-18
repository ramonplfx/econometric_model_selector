import { describe, expect, it } from 'vitest';
import rRef from '../__fixtures__/r_reference.json';
import { buildCommonSample } from '../data/commonSample';
import { fitSingleArdl } from './ardlEstimator';
import { estimateArdlSearchSize, runEstimation } from '../search/combinations';
import type { ArdlSearchConfig, Dataset, OlsSearchConfig } from '../types';

function makeDataset(): Dataset {
  const n = rRef.series.y.length;
  return {
    columnNames: ['y', 'x1', 'x2'],
    columns: {
      y: new Float64Array(rRef.series.y),
      x1: new Float64Array(rRef.series.x1),
      x2: new Float64Array(rRef.series.x2),
    },
    rowCount: n,
  };
}

describe('OLS & ARDL estimators, Bounds cointegration, and search safeguards', () => {
  const dataset = makeDataset();

  it('reproduces ARDL(1,1,0) AIC/BIC, UECM speed of adjustment, Bounds F-stat, and Delta-Method LR multipliers', () => {
    const sample = buildCommonSample(dataset, ['y', 'x1', 'x2'], 3, 0);
    expect(sample.trainIndices.length).toBe(45);

    const res = fitSingleArdl({
      id: 1,
      yVar: 'y',
      xVars: ['x1', 'x2'],
      lagOrders: [1, 1, 0],
      objective: 'long_run',
      searchMethod: 'exhaustive',
      bgOrder: 1,
      forecastMode: 'static',
      boundsCase: 3,
      boundsAlpha: 0.05,
      hasPotentialI2Warning: false,
      sample,
    });

    expect(res).not.toBeNull();
    expect(res!.fitStats.aic).toBeCloseTo(rRef.ardl.aic, 9);
    expect(res!.fitStats.bic).toBeCloseTo(rRef.ardl.bic, 9);

    const speed = res!.uecm!.speedOfAdjustment;
    expect(speed.estimate).toBeCloseTo(rRef.ardl.speedOfAdjustment[0], 8);
    expect(speed.stdError).toBeCloseTo(rRef.ardl.speedOfAdjustment[1], 8);
    expect(speed.tStat).toBeCloseTo(rRef.ardl.speedOfAdjustment[2], 7);
    expect(speed.pValue).toBeCloseTo(rRef.ardl.speedOfAdjustment[3], 9);

    expect(res!.boundsTest).toBeDefined();
    expect(res!.boundsTest!.fStatistic).toBeCloseTo(rRef.ardl.boundsF, 8);
    expect(res!.boundsTest!.df1).toBe(rRef.ardl.boundsDf1);
    expect(res!.boundsTest!.df2).toBe(rRef.ardl.boundsDf2);
    expect(res!.boundsTest!.classification).toBe('cointegrated');
    expect(res!.equilibriumValid).toBe(true);

    expect(res!.longRunMultipliers![0].estimate).toBeCloseTo(rRef.ardl.lr_x1.est, 8);
    expect(res!.longRunMultipliers![0].stdError).toBeCloseTo(rRef.ardl.lr_x1.se, 8);
    expect(res!.longRunMultipliers![1].estimate).toBeCloseTo(rRef.ardl.lr_x2.est, 8);
    expect(res!.longRunMultipliers![1].stdError).toBeCloseTo(rRef.ardl.lr_x2.se, 8);
  });

  it('enforces common effective sample across OLS models with different lag orders and omits Bounds test', () => {
    const config: OlsSearchConfig = {
      family: 'ols',
      yVar: 'y',
      candidateTerms: [
        { variable: 'x1', lag: 0, label: 'x1' },
        { variable: 'x2', lag: 3, label: 'lag(x2, 3)' },
      ],
      focusTerms: ['x1'],
      forcedTerms: [],
      minRegressors: 1,
      maxRegressors: 2,
      bgOrder: 2,
      holdoutSize: 6,
      budget: { maxCandidates: 5000 },
    };

    const run = runEstimation(dataset, config);
    expect(run.family).toBe('ols');
    expect(run.nTrain).toBe(39); // 48 - 3 (maxLag) - 6 (holdout)
    expect(run.nTest).toBe(6);
    expect(run.models.length).toBe(2); // {x1}, {x1, lag(x2, 3)}

    for (const m of run.models) {
      expect(m.nTrain).toBe(39);
      expect(m.boundsTest).toBeUndefined();
      expect(m.uecm).toBeUndefined();
      expect(m.longRunMultipliers).toBeUndefined();
      expect(m.forecast).not.toBeNull();
      expect(m.forecast!.horizon).toBe(6);
      expect(m.forecast!.rmse).toBeGreaterThan(0);
    }
  });

  it('omits Bounds test in ARDL short_run objective and includes ADF I(2) screening in long_run objective', () => {
    const base: Omit<ArdlSearchConfig, 'objective'> = {
      family: 'ardl',
      yVar: 'y',
      candidateXVars: ['x1', 'x2'],
      focusVars: ['x1'],
      forcedVars: [],
      minRegressors: 1,
      maxRegressors: 2,
      minP: 1,
      maxP: 2,
      minQ: 0,
      maxQ: 1,
      lagSelectionCriterion: 'aic',
      searchMode: 'exhaustive',
      bgOrder: 1,
      holdoutSize: 4,
      forecastMode: 'dynamic',
      boundsCase: 3,
      boundsAlpha: 0.05,
      budget: { maxCandidates: 5000 },
    };

    const shortRun = runEstimation(dataset, { ...base, objective: 'short_run' });
    expect(shortRun.adfScreening).toBeUndefined();
    expect(shortRun.models[0].boundsTest).toBeUndefined();
    expect(shortRun.models[0].forecast?.mode).toBe('dynamic');

    // Build an 80-obs unambiguously I(1) cointegrated dataset (so diff ADF strongly rejects I(2))
    const nLong = 80;
    const x1L = new Float64Array(nLong);
    const x2L = new Float64Array(nLong);
    const yL = new Float64Array(nLong);
    let seed = 12345;
    const randn = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      const u1 = Math.max(1e-9, seed / 4294967296);
      seed = (seed * 1664525 + 1013904223) >>> 0;
      const u2 = seed / 4294967296;
      return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    };
    x1L[0] = 10;
    x2L[0] = 5;
    yL[0] = 2 + 1.5 * x1L[0] - 0.8 * x2L[0];
    for (let t = 1; t < nLong; t++) {
      x1L[t] = x1L[t - 1] + randn() * 0.5;
      x2L[t] = x2L[t - 1] + randn() * 0.4;
      yL[t] =
        0.6 +
        0.4 * yL[t - 1] +
        0.9 * x1L[t] -
        0.48 * x2L[t] +
        randn() * 0.2;
    }
    const cleanDataset: Dataset = {
      columnNames: ['y', 'x1', 'x2'],
      columns: { y: yL, x1: x1L, x2: x2L },
      rowCount: nLong,
    };

    const longRun = runEstimation(cleanDataset, { ...base, objective: 'long_run' });
    expect(longRun.adfScreening?.length).toBe(3);
    expect(longRun.hasPotentialI2Warning).toBe(false);
    expect(longRun.models[0].boundsTest).toBeDefined();
    expect(longRun.models.some((m) => m.equilibriumValid)).toBe(true);
  });

  it('flags potential I(2) series in ADF screening and blocks equilibriumValid when I(2) warning is present', () => {
    const n = 50;
    // Construct an I(2) series: cumulative sum of a random walk
    const i2Series = new Float64Array(n);
    const rw = new Float64Array(n);
    for (let t = 1; t < n; t++) {
      rw[t] = rw[t - 1] + (t % 2 === 0 ? 0.5 : 0.3);
      i2Series[t] = i2Series[t - 1] + rw[t];
    }
    const i2Data: Dataset = {
      columnNames: ['y', 'x1'],
      columns: {
        y: new Float64Array(i2Series.map((v, idx) => v * 1.5 + (idx % 3) * 0.01)),
        x1: i2Series,
      },
      rowCount: n,
    };

    const longRun = runEstimation(i2Data, {
      family: 'ardl',
      objective: 'long_run',
      yVar: 'y',
      candidateXVars: ['x1'],
      focusVars: ['x1'],
      forcedVars: [],
      minRegressors: 1,
      maxRegressors: 1,
      minP: 1,
      maxP: 1,
      minQ: 0,
      maxQ: 1,
      lagSelectionCriterion: 'aic',
      searchMode: 'exhaustive',
      bgOrder: 1,
      holdoutSize: 0,
      forecastMode: 'static',
      boundsCase: 3,
      boundsAlpha: 0.05,
      budget: { maxCandidates: 5000 },
    });

    expect(longRun.hasPotentialI2Warning).toBe(true);
    for (const m of longRun.models) {
      expect(m.equilibriumValid).toBe(false);
    }
  });

  it('refuses to auto-switch ARDL search strategies when exhaustive search exceeds budget and tags approximate modes explicitly', () => {
    const oversizedConfig: ArdlSearchConfig = {
      family: 'ardl',
      objective: 'long_run',
      yVar: 'y',
      candidateXVars: ['x1', 'x2'],
      focusVars: ['x1'],
      forcedVars: [],
      minRegressors: 2,
      maxRegressors: 2,
      minP: 1,
      maxP: 4,
      minQ: 0,
      maxQ: 6,
      lagSelectionCriterion: 'aic',
      searchMode: 'exhaustive',
      bgOrder: 1,
      holdoutSize: 0,
      forecastMode: 'static',
      boundsCase: 3,
      boundsAlpha: 0.05,
      budget: { maxCandidates: 100 }, // 4 * 7 * 7 = 196 > 100
    };

    const est = estimateArdlSearchSize(oversizedConfig);
    expect(est.exceedsBudget).toBe(true);
    expect(est.estimatedModels).toBe(196);

    expect(() => runEstimation(dataset, oversizedConfig)).toThrow(/exceeds/i);

    const stepwiseRun = runEstimation(dataset, {
      ...oversizedConfig,
      searchMode: 'stepwise',
    });
    expect(stepwiseRun.searchMethod).toBe('approximate_stepwise');
    expect(stepwiseRun.models[0].searchMethod).toBe('approximate_stepwise');
  });
});
