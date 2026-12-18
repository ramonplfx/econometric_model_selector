import type { CommonSampleContext } from '../data/commonSample';
import { computeDiagnostics } from '../diagnostics/diagnostics';
import {
  evaluateArdlDynamicForecast,
  evaluateStaticForecast,
} from '../forecast/forecastEvaluator';
import { twoSidedTPValue } from '../math/distributions';
import { fitOls, type OlsFitResult } from '../math/olsCore';
import type {
  ArdlObjective,
  ArdlSearchMode,
  BoundsCase,
  BoundsTestResult,
  CandidateModelResult,
  InformationCriterionChoice,
  LongRunMultiplier,
  SearchMethodTag,
  SignificanceLevel,
  UecmSummary,
} from '../types';
import { classifyBoundsFTest } from './pssBoundsTables';

export interface ArdlSingleFitParams {
  id: number;
  yVar: string;
  xVars: readonly string[];
  /** [p, q_1, ..., q_k] with p >= 1 and q_j >= 0. */
  lagOrders: readonly number[];
  objective: ArdlObjective;
  searchMethod: SearchMethodTag;
  bgOrder: number;
  forecastMode: 'static' | 'dynamic';
  boundsCase: BoundsCase;
  boundsAlpha: SignificanceLevel;
  hasPotentialI2Warning: boolean;
  sample: CommonSampleContext;
}

function diffSeries(
  curr: Float64Array,
  prev: Float64Array,
): Float64Array {
  const out = new Float64Array(curr.length);
  for (let i = 0; i < curr.length; i++) {
    out[i] = curr[i] - prev[i];
  }
  return out;
}

function computeLongRunMultipliers(
  ardlFit: OlsFitResult,
  p: number,
  xVars: readonly string[],
  qOrders: readonly number[],
): LongRunMultiplier[] {
  if (!ardlFit.vcov) return [];

  // Coefficient layout in ardlFit:
  // [0] = Intercept, [1..p] = phi_1..phi_p, followed by blocks of (q_j + 1) for each x_j.
  const kCoef = ardlFit.kCoef;
  const coefs = ardlFit.coefficients.map((c) => c.estimate);

  let phiSum = 0;
  for (let i = 1; i <= p; i++) {
    phiSum += coefs[i];
  }
  const sy = 1 - phiSum;
  if (Math.abs(sy) < 1e-10) {
    return xVars.map((variable) => ({
      variable,
      estimate: NaN,
      stdError: NaN,
      tStat: NaN,
      pValue: NaN,
    }));
  }

  const results: LongRunMultiplier[] = [];
  let offset = 1 + p;

  for (let j = 0; j < xVars.length; j++) {
    const qj = qOrders[j];
    const blockLen = qj + 1;
    let betaSum = 0;
    for (let l = 0; l < blockLen; l++) {
      betaSum += coefs[offset + l];
    }
    const theta = betaSum / sy;

    // Gradient vector for Delta Method variance g' * V * g
    const grad = new Float64Array(kCoef);
    const dPhi = theta / sy;
    for (let i = 1; i <= p; i++) {
      grad[i] = dPhi;
    }
    const dBeta = 1 / sy;
    for (let l = 0; l < blockLen; l++) {
      grad[offset + l] = dBeta;
    }

    let variance = 0;
    const vcov = ardlFit.vcov;
    for (let r = 0; r < kCoef; r++) {
      if (grad[r] === 0) continue;
      for (let c = 0; c < kCoef; c++) {
        if (grad[c] === 0) continue;
        variance += grad[r] * vcov[r * kCoef + c] * grad[c];
      }
    }

    const stdError = variance >= 0 ? Math.sqrt(variance) : NaN;
    const tStat = stdError > 0 ? theta / stdError : NaN;
    const pValue = Number.isFinite(tStat)
      ? twoSidedTPValue(tStat, ardlFit.dfResidual)
      : NaN;

    results.push({
      variable: xVars[j],
      estimate: theta,
      stdError,
      tStat,
      pValue,
    });

    offset += blockLen;
  }

  return results;
}

function buildUecmAndBounds(
  yVar: string,
  xVars: readonly string[],
  p: number,
  qOrders: readonly number[],
  sample: CommonSampleContext,
  objective: ArdlObjective,
  boundsCase: BoundsCase,
  boundsAlpha: SignificanceLevel,
): { uecm: UecmSummary; boundsTest?: BoundsTestResult } | null {
  const trainIdx = sample.trainIndices;
  const y0 = sample.extractSeries(yVar, 0, trainIdx);
  const y1 = sample.extractSeries(yVar, 1, trainIdx);
  const dy = diffSeries(y0, y1);

  const levelCols: Float64Array[] = [y1];
  const levelNames: string[] = [`L(${yVar}, 1)`];

  for (let j = 0; j < xVars.length; j++) {
    const xName = xVars[j];
    const qj = qOrders[j];
    if (qj === 0) {
      levelCols.push(sample.extractSeries(xName, 0, trainIdx));
      levelNames.push(xName);
    } else {
      levelCols.push(sample.extractSeries(xName, 1, trainIdx));
      levelNames.push(`L(${xName}, 1)`);
    }
  }

  const shortRunCols: Float64Array[] = [];
  const shortRunNames: string[] = [];

  for (let i = 1; i <= p - 1; i++) {
    const curr = sample.extractSeries(yVar, i, trainIdx);
    const prev = sample.extractSeries(yVar, i + 1, trainIdx);
    shortRunCols.push(diffSeries(curr, prev));
    shortRunNames.push(`d(L(${yVar}, ${i}))`);
  }

  for (let j = 0; j < xVars.length; j++) {
    const xName = xVars[j];
    const qj = qOrders[j];
    for (let l = 0; l <= qj - 1; l++) {
      const curr = sample.extractSeries(xName, l, trainIdx);
      const prev = sample.extractSeries(xName, l + 1, trainIdx);
      shortRunCols.push(diffSeries(curr, prev));
      shortRunNames.push(l === 0 ? `d(${xName})` : `d(L(${xName}, ${l}))`);
    }
  }

  const uecmCols = [...levelCols, ...shortRunCols];
  const uecmNames = [...levelNames, ...shortRunNames];
  const uecmFit = fitOls(uecmCols, dy, uecmNames, true);
  if (uecmFit.isRankDeficient) return null;

  const speedOfAdjustment = uecmFit.coefficients[1]; // L(y, 1)
  const levelTerms = uecmFit.coefficients.slice(1, 1 + levelCols.length);

  const uecm: UecmSummary = {
    formula: `d(${yVar}) ~ ${uecmNames.join(' + ')}`,
    speedOfAdjustment,
    levelTerms,
  };

  if (objective !== 'long_run') {
    return { uecm };
  }

  // Pesaran-Shin-Smith (2001) Bounds Wald F-test:
  // Case 3 (unrestricted intercept): restrict levelCols = 0 (keep intercept).
  // Case 2 (restricted intercept): restrict intercept + levelCols = 0.
  const keepIntercept = boundsCase === 3;
  let fStat = NaN;
  const df1 = levelCols.length + (boundsCase === 2 ? 1 : 0);
  const df2 = uecmFit.dfResidual;

  if (shortRunCols.length === 0 && !keepIntercept) {
    // Restricted model has zero regressors -> RSS_restricted = sum(dy^2)
    let rssRest = 0;
    for (let i = 0; i < dy.length; i++) rssRest += dy[i] * dy[i];
    if (uecmFit.rss > 0 && df2 > 0) {
      fStat = ((rssRest - uecmFit.rss) / df1) / (uecmFit.rss / df2);
    }
  } else if (shortRunCols.length === 0 && keepIntercept) {
    // Restricted model has intercept only -> RSS_restricted = TSS(dy)
    let meanDy = 0;
    for (let i = 0; i < dy.length; i++) meanDy += dy[i];
    meanDy /= dy.length;
    let rssRest = 0;
    for (let i = 0; i < dy.length; i++) {
      const d = dy[i] - meanDy;
      rssRest += d * d;
    }
    if (uecmFit.rss > 0 && df2 > 0) {
      fStat = ((rssRest - uecmFit.rss) / df1) / (uecmFit.rss / df2);
    }
  } else {
    const restFit = fitOls(shortRunCols, dy, shortRunNames, keepIntercept);
    if (!restFit.isRankDeficient && uecmFit.rss > 0 && df2 > 0) {
      fStat = ((restFit.rss - uecmFit.rss) / df1) / (uecmFit.rss / df2);
    }
  }

  const boundsTest = classifyBoundsFTest(
    fStat,
    df1,
    df2,
    boundsCase,
    xVars.length,
    boundsAlpha,
  );

  return { uecm, boundsTest };
}

function buildArdlColumns(
  yVar: string,
  xVars: readonly string[],
  lagOrders: readonly number[],
  sample: CommonSampleContext,
  indices: number[],
): { cols: Float64Array[]; names: string[] } {
  const p = lagOrders[0];
  const cols: Float64Array[] = [];
  const names: string[] = [];

  for (let i = 1; i <= p; i++) {
    cols.push(sample.extractSeries(yVar, i, indices));
    names.push(`L(${yVar}, ${i})`);
  }

  for (let j = 0; j < xVars.length; j++) {
    const qj = lagOrders[j + 1];
    for (let l = 0; l <= qj; l++) {
      cols.push(sample.extractSeries(xVars[j], l, indices));
      names.push(l === 0 ? xVars[j] : `L(${xVars[j]}, ${l})`);
    }
  }

  return { cols, names };
}

export function fitSingleArdl(
  params: ArdlSingleFitParams,
): CandidateModelResult | null {
  const {
    id,
    yVar,
    xVars,
    lagOrders,
    objective,
    searchMethod,
    bgOrder,
    forecastMode,
    boundsCase,
    boundsAlpha,
    hasPotentialI2Warning,
    sample,
  } = params;

  const p = lagOrders[0];
  const qOrders = lagOrders.slice(1);
  const yTrain = sample.extractSeries(yVar, 0, sample.trainIndices);
  const { cols, names } = buildArdlColumns(
    yVar,
    xVars,
    lagOrders,
    sample,
    sample.trainIndices,
  );

  const fit = fitOls(cols, yTrain, names, true);
  if (fit.isRankDeficient) return null;

  const uecmBundle = buildUecmAndBounds(
    yVar,
    xVars,
    p,
    qOrders,
    sample,
    objective,
    boundsCase,
    boundsAlpha,
  );
  if (!uecmBundle) return null;

  const longRunMultipliers = computeLongRunMultipliers(fit, p, xVars, qOrders);
  const diagnostics = computeDiagnostics(cols, yTrain, fit, bgOrder, true);

  let forecast = null;
  if (sample.testIndices.length > 0) {
    const yTest = sample.extractSeries(yVar, 0, sample.testIndices);
    const { cols: testCols } = buildArdlColumns(
      yVar,
      xVars,
      lagOrders,
      sample,
      sample.testIndices,
    );

    if (forecastMode === 'dynamic') {
      const intercept = fit.coefficients[0].estimate;
      const yLagCoefs = fit.coefficients.slice(1, 1 + p).map((c) => c.estimate);
      const xTerms = testCols.slice(p).map((testCol, idx) => ({
        coef: fit.coefficients[1 + p + idx].estimate,
        testCol,
      }));
      const yTrainTail = Array.from(yTrain.slice(yTrain.length - p));
      forecast = evaluateArdlDynamicForecast(
        intercept,
        yLagCoefs,
        xTerms,
        yTrainTail,
        yTest,
        sample.testDates,
      );
    } else {
      const coefValues = fit.coefficients.map((c) => c.estimate);
      forecast = evaluateStaticForecast(coefValues, testCols, yTest, sample.testDates);
    }
  }

  let equilibriumValid: boolean | undefined;
  if (objective === 'long_run' && uecmBundle.boundsTest) {
    const speed = uecmBundle.uecm.speedOfAdjustment;
    const speedValid =
      Number.isFinite(speed.estimate) &&
      speed.estimate < 0 &&
      Number.isFinite(speed.pValue) &&
      speed.pValue < boundsAlpha;
    equilibriumValid =
      uecmBundle.boundsTest.classification === 'cointegrated' &&
      speedValid &&
      !hasPotentialI2Warning;
  }

  return {
    id,
    family: 'ardl',
    objective,
    searchMethod,
    formula: `${yVar} ~ ARDL(${lagOrders.join(', ')}) [${xVars.join(', ')}]`,
    variables: [...xVars],
    lagOrders: [...lagOrders],
    nTrain: fit.n,
    nTest: sample.testIndices.length,
    kCoef: fit.kCoef,
    coefficients: fit.coefficients,
    fitStats: {
      r2: fit.r2,
      adjR2: fit.adjR2,
      sigma: fit.sigma,
      logLik: fit.logLik,
      aic: fit.aic,
      bic: fit.bic,
      aicc: fit.aicc,
    },
    diagnostics,
    forecast,
    uecm: uecmBundle.uecm,
    longRunMultipliers,
    boundsTest: uecmBundle.boundsTest,
    equilibriumValid,
    trainDates: sample.trainDates,
    observed: Array.from(yTrain),
    fitted: Array.from(fit.fitted),
    residuals: Array.from(fit.residuals),
  };
}

export interface ArdlLagSelectionConfig {
  yVar: string;
  xVars: readonly string[];
  minP: number;
  maxP: number;
  minQ: number;
  maxQ: number;
  criterion: InformationCriterionChoice;
  searchMode: ArdlSearchMode;
  sample: CommonSampleContext;
}

/**
 * Selects lag order [p, q_1, ..., q_k] for a single ARDL variable subset using the
 * user-approved search mode (exhaustive, uniform-q, or coordinate-descent stepwise).
 * Returns null if all tested lag specifications are rank-deficient.
 */
export function selectArdlLagOrder(
  cfg: ArdlLagSelectionConfig,
): { bestOrders: number[]; evaluatedCount: number; skippedCollinear: number } | null {
  const { yVar, xVars, minP, maxP, minQ, maxQ, criterion, searchMode, sample } = cfg;
  const k = xVars.length;
  const yTrain = sample.extractSeries(yVar, 0, sample.trainIndices);

  let bestScore = Infinity;
  let bestOrders: number[] | null = null;
  let evaluatedCount = 0;
  let skippedCollinear = 0;

  const scoreOrders = (orders: readonly number[]): number => {
    evaluatedCount++;
    const { cols, names } = buildArdlColumns(
      yVar,
      xVars,
      orders,
      sample,
      sample.trainIndices,
    );
    const fit = fitOls(cols, yTrain, names, true);
    if (fit.isRankDeficient) {
      skippedCollinear++;
      return Infinity;
    }
    const ic = criterion === 'bic' ? fit.bic : fit.aic;
    if (ic < bestScore) {
      bestScore = ic;
      bestOrders = [...orders];
    }
    return ic;
  };

  if (searchMode === 'uniform') {
    for (let p = minP; p <= maxP; p++) {
      for (let q = minQ; q <= maxQ; q++) {
        scoreOrders([p, ...new Array(k).fill(q)]);
      }
    }
  } else if (searchMode === 'stepwise') {
    // Coordinate-descent heuristic starting from [minP, minQ, ..., minQ]
    const current = [minP, ...new Array(k).fill(minQ)];
    const cache = new Map<string, number>();
    const evalCached = (orders: readonly number[]) => {
      const key = orders.join(',');
      const cached = cache.get(key);
      if (cached !== undefined) return cached;
      const val = scoreOrders(orders);
      cache.set(key, val);
      return val;
    };

    let currentScore = evalCached(current);
    let improved = true;
    let sweeps = 0;
    while (improved && sweeps < 6) {
      improved = false;
      sweeps++;

      // Optimize p holding q's fixed
      for (let p = minP; p <= maxP; p++) {
        if (p === current[0]) continue;
        const candidate = [...current];
        candidate[0] = p;
        const val = evalCached(candidate);
        if (val < currentScore) {
          currentScore = val;
          current[0] = p;
          improved = true;
        }
      }

      // Optimize each q_j holding other orders fixed
      for (let j = 1; j <= k; j++) {
        for (let q = minQ; q <= maxQ; q++) {
          if (q === current[j]) continue;
          const candidate = [...current];
          candidate[j] = q;
          const val = evalCached(candidate);
          if (val < currentScore) {
            currentScore = val;
            current[j] = q;
            improved = true;
          }
        }
      }
    }
  } else {
    // Exhaustive search over all (p, q_1, ..., q_k)
    const current = new Array<number>(k + 1);
    const walk = (depth: number) => {
      if (depth === k + 1) {
        scoreOrders(current);
        return;
      }
      const lo = depth === 0 ? minP : minQ;
      const hi = depth === 0 ? maxP : maxQ;
      for (let v = lo; v <= hi; v++) {
        current[depth] = v;
        walk(depth + 1);
      }
    };
    walk(0);
  }

  return bestOrders ? { bestOrders, evaluatedCount, skippedCollinear } : null;
}
