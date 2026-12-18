import type {
  CandidateModelResult,
  EstimationRunResult,
  SignificanceLevel,
} from '../types';

export interface HardFilterConfig {
  diagAlpha: SignificanceLevel;
  sigAlpha: SignificanceLevel;
  requireNoAutocorrelation: boolean;
  requireHomoskedasticity: boolean;
  requireNormality: boolean;
  requireFunctionalForm: boolean;
  enableMaxVif: boolean;
  maxVifThreshold: number;
  /** Fraction in [0, 1] of non-intercept regressors that must have p < sigAlpha. */
  minSignificantShare: number;
  /** ARDL Long-Run only: require PSS Bounds classification === 'cointegrated'. */
  requireCointegration: boolean;
  /** ARDL Long-Run only: require UECM speed-of-adjustment < 0 and p < sigAlpha. */
  requireNegativeEcm: boolean;
}

export interface ScoringWeightConfig {
  icMode: 'aic' | 'bic' | 'blend';
  forecastMetric: 'rmse' | 'mae';
  icWeight: number;
  sigWeight: number;
  diagWeight: number;
  forecastWeight: number;
}

export type EligibilityBucket =
  | 'main_eligible'
  | 'inconclusive_cointegration'
  | 'no_cointegration'
  | 'failed_restrictions';

export interface RankedModel {
  model: CandidateModelResult;
  rank: number | null;
  bucket: EligibilityBucket;
  passedHardFilters: boolean;
  diagnosticsPassed: boolean;
  failureReasons: string[];
  subScores: {
    ic: number;
    significance: number;
    diagnostics: number;
    forecast: number | null;
  };
  /** Weighted composite score in [0, 100] (null when ineligible for main ranking). */
  compositeScore: number | null;
}

export interface NormalizedWeights {
  ic: number;
  significance: number;
  diagnostics: number;
  forecast: number;
}

export interface RankedEvaluationResult {
  normalizedWeights: NormalizedWeights;
  mainRanked: RankedModel[];
  inconclusive: RankedModel[];
  noCointegration: RankedModel[];
  failedRestrictions: RankedModel[];
  allEvaluated: RankedModel[];
}

export const DEFAULT_HARD_FILTERS: HardFilterConfig = {
  diagAlpha: 0.05,
  sigAlpha: 0.05,
  requireNoAutocorrelation: true,
  requireHomoskedasticity: false,
  requireNormality: true,
  requireFunctionalForm: false,
  enableMaxVif: false,
  maxVifThreshold: 10,
  minSignificantShare: 0,
  requireCointegration: true,
  requireNegativeEcm: true,
};

export const DEFAULT_SCORING_WEIGHTS: ScoringWeightConfig = {
  icMode: 'aic',
  forecastMetric: 'rmse',
  icWeight: 35,
  sigWeight: 25,
  diagWeight: 20,
  forecastWeight: 20,
};

export function normalizeScoringWeights(
  weights: ScoringWeightConfig,
  hasForecast: boolean,
): NormalizedWeights {
  const ic = Math.max(0, weights.icWeight);
  const sig = Math.max(0, weights.sigWeight);
  const diag = Math.max(0, weights.diagWeight);
  const fcst = hasForecast ? Math.max(0, weights.forecastWeight) : 0;
  const total = ic + sig + diag + fcst;

  if (total <= 0) {
    return hasForecast
      ? { ic: 0.25, significance: 0.25, diagnostics: 0.25, forecast: 0.25 }
      : { ic: 1 / 3, significance: 1 / 3, diagnostics: 1 / 3, forecast: 0 };
  }

  return {
    ic: ic / total,
    significance: sig / total,
    diagnostics: diag / total,
    forecast: fcst / total,
  };
}

function getIcValue(model: CandidateModelResult, mode: ScoringWeightConfig['icMode']): number {
  if (mode === 'aic') return model.fitStats.aic;
  if (mode === 'bic') return model.fitStats.bic;
  return 0.5 * (model.fitStats.aic + model.fitStats.bic);
}

function getForecastError(
  model: CandidateModelResult,
  metric: ScoringWeightConfig['forecastMetric'],
): number | null {
  if (!model.forecast) return null;
  return metric === 'mae' ? model.forecast.mae : model.forecast.rmse;
}

function computeSignificanceShare(model: CandidateModelResult, sigAlpha: number): number {
  const nonIntercept = model.coefficients.slice(1);
  if (nonIntercept.length === 0) return 0;
  const sigCount = nonIntercept.filter(
    (c) => Number.isFinite(c.pValue) && c.pValue < sigAlpha,
  ).length;
  return sigCount / nonIntercept.length;
}

function computeDiagnosticSubScore(model: CandidateModelResult, diagAlpha: number): number {
  const tests = [
    model.diagnostics.breuschGodfrey.pValue,
    model.diagnostics.breuschPagan.pValue,
    model.diagnostics.jarqueBera.pValue,
    model.diagnostics.reset.pValue,
  ];
  let scoreSum = 0;
  let validCount = 0;
  for (const p of tests) {
    if (!Number.isFinite(p)) continue;
    validCount++;
    // Passing test contributes 0.75 base + up to 0.25 p-value margin; failing contributes scaled p/alpha * 0.25
    if (p > diagAlpha) {
      scoreSum += 0.75 + 0.25 * Math.min(1, p);
    } else {
      scoreSum += 0.25 * Math.max(0, p / diagAlpha);
    }
  }
  return validCount > 0 ? scoreSum / validCount : 0;
}

function evaluateEligibility(
  model: CandidateModelResult,
  filters: HardFilterConfig,
): { bucket: EligibilityBucket; diagnosticsPassed: boolean; failureReasons: string[] } {
  const failureReasons: string[] = [];
  const d = model.diagnostics;

  if (filters.requireNoAutocorrelation) {
    const p = d.breuschGodfrey.pValue;
    if (!Number.isFinite(p) || p <= filters.diagAlpha) {
      failureReasons.push(
        `Serial correlation (Breusch–Godfrey p = ${Number.isFinite(p) ? p.toFixed(4) : 'NA'} ≤ ${filters.diagAlpha})`,
      );
    }
  }

  if (filters.requireHomoskedasticity) {
    const p = d.breuschPagan.pValue;
    if (!Number.isFinite(p) || p <= filters.diagAlpha) {
      failureReasons.push(
        `Heteroskedasticity (Breusch–Pagan p = ${Number.isFinite(p) ? p.toFixed(4) : 'NA'} ≤ ${filters.diagAlpha})`,
      );
    }
  }

  if (filters.requireNormality) {
    const p = d.jarqueBera.pValue;
    if (!Number.isFinite(p) || p <= filters.diagAlpha) {
      failureReasons.push(
        `Non-normal residuals (Jarque–Bera p = ${Number.isFinite(p) ? p.toFixed(4) : 'NA'} ≤ ${filters.diagAlpha})`,
      );
    }
  }

  if (filters.requireFunctionalForm) {
    const p = d.reset.pValue;
    if (!Number.isFinite(p) || p <= filters.diagAlpha) {
      failureReasons.push(
        `Functional misspecification (RESET p = ${Number.isFinite(p) ? p.toFixed(4) : 'NA'} ≤ ${filters.diagAlpha})`,
      );
    }
  }

  if (filters.enableMaxVif && d.maxVif !== null) {
    if (!Number.isFinite(d.maxVif) || d.maxVif >= filters.maxVifThreshold) {
      failureReasons.push(
        `Multicollinearity (Max VIF = ${Number.isFinite(d.maxVif) ? d.maxVif.toFixed(2) : '∞'} ≥ ${filters.maxVifThreshold})`,
      );
    }
  }

  const sigShare = computeSignificanceShare(model, filters.sigAlpha);
  if (filters.minSignificantShare > 0 && sigShare + 1e-12 < filters.minSignificantShare) {
    failureReasons.push(
      `Significant regressors (${(sigShare * 100).toFixed(0)}% < ${(filters.minSignificantShare * 100).toFixed(0)}%)`,
    );
  }

  const diagnosticsPassed = failureReasons.length === 0;

  // ARDL Long-Run cointegration classification is strictly separate from residual diagnostics.
  if (model.family === 'ardl' && model.objective === 'long_run' && model.boundsTest) {
    if (filters.requireNegativeEcm && model.uecm) {
      const ecm = model.uecm.speedOfAdjustment;
      if (
        !Number.isFinite(ecm.estimate) ||
        ecm.estimate >= 0 ||
        !Number.isFinite(ecm.pValue) ||
        ecm.pValue >= filters.sigAlpha
      ) {
        failureReasons.push(
          `Invalid ECM adjustment (π_y = ${Number.isFinite(ecm.estimate) ? ecm.estimate.toFixed(4) : 'NA'}, p = ${Number.isFinite(ecm.pValue) ? ecm.pValue.toFixed(4) : 'NA'})`,
        );
      }
    }

    if (model.boundsTest.classification === 'inconclusive') {
      failureReasons.unshift(
        `Bounds F = ${model.boundsTest.fStatistic.toFixed(3)} in inconclusive band [${model.boundsTest.lowerBoundI0.toFixed(2)}, ${model.boundsTest.upperBoundI1.toFixed(2)}]`,
      );
      if (filters.requireCointegration) {
        return { bucket: 'inconclusive_cointegration', diagnosticsPassed, failureReasons };
      }
    } else if (model.boundsTest.classification === 'no_cointegration') {
      failureReasons.unshift(
        `No cointegration (Bounds F = ${model.boundsTest.fStatistic.toFixed(3)} < I(0) = ${model.boundsTest.lowerBoundI0.toFixed(2)})`,
      );
      if (filters.requireCointegration) {
        return { bucket: 'no_cointegration', diagnosticsPassed, failureReasons };
      }
    }
  }

  return {
    bucket: failureReasons.length === 0 ? 'main_eligible' : 'failed_restrictions',
    diagnosticsPassed,
    failureReasons,
  };
}

/**
 * Evaluates hard-filter eligibility FIRST, then normalizes composite scoring strictly
 * across eligible models so disqualified/non-cointegrated models never skew rankings.
 * Pure in-memory operation: executes instantaneously when sliders or filters change.
 */
export function evaluateAndRankModels(
  run: EstimationRunResult,
  filters: HardFilterConfig,
  weights: ScoringWeightConfig,
): RankedEvaluationResult {
  const hasForecast = run.nTest > 0;
  const normalizedWeights = normalizeScoringWeights(weights, hasForecast);

  const preliminary = run.models.map((model) => {
    const eligibility = evaluateEligibility(model, filters);
    return { model, ...eligibility };
  });

  const eligibleItems = preliminary.filter((item) => item.bucket === 'main_eligible');

  // Min-max ranges computed strictly over eligible models.
  let minIc = Infinity;
  let maxIc = -Infinity;
  let minFcst = Infinity;
  let maxFcst = -Infinity;

  for (const item of eligibleItems) {
    const ic = getIcValue(item.model, weights.icMode);
    if (Number.isFinite(ic)) {
      if (ic < minIc) minIc = ic;
      if (ic > maxIc) maxIc = ic;
    }
    const err = getForecastError(item.model, weights.forecastMetric);
    if (err !== null && Number.isFinite(err)) {
      if (err < minFcst) minFcst = err;
      if (err > maxFcst) maxFcst = err;
    }
  }

  const icRange = maxIc - minIc;
  const fcstRange = maxFcst - minFcst;

  const mainRanked: RankedModel[] = [];
  const inconclusive: RankedModel[] = [];
  const noCointegration: RankedModel[] = [];
  const failedRestrictions: RankedModel[] = [];

  for (const item of preliminary) {
    const sigScore = computeSignificanceShare(item.model, filters.sigAlpha);
    const diagScore = computeDiagnosticSubScore(item.model, filters.diagAlpha);

    if (item.bucket === 'main_eligible') {
      const icVal = getIcValue(item.model, weights.icMode);
      const icScore =
        !Number.isFinite(icVal) || !Number.isFinite(minIc)
          ? 0
          : icRange <= 1e-12
            ? 1
            : (maxIc - icVal) / icRange;

      let fcstScore: number | null = null;
      if (hasForecast) {
        const err = getForecastError(item.model, weights.forecastMetric);
        fcstScore =
          err === null || !Number.isFinite(err) || !Number.isFinite(minFcst)
            ? 0
            : fcstRange <= 1e-12
              ? 1
              : (maxFcst - err) / fcstRange;
      }

      const composite =
        100 *
        (normalizedWeights.ic * icScore +
          normalizedWeights.significance * sigScore +
          normalizedWeights.diagnostics * diagScore +
          normalizedWeights.forecast * (fcstScore ?? 0));

      mainRanked.push({
        model: item.model,
        rank: 0,
        bucket: item.bucket,
        passedHardFilters: true,
        diagnosticsPassed: item.diagnosticsPassed,
        failureReasons: [],
        subScores: {
          ic: icScore,
          significance: sigScore,
          diagnostics: diagScore,
          forecast: fcstScore,
        },
        compositeScore: composite,
      });
    } else {
      const rejected: RankedModel = {
        model: item.model,
        rank: null,
        bucket: item.bucket,
        passedHardFilters: false,
        diagnosticsPassed: item.diagnosticsPassed,
        failureReasons: item.failureReasons,
        subScores: {
          ic: 0,
          significance: sigScore,
          diagnostics: diagScore,
          forecast: null,
        },
        compositeScore: null,
      };
      if (item.bucket === 'inconclusive_cointegration') {
        inconclusive.push(rejected);
      } else if (item.bucket === 'no_cointegration') {
        noCointegration.push(rejected);
      } else {
        failedRestrictions.push(rejected);
      }
    }
  }

  mainRanked.sort((a, b) => {
    const diff = (b.compositeScore ?? 0) - (a.compositeScore ?? 0);
    if (Math.abs(diff) > 1e-10) return diff;
    const aicDiff = a.model.fitStats.aic - b.model.fitStats.aic;
    if (Math.abs(aicDiff) > 1e-10) return aicDiff;
    return b.model.fitStats.adjR2 - a.model.fitStats.adjR2;
  });

  mainRanked.forEach((m, idx) => {
    m.rank = idx + 1;
  });

  return {
    normalizedWeights,
    mainRanked,
    inconclusive,
    noCointegration,
    failedRestrictions,
    allEvaluated: [
      ...mainRanked,
      ...inconclusive,
      ...noCointegration,
      ...failedRestrictions,
    ],
  };
}
