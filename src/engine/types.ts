import type { CoefficientEstimate } from './math/olsCore';

export interface Dataset {
  columnNames: string[];
  /** Optional raw date strings (YYYY-MM-DD or ISO) aligned with rows. */
  dates?: string[];
  /** Numeric columns aligned by row index; non-finite/missing cells stored as NaN. */
  columns: Record<string, Float64Array>;
  rowCount: number;
}

export type ModelFamily = 'ols' | 'ardl';
export type ArdlObjective = 'short_run' | 'long_run';
export type ArdlSearchMode = 'exhaustive' | 'uniform' | 'stepwise';
export type BoundsCase = 2 | 3;
export type SignificanceLevel = 0.01 | 0.05 | 0.1;
export type InformationCriterionChoice = 'aic' | 'bic';

export interface OlsRegressorTerm {
  /** Base column name in Dataset. */
  variable: string;
  /** Lag order >= 0 (0 = contemporaneous, k = t - k). */
  lag: number;
  /** Canonical display label, e.g., "tpm" or "lag(tpm, 1)". */
  label: string;
}

export interface SearchBudgetConfig {
  /** Default 5000; configurable. */
  maxCandidates: number;
}

export interface OlsSearchConfig {
  family: 'ols';
  yVar: string;
  candidateTerms: OlsRegressorTerm[];
  /** Subset of term labels; every model must include >= 1 focus term when non-empty. */
  focusTerms: string[];
  /** Terms always included in every model. */
  forcedTerms: string[];
  minRegressors: number;
  maxRegressors: number;
  bgOrder: number;
  holdoutSize: number;
  dateStart?: string;
  dateEnd?: string;
  budget: SearchBudgetConfig;
}

export interface ArdlSearchConfig {
  family: 'ardl';
  objective: ArdlObjective;
  yVar: string;
  candidateXVars: string[];
  focusVars: string[];
  forcedVars: string[];
  minRegressors: number;
  maxRegressors: number;
  minP: number;
  maxP: number;
  minQ: number;
  maxQ: number;
  lagSelectionCriterion: InformationCriterionChoice;
  searchMode: ArdlSearchMode;
  bgOrder: number;
  holdoutSize: number;
  forecastMode: 'static' | 'dynamic';
  /** Applies strictly when objective === 'long_run'. */
  boundsCase: BoundsCase;
  boundsAlpha: SignificanceLevel;
  dateStart?: string;
  dateEnd?: string;
  budget: SearchBudgetConfig;
}

export interface DiagnosticReport {
  fTest: {
    statistic: number;
    df1: number;
    df2: number;
    pValue: number;
  };
  breuschGodfrey: {
    order: number;
    statistic: number;
    pValue: number;
    fStatistic: number;
    fPValue: number;
  };
  durbinWatson: {
    statistic: number;
    pValue: number;
    /** True whenever lagged dependent variable appears in the model. */
    laggedDependentWarning: boolean;
  };
  breuschPagan: {
    statistic: number;
    df: number;
    pValue: number;
  };
  jarqueBera: {
    statistic: number;
    pValue: number;
    skewness: number;
    excessKurtosis: number;
  };
  reset: {
    statistic: number;
    df1: number;
    df2: number;
    pValue: number;
  };
  maxVif: number | null;
  vifs: number[];
}

export interface ForecastMetrics {
  horizon: number;
  mode: 'static' | 'dynamic';
  rmse: number;
  mae: number;
  mape: number | null;
  actual: number[];
  predicted: number[];
  dates?: string[];
}

export type BoundsClassification = 'cointegrated' | 'inconclusive' | 'no_cointegration';

export interface BoundsTestResult {
  case: BoundsCase;
  alpha: SignificanceLevel;
  fStatistic: number;
  df1: number;
  df2: number;
  lowerBoundI0: number;
  upperBoundI1: number;
  classification: BoundsClassification;
}

export interface UecmSummary {
  formula: string;
  speedOfAdjustment: CoefficientEstimate;
  levelTerms: CoefficientEstimate[];
}

export interface LongRunMultiplier {
  variable: string;
  estimate: number;
  stdError: number;
  tStat: number;
  pValue: number;
}

export interface AdfScreeningItem {
  variable: string;
  diffStatistic: number;
  diffCritical1Pct: number;
  diffCritical5Pct: number;
  diffCritical10Pct: number;
  lagUsed: number;
  /** True when first-difference ADF fails to reject unit root at 5%. */
  potentialI2: boolean;
}

export type SearchMethodTag =
  | 'exhaustive'
  | 'approximate_uniform'
  | 'approximate_stepwise';

export interface CandidateModelResult {
  id: number;
  family: ModelFamily;
  objective?: ArdlObjective;
  searchMethod: SearchMethodTag;
  formula: string;
  variables: string[];
  /** For ARDL: [p, q_1, ..., q_k]. */
  lagOrders?: number[];
  nTrain: number;
  nTest: number;
  kCoef: number;
  coefficients: CoefficientEstimate[];
  fitStats: {
    r2: number;
    adjR2: number;
    sigma: number;
    logLik: number;
    aic: number;
    bic: number;
    aicc: number;
  };
  diagnostics: DiagnosticReport;
  forecast: ForecastMetrics | null;
  /** Present only for ARDL models. */
  uecm?: UecmSummary;
  longRunMultipliers?: LongRunMultiplier[];
  /** Present strictly for ARDL Long-Run Analysis. Never computed for OLS. */
  boundsTest?: BoundsTestResult;
  /** True only when cointegrated (if long-run) AND speed of adjustment < 0 (p < 0.05) AND no I(2) flag. */
  equilibriumValid?: boolean;
  trainDates?: string[];
  observed: number[];
  fitted: number[];
  residuals: number[];
}

export interface SearchEstimateSummary {
  subsetCount: number;
  estimatedModels: number;
  budget: number;
  exceedsBudget: boolean;
}

export interface EstimationRunResult {
  family: ModelFamily;
  objective?: ArdlObjective;
  searchMethod: SearchMethodTag;
  nTrain: number;
  nTest: number;
  skippedCollinearCount: number;
  /** Present for ARDL Long-Run Analysis to warn on potential I(2) series. */
  adfScreening?: AdfScreeningItem[];
  hasPotentialI2Warning?: boolean;
  models: CandidateModelResult[];
}
