import type { CommonSampleContext } from '../data/commonSample';
import { computeDiagnostics } from '../diagnostics/diagnostics';
import { evaluateStaticForecast } from '../forecast/forecastEvaluator';
import { fitOls } from '../math/olsCore';
import type { CandidateModelResult, OlsRegressorTerm } from '../types';

export interface OlsEstimationParams {
  id: number;
  yVar: string;
  terms: readonly OlsRegressorTerm[];
  bgOrder: number;
  sample: CommonSampleContext;
}

/**
 * Estimates a single OLS specification on the shared common effective sample.
 * Never computes or invokes the ARDL Bounds cointegration test.
 */
export function estimateOlsModel(
  params: OlsEstimationParams,
): CandidateModelResult | null {
  const { id, yVar, terms, bgOrder, sample } = params;
  const yTrain = sample.extractSeries(yVar, 0, sample.trainIndices);
  const cols = terms.map((term) =>
    sample.extractSeries(term.variable, term.lag, sample.trainIndices),
  );
  const names = terms.map((term) => term.label);

  const fit = fitOls(cols, yTrain, names, true);
  if (fit.isRankDeficient) {
    return null;
  }

  const hasLaggedDependent = terms.some((t) => t.variable === yVar && t.lag > 0);
  const diagnostics = computeDiagnostics(cols, yTrain, fit, bgOrder, hasLaggedDependent);

  let forecast = null;
  if (sample.testIndices.length > 0) {
    const yTest = sample.extractSeries(yVar, 0, sample.testIndices);
    const testCols = terms.map((term) =>
      sample.extractSeries(term.variable, term.lag, sample.testIndices),
    );
    const coefValues = fit.coefficients.map((c) => c.estimate);
    forecast = evaluateStaticForecast(coefValues, testCols, yTest, sample.testDates);
  }

  const varsStr = names.join(' + ');
  return {
    id,
    family: 'ols',
    searchMethod: 'exhaustive',
    formula: `${yVar} ~ ${varsStr}`,
    variables: names,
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
    trainDates: sample.trainDates,
    observed: Array.from(yTrain),
    fitted: Array.from(fit.fitted),
    residuals: Array.from(fit.residuals),
  };
}
