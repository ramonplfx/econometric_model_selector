import { buildCommonSample } from '../data/commonSample';
import { screenVariablesForI2 } from '../diagnostics/adfScreening';
import { fitSingleArdl, selectArdlLagOrder } from '../estimators/ardlEstimator';
import { estimateOlsModel } from '../estimators/olsEstimator';
import type {
  AdfScreeningItem,
  ArdlSearchConfig,
  CandidateModelResult,
  Dataset,
  EstimationRunResult,
  OlsRegressorTerm,
  OlsSearchConfig,
  SearchBudgetConfig,
  SearchEstimateSummary,
  SearchMethodTag,
} from '../types';

export const DEFAULT_SEARCH_BUDGET: SearchBudgetConfig = {
  maxCandidates: 5000,
};

function generateCombinations<T>(items: readonly T[], k: number): T[][] {
  const result: T[][] = [];
  const current: T[] = [];
  const walk = (start: number) => {
    if (current.length === k) {
      result.push([...current]);
      return;
    }
    for (let i = start; i <= items.length - (k - current.length); i++) {
      current.push(items[i]);
      walk(i + 1);
      current.pop();
    }
  };
  walk(0);
  return result;
}

export function generateFilteredSubsets<T>(
  allItems: readonly T[],
  getKey: (item: T) => string,
  forcedKeys: readonly string[],
  focusKeys: readonly string[],
  minSize: number,
  maxSize: number,
): T[][] {
  const forcedSet = new Set(forcedKeys);
  const focusSet = new Set(focusKeys);

  const forcedItems = allItems.filter((item) => forcedSet.has(getKey(item)));
  const optionalItems = allItems.filter((item) => !forcedSet.has(getKey(item)));

  const lo = Math.max(1, minSize, forcedItems.length);
  const hi = Math.min(allItems.length, maxSize);
  if (lo > hi) return [];

  const subsets: T[][] = [];
  for (let size = lo; size <= hi; size++) {
    const needOptional = size - forcedItems.length;
    if (needOptional < 0 || needOptional > optionalItems.length) continue;

    if (needOptional === 0) {
      const subset = [...forcedItems];
      if (focusSet.size === 0 || subset.some((x) => focusSet.has(getKey(x)))) {
        subsets.push(subset);
      }
      continue;
    }

    const optCombos = generateCombinations(optionalItems, needOptional);
    for (const opt of optCombos) {
      const subset = [...forcedItems, ...opt];
      if (focusSet.size === 0 || subset.some((x) => focusSet.has(getKey(x)))) {
        subsets.push(subset);
      }
    }
  }

  return subsets;
}

export function estimateOlsSearchSize(config: OlsSearchConfig): SearchEstimateSummary {
  const subsets = generateFilteredSubsets<OlsRegressorTerm>(
    config.candidateTerms,
    (t) => t.label,
    config.forcedTerms,
    config.focusTerms,
    config.minRegressors,
    config.maxRegressors,
  );
  const budget = config.budget.maxCandidates;
  return {
    subsetCount: subsets.length,
    estimatedModels: subsets.length,
    budget,
    exceedsBudget: subsets.length > budget,
  };
}

export function estimateArdlSearchSize(config: ArdlSearchConfig): SearchEstimateSummary {
  const subsets = generateFilteredSubsets<string>(
    config.candidateXVars,
    (v) => v,
    config.forcedVars,
    config.focusVars,
    config.minRegressors,
    config.maxRegressors,
  );

  const pCount = Math.max(1, config.maxP - config.minP + 1);
  const qCount = Math.max(1, config.maxQ - config.minQ + 1);

  let estimatedModels = 0;
  for (const subset of subsets) {
    const k = subset.length;
    if (config.searchMode === 'exhaustive') {
      estimatedModels += pCount * Math.pow(qCount, k);
    } else if (config.searchMode === 'uniform') {
      estimatedModels += pCount * qCount;
    } else {
      // Coordinate-descent upper bound (~3 sweeps * (pCount + k * qCount))
      estimatedModels += 3 * (pCount + k * qCount);
    }
  }

  const budget = config.budget.maxCandidates;
  return {
    subsetCount: subsets.length,
    estimatedModels: Math.round(estimatedModels),
    budget,
    exceedsBudget: estimatedModels > budget,
  };
}

export interface ProgressUpdate {
  completed: number;
  total: number;
  phase: string;
}

export function runEstimation(
  dataset: Dataset,
  config: OlsSearchConfig | ArdlSearchConfig,
  onProgress?: (update: ProgressUpdate) => void,
  isCancelled?: () => boolean,
): EstimationRunResult {
  if (config.family === 'ols') {
    const size = estimateOlsSearchSize(config);
    if (size.exceedsBudget) {
      throw new Error(
        `OLS search space (${size.estimatedModels.toLocaleString()} models) exceeds the configured budget (${size.budget.toLocaleString()}). Reduce candidate terms or adjust regressor bounds.`,
      );
    }

    const subsets = generateFilteredSubsets<OlsRegressorTerm>(
      config.candidateTerms,
      (t) => t.label,
      config.forcedTerms,
      config.focusTerms,
      config.minRegressors,
      config.maxRegressors,
    );

    const maxLag = config.candidateTerms.reduce((m, t) => Math.max(m, t.lag), 0);
    const requiredVars = [
      config.yVar,
      ...config.candidateTerms.map((t) => t.variable),
    ];

    const sample = buildCommonSample(
      dataset,
      requiredVars,
      maxLag,
      config.holdoutSize,
      config.dateStart,
      config.dateEnd,
    );

    const models: CandidateModelResult[] = [];
    let skippedCollinearCount = 0;

    for (let i = 0; i < subsets.length; i++) {
      if (isCancelled?.()) break;
      const result = estimateOlsModel({
        id: i + 1,
        yVar: config.yVar,
        terms: subsets[i],
        bgOrder: config.bgOrder,
        sample,
      });
      if (result) {
        models.push(result);
      } else {
        skippedCollinearCount++;
      }
      if (onProgress && (i % 10 === 0 || i === subsets.length - 1)) {
        onProgress({
          completed: i + 1,
          total: subsets.length,
          phase: 'Estimating OLS specifications',
        });
      }
    }

    return {
      family: 'ols',
      searchMethod: 'exhaustive',
      nTrain: sample.trainIndices.length,
      nTest: sample.testIndices.length,
      skippedCollinearCount,
      models,
    };
  }

  // ARDL mode
  const size = estimateArdlSearchSize(config);
  if (config.searchMode === 'exhaustive' && size.exceedsBudget) {
    throw new Error(
      `Exhaustive ARDL search (${size.estimatedModels.toLocaleString()} candidate models) exceeds the ${size.budget.toLocaleString()}-model budget. Reduce lag orders, reduce candidate variables, or explicitly select Uniform or Stepwise lag search.`,
    );
  }

  const subsets = generateFilteredSubsets<string>(
    config.candidateXVars,
    (v) => v,
    config.forcedVars,
    config.focusVars,
    config.minRegressors,
    config.maxRegressors,
  );

  const maxLag = Math.max(1, config.maxP, config.maxQ);
  const requiredVars = [config.yVar, ...config.candidateXVars];
  const sample = buildCommonSample(
    dataset,
    requiredVars,
    maxLag,
    config.holdoutSize,
    config.dateStart,
    config.dateEnd,
  );

  let adfScreening: AdfScreeningItem[] | undefined;
  let hasPotentialI2Warning = false;
  if (config.objective === 'long_run') {
    adfScreening = screenVariablesForI2(
      requiredVars,
      sample.extractSeries,
      sample.filteredIndices,
    );
    hasPotentialI2Warning = adfScreening.some((item) => item.potentialI2);
  }

  const searchMethod: SearchMethodTag =
    config.searchMode === 'exhaustive'
      ? 'exhaustive'
      : config.searchMode === 'uniform'
        ? 'approximate_uniform'
        : 'approximate_stepwise';

  const models: CandidateModelResult[] = [];
  let skippedCollinearCount = 0;

  for (let i = 0; i < subsets.length; i++) {
    if (isCancelled?.()) break;
    const xVars = subsets[i];

    const selected = selectArdlLagOrder({
      yVar: config.yVar,
      xVars,
      minP: config.minP,
      maxP: config.maxP,
      minQ: config.minQ,
      maxQ: config.maxQ,
      criterion: config.lagSelectionCriterion,
      searchMode: config.searchMode,
      sample,
    });

    if (!selected) {
      skippedCollinearCount++;
      continue;
    }

    skippedCollinearCount += selected.skippedCollinear;

    const fitted = fitSingleArdl({
      id: i + 1,
      yVar: config.yVar,
      xVars,
      lagOrders: selected.bestOrders,
      objective: config.objective,
      searchMethod,
      bgOrder: config.bgOrder,
      forecastMode: config.forecastMode,
      boundsCase: config.boundsCase,
      boundsAlpha: config.boundsAlpha,
      hasPotentialI2Warning,
      sample,
    });

    if (fitted) {
      models.push(fitted);
    } else {
      skippedCollinearCount++;
    }

    if (onProgress) {
      onProgress({
        completed: i + 1,
        total: subsets.length,
        phase:
          config.objective === 'long_run'
            ? 'Estimating ARDL, UECM & Bounds tests'
            : 'Estimating ARDL specifications',
      });
    }
  }

  return {
    family: 'ardl',
    objective: config.objective,
    searchMethod,
    nTrain: sample.trainIndices.length,
    nTest: sample.testIndices.length,
    skippedCollinearCount,
    adfScreening,
    hasPotentialI2Warning,
    models,
  };
}
