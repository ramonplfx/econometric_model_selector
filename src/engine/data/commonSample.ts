import type { Dataset } from '../types';

export interface CommonSampleContext {
  /** Filtered dataset row indices (after optional date filter). */
  filteredIndices: number[];
  /** Effective training row indices inside `dataset` (guaranteed valid across [t - maxLag .. t]). */
  trainIndices: number[];
  /** Effective holdout test row indices inside `dataset` (last `holdoutSize` effective observations). */
  testIndices: number[];
  /** Optional dates aligned with `trainIndices` and `testIndices`. */
  trainDates?: string[];
  testDates?: string[];
  /** Convenience lookup: lag column extracted over `indices` using `dataset` rows `idx - lag`. */
  extractSeries: (variable: string, lag: number, indices: number[]) => Float64Array;
}

/**
 * Computes the strict common effective sample across all candidate variables and maxLag,
 * ensuring every candidate model is estimated and evaluated on the exact same observations.
 */
export function buildCommonSample(
  dataset: Dataset,
  requiredVariables: readonly string[],
  maxLag: number,
  holdoutSize: number,
  dateStart?: string,
  dateEnd?: string,
): CommonSampleContext {
  if (maxLag < 0 || !Number.isInteger(maxLag)) {
    throw new Error(`maxLag must be a non-negative integer, received ${maxLag}.`);
  }
  if (holdoutSize < 0 || !Number.isInteger(holdoutSize)) {
    throw new Error(`holdoutSize must be a non-negative integer, received ${holdoutSize}.`);
  }

  const uniqueVars = Array.from(new Set(requiredVariables));
  for (const v of uniqueVars) {
    if (!(v in dataset.columns)) {
      throw new Error(`Variable "${v}" not found in dataset.`);
    }
  }

  // 1. Apply optional chronological date filter (matching R's filter(fecha >= ..., fecha <= ...)).
  const filteredIndices: number[] = [];
  for (let row = 0; row < dataset.rowCount; row++) {
    if (dataset.dates && (dateStart || dateEnd)) {
      const d = dataset.dates[row];
      if (!d) continue;
      if (dateStart && d < dateStart) continue;
      if (dateEnd && d > dateEnd) continue;
    }
    filteredIndices.push(row);
  }

  // 2. Keep only positions t in filteredIndices where all requiredVariables are finite
  //    across every lag [t - maxLag .. t].
  const effectiveFilteredPositions: number[] = [];
  for (let pos = maxLag; pos < filteredIndices.length; pos++) {
    let allFinite = true;
    for (let lag = 0; lag <= maxLag && allFinite; lag++) {
      const rowIdx = filteredIndices[pos - lag];
      for (let vIdx = 0; vIdx < uniqueVars.length; vIdx++) {
        const val = dataset.columns[uniqueVars[vIdx]][rowIdx];
        if (!Number.isFinite(val)) {
          allFinite = false;
          break;
        }
      }
    }
    if (allFinite) {
      effectiveFilteredPositions.push(pos);
    }
  }

  if (effectiveFilteredPositions.length === 0) {
    throw new Error(
      'No complete observations remain after applying date range, lag truncation, and missing-value alignment.',
    );
  }

  if (holdoutSize >= effectiveFilteredPositions.length) {
    throw new Error(
      `Holdout size (${holdoutSize}) must be smaller than effective sample size (${effectiveFilteredPositions.length}).`,
    );
  }

  const splitAt = effectiveFilteredPositions.length - holdoutSize;
  const trainPositions = effectiveFilteredPositions.slice(0, splitAt);
  const testPositions = effectiveFilteredPositions.slice(splitAt);

  // Map filtered position -> dataset row index, keeping a lag lookup table per filtered position.
  const positionMap = new Map<number, number>();
  for (let pos = 0; pos < filteredIndices.length; pos++) {
    positionMap.set(filteredIndices[pos], pos);
  }

  const trainIndices = trainPositions.map((p) => filteredIndices[p]);
  const testIndices = testPositions.map((p) => filteredIndices[p]);

  const trainDates = dataset.dates
    ? trainIndices.map((idx) => dataset.dates![idx])
    : undefined;
  const testDates = dataset.dates
    ? testIndices.map((idx) => dataset.dates![idx])
    : undefined;

  const extractSeries = (
    variable: string,
    lag: number,
    indices: number[],
  ): Float64Array => {
    const col = dataset.columns[variable];
    if (!col) {
      throw new Error(`Unknown variable "${variable}".`);
    }
    const out = new Float64Array(indices.length);
    for (let i = 0; i < indices.length; i++) {
      const pos = positionMap.get(indices[i]);
      if (pos === undefined || pos - lag < 0) {
        out[i] = NaN;
      } else {
        out[i] = col[filteredIndices[pos - lag]];
      }
    }
    return out;
  };

  return {
    filteredIndices,
    trainIndices,
    testIndices,
    trainDates,
    testDates,
    extractSeries,
  };
}
