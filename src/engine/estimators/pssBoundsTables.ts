import type {
  BoundsCase,
  BoundsClassification,
  BoundsTestResult,
  SignificanceLevel,
} from '../types';

export interface BoundsCriticalPair {
  i0: number;
  i1: number;
}

type BoundsLevelTable = Record<SignificanceLevel, BoundsCriticalPair>;

/**
 * Pesaran, Shin & Smith (2001), Journal of Applied Econometrics 16(3), p. 300:
 * Table CI(ii) Case II: Restricted intercept and no trend (verified k = 1..5)
 */
const PSS_CASE_2: Record<number, BoundsLevelTable> = {
  1: { 0.1: { i0: 3.02, i1: 3.51 }, 0.05: { i0: 3.62, i1: 4.16 }, 0.01: { i0: 4.94, i1: 5.58 } },
  2: { 0.1: { i0: 2.63, i1: 3.35 }, 0.05: { i0: 3.1, i1: 3.87 }, 0.01: { i0: 4.13, i1: 5.0 } },
  3: { 0.1: { i0: 2.37, i1: 3.2 }, 0.05: { i0: 2.79, i1: 3.67 }, 0.01: { i0: 3.65, i1: 4.66 } },
  4: { 0.1: { i0: 2.2, i1: 3.09 }, 0.05: { i0: 2.56, i1: 3.49 }, 0.01: { i0: 3.29, i1: 4.37 } },
  5: { 0.1: { i0: 2.08, i1: 3.0 }, 0.05: { i0: 2.39, i1: 3.38 }, 0.01: { i0: 3.06, i1: 4.15 } },
};

/**
 * Pesaran, Shin & Smith (2001), Journal of Applied Econometrics 16(3), p. 300:
 * Table CI(iii) Case III: Unrestricted intercept and no trend (k = 1..10)
 */
const PSS_CASE_3: Record<number, BoundsLevelTable> = {
  1: { 0.1: { i0: 4.04, i1: 4.78 }, 0.05: { i0: 4.94, i1: 5.73 }, 0.01: { i0: 6.84, i1: 7.84 } },
  2: { 0.1: { i0: 3.17, i1: 4.14 }, 0.05: { i0: 3.79, i1: 4.85 }, 0.01: { i0: 5.15, i1: 6.36 } },
  3: { 0.1: { i0: 2.72, i1: 3.77 }, 0.05: { i0: 3.23, i1: 4.35 }, 0.01: { i0: 4.29, i1: 5.61 } },
  4: { 0.1: { i0: 2.45, i1: 3.52 }, 0.05: { i0: 2.86, i1: 4.01 }, 0.01: { i0: 3.74, i1: 5.06 } },
  5: { 0.1: { i0: 2.26, i1: 3.35 }, 0.05: { i0: 2.62, i1: 3.79 }, 0.01: { i0: 3.38, i1: 4.63 } },
  6: { 0.1: { i0: 1.99, i1: 2.94 }, 0.05: { i0: 2.27, i1: 3.28 }, 0.01: { i0: 2.88, i1: 3.99 } },
  7: { 0.1: { i0: 1.92, i1: 2.89 }, 0.05: { i0: 2.17, i1: 3.21 }, 0.01: { i0: 2.73, i1: 3.9 } },
  8: { 0.1: { i0: 1.85, i1: 2.85 }, 0.05: { i0: 2.11, i1: 3.15 }, 0.01: { i0: 2.62, i1: 3.77 } },
  9: { 0.1: { i0: 1.8, i1: 2.8 }, 0.05: { i0: 2.04, i1: 3.08 }, 0.01: { i0: 2.5, i1: 3.68 } },
  10: { 0.1: { i0: 1.76, i1: 2.77 }, 0.05: { i0: 1.98, i1: 3.04 }, 0.01: { i0: 2.41, i1: 3.61 } },
};

export function getPssBoundsCriticalValues(
  boundsCase: BoundsCase,
  kExogenous: number,
  alpha: SignificanceLevel,
): BoundsCriticalPair {
  const table = boundsCase === 2 ? PSS_CASE_2 : PSS_CASE_3;
  const row = table[kExogenous];
  if (!row) {
    const maxSupported = boundsCase === 2 ? 5 : 10;
    throw new Error(
      `PSS (2001) Case ${boundsCase} critical values support k = 1..${maxSupported} exogenous variables (received k = ${kExogenous}).`,
    );
  }
  return row[alpha];
}

export function classifyBoundsFTest(
  fStatistic: number,
  df1: number,
  df2: number,
  boundsCase: BoundsCase,
  kExogenous: number,
  alpha: SignificanceLevel,
): BoundsTestResult {
  const { i0, i1 } = getPssBoundsCriticalValues(boundsCase, kExogenous, alpha);
  let classification: BoundsClassification;
  if (!Number.isFinite(fStatistic)) {
    classification = 'inconclusive';
  } else if (fStatistic > i1) {
    classification = 'cointegrated';
  } else if (fStatistic < i0) {
    classification = 'no_cointegration';
  } else {
    classification = 'inconclusive';
  }

  return {
    case: boundsCase,
    alpha,
    fStatistic,
    df1,
    df2,
    lowerBoundI0: i0,
    upperBoundI1: i1,
    classification,
  };
}
