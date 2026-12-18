/**
 * Column-pivoted Householder QR decomposition for numerically stable OLS estimation.
 * Mirrors R's LINPACK dqrdc2 tolerance logic (tol = 1e-7) so collinear econometric
 * lag series are handled accurately without forming X'X.
 */

export interface QrSolveResult {
  n: number;
  p: number;
  rank: number;
  isRankDeficient: boolean;
  /** Estimated coefficients in original column order (NaN for aliased columns). */
  coefficients: Float64Array;
  fitted: Float64Array;
  residuals: Float64Array;
  rss: number;
  dfResidual: number;
  sigma2: number;
  /** (X'X)^(-1) in original column order (null when rank < p or dfResidual <= 0). */
  xtxInv: Float64Array | null;
}

const DEFAULT_TOL = 1e-7;

/**
 * Solves min ||y - X * beta||_2 via column-pivoted Householder QR.
 * @param columns Column-major design matrix (each column has length n).
 * @param y Response vector of length n.
 * @param tol Relative rank tolerance matching R's lm.fit default (1e-7).
 */
export function solveQrOls(
  columns: readonly Float64Array[],
  y: Float64Array,
  tol = DEFAULT_TOL,
): QrSolveResult {
  const p = columns.length;
  const n = y.length;

  if (p === 0) {
    throw new Error('Design matrix must have at least one column.');
  }
  for (let j = 0; j < p; j++) {
    if (columns[j].length !== n) {
      throw new Error(`Column ${j} length (${columns[j].length}) does not match y length (${n}).`);
    }
  }
  if (n < p) {
    return {
      n,
      p,
      rank: Math.min(n, p),
      isRankDeficient: true,
      coefficients: new Float64Array(p).fill(NaN),
      fitted: new Float64Array(n).fill(NaN),
      residuals: new Float64Array(n).fill(NaN),
      rss: NaN,
      dfResidual: n - p,
      sigma2: NaN,
      xtxInv: null,
    };
  }

  // Copy columns and y into working Float64Arrays for in-place Householder transforms.
  const workCols: Float64Array[] = new Array(p);
  const origNorms = new Float64Array(p);
  const pivot = new Int32Array(p);

  for (let j = 0; j < p; j++) {
    const colCopy = new Float64Array(columns[j]);
    workCols[j] = colCopy;
    pivot[j] = j;
    let sumSq = 0;
    for (let i = 0; i < n; i++) {
      const val = colCopy[i];
      sumSq += val * val;
    }
    origNorms[j] = Math.sqrt(sumSq);
  }

  const qty = new Float64Array(y);
  let rank = 0;

  for (let k = 0; k < p; k++) {
    // Select column in [k..p-1] with largest remaining norm to improve conditioning.
    let bestCol = k;
    let bestNormSq = -1;
    for (let j = k; j < p; j++) {
      const col = workCols[j];
      let normSq = 0;
      for (let i = k; i < n; i++) {
        const val = col[i];
        normSq += val * val;
      }
      if (normSq > bestNormSq) {
        bestNormSq = normSq;
        bestCol = j;
      }
    }

    const bestNorm = Math.sqrt(bestNormSq);
    const origNorm = origNorms[pivot[bestCol]];
    if (origNorm === 0 || bestNorm <= tol * origNorm || bestNorm <= 1e-12) {
      break;
    }

    if (bestCol !== k) {
      const tmpCol = workCols[k];
      workCols[k] = workCols[bestCol];
      workCols[bestCol] = tmpCol;

      const tmpPivot = pivot[k];
      pivot[k] = pivot[bestCol];
      pivot[bestCol] = tmpPivot;
    }

    const pivotCol = workCols[k];
    const x0 = pivotCol[k];
    const s = x0 >= 0 ? bestNorm : -bestNorm;
    // Householder vector v stored in pivotCol[k..n-1] after transforming R[k,k] = -s.
    const v0 = x0 + s;
    pivotCol[k] = v0;

    let vNormSq = v0 * v0;
    for (let i = k + 1; i < n; i++) {
      const vi = pivotCol[i];
      vNormSq += vi * vi;
    }

    if (vNormSq > 0) {
      const scale = 2 / vNormSq;
      // Apply H = I - scale * v * v' to trailing columns k+1 .. p-1.
      for (let j = k + 1; j < p; j++) {
        const target = workCols[j];
        let dot = 0;
        for (let i = k; i < n; i++) {
          dot += pivotCol[i] * target[i];
        }
        const factor = scale * dot;
        for (let i = k; i < n; i++) {
          target[i] -= factor * pivotCol[i];
        }
      }

      // Apply H to qty.
      let dotY = 0;
      for (let i = k; i < n; i++) {
        dotY += pivotCol[i] * qty[i];
      }
      const factorY = scale * dotY;
      for (let i = k; i < n; i++) {
        qty[i] -= factorY * pivotCol[i];
      }
    }

    // Store R[k, k] = -s on the diagonal after reflections finish.
    pivotCol[k] = -s;
    rank = k + 1;
  }

  const isRankDeficient = rank < p;
  const coefficients = new Float64Array(p).fill(NaN);

  if (isRankDeficient) {
    return {
      n,
      p,
      rank,
      isRankDeficient: true,
      coefficients,
      fitted: new Float64Array(n).fill(NaN),
      residuals: new Float64Array(n).fill(NaN),
      rss: NaN,
      dfResidual: n - rank,
      sigma2: NaN,
      xtxInv: null,
    };
  }

  // Back-substitution on upper-triangular R * beta_pivoted = qty[0..p-1].
  const betaPivoted = new Float64Array(p);
  for (let i = p - 1; i >= 0; i--) {
    let sum = qty[i];
    for (let j = i + 1; j < p; j++) {
      sum -= workCols[j][i] * betaPivoted[j];
    }
    betaPivoted[i] = sum / workCols[i][i];
  }

  for (let j = 0; j < p; j++) {
    coefficients[pivot[j]] = betaPivoted[j];
  }

  // Compute fitted values and residuals using original columns for exactness.
  const fitted = new Float64Array(n);
  for (let j = 0; j < p; j++) {
    const beta = coefficients[j];
    const col = columns[j];
    for (let i = 0; i < n; i++) {
      fitted[i] += beta * col[i];
    }
  }

  const residuals = new Float64Array(n);
  let rss = 0;
  for (let i = 0; i < n; i++) {
    const e = y[i] - fitted[i];
    residuals[i] = e;
    rss += e * e;
  }

  const dfResidual = n - p;
  const sigma2 = dfResidual > 0 ? rss / dfResidual : NaN;

  // Compute (X'X)^(-1) = P * R^(-1) * (R^(-1))' * P' when dfResidual > 0.
  let xtxInv: Float64Array | null = null;
  if (dfResidual > 0) {
    // Rinv stored row-major (p x p), upper triangular.
    const rInv = new Float64Array(p * p);
    for (let colIdx = p - 1; colIdx >= 0; colIdx--) {
      rInv[colIdx * p + colIdx] = 1 / workCols[colIdx][colIdx];
      for (let rowIdx = colIdx - 1; rowIdx >= 0; rowIdx--) {
        let sum = 0;
        for (let m = rowIdx + 1; m <= colIdx; m++) {
          sum += workCols[m][rowIdx] * rInv[m * p + colIdx];
        }
        rInv[rowIdx * p + colIdx] = -sum / workCols[rowIdx][rowIdx];
      }
    }

    xtxInv = new Float64Array(p * p);
    for (let i = 0; i < p; i++) {
      const origI = pivot[i];
      for (let j = i; j < p; j++) {
        const origJ = pivot[j];
        let dot = 0;
        for (let m = j; m < p; m++) {
          dot += rInv[i * p + m] * rInv[j * p + m];
        }
        xtxInv[origI * p + origJ] = dot;
        xtxInv[origJ * p + origI] = dot;
      }
    }
  }

  return {
    n,
    p,
    rank,
    isRankDeficient: false,
    coefficients,
    fitted,
    residuals,
    rss,
    dfResidual,
    sigma2,
    xtxInv,
  };
}
