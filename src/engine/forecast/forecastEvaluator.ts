import type { ForecastMetrics } from '../types';

export function computeErrorMetrics(
  actual: readonly number[],
  predicted: readonly number[],
  mode: 'static' | 'dynamic',
  dates?: string[],
): ForecastMetrics {
  const h = actual.length;
  if (h === 0 || h !== predicted.length) {
    throw new Error('Forecast actual and predicted arrays must have identical non-zero length.');
  }

  let sqSum = 0;
  let absSum = 0;
  let apeSum = 0;
  let mapeValid = true;

  for (let i = 0; i < h; i++) {
    const err = actual[i] - predicted[i];
    sqSum += err * err;
    absSum += Math.abs(err);
    if (Math.abs(actual[i]) < 1e-12) {
      mapeValid = false;
    } else {
      apeSum += Math.abs(err / actual[i]);
    }
  }

  return {
    horizon: h,
    mode,
    rmse: Math.sqrt(sqSum / h),
    mae: absSum / h,
    mape: mapeValid ? (apeSum / h) * 100 : null,
    actual: [...actual],
    predicted: [...predicted],
    dates,
  };
}

/**
 * Evaluates 1-step-ahead static out-of-sample forecasts for any linear specification
 * whose design columns are evaluated on `testIndices`.
 */
export function evaluateStaticForecast(
  coefficients: readonly number[],
  testColumns: readonly Float64Array[],
  yTest: Float64Array,
  testDates?: string[],
): ForecastMetrics {
  const h = yTest.length;
  const actual: number[] = new Array(h);
  const predicted: number[] = new Array(h);

  for (let t = 0; t < h; t++) {
    let yHat = coefficients[0]; // Intercept
    for (let j = 0; j < testColumns.length; j++) {
      yHat += coefficients[j + 1] * testColumns[j][t];
    }
    actual[t] = yTest[t];
    predicted[t] = yHat;
  }

  return computeErrorMetrics(actual, predicted, 'static', testDates);
}

/**
 * Evaluates dynamic multi-step forecasts for an ARDL(p, q_1, ..., q_k) model over the
 * holdout window using previously predicted y_hat for y lags inside the holdout period
 * and actual observed exogenous variables X.
 */
export function evaluateArdlDynamicForecast(
  intercept: number,
  yLagCoefs: readonly number[], // length p: phi_1 .. phi_p
  xTerms: readonly { coef: number; testCol: Float64Array }[],
  yTrainTail: readonly number[], // last p training values [y_{T-p}, ..., y_{T-1}]
  yTest: Float64Array,
  testDates?: string[],
): ForecastMetrics {
  const h = yTest.length;
  const p = yLagCoefs.length;
  const history = [...yTrainTail];
  const actual: number[] = new Array(h);
  const predicted: number[] = new Array(h);

  for (let t = 0; t < h; t++) {
    let yHat = intercept;
    for (let i = 1; i <= p; i++) {
      const histVal = history[history.length - i];
      yHat += yLagCoefs[i - 1] * histVal;
    }
    for (let j = 0; j < xTerms.length; j++) {
      yHat += xTerms[j].coef * xTerms[j].testCol[t];
    }
    history.push(yHat);
    actual[t] = yTest[t];
    predicted[t] = yHat;
  }

  return computeErrorMetrics(actual, predicted, 'dynamic', testDates);
}
