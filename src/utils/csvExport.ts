import type { RankedEvaluationResult, RankedModel } from '../engine/scoring/scoringEngine';
import type { EstimationRunResult } from '../engine/types';

function escapeCsvCell(value: string | number | boolean | null | undefined): string {
  if (value === null || value === undefined) return '';
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) return '';
    return String(value);
  }
  const str = String(value);
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

function toCsvRow(cells: Array<string | number | boolean | null | undefined>): string {
  return cells.map(escapeCsvCell).join(',');
}

/**
 * Exports a clean ranked summary CSV containing the eligible models satisfying the
 * user's active hard filters (ordered by Rank). Bounds/UECM/multiplier columns are
 * emitted strictly for ARDL Long-Run runs and omitted for OLS.
 */
export function buildRankedSummaryCsv(
  run: EstimationRunResult,
  ranked: RankedEvaluationResult,
): string {
  const isArdl = run.family === 'ardl';
  const isArdlLongRun = isArdl && run.objective === 'long_run';
  const hasForecast = run.nTest > 0;

  const headers: string[] = [
    'Rank',
    'Model_ID',
    'Family',
    'Search_Method',
    'Formula',
    ...(isArdl ? ['Lag_Orders'] : []),
    'N_Train',
    'N_Test',
    'Composite_Score',
    'SubScore_IC_Pct',
    'SubScore_Sig_Pct',
    'SubScore_Diag_Pct',
    ...(hasForecast ? ['SubScore_Forecast_Pct'] : []),
    'R2',
    'Adj_R2',
    'AIC_R',
    'BIC_R',
    'LogLik',
    ...(hasForecast ? ['Holdout_RMSE', 'Holdout_MAE', 'Holdout_MAPE'] : []),
    'BG_pValue',
    'BP_pValue',
    'JB_pValue',
    'RESET_pValue',
    'DW_Stat',
    'Max_VIF',
    'Diagnostics_Passed',
    ...(isArdl
      ? ['ECM_SpeedOfAdj', 'ECM_pValue']
      : []),
    ...(isArdlLongRun
      ? [
          'Bounds_F',
          'Bounds_I0',
          'Bounds_I1',
          'Bounds_Classification',
          'Equilibrium_Valid',
          'LongRun_Multipliers',
        ]
      : []),
  ];

  const lines: string[] = [toCsvRow(headers)];

  for (const item of ranked.mainRanked) {
    const m = item.model;
    const d = m.diagnostics;
    const row: Array<string | number | boolean | null | undefined> = [
      item.rank,
      m.id,
      m.family.toUpperCase(),
      m.searchMethod,
      m.formula,
      ...(isArdl ? [m.lagOrders ? `(${m.lagOrders.join(',')})` : ''] : []),
      m.nTrain,
      m.nTest,
      item.compositeScore !== null ? Number(item.compositeScore.toFixed(4)) : '',
      Number((item.subScores.ic * 100).toFixed(2)),
      Number((item.subScores.significance * 100).toFixed(2)),
      Number((item.subScores.diagnostics * 100).toFixed(2)),
      ...(hasForecast
        ? [
            item.subScores.forecast !== null
              ? Number((item.subScores.forecast * 100).toFixed(2))
              : '',
          ]
        : []),
      m.fitStats.r2,
      m.fitStats.adjR2,
      m.fitStats.aic,
      m.fitStats.bic,
      m.fitStats.logLik,
      ...(hasForecast
        ? [
            m.forecast?.rmse ?? '',
            m.forecast?.mae ?? '',
            m.forecast?.mape ?? '',
          ]
        : []),
      d.breuschGodfrey.pValue,
      d.breuschPagan.pValue,
      d.jarqueBera.pValue,
      d.reset.pValue,
      d.durbinWatson.statistic,
      d.maxVif,
      item.diagnosticsPassed,
      ...(isArdl
        ? [
            m.uecm?.speedOfAdjustment.estimate ?? '',
            m.uecm?.speedOfAdjustment.pValue ?? '',
          ]
        : []),
      ...(isArdlLongRun
        ? [
            m.boundsTest?.fStatistic ?? '',
            m.boundsTest?.lowerBoundI0 ?? '',
            m.boundsTest?.upperBoundI1 ?? '',
            m.boundsTest?.classification ?? '',
            m.equilibriumValid ?? false,
            m.longRunMultipliers
              ? m.longRunMultipliers
                  .map(
                    (lr) =>
                      `${lr.variable}=${lr.estimate.toFixed(4)} (p=${lr.pValue.toFixed(4)})`,
                  )
                  .join('; ')
              : '',
          ]
        : []),
    ];
    lines.push(toCsvRow(row));
  }

  return lines.join('\r\n');
}

/**
 * Exports full detailed results for a single inspected model:
 * metadata, fit statistics, coefficients, diagnostics, ARDL-specific UECM/Bounds/LR
 * multipliers (when applicable), and observed vs. fitted/forecast series.
 */
export function buildModelDetailCsv(
  item: RankedModel,
  run: EstimationRunResult,
): string {
  const m = item.model;
  const lines: string[] = [];

  lines.push(toCsvRow(['SECTION', 'MODEL_SUMMARY']));
  lines.push(toCsvRow(['Model_ID', m.id]));
  lines.push(toCsvRow(['Rank', item.rank ?? 'Unranked / Excluded']));
  lines.push(toCsvRow(['Family', m.family.toUpperCase()]));
  lines.push(toCsvRow(['Search_Method', m.searchMethod]));
  lines.push(toCsvRow(['Formula', m.formula]));
  if (m.lagOrders) {
    lines.push(toCsvRow(['Lag_Orders', `(${m.lagOrders.join(', ')})`]));
  }
  lines.push(toCsvRow(['Passed_Hard_Filters', item.passedHardFilters]));
  if (item.failureReasons.length > 0) {
    lines.push(toCsvRow(['Failure_Reasons', item.failureReasons.join(' | ')]));
  }
  lines.push(
    toCsvRow([
      'Composite_Score',
      item.compositeScore !== null ? item.compositeScore.toFixed(4) : '',
    ]),
  );
  lines.push(toCsvRow(['N_Train', m.nTrain]));
  lines.push(toCsvRow(['N_Test', m.nTest]));
  lines.push(toCsvRow(['R2', m.fitStats.r2]));
  lines.push(toCsvRow(['Adj_R2', m.fitStats.adjR2]));
  lines.push(toCsvRow(['AIC_R', m.fitStats.aic]));
  lines.push(toCsvRow(['BIC_R', m.fitStats.bic]));
  lines.push(toCsvRow(['LogLik', m.fitStats.logLik]));
  lines.push(toCsvRow(['Sigma', m.fitStats.sigma]));
  lines.push('');

  lines.push(toCsvRow(['SECTION', 'COEFFICIENTS']));
  lines.push(toCsvRow(['Term', 'Estimate', 'Std_Error', 't_Stat', 'p_Value']));
  for (const c of m.coefficients) {
    lines.push(toCsvRow([c.name, c.estimate, c.stdError, c.tStat, c.pValue]));
  }
  lines.push('');

  lines.push(toCsvRow(['SECTION', 'DIAGNOSTICS']));
  lines.push(toCsvRow(['Test', 'Statistic', 'df', 'p_Value']));
  const d = m.diagnostics;
  lines.push(
    toCsvRow([
      'Global F-test',
      d.fTest.statistic,
      `${d.fTest.df1}, ${d.fTest.df2}`,
      d.fTest.pValue,
    ]),
  );
  lines.push(
    toCsvRow([
      `Breusch-Godfrey (order=${d.breuschGodfrey.order})`,
      d.breuschGodfrey.statistic,
      d.breuschGodfrey.order,
      d.breuschGodfrey.pValue,
    ]),
  );
  lines.push(
    toCsvRow([
      'Durbin-Watson (normal approx)',
      d.durbinWatson.statistic,
      '',
      d.durbinWatson.pValue,
    ]),
  );
  lines.push(
    toCsvRow([
      'Breusch-Pagan (Koenker)',
      d.breuschPagan.statistic,
      d.breuschPagan.df,
      d.breuschPagan.pValue,
    ]),
  );
  lines.push(
    toCsvRow(['Jarque-Bera', d.jarqueBera.statistic, 2, d.jarqueBera.pValue]),
  );
  lines.push(
    toCsvRow([
      'Ramsey RESET',
      d.reset.statistic,
      `${d.reset.df1}, ${d.reset.df2}`,
      d.reset.pValue,
    ]),
  );
  lines.push(toCsvRow(['Max VIF', d.maxVif ?? '', '', '']));
  lines.push('');

  if (m.family === 'ardl') {
    if (m.uecm) {
      lines.push(toCsvRow(['SECTION', 'ARDL_UECM']));
      lines.push(toCsvRow(['UECM_Formula', m.uecm.formula]));
      lines.push(
        toCsvRow([
          'Speed_of_Adjustment',
          m.uecm.speedOfAdjustment.estimate,
          m.uecm.speedOfAdjustment.stdError,
          m.uecm.speedOfAdjustment.tStat,
          m.uecm.speedOfAdjustment.pValue,
        ]),
      );
      lines.push('');
    }
    if (m.objective === 'long_run' && m.boundsTest) {
      lines.push(toCsvRow(['SECTION', 'PSS_BOUNDS_TEST']));
      lines.push(
        toCsvRow([
          'Case',
          'Alpha',
          'F_Statistic',
          'I0_Bound',
          'I1_Bound',
          'Classification',
          'Equilibrium_Valid',
          'Potential_I2_Warning',
        ]),
      );
      lines.push(
        toCsvRow([
          m.boundsTest.case,
          m.boundsTest.alpha,
          m.boundsTest.fStatistic,
          m.boundsTest.lowerBoundI0,
          m.boundsTest.upperBoundI1,
          m.boundsTest.classification,
          m.equilibriumValid ?? false,
          run.hasPotentialI2Warning ?? false,
        ]),
      );
      lines.push('');
    }
    if (m.longRunMultipliers && m.longRunMultipliers.length > 0) {
      lines.push(toCsvRow(['SECTION', 'LONG_RUN_MULTIPLIERS']));
      lines.push(
        toCsvRow(['Variable', 'Estimate', 'Std_Error', 't_Stat', 'p_Value']),
      );
      for (const lr of m.longRunMultipliers) {
        lines.push(
          toCsvRow([lr.variable, lr.estimate, lr.stdError, lr.tStat, lr.pValue]),
        );
      }
      lines.push('');
    }
  }

  if (m.forecast) {
    lines.push(toCsvRow(['SECTION', 'HOLDOUT_FORECAST_METRICS']));
    lines.push(toCsvRow(['Mode', m.forecast.mode]));
    lines.push(toCsvRow(['Horizon', m.forecast.horizon]));
    lines.push(toCsvRow(['RMSE', m.forecast.rmse]));
    lines.push(toCsvRow(['MAE', m.forecast.mae]));
    lines.push(toCsvRow(['MAPE_Pct', m.forecast.mape ?? '']));
    lines.push('');
  }

  lines.push(toCsvRow(['SECTION', 'SERIES_OBSERVED_FITTED_RESIDUALS']));
  lines.push(toCsvRow(['Date_Or_Index', 'Split', 'Observed', 'Fitted_Or_Forecast', 'Residual']));
  for (let i = 0; i < m.observed.length; i++) {
    const label = m.trainDates?.[i] ?? `train_${i + 1}`;
    lines.push(toCsvRow([label, 'train', m.observed[i], m.fitted[i], m.residuals[i]]));
  }
  if (m.forecast) {
    for (let i = 0; i < m.forecast.actual.length; i++) {
      const label = m.forecast.dates?.[i] ?? `holdout_${i + 1}`;
      const obs = m.forecast.actual[i];
      const pred = m.forecast.predicted[i];
      lines.push(toCsvRow([label, 'holdout', obs, pred, obs - pred]));
    }
  }

  return lines.join('\r\n');
}

export function triggerCsvDownload(filename: string, csvContent: string): void {
  const blob = new Blob(['\uFEFF' + csvContent], {
    type: 'text/csv;charset=utf-8;',
  });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}
