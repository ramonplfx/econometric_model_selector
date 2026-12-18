import { AlertTriangle, CheckCircle2, Download, Info, XCircle } from 'lucide-react';
import { useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { computeResidualAcf } from '../engine/diagnostics/acf';
import type {
  HardFilterConfig,
  NormalizedWeights,
  RankedModel,
} from '../engine/scoring/scoringEngine';
import type { EstimationRunResult } from '../engine/types';
import { buildModelDetailCsv, triggerCsvDownload } from '../utils/csvExport';

interface ModelInspectorProps {
  item: RankedModel;
  runResult: EstimationRunResult;
  normalizedWeights: NormalizedWeights;
  filters: HardFilterConfig;
}

type InspectorTab = 'coefficients' | 'diagnostics' | 'ardl_long_run' | 'plots';

function sigStars(p: number): string {
  if (!Number.isFinite(p)) return '';
  if (p < 0.01) return '***';
  if (p < 0.05) return '**';
  if (p < 0.1) return '*';
  return '';
}

function fmtNum(v: number, digits = 4): string {
  return Number.isFinite(v) ? v.toFixed(digits) : 'NA';
}

function fmtP(p: number): string {
  if (!Number.isFinite(p)) return 'NA';
  return p < 0.0001 ? p.toExponential(2) : p.toFixed(4);
}

export function ModelInspector({
  item,
  runResult,
  normalizedWeights,
  filters,
}: ModelInspectorProps) {
  const [tab, setTab] = useState<InspectorTab>('coefficients');
  const m = item.model;
  const isArdl = m.family === 'ardl';
  const isArdlLongRun = isArdl && m.objective === 'long_run';

  // Ensure invalid tab isn't stuck when switching from ARDL to OLS.
  const effectiveTab: InspectorTab = !isArdl && tab === 'ardl_long_run' ? 'coefficients' : tab;

  const seriesData = useMemo(() => {
    const rows = m.observed.map((obs, idx) => ({
      label: m.trainDates?.[idx] ?? `t=${idx + 1}`,
      observed: obs,
      fitted: m.fitted[idx],
      forecast: null as number | null,
      residual: m.residuals[idx],
    }));

    if (m.forecast) {
      for (let i = 0; i < m.forecast.actual.length; i++) {
        const pred = m.forecast.predicted[i];
        const obs = m.forecast.actual[i];
        rows.push({
          label: m.forecast.dates?.[i] ?? `h=${i + 1}`,
          observed: obs,
          fitted: NaN,
          forecast: pred,
          residual: obs - pred,
        });
      }
    }
    return rows;
  }, [m]);

  const splitLabel =
    m.forecast && m.trainDates && m.trainDates.length > 0
      ? m.trainDates[m.trainDates.length - 1]
      : m.forecast
        ? `t=${m.observed.length}`
        : null;

  const acfData = useMemo(() => computeResidualAcf(m.residuals, 12), [m.residuals]);

  const handleExportDetail = () => {
    const csv = buildModelDetailCsv(item, runResult);
    triggerCsvDownload(`model_${m.id}_${m.family}_details.csv`, csv);
  };

  const diagRows = [
    {
      name: 'Global F-test (overall fit)',
      stat: m.diagnostics.fTest.statistic,
      df: `${m.diagnostics.fTest.df1}, ${m.diagnostics.fTest.df2}`,
      p: m.diagnostics.fTest.pValue,
      pass: m.diagnostics.fTest.pValue < filters.diagAlpha,
      note: 'H₀: all slope coefficients = 0',
      gated: false,
    },
    {
      name: `Breusch–Godfrey (order ${m.diagnostics.breuschGodfrey.order})`,
      stat: m.diagnostics.breuschGodfrey.statistic,
      df: `${m.diagnostics.breuschGodfrey.order}`,
      p: m.diagnostics.breuschGodfrey.pValue,
      pass: m.diagnostics.breuschGodfrey.pValue > filters.diagAlpha,
      note: 'H₀: no serial correlation',
      gated: filters.requireNoAutocorrelation,
    },
    {
      name: 'Breusch–Pagan (Koenker)',
      stat: m.diagnostics.breuschPagan.statistic,
      df: `${m.diagnostics.breuschPagan.df}`,
      p: m.diagnostics.breuschPagan.pValue,
      pass: m.diagnostics.breuschPagan.pValue > filters.diagAlpha,
      note: 'H₀: homoskedastic residuals',
      gated: filters.requireHomoskedasticity,
    },
    {
      name: 'Jarque–Bera normality',
      stat: m.diagnostics.jarqueBera.statistic,
      df: '2',
      p: m.diagnostics.jarqueBera.pValue,
      pass: m.diagnostics.jarqueBera.pValue > filters.diagAlpha,
      note: `Skew=${fmtNum(m.diagnostics.jarqueBera.skewness, 2)}, ExKurt=${fmtNum(m.diagnostics.jarqueBera.excessKurtosis, 2)}`,
      gated: filters.requireNormality,
    },
    {
      name: 'Ramsey RESET (powers 2, 3)',
      stat: m.diagnostics.reset.statistic,
      df: `${m.diagnostics.reset.df1}, ${m.diagnostics.reset.df2}`,
      p: m.diagnostics.reset.pValue,
      pass: m.diagnostics.reset.pValue > filters.diagAlpha,
      note: 'H₀: linear functional form adequate',
      gated: filters.requireFunctionalForm,
    },
    {
      name: 'Durbin–Watson',
      stat: m.diagnostics.durbinWatson.statistic,
      df: '—',
      p: m.diagnostics.durbinWatson.pValue,
      pass: null as boolean | null,
      note: m.diagnostics.durbinWatson.laggedDependentWarning
        ? 'Advisory only: lagged Y present (prefer Breusch–Godfrey)'
        : 'Normal approx (H₁: positive AR(1))',
      gated: false,
    },
  ];

  return (
    <div className="rounded-xl border border-indigo-200 bg-slate-50/70 p-5">
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <span className="rounded bg-indigo-600 px-2 py-0.5 text-xs font-bold text-white">
              {item.rank !== null ? `Rank #${item.rank}` : `Model #${m.id}`}
            </span>
            <span className="rounded bg-slate-200 px-2 py-0.5 text-[11px] font-semibold text-slate-700">
              {m.family.toUpperCase()}
              {m.lagOrders ? ` (${m.lagOrders.join(', ')})` : ''}
            </span>
            {item.passedHardFilters ? (
              <span className="inline-flex items-center gap-1 rounded bg-emerald-100 px-2 py-0.5 text-[11px] font-semibold text-emerald-800">
                <CheckCircle2 className="h-3.5 w-3.5" /> Passed All Restrictions
              </span>
            ) : (
              <span className="inline-flex items-center gap-1 rounded bg-rose-100 px-2 py-0.5 text-[11px] font-semibold text-rose-800">
                <XCircle className="h-3.5 w-3.5" /> Excluded by Hard Filters
              </span>
            )}
          </div>
          <h3 className="mt-2 font-mono text-sm font-semibold text-slate-900">
            {m.formula}
          </h3>
        </div>

        <button
          type="button"
          onClick={handleExportDetail}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 shadow-sm transition hover:bg-slate-100"
        >
          <Download className="h-3.5 w-3.5" />
          Export Model #{m.id} CSV
        </button>
      </div>

      {/* Transparency Strip: Eligibility & Exact Score Breakdown */}
      <div className="mt-4 grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="rounded-lg border border-slate-200 bg-white p-3.5 text-xs">
          <p className="font-semibold text-slate-800">
            Eligibility &amp; Specification Audit
          </p>
          {item.passedHardFilters ? (
            <p className="mt-1.5 text-emerald-700">
              Passed all active diagnostic restrictions
              {isArdlLongRun && m.boundsTest
                ? ` and PSS Bounds cointegration test (${m.boundsTest.classification} at α=${(m.boundsTest.alpha * 100).toFixed(0)}%)`
                : ''}
              .
            </p>
          ) : (
            <ul className="mt-1.5 list-disc space-y-0.5 pl-4 text-rose-700">
              {item.failureReasons.map((reason, idx) => (
                <li key={idx}>{reason}</li>
              ))}
            </ul>
          )}
          {isArdlLongRun && (
            <p className="mt-2 text-[11px] text-slate-500">
              Note: Residual diagnostics ({item.diagnosticsPassed ? 'Passed' : 'Failed'}) and Bounds cointegration ({m.boundsTest?.classification ?? 'N/A'}) are evaluated independently.
            </p>
          )}
        </div>

        <div className="rounded-lg border border-slate-200 bg-white p-3.5 text-xs">
          <div className="flex items-center justify-between">
            <p className="font-semibold text-slate-800">Score Calculation Transparency</p>
            <span className="font-mono font-bold text-indigo-700">
              {item.compositeScore !== null
                ? `Total: ${item.compositeScore.toFixed(2)} / 100`
                : 'Unranked (Disqualified)'}
            </span>
          </div>
          {item.compositeScore !== null ? (
            <div className="mt-2 grid grid-cols-2 gap-2 text-[11px] sm:grid-cols-4">
              <div className="rounded bg-slate-50 p-2">
                <div className="text-slate-500">IC ({(normalizedWeights.ic * 100).toFixed(0)}%)</div>
                <div className="font-mono font-semibold text-slate-800">
                  {(item.subScores.ic * 100).toFixed(1)}% → +
                  {(normalizedWeights.ic * item.subScores.ic * 100).toFixed(1)}
                </div>
              </div>
              <div className="rounded bg-slate-50 p-2">
                <div className="text-slate-500">Sig ({(normalizedWeights.significance * 100).toFixed(0)}%)</div>
                <div className="font-mono font-semibold text-slate-800">
                  {(item.subScores.significance * 100).toFixed(1)}% → +
                  {(normalizedWeights.significance * item.subScores.significance * 100).toFixed(1)}
                </div>
              </div>
              <div className="rounded bg-slate-50 p-2">
                <div className="text-slate-500">Diag ({(normalizedWeights.diagnostics * 100).toFixed(0)}%)</div>
                <div className="font-mono font-semibold text-slate-800">
                  {(item.subScores.diagnostics * 100).toFixed(1)}% → +
                  {(normalizedWeights.diagnostics * item.subScores.diagnostics * 100).toFixed(1)}
                </div>
              </div>
              <div className="rounded bg-slate-50 p-2">
                <div className="text-slate-500">Fcst ({(normalizedWeights.forecast * 100).toFixed(0)}%)</div>
                <div className="font-mono font-semibold text-slate-800">
                  {item.subScores.forecast !== null
                    ? `${(item.subScores.forecast * 100).toFixed(1)}% → +${(normalizedWeights.forecast * item.subScores.forecast * 100).toFixed(1)}`
                    : 'N/A'}
                </div>
              </div>
            </div>
          ) : (
            <p className="mt-1.5 text-slate-500">
              Excluded models are not assigned a composite score so they cannot skew min-max normalization of eligible specifications.
            </p>
          )}
        </div>
      </div>

      {/* Inspector Sub-Tabs */}
      <div className="mt-4 flex flex-wrap gap-2 border-b border-slate-200 pb-2 text-xs">
        <button
          type="button"
          onClick={() => setTab('coefficients')}
          className={`rounded-md px-3 py-1.5 font-semibold ${
            effectiveTab === 'coefficients'
              ? 'bg-white text-indigo-700 shadow-sm ring-1 ring-slate-200'
              : 'text-slate-600 hover:text-slate-900'
          }`}
        >
          Coefficients &amp; Fit
        </button>
        <button
          type="button"
          onClick={() => setTab('diagnostics')}
          className={`rounded-md px-3 py-1.5 font-semibold ${
            effectiveTab === 'diagnostics'
              ? 'bg-white text-indigo-700 shadow-sm ring-1 ring-slate-200'
              : 'text-slate-600 hover:text-slate-900'
          }`}
        >
          Diagnostic Tests
        </button>
        {isArdl && (
          <button
            type="button"
            onClick={() => setTab('ardl_long_run')}
            className={`rounded-md px-3 py-1.5 font-semibold ${
              effectiveTab === 'ardl_long_run'
                ? 'bg-white text-indigo-700 shadow-sm ring-1 ring-slate-200'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            {isArdlLongRun ? 'ARDL Bounds, ECM & Long-Run' : 'ARDL ECM & Multipliers'}
          </button>
        )}
        <button
          type="button"
          onClick={() => setTab('plots')}
          className={`rounded-md px-3 py-1.5 font-semibold ${
            effectiveTab === 'plots'
              ? 'bg-white text-indigo-700 shadow-sm ring-1 ring-slate-200'
              : 'text-slate-600 hover:text-slate-900'
          }`}
        >
          Visualizations &amp; Forecast Plots
        </button>
      </div>

      {/* Tab Content */}
      <div className="mt-4">
        {effectiveTab === 'coefficients' && (
          <div className="space-y-4">
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-7">
              {[
                ['R²', fmtNum(m.fitStats.r2, 4)],
                ['Adj R²', fmtNum(m.fitStats.adjR2, 4)],
                ['AIC (R)', fmtNum(m.fitStats.aic, 2)],
                ['BIC (R)', fmtNum(m.fitStats.bic, 2)],
                ['LogLik', fmtNum(m.fitStats.logLik, 2)],
                ['Sigma', fmtNum(m.fitStats.sigma, 4)],
                [
                  'Max VIF',
                  m.diagnostics.maxVif !== null ? fmtNum(m.diagnostics.maxVif, 2) : '—',
                ],
              ].map(([label, val]) => (
                <div
                  key={label}
                  className="rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs"
                >
                  <div className="text-[11px] text-slate-500">{label}</div>
                  <div className="font-mono text-sm font-semibold text-slate-900">{val}</div>
                </div>
              ))}
            </div>

            <div className="overflow-x-auto rounded-lg border border-slate-200 bg-white">
              <table className="min-w-full divide-y divide-slate-200 text-xs">
                <thead className="bg-slate-50">
                  <tr>
                    <th className="px-3 py-2 text-left font-semibold text-slate-600">Term</th>
                    <th className="px-3 py-2 text-right font-semibold text-slate-600">Estimate</th>
                    <th className="px-3 py-2 text-right font-semibold text-slate-600">Std. Error</th>
                    <th className="px-3 py-2 text-right font-semibold text-slate-600">t-Stat</th>
                    <th className="px-3 py-2 text-right font-semibold text-slate-600">p-Value</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {m.coefficients.map((c) => (
                    <tr key={c.name}>
                      <td className="px-3 py-2 font-mono font-medium text-slate-800">{c.name}</td>
                      <td className="px-3 py-2 text-right font-mono">{fmtNum(c.estimate, 5)}</td>
                      <td className="px-3 py-2 text-right font-mono text-slate-600">
                        {fmtNum(c.stdError, 5)}
                      </td>
                      <td className="px-3 py-2 text-right font-mono">{fmtNum(c.tStat, 3)}</td>
                      <td className="px-3 py-2 text-right font-mono">
                        <span
                          className={
                            c.pValue < filters.sigAlpha
                              ? 'font-semibold text-emerald-700'
                              : 'text-slate-600'
                          }
                        >
                          {fmtP(c.pValue)} {sigStars(c.pValue)}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="text-[11px] text-slate-500">
              Significance codes: *** p &lt; 0.01, ** p &lt; 0.05, * p &lt; 0.10. AIC/BIC follow R&apos;s Gaussian stats::AIC/BIC convention (including n·ln(2π)+n and σ² df).
            </p>
          </div>
        )}

        {effectiveTab === 'diagnostics' && (
          <div className="space-y-3">
            <div className="overflow-x-auto rounded-lg border border-slate-200 bg-white">
              <table className="min-w-full divide-y divide-slate-200 text-xs">
                <thead className="bg-slate-50">
                  <tr>
                    <th className="px-3 py-2 text-left font-semibold text-slate-600">Diagnostic Test</th>
                    <th className="px-3 py-2 text-right font-semibold text-slate-600">Statistic</th>
                    <th className="px-3 py-2 text-right font-semibold text-slate-600">df</th>
                    <th className="px-3 py-2 text-right font-semibold text-slate-600">p-Value</th>
                    <th className="px-3 py-2 text-left font-semibold text-slate-600">Status</th>
                    <th className="px-3 py-2 text-left font-semibold text-slate-600">Notes</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {diagRows.map((row) => (
                    <tr key={row.name}>
                      <td className="px-3 py-2 font-medium text-slate-800">{row.name}</td>
                      <td className="px-3 py-2 text-right font-mono">{fmtNum(row.stat, 4)}</td>
                      <td className="px-3 py-2 text-right font-mono text-slate-600">{row.df}</td>
                      <td className="px-3 py-2 text-right font-mono">{fmtP(row.p)}</td>
                      <td className="px-3 py-2">
                        {row.pass === null ? (
                          <span className="rounded bg-slate-100 px-2 py-0.5 text-[11px] text-slate-600">
                            Advisory
                          </span>
                        ) : row.pass ? (
                          <span className="rounded bg-emerald-50 px-2 py-0.5 text-[11px] font-medium text-emerald-700">
                            Pass{row.gated ? ' (Gate)' : ''}
                          </span>
                        ) : (
                          <span className="rounded bg-rose-50 px-2 py-0.5 text-[11px] font-medium text-rose-700">
                            Fail{row.gated ? ' (Gate)' : ''}
                          </span>
                        )}
                      </td>
                      <td className="px-3 py-2 text-slate-600">{row.note}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="flex items-start gap-2 rounded-lg border border-slate-200 bg-white px-3 py-2 text-[11px] text-slate-600">
              <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-slate-400" />
              <span>
                Max VIF: {m.diagnostics.maxVif !== null ? fmtNum(m.diagnostics.maxVif, 3) : 'N/A (single regressor)'}.
                {m.diagnostics.vifs.length > 0 &&
                  ` Regressor VIFs: ${m.variables.map((v, i) => `${v}=${fmtNum(m.diagnostics.vifs[i], 2)}`).join(', ')}.`}
              </span>
            </div>
          </div>
        )}

        {effectiveTab === 'ardl_long_run' && isArdl && (
          <div className="space-y-4">
            {isArdlLongRun && m.boundsTest && (
              <>
                <div
                  className={`rounded-lg border p-4 text-xs ${
                    m.equilibriumValid && item.diagnosticsPassed
                      ? 'border-emerald-200 bg-emerald-50 text-emerald-950'
                      : 'border-amber-300 bg-amber-50 text-amber-950'
                  }`}
                >
                  <div className="flex items-start gap-2">
                    {m.equilibriumValid && item.diagnosticsPassed ? (
                      <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
                    ) : (
                      <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
                    )}
                    <div>
                      <p className="font-semibold">
                        {m.equilibriumValid && item.diagnosticsPassed
                          ? 'Equilibrium Interpretation Supported'
                          : 'Caution: Do Not Interpret Long-Run Multipliers as an Equilibrium Relationship'}
                      </p>
                      <p className="mt-1 text-[11px]">
                        {m.equilibriumValid && item.diagnosticsPassed
                          ? 'PSS Bounds cointegration holds, ECM speed of adjustment is negative and statistically significant, no I(2) warning was triggered, and residual diagnostics passed.'
                          : 'Equilibrium interpretation requires: (1) PSS Bounds F > I(1), (2) negative & significant ECM speed of adjustment, (3) no unresolved I(2) screening warning, and (4) passing residual diagnostics.'}
                      </p>
                    </div>
                  </div>
                </div>

                <div className="grid grid-cols-1 gap-3 sm:grid-cols-4">
                  <div className="rounded-lg border border-slate-200 bg-white p-3 text-xs">
                    <div className="text-slate-500">
                      PSS Bounds F (Case {m.boundsTest.case})
                    </div>
                    <div className="mt-0.5 font-mono text-base font-bold text-slate-900">
                      {fmtNum(m.boundsTest.fStatistic, 3)}
                    </div>
                  </div>
                  <div className="rounded-lg border border-slate-200 bg-white p-3 text-xs">
                    <div className="text-slate-500">
                      Lower Bound I(0) ({(m.boundsTest.alpha * 100).toFixed(0)}%)
                    </div>
                    <div className="mt-0.5 font-mono text-base font-semibold text-slate-800">
                      {fmtNum(m.boundsTest.lowerBoundI0, 2)}
                    </div>
                  </div>
                  <div className="rounded-lg border border-slate-200 bg-white p-3 text-xs">
                    <div className="text-slate-500">
                      Upper Bound I(1) ({(m.boundsTest.alpha * 100).toFixed(0)}%)
                    </div>
                    <div className="mt-0.5 font-mono text-base font-semibold text-slate-800">
                      {fmtNum(m.boundsTest.upperBoundI1, 2)}
                    </div>
                  </div>
                  <div className="rounded-lg border border-slate-200 bg-white p-3 text-xs">
                    <div className="text-slate-500">Cointegration Status</div>
                    <div className="mt-1 font-semibold uppercase text-indigo-700">
                      {m.boundsTest.classification.replace('_', ' ')}
                    </div>
                  </div>
                </div>
              </>
            )}

            {m.uecm && (
              <div className="rounded-lg border border-slate-200 bg-white p-4 text-xs">
                <p className="font-semibold text-slate-800">
                  Error-Correction Model (UECM) Speed of Adjustment
                </p>
                <p className="mt-1 font-mono text-[11px] text-slate-500">{m.uecm.formula}</p>
                <div className="mt-3 grid grid-cols-2 gap-3 sm:grid-cols-4">
                  <div>
                    <span className="text-slate-500">π_y (Estimate)</span>
                    <div className="font-mono font-semibold text-slate-900">
                      {fmtNum(m.uecm.speedOfAdjustment.estimate, 5)}
                    </div>
                  </div>
                  <div>
                    <span className="text-slate-500">Std. Error</span>
                    <div className="font-mono">{fmtNum(m.uecm.speedOfAdjustment.stdError, 5)}</div>
                  </div>
                  <div>
                    <span className="text-slate-500">t-Stat</span>
                    <div className="font-mono">{fmtNum(m.uecm.speedOfAdjustment.tStat, 3)}</div>
                  </div>
                  <div>
                    <span className="text-slate-500">p-Value</span>
                    <div className="font-mono">{fmtP(m.uecm.speedOfAdjustment.pValue)}</div>
                  </div>
                </div>
              </div>
            )}

            {m.longRunMultipliers && m.longRunMultipliers.length > 0 && (
              <div className="overflow-x-auto rounded-lg border border-slate-200 bg-white">
                <div className="border-b border-slate-200 bg-slate-50 px-3 py-2 text-xs font-semibold text-slate-700">
                  Long-Run Multipliers (Delta Method Standard Errors)
                </div>
                <table className="min-w-full divide-y divide-slate-200 text-xs">
                  <thead className="bg-slate-50">
                    <tr>
                      <th className="px-3 py-2 text-left font-semibold text-slate-600">Variable</th>
                      <th className="px-3 py-2 text-right font-semibold text-slate-600">Multiplier</th>
                      <th className="px-3 py-2 text-right font-semibold text-slate-600">Std. Error</th>
                      <th className="px-3 py-2 text-right font-semibold text-slate-600">t-Stat</th>
                      <th className="px-3 py-2 text-right font-semibold text-slate-600">p-Value</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {m.longRunMultipliers.map((lr) => (
                      <tr key={lr.variable}>
                        <td className="px-3 py-2 font-mono font-medium text-slate-800">
                          {lr.variable}
                        </td>
                        <td className="px-3 py-2 text-right font-mono">{fmtNum(lr.estimate, 5)}</td>
                        <td className="px-3 py-2 text-right font-mono text-slate-600">
                          {fmtNum(lr.stdError, 5)}
                        </td>
                        <td className="px-3 py-2 text-right font-mono">{fmtNum(lr.tStat, 3)}</td>
                        <td className="px-3 py-2 text-right font-mono">
                          {fmtP(lr.pValue)} {sigStars(lr.pValue)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}

        {effectiveTab === 'plots' && (
          <div className="space-y-6">
            {/* Observed vs Fitted + Holdout Forecast */}
            <div className="rounded-lg border border-slate-200 bg-white p-4">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h4 className="text-xs font-semibold text-slate-800">
                    Observed vs. Fitted {m.forecast ? '& Out-of-Sample Forecast' : ''}
                  </h4>
                  <p className="text-[11px] text-slate-500">
                    In-sample fit (n = {m.nTrain})
                    {m.forecast
                      ? ` + ${m.forecast.mode} holdout forecast (h = ${m.forecast.horizon})`
                      : ''}
                  </p>
                </div>

                {m.forecast && (
                  <div className="flex flex-wrap gap-2 text-[11px]">
                    <span className="rounded bg-indigo-50 px-2 py-0.5 font-mono font-semibold text-indigo-800">
                      RMSE: {fmtNum(m.forecast.rmse, 4)}
                    </span>
                    <span className="rounded bg-indigo-50 px-2 py-0.5 font-mono font-semibold text-indigo-800">
                      MAE: {fmtNum(m.forecast.mae, 4)}
                    </span>
                    {m.forecast.mape !== null && (
                      <span className="rounded bg-indigo-50 px-2 py-0.5 font-mono font-semibold text-indigo-800">
                        MAPE: {fmtNum(m.forecast.mape, 2)}%
                      </span>
                    )}
                  </div>
                )}
              </div>

              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={seriesData} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="label" tick={{ fontSize: 10 }} minTickGap={24} />
                    <YAxis tick={{ fontSize: 10 }} width={56} domain={['auto', 'auto']} />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    {splitLabel && (
                      <ReferenceLine
                        x={splitLabel}
                        stroke="#64748b"
                        strokeDasharray="4 4"
                        label={{ value: 'Holdout', position: 'top', fontSize: 10 }}
                      />
                    )}
                    <Line
                      type="monotone"
                      dataKey="observed"
                      name="Observed"
                      stroke="#0f172a"
                      strokeWidth={2}
                      dot={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="fitted"
                      name="Fitted (In-Sample)"
                      stroke="#4f46e5"
                      strokeWidth={2}
                      dot={false}
                      connectNulls={false}
                    />
                    {m.forecast && (
                      <Line
                        type="monotone"
                        dataKey="forecast"
                        name="Holdout Forecast"
                        stroke="#059669"
                        strokeWidth={2}
                        strokeDasharray="5 3"
                        dot={{ r: 2.5 }}
                        connectNulls={false}
                      />
                    )}
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Residuals + Residual ACF */}
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
              <div className="rounded-lg border border-slate-200 bg-white p-4">
                <h4 className="mb-2 text-xs font-semibold text-slate-800">
                  Residuals Over Time (In-Sample &amp; Holdout Errors)
                </h4>
                <div className="h-56 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={seriesData} margin={{ top: 8, right: 12, left: 0, bottom: 8 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="label" tick={{ fontSize: 10 }} minTickGap={24} />
                      <YAxis tick={{ fontSize: 10 }} width={52} />
                      <Tooltip />
                      <ReferenceLine y={0} stroke="#94a3b8" />
                      <Line
                        type="monotone"
                        dataKey="residual"
                        name="Residual"
                        stroke="#e11d48"
                        strokeWidth={1.5}
                        dot={false}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="rounded-lg border border-slate-200 bg-white p-4">
                <h4 className="mb-2 text-xs font-semibold text-slate-800">
                  In-Sample Residual Autocorrelation (ACF ± 1.96/√n)
                </h4>
                <div className="h-56 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={acfData} margin={{ top: 8, right: 12, left: 0, bottom: 8 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="lag" tick={{ fontSize: 10 }} />
                      <YAxis tick={{ fontSize: 10 }} domain={[-1, 1]} width={44} />
                      <Tooltip />
                      <ReferenceLine y={0} stroke="#64748b" />
                      {acfData[0] && (
                        <>
                          <ReferenceLine
                            y={acfData[0].ciUpper}
                            stroke="#4f46e5"
                            strokeDasharray="4 4"
                          />
                          <ReferenceLine
                            y={acfData[0].ciLower}
                            stroke="#4f46e5"
                            strokeDasharray="4 4"
                          />
                        </>
                      )}
                      <Bar dataKey="acf" name="ACF" fill="#6366f1" radius={[2, 2, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
