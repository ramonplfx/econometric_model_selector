import { AlertTriangle, CheckCircle2, Info, Settings2 } from 'lucide-react';
import type {
  ArdlObjective,
  ArdlSearchMode,
  BoundsCase,
  Dataset,
  InformationCriterionChoice,
  ModelFamily,
  SearchEstimateSummary,
  SignificanceLevel,
} from '../engine/types';

export interface UiModelConfig {
  family: ModelFamily;
  ardlObjective: ArdlObjective;
  yVar: string;
  candidateVars: string[];
  focusVars: string[];
  forcedVars: string[];
  minRegressors: number;
  maxRegressors: number;
  // OLS specific: optional explicit lag additions
  olsIncludeYLags: boolean;
  olsYMaxLag: number;
  olsXMaxLag: number;
  // ARDL specific
  minP: number;
  maxP: number;
  minQ: number;
  maxQ: number;
  lagSelectionCriterion: InformationCriterionChoice;
  searchMode: ArdlSearchMode;
  forecastMode: 'static' | 'dynamic';
  boundsCase: BoundsCase;
  boundsAlpha: SignificanceLevel;
  // Common
  bgOrder: number;
  holdoutSize: number;
  maxCandidatesBudget: number;
}

interface ModelConfigPanelProps {
  dataset: Dataset;
  config: UiModelConfig;
  searchEstimate: SearchEstimateSummary;
  onChange: (next: UiModelConfig) => void;
}

export function ModelConfigPanel({
  dataset,
  config,
  searchEstimate,
  onChange,
}: ModelConfigPanelProps) {
  const nonDependentVars = dataset.columnNames.filter((c) => c !== config.yVar);

  const update = (patch: Partial<UiModelConfig>) => {
    onChange({ ...config, ...patch });
  };

  const handleYChange = (newY: string) => {
    const remaining = dataset.columnNames.filter((c) => c !== newY);
    const candidateVars = config.candidateVars.filter((c) => c !== newY);
    const finalCandidates =
      candidateVars.length > 0 ? candidateVars : remaining.slice(0, Math.min(4, remaining.length));
    const focusVars = config.focusVars.filter((c) => finalCandidates.includes(c));
    const forcedVars = config.forcedVars.filter((c) => finalCandidates.includes(c));
    update({
      yVar: newY,
      candidateVars: finalCandidates,
      focusVars,
      forcedVars,
    });
  };

  const toggleCandidate = (col: string) => {
    const exists = config.candidateVars.includes(col);
    const nextCandidates = exists
      ? config.candidateVars.filter((c) => c !== col)
      : [...config.candidateVars, col];
    const nextFocus = config.focusVars.filter((c) => nextCandidates.includes(c));
    const nextForced = config.forcedVars.filter((c) => nextCandidates.includes(c));
    update({
      candidateVars: nextCandidates,
      focusVars: nextFocus,
      forcedVars: nextForced,
      maxRegressors: Math.max(
        1,
        Math.min(config.maxRegressors, Math.max(1, nextCandidates.length)),
      ),
    });
  };

  const toggleFocus = (col: string) => {
    if (!config.candidateVars.includes(col)) return;
    const exists = config.focusVars.includes(col);
    update({
      focusVars: exists
        ? config.focusVars.filter((c) => c !== col)
        : [...config.focusVars, col],
    });
  };

  const toggleForced = (col: string) => {
    if (!config.candidateVars.includes(col)) return;
    const exists = config.forcedVars.includes(col);
    update({
      forcedVars: exists
        ? config.forcedVars.filter((c) => c !== col)
        : [...config.forcedVars, col],
    });
  };

  const isArdlLongRun = config.family === 'ardl' && config.ardlObjective === 'long_run';
  const needsStrategyChoice =
    config.family === 'ardl' &&
    config.searchMode === 'exhaustive' &&
    searchEstimate.exceedsBudget;

  return (
    <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-2.5">
          <div className="rounded-lg bg-indigo-50 p-2 text-indigo-600">
            <Settings2 className="h-5 w-5" />
          </div>
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              2. Model Family &amp; Specification Builder
            </h2>
            <p className="text-xs text-slate-500">
              Options adapt strictly to the selected econometric family.
            </p>
          </div>
        </div>

        <div className="inline-flex rounded-lg border border-slate-200 bg-slate-100 p-1">
          <button
            type="button"
            onClick={() => update({ family: 'ols', bgOrder: 2 })}
            className={`rounded-md px-4 py-1.5 text-xs font-semibold transition ${
              config.family === 'ols'
                ? 'bg-white text-indigo-700 shadow-sm'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            OLS (MCO)
          </button>
          <button
            type="button"
            onClick={() => update({ family: 'ardl', bgOrder: 1 })}
            className={`rounded-md px-4 py-1.5 text-xs font-semibold transition ${
              config.family === 'ardl'
                ? 'bg-white text-indigo-700 shadow-sm'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            ARDL
          </button>
        </div>
      </div>

      {/* ARDL-only objective & Bounds cointegration controls */}
      {config.family === 'ardl' && (
        <div className="mt-5 rounded-lg border border-indigo-100 bg-indigo-50/40 p-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <span className="text-xs font-semibold uppercase tracking-wide text-indigo-900">
                ARDL Analytical Objective
              </span>
              <p className="text-xs text-slate-600">
                Long-run analysis activates the Pesaran–Shin–Smith (2001) Bounds cointegration test and UECM/long-run equilibrium guards.
              </p>
            </div>
            <div className="inline-flex rounded-lg border border-indigo-200 bg-white p-1">
              <button
                type="button"
                onClick={() => update({ ardlObjective: 'long_run' })}
                className={`rounded-md px-3 py-1 text-xs font-medium transition ${
                  config.ardlObjective === 'long_run'
                    ? 'bg-indigo-600 text-white'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Long-Run Analysis
              </button>
              <button
                type="button"
                onClick={() => update({ ardlObjective: 'short_run' })}
                className={`rounded-md px-3 py-1 text-xs font-medium transition ${
                  config.ardlObjective === 'short_run'
                    ? 'bg-indigo-600 text-white'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Short-Run / Forecasting
              </button>
            </div>
          </div>

          {isArdlLongRun && (
            <div className="mt-4 space-y-3 border-t border-indigo-100 pt-3">
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <div>
                  <label className="block text-xs font-medium text-slate-700">
                    PSS Bounds Case (Deterministics)
                  </label>
                  <select
                    value={config.boundsCase}
                    onChange={(e) =>
                      update({ boundsCase: Number(e.target.value) as BoundsCase })
                    }
                    className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-sm"
                  >
                    <option value={3}>Case III — Unrestricted Intercept, No Trend (k = 1..10)</option>
                    <option value={2}>Case II — Restricted Intercept, No Trend (k = 1..5)</option>
                  </select>
                </div>

                <div>
                  <label className="block text-xs font-medium text-slate-700">
                    Bounds Cointegration Significance Level
                  </label>
                  <select
                    value={config.boundsAlpha}
                    onChange={(e) =>
                      update({ boundsAlpha: Number(e.target.value) as SignificanceLevel })
                    }
                    className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-sm"
                  >
                    <option value={0.01}>1% (Strict — F &gt; I(1) at α = 0.01)</option>
                    <option value={0.05}>5% (Standard — F &gt; I(1) at α = 0.05)</option>
                    <option value={0.1}>10% (Lenient — F &gt; I(1) at α = 0.10)</option>
                  </select>
                </div>
              </div>

              <div className="flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-900">
                <Info className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
                <span>
                  <strong>No-I(2) Assumption:</strong> The PSS Bounds test is valid only when variables are I(0) or I(1). An automated first-difference ADF check will flag any suspected I(2) series. Cointegration is evaluated separately from residual diagnostics.
                </span>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Dependent & Explanatory Variable Matrix */}
      <div className="mt-5 grid grid-cols-1 gap-5 lg:grid-cols-3">
        <div>
          <label className="block text-xs font-semibold uppercase tracking-wide text-slate-600">
            Dependent Variable (Y)
          </label>
          <select
            value={config.yVar}
            onChange={(e) => handleYChange(e.target.value)}
            className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm font-medium"
          >
            {dataset.columnNames.map((col) => (
              <option key={col} value={col}>
                {col}
              </option>
            ))}
          </select>

          <div className="mt-4 space-y-3 rounded-lg border border-slate-200 bg-slate-50 p-3.5 text-xs">
            <p className="font-semibold text-slate-700">Subset Size &amp; Holdout</p>
            <div className="grid grid-cols-2 gap-2">
              <div>
                <label className="block text-slate-600">Min X Vars</label>
                <input
                  type="number"
                  min={1}
                  max={Math.max(1, config.candidateVars.length)}
                  value={config.minRegressors}
                  onChange={(e) =>
                    update({ minRegressors: Math.max(1, Number(e.target.value) || 1) })
                  }
                  className="mt-1 w-full rounded border border-slate-300 bg-white px-2 py-1 text-sm"
                />
              </div>
              <div>
                <label className="block text-slate-600">Max X Vars</label>
                <input
                  type="number"
                  min={1}
                  max={Math.max(1, config.candidateVars.length)}
                  value={config.maxRegressors}
                  onChange={(e) =>
                    update({ maxRegressors: Math.max(1, Number(e.target.value) || 1) })
                  }
                  className="mt-1 w-full rounded border border-slate-300 bg-white px-2 py-1 text-sm"
                />
              </div>
            </div>

            <div className="grid grid-cols-2 gap-2">
              <div>
                <label className="block text-slate-600">BG Test Lags</label>
                <input
                  type="number"
                  min={1}
                  max={12}
                  value={config.bgOrder}
                  onChange={(e) =>
                    update({ bgOrder: Math.max(1, Math.min(12, Number(e.target.value) || 1)) })
                  }
                  className="mt-1 w-full rounded border border-slate-300 bg-white px-2 py-1 text-sm"
                />
              </div>
              <div>
                <label className="block text-slate-600">Holdout Periods (h)</label>
                <input
                  type="number"
                  min={0}
                  max={Math.max(0, dataset.rowCount - 15)}
                  value={config.holdoutSize}
                  onChange={(e) =>
                    update({ holdoutSize: Math.max(0, Number(e.target.value) || 0) })
                  }
                  className="mt-1 w-full rounded border border-slate-300 bg-white px-2 py-1 text-sm"
                />
              </div>
            </div>
          </div>
        </div>

        <div className="lg:col-span-2">
          <div className="flex items-center justify-between">
            <label className="block text-xs font-semibold uppercase tracking-wide text-slate-600">
              Explanatory Variable Roles ({config.candidateVars.length} candidates selected)
            </label>
            <span className="text-xs text-slate-500">
              Focus = at least 1 required (`var_interes`); Forced = always included
            </span>
          </div>

          <div className="mt-1.5 overflow-hidden rounded-lg border border-slate-200">
            <table className="min-w-full divide-y divide-slate-200 text-xs">
              <thead className="bg-slate-50">
                <tr>
                  <th className="px-3 py-2 text-left font-semibold text-slate-600">Variable</th>
                  <th className="px-3 py-2 text-center font-semibold text-slate-600">
                    Candidate (X)
                  </th>
                  <th className="px-3 py-2 text-center font-semibold text-slate-600">
                    Focus (`var_interes`)
                  </th>
                  <th className="px-3 py-2 text-center font-semibold text-slate-600">
                    Forced (Always)
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 bg-white">
                {nonDependentVars.map((col) => {
                  const isCand = config.candidateVars.includes(col);
                  const isFocus = config.focusVars.includes(col);
                  const isForced = config.forcedVars.includes(col);
                  return (
                    <tr key={col} className={isCand ? 'bg-white' : 'bg-slate-50/50 text-slate-400'}>
                      <td className="px-3 py-2 font-mono text-xs font-medium text-slate-800">
                        {col}
                      </td>
                      <td className="px-3 py-2 text-center">
                        <input
                          type="checkbox"
                          checked={isCand}
                          onChange={() => toggleCandidate(col)}
                          className="h-4 w-4 rounded border-slate-300 text-indigo-600"
                        />
                      </td>
                      <td className="px-3 py-2 text-center">
                        <input
                          type="checkbox"
                          checked={isFocus}
                          disabled={!isCand}
                          onChange={() => toggleFocus(col)}
                          className="h-4 w-4 rounded border-slate-300 text-amber-600 disabled:opacity-30"
                        />
                      </td>
                      <td className="px-3 py-2 text-center">
                        <input
                          type="checkbox"
                          checked={isForced}
                          disabled={!isCand}
                          onChange={() => toggleForced(col)}
                          className="h-4 w-4 rounded border-slate-300 text-emerald-600 disabled:opacity-30"
                        />
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Model-Specific Lag Configuration */}
      {config.family === 'ols' ? (
        <div className="mt-5 rounded-lg border border-slate-200 bg-slate-50 p-4">
          <p className="text-xs font-semibold uppercase tracking-wide text-slate-700">
            OLS Lag Term Expansion (from MCO_Automatizado.R)
          </p>
          <div className="mt-3 grid grid-cols-1 gap-4 sm:grid-cols-3">
            <label className="flex items-center gap-2 text-xs font-medium text-slate-700">
              <input
                type="checkbox"
                checked={config.olsIncludeYLags}
                onChange={(e) => update({ olsIncludeYLags: e.target.checked })}
                className="h-4 w-4 rounded border-slate-300 text-indigo-600"
              />
              Include lagged {config.yVar} terms
            </label>
            <div>
              <label className="block text-xs text-slate-600">
                Max Lag of {config.yVar}
              </label>
              <input
                type="number"
                min={1}
                max={6}
                disabled={!config.olsIncludeYLags}
                value={config.olsYMaxLag}
                onChange={(e) =>
                  update({ olsYMaxLag: Math.max(1, Math.min(6, Number(e.target.value) || 1)) })
                }
                className="mt-1 w-full rounded border border-slate-300 bg-white px-2.5 py-1 text-sm disabled:bg-slate-100"
              />
            </div>
            <div>
              <label className="block text-xs text-slate-600">
                Max Lag for Each Candidate X (0 = contemporaneous only)
              </label>
              <input
                type="number"
                min={0}
                max={6}
                value={config.olsXMaxLag}
                onChange={(e) =>
                  update({ olsXMaxLag: Math.max(0, Math.min(6, Number(e.target.value) || 0)) })
                }
                className="mt-1 w-full rounded border border-slate-300 bg-white px-2.5 py-1 text-sm"
              />
            </div>
          </div>
        </div>
      ) : (
        <div className="mt-5 rounded-lg border border-slate-200 bg-slate-50 p-4 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <p className="text-xs font-semibold uppercase tracking-wide text-slate-700">
              ARDL Lag Order Search &amp; Forecast Mode
            </p>
            <div className="flex items-center gap-2 text-xs">
              <span className="text-slate-600">Search Strategy:</span>
              <select
                value={config.searchMode}
                onChange={(e) => update({ searchMode: e.target.value as ArdlSearchMode })}
                className="rounded border border-slate-300 bg-white px-2 py-1 text-xs font-medium"
              >
                <option value="exhaustive">Exhaustive (Exact)</option>
                <option value="uniform">Uniform Lag q (Approximate)</option>
                <option value="stepwise">Stepwise Coordinate-Descent (Approximate)</option>
              </select>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3 sm:grid-cols-6">
            <div>
              <label className="block text-xs text-slate-600">Min p (Y)</label>
              <input
                type="number"
                min={1}
                max={config.maxP}
                value={config.minP}
                onChange={(e) =>
                  update({ minP: Math.max(1, Math.min(config.maxP, Number(e.target.value) || 1)) })
                }
                className="mt-1 w-full rounded border border-slate-300 bg-white px-2 py-1 text-sm"
              />
            </div>
            <div>
              <label className="block text-xs text-slate-600">Max p (Y)</label>
              <input
                type="number"
                min={config.minP}
                max={8}
                value={config.maxP}
                onChange={(e) =>
                  update({ maxP: Math.max(config.minP, Math.min(8, Number(e.target.value) || 1)) })
                }
                className="mt-1 w-full rounded border border-slate-300 bg-white px-2 py-1 text-sm"
              />
            </div>
            <div>
              <label className="block text-xs text-slate-600">Min q (X)</label>
              <input
                type="number"
                min={0}
                max={config.maxQ}
                value={config.minQ}
                onChange={(e) =>
                  update({ minQ: Math.max(0, Math.min(config.maxQ, Number(e.target.value) || 0)) })
                }
                className="mt-1 w-full rounded border border-slate-300 bg-white px-2 py-1 text-sm"
              />
            </div>
            <div>
              <label className="block text-xs text-slate-600">Max q (X)</label>
              <input
                type="number"
                min={config.minQ}
                max={8}
                value={config.maxQ}
                onChange={(e) =>
                  update({ maxQ: Math.max(config.minQ, Math.min(8, Number(e.target.value) || 0)) })
                }
                className="mt-1 w-full rounded border border-slate-300 bg-white px-2 py-1 text-sm"
              />
            </div>
            <div>
              <label className="block text-xs text-slate-600">Lag IC</label>
              <select
                value={config.lagSelectionCriterion}
                onChange={(e) =>
                  update({ lagSelectionCriterion: e.target.value as InformationCriterionChoice })
                }
                className="mt-1 w-full rounded border border-slate-300 bg-white px-2 py-1 text-sm"
              >
                <option value="aic">AIC</option>
                <option value="bic">BIC</option>
              </select>
            </div>
            <div>
              <label className="block text-xs text-slate-600">Forecast</label>
              <select
                value={config.forecastMode}
                onChange={(e) =>
                  update({ forecastMode: e.target.value as 'static' | 'dynamic' })
                }
                className="mt-1 w-full rounded border border-slate-300 bg-white px-2 py-1 text-sm"
              >
                <option value="static">Static 1-step</option>
                <option value="dynamic">Dynamic</option>
              </select>
            </div>
          </div>

          {config.searchMode !== 'exhaustive' && (
            <div className="rounded-md border border-sky-200 bg-sky-50 px-3 py-2 text-xs text-sky-900">
              <strong>Approximate Search Active:</strong>{' '}
              {config.searchMode === 'uniform'
                ? 'Uniform lag order forces q_1 = ... = q_k across regressors.'
                : 'Stepwise coordinate-descent evaluates local lag steps.'}{' '}
              Heuristic/approximate strategies do <strong>not</strong> guarantee finding the globally optimal specification.
            </div>
          )}
        </div>
      )}

      {/* Pre-Run Search Budget Preview & User-Approved Fallback */}
      <div
        className={`mt-5 rounded-lg border p-4 ${
          needsStrategyChoice || searchEstimate.exceedsBudget
            ? 'border-amber-300 bg-amber-50'
            : 'border-emerald-200 bg-emerald-50/60'
        }`}
      >
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2 text-xs">
            {needsStrategyChoice || searchEstimate.exceedsBudget ? (
              <AlertTriangle className="h-4 w-4 text-amber-600" />
            ) : (
              <CheckCircle2 className="h-4 w-4 text-emerald-600" />
            )}
            <span className="font-medium text-slate-800">
              Pre-run Search Preview:{' '}
              <strong>{searchEstimate.subsetCount.toLocaleString()}</strong> variable subsets →{' '}
              <strong>{searchEstimate.estimatedModels.toLocaleString()}</strong> candidate estimations
              (Budget: {searchEstimate.budget.toLocaleString()})
            </span>
          </div>

          <div className="flex items-center gap-2 text-xs">
            <label className="text-slate-600">Max Budget:</label>
            <input
              type="number"
              min={100}
              max={50000}
              step={500}
              value={config.maxCandidatesBudget}
              onChange={(e) =>
                update({ maxCandidatesBudget: Math.max(100, Number(e.target.value) || 5000) })
              }
              className="w-24 rounded border border-slate-300 bg-white px-2 py-1 text-xs font-mono"
            />
          </div>
        </div>

        {needsStrategyChoice && (
          <div className="mt-3 space-y-2 border-t border-amber-200 pt-3 text-xs text-amber-950">
            <p className="font-semibold">
              Exhaustive ARDL search ({searchEstimate.estimatedModels.toLocaleString()} candidate models) exceeds the{' '}
              {searchEstimate.budget.toLocaleString()}-model budget. Choose how to proceed:
            </p>
            <ul className="list-disc space-y-1 pl-5 text-amber-900">
              <li>Reduce maximum lag orders (`Max p`, `Max q`) or reduce candidate variables (`Max X Vars`) above, OR</li>
              <li>Explicitly choose an approximate lag-selection strategy below (the app will never switch strategies automatically):</li>
            </ul>
            <div className="flex flex-wrap gap-2 pt-1">
              <button
                type="button"
                onClick={() => update({ searchMode: 'uniform' })}
                className="rounded-md bg-amber-700 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-amber-800"
              >
                Use Uniform Lag Orders (Approximate)
              </button>
              <button
                type="button"
                onClick={() => update({ searchMode: 'stepwise' })}
                className="rounded-md bg-indigo-700 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-indigo-800"
              >
                Use Stepwise Heuristic Lag Search (Approximate)
              </button>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
