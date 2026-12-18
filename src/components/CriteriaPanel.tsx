import { Filter, Scale } from 'lucide-react';
import {
  normalizeScoringWeights,
  type HardFilterConfig,
  type ScoringWeightConfig,
} from '../engine/scoring/scoringEngine';
import type { ArdlObjective, ModelFamily, SignificanceLevel } from '../engine/types';

interface CriteriaPanelProps {
  family: ModelFamily;
  ardlObjective: ArdlObjective;
  hasHoldout: boolean;
  boundsAlpha: SignificanceLevel;
  filters: HardFilterConfig;
  weights: ScoringWeightConfig;
  onFiltersChange: (next: HardFilterConfig) => void;
  onWeightsChange: (next: ScoringWeightConfig) => void;
}

export function CriteriaPanel({
  family,
  ardlObjective,
  hasHoldout,
  boundsAlpha,
  filters,
  weights,
  onFiltersChange,
  onWeightsChange,
}: CriteriaPanelProps) {
  const showArdlLongRunGates = family === 'ardl' && ardlObjective === 'long_run';
  const norm = normalizeScoringWeights(weights, hasHoldout);

  const patchFilter = (patch: Partial<HardFilterConfig>) =>
    onFiltersChange({ ...filters, ...patch });

  const patchWeight = (patch: Partial<ScoringWeightConfig>) =>
    onWeightsChange({ ...weights, ...patch });

  return (
    <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            3. Hard Filters (Eligibility) vs. Ranking Weights (Scoring)
          </h2>
          <p className="text-xs text-slate-500">
            Hard filters determine eligibility <strong>first</strong>; ranking weights then score eligible models. Both can be changed after estimation without re-running regressions.
          </p>
        </div>
      </div>

      <div className="mt-5 grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* LEFT: HARD FILTERS */}
        <div className="rounded-xl border-2 border-rose-200 bg-rose-50/30 p-5">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Filter className="h-4 w-4 text-rose-600" />
              <h3 className="text-sm font-bold text-slate-900">
                Step 1: Mandatory Hard Filters
              </h3>
            </div>
            <span className="rounded-full bg-rose-100 px-2.5 py-0.5 text-[11px] font-semibold text-rose-800">
              Pass / Disqualify Gate
            </span>
          </div>
          <p className="mt-1 text-xs text-slate-600">
            Models failing any active condition are excluded from the main ranking.
          </p>

          <div className="mt-4 grid grid-cols-2 gap-3 text-xs">
            <div>
              <label className="block font-medium text-slate-700">Diagnostic α</label>
              <select
                value={filters.diagAlpha}
                onChange={(e) =>
                  patchFilter({ diagAlpha: Number(e.target.value) as SignificanceLevel })
                }
                className="mt-1 w-full rounded border border-slate-300 bg-white px-2 py-1 text-xs"
              >
                <option value={0.01}>1% (p &gt; 0.01)</option>
                <option value={0.05}>5% (p &gt; 0.05)</option>
                <option value={0.1}>10% (p &gt; 0.10)</option>
              </select>
            </div>
            <div>
              <label className="block font-medium text-slate-700">Coefficient Sig. α</label>
              <select
                value={filters.sigAlpha}
                onChange={(e) =>
                  patchFilter({ sigAlpha: Number(e.target.value) as SignificanceLevel })
                }
                className="mt-1 w-full rounded border border-slate-300 bg-white px-2 py-1 text-xs"
              >
                <option value={0.01}>1% (p &lt; 0.01)</option>
                <option value={0.05}>5% (p &lt; 0.05)</option>
                <option value={0.1}>10% (p &lt; 0.10)</option>
              </select>
            </div>
          </div>

          <div className="mt-4 space-y-2.5 text-xs">
            <label className="flex items-center gap-2 font-medium text-slate-800">
              <input
                type="checkbox"
                checked={filters.requireNoAutocorrelation}
                onChange={(e) =>
                  patchFilter({ requireNoAutocorrelation: e.target.checked })
                }
                className="h-4 w-4 rounded border-slate-300 text-rose-600"
              />
              No serial correlation (Breusch–Godfrey p &gt; {filters.diagAlpha})
            </label>

            <label className="flex items-center gap-2 font-medium text-slate-800">
              <input
                type="checkbox"
                checked={filters.requireHomoskedasticity}
                onChange={(e) =>
                  patchFilter({ requireHomoskedasticity: e.target.checked })
                }
                className="h-4 w-4 rounded border-slate-300 text-rose-600"
              />
              Homoskedasticity (Breusch–Pagan p &gt; {filters.diagAlpha})
            </label>

            <label className="flex items-center gap-2 font-medium text-slate-800">
              <input
                type="checkbox"
                checked={filters.requireNormality}
                onChange={(e) => patchFilter({ requireNormality: e.target.checked })}
                className="h-4 w-4 rounded border-slate-300 text-rose-600"
              />
              Normal residuals (Jarque–Bera p &gt; {filters.diagAlpha})
            </label>

            <label className="flex items-center gap-2 font-medium text-slate-800">
              <input
                type="checkbox"
                checked={filters.requireFunctionalForm}
                onChange={(e) => patchFilter({ requireFunctionalForm: e.target.checked })}
                className="h-4 w-4 rounded border-slate-300 text-rose-600"
              />
              Correct functional form (Ramsey RESET p &gt; {filters.diagAlpha})
            </label>

            <div className="flex items-center justify-between gap-2">
              <label className="flex items-center gap-2 font-medium text-slate-800">
                <input
                  type="checkbox"
                  checked={filters.enableMaxVif}
                  onChange={(e) => patchFilter({ enableMaxVif: e.target.checked })}
                  className="h-4 w-4 rounded border-slate-300 text-rose-600"
                />
                Max VIF below threshold
              </label>
              <input
                type="number"
                min={2}
                max={50}
                disabled={!filters.enableMaxVif}
                value={filters.maxVifThreshold}
                onChange={(e) =>
                  patchFilter({ maxVifThreshold: Math.max(2, Number(e.target.value) || 10) })
                }
                className="w-16 rounded border border-slate-300 bg-white px-2 py-0.5 text-xs disabled:bg-slate-100"
              />
            </div>

            <div className="flex items-center justify-between gap-2">
              <label className="font-medium text-slate-800">
                Min. significant regressors
              </label>
              <select
                value={filters.minSignificantShare}
                onChange={(e) => patchFilter({ minSignificantShare: Number(e.target.value) })}
                className="rounded border border-slate-300 bg-white px-2 py-1 text-xs"
              >
                <option value={0}>No hard requirement</option>
                <option value={0.5}>At least 50% (p &lt; {filters.sigAlpha})</option>
                <option value={0.75}>At least 75% (p &lt; {filters.sigAlpha})</option>
                <option value={1}>100% all regressors (p &lt; {filters.sigAlpha})</option>
              </select>
            </div>
          </div>

          {showArdlLongRunGates && (
            <div className="mt-4 space-y-2 border-t border-rose-200 pt-3 text-xs">
              <p className="font-semibold text-rose-900">
                ARDL Long-Run Cointegration Gates (Separate from Residual Diagnostics)
              </p>
              <label className="flex items-center gap-2 font-medium text-slate-800">
                <input
                  type="checkbox"
                  checked={filters.requireCointegration}
                  onChange={(e) =>
                    patchFilter({ requireCointegration: e.target.checked })
                  }
                  className="h-4 w-4 rounded border-slate-300 text-rose-600"
                />
                Require PSS Bounds Cointegration (F &gt; I(1) at {(boundsAlpha * 100).toFixed(0)}%)
              </label>
              <label className="flex items-center gap-2 font-medium text-slate-800">
                <input
                  type="checkbox"
                  checked={filters.requireNegativeEcm}
                  onChange={(e) => patchFilter({ requireNegativeEcm: e.target.checked })}
                  className="h-4 w-4 rounded border-slate-300 text-rose-600"
                />
                Require negative &amp; significant ECM adjustment (π_y &lt; 0, p &lt; {filters.sigAlpha})
              </label>
            </div>
          )}
        </div>

        {/* RIGHT: SCORING WEIGHTS */}
        <div className="rounded-xl border-2 border-indigo-200 bg-indigo-50/30 p-5">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Scale className="h-4 w-4 text-indigo-600" />
              <h3 className="text-sm font-bold text-slate-900">
                Step 2: Composite Ranking Weights
              </h3>
            </div>
            <span className="rounded-full bg-indigo-100 px-2.5 py-0.5 text-[11px] font-semibold text-indigo-800">
              Scoring Eligible Models (0–100)
            </span>
          </div>
          <p className="mt-1 text-xs text-slate-600">
            Assign relative importance across criteria; weights normalize automatically to 100%.
          </p>

          <div className="mt-4 space-y-4 text-xs">
            {/* Information Criteria */}
            <div className="rounded-lg border border-indigo-100 bg-white p-3">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-slate-800">
                  Information Criteria ({(norm.ic * 100).toFixed(1)}%)
                </span>
                <select
                  value={weights.icMode}
                  onChange={(e) =>
                    patchWeight({ icMode: e.target.value as ScoringWeightConfig['icMode'] })
                  }
                  className="rounded border border-slate-300 bg-white px-2 py-0.5 text-xs"
                >
                  <option value="aic">R AIC</option>
                  <option value="bic">R BIC</option>
                  <option value="blend">50/50 AIC + BIC</option>
                </select>
              </div>
              <input
                type="range"
                min={0}
                max={100}
                value={weights.icWeight}
                onChange={(e) => patchWeight({ icWeight: Number(e.target.value) })}
                className="mt-2 w-full accent-indigo-600"
              />
            </div>

            {/* Statistical Significance */}
            <div className="rounded-lg border border-indigo-100 bg-white p-3">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-slate-800">
                  Statistical Significance ({(norm.significance * 100).toFixed(1)}%)
                </span>
                <span className="text-slate-500">Regressors p &lt; {filters.sigAlpha}</span>
              </div>
              <input
                type="range"
                min={0}
                max={100}
                value={weights.sigWeight}
                onChange={(e) => patchWeight({ sigWeight: Number(e.target.value) })}
                className="mt-2 w-full accent-indigo-600"
              />
            </div>

            {/* Residual Diagnostics */}
            <div className="rounded-lg border border-indigo-100 bg-white p-3">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-slate-800">
                  Model Diagnostics ({(norm.diagnostics * 100).toFixed(1)}%)
                </span>
                <span className="text-slate-500">BG, BP, JB, RESET margins</span>
              </div>
              <input
                type="range"
                min={0}
                max={100}
                value={weights.diagWeight}
                onChange={(e) => patchWeight({ diagWeight: Number(e.target.value) })}
                className="mt-2 w-full accent-indigo-600"
              />
            </div>

            {/* Forecasting Performance */}
            <div
              className={`rounded-lg border p-3 ${
                hasHoldout
                  ? 'border-indigo-100 bg-white'
                  : 'border-slate-200 bg-slate-100/70 opacity-70'
              }`}
            >
              <div className="flex items-center justify-between">
                <span className="font-semibold text-slate-800">
                  Forecasting Performance ({(norm.forecast * 100).toFixed(1)}%)
                </span>
                {hasHoldout ? (
                  <select
                    value={weights.forecastMetric}
                    onChange={(e) =>
                      patchWeight({
                        forecastMetric: e.target.value as ScoringWeightConfig['forecastMetric'],
                      })
                    }
                    className="rounded border border-slate-300 bg-white px-2 py-0.5 text-xs"
                  >
                    <option value="rmse">Holdout RMSE</option>
                    <option value="mae">Holdout MAE</option>
                  </select>
                ) : (
                  <span className="text-slate-500">Inactive (Holdout h = 0)</span>
                )}
              </div>
              <input
                type="range"
                min={0}
                max={100}
                disabled={!hasHoldout}
                value={weights.forecastWeight}
                onChange={(e) => patchWeight({ forecastWeight: Number(e.target.value) })}
                className="mt-2 w-full accent-indigo-600 disabled:opacity-40"
              />
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
