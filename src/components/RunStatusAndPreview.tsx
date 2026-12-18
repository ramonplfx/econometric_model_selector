import { AlertTriangle, CheckCircle2, Play, Square, XCircle } from 'lucide-react';
import type { ProgressUpdate } from '../engine/search/combinations';
import type {
  HardFilterConfig,
  RankedEvaluationResult,
} from '../engine/scoring/scoringEngine';
import type { EstimationRunResult } from '../engine/types';
import { ResultsExplorer } from './ResultsExplorer';

interface RunStatusAndPreviewProps {
  canRun: boolean;
  isRunning: boolean;
  progress: ProgressUpdate | null;
  runError: string | null;
  runResult: EstimationRunResult | null;
  ranked: RankedEvaluationResult | null;
  filters: HardFilterConfig;
  onRun: () => void;
  onCancel: () => void;
}

export function RunStatusAndPreview({
  canRun,
  isRunning,
  progress,
  runError,
  runResult,
  ranked,
  filters,
  onRun,
  onCancel,
}: RunStatusAndPreviewProps) {
  const isArdlLongRun =
    runResult?.family === 'ardl' && runResult.objective === 'long_run';

  return (
    <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            4. Estimation Runner, Model Comparison &amp; Inspection
          </h2>
          <p className="text-xs text-slate-500">
            Runs inside a dedicated Web Worker. Adjust hard filters or weights above afterward for instant live re-ranking.
          </p>
        </div>

        <div className="flex items-center gap-2">
          {!isRunning ? (
            <button
              type="button"
              disabled={!canRun}
              onClick={onRun}
              className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:bg-slate-300"
            >
              <Play className="h-4 w-4" />
              Run Automated Estimation
            </button>
          ) : (
            <button
              type="button"
              onClick={onCancel}
              className="inline-flex items-center gap-2 rounded-lg bg-rose-600 px-5 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-rose-700"
            >
              <Square className="h-4 w-4" />
              Cancel
            </button>
          )}
        </div>
      </div>

      {isRunning && progress && (
        <div className="mt-4 space-y-1.5">
          <div className="flex justify-between text-xs text-slate-600">
            <span>{progress.phase}</span>
            <span>
              {progress.completed} / {progress.total}
            </span>
          </div>
          <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-100">
            <div
              className="h-full bg-indigo-600 transition-all"
              style={{
                width: `${Math.min(100, (progress.completed / Math.max(1, progress.total)) * 100)}%`,
              }}
            />
          </div>
        </div>
      )}

      {runError && (
        <div className="mt-4 flex items-start gap-2 rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-800">
          <XCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
          <span>{runError}</span>
        </div>
      )}

      {runResult && ranked && (
        <div className="mt-5 space-y-5">
          {/* Search Metadata & Strategy Tag */}
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span
              className={`rounded-full px-3 py-1 font-semibold ${
                runResult.searchMethod === 'exhaustive'
                  ? 'bg-emerald-100 text-emerald-800'
                  : 'bg-sky-100 text-sky-900'
              }`}
            >
              {runResult.searchMethod === 'exhaustive'
                ? 'Exhaustive Search'
                : runResult.searchMethod === 'approximate_uniform'
                  ? 'Approximate Search (Uniform Lag q — non-exhaustive)'
                  : 'Approximate Search (Stepwise Heuristic — global optimum not guaranteed)'}
            </span>
            <span className="rounded-full bg-slate-100 px-3 py-1 text-slate-700">
              Common Effective Sample: <strong>n = {runResult.nTrain}</strong>
              {runResult.nTest > 0 ? ` (+ ${runResult.nTest} holdout)` : ''}
            </span>
            <span className="rounded-full bg-slate-100 px-3 py-1 text-slate-700">
              Estimated: <strong>{runResult.models.length}</strong>
              {runResult.skippedCollinearCount > 0
                ? ` (${runResult.skippedCollinearCount} collinear skipped)`
                : ''}
            </span>
          </div>

          {/* Persistent I(2) Screening Warning for ARDL Long-Run */}
          {isArdlLongRun && runResult.adfScreening && (
            <div
              className={`rounded-lg border p-3.5 text-xs ${
                runResult.hasPotentialI2Warning
                  ? 'border-amber-300 bg-amber-50 text-amber-950'
                  : 'border-emerald-200 bg-emerald-50 text-emerald-900'
              }`}
            >
              <div className="flex items-start gap-2">
                {runResult.hasPotentialI2Warning ? (
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
                ) : (
                  <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
                )}
                <div>
                  <p className="font-semibold">
                    {runResult.hasPotentialI2Warning
                      ? 'Warning: Possible I(2) Variable Detected — Bounds Cointegration Conclusions May Be Invalid'
                      : 'First-Difference ADF Screening Passed (No I(2) Evidence at 5%)'}
                  </p>
                  <p className="mt-1 text-[11px] opacity-90">
                    PSS Bounds assumes all variables are I(0) or I(1). First-difference ADF statistics (τ₂ vs. 5% critical value):{' '}
                    {runResult.adfScreening
                      .map(
                        (s) =>
                          `${s.variable}: ${s.diffStatistic.toFixed(2)} (cv5=${s.diffCritical5Pct.toFixed(2)}${s.potentialI2 ? ', FLAG I(2)?' : ''})`,
                      )
                      .join(' · ')}
                  </p>
                </div>
              </div>
            </div>
          )}

          <ResultsExplorer runResult={runResult} ranked={ranked} filters={filters} />
        </div>
      )}
    </section>
  );
}
