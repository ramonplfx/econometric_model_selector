import { BarChart3, ShieldCheck } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { CriteriaPanel } from './components/CriteriaPanel';
import { DatasetUploadPanel } from './components/DatasetUploadPanel';
import { ModelConfigPanel, type UiModelConfig } from './components/ModelConfigPanel';
import { RunStatusAndPreview } from './components/RunStatusAndPreview';
import {
  DEFAULT_HARD_FILTERS,
  DEFAULT_SCORING_WEIGHTS,
  evaluateAndRankModels,
  type HardFilterConfig,
  type ScoringWeightConfig,
} from './engine/scoring/scoringEngine';
import {
  estimateArdlSearchSize,
  estimateOlsSearchSize,
  type ProgressUpdate,
} from './engine/search/combinations';
import type {
  ArdlSearchConfig,
  Dataset,
  EstimationRunResult,
  OlsRegressorTerm,
  OlsSearchConfig,
} from './engine/types';
import { EstimationWorkerClient } from './engine/worker/workerClient';
import {
  buildDatasetFromPreview,
  inspectUploadedFile,
  readExcelSheetPreview,
  type ParsedTabularPreview,
} from './utils/datasetParser';
import { createSampleMacroPreview } from './utils/sampleDataset';

function createDefaultUiConfig(ds: Dataset): UiModelConfig {
  const yVar = ds.columnNames[0];
  const others = ds.columnNames.slice(1);
  const candidateVars = others.slice(0, Math.min(4, others.length));
  return {
    family: 'ardl',
    ardlObjective: 'long_run',
    yVar,
    candidateVars,
    focusVars: candidateVars.length > 0 ? [candidateVars[0]] : [],
    forcedVars: [],
    minRegressors: 1,
    maxRegressors: Math.max(1, Math.min(4, candidateVars.length)),
    olsIncludeYLags: false,
    olsYMaxLag: 2,
    olsXMaxLag: 1,
    minP: 1,
    maxP: 2,
    minQ: 0,
    maxQ: 2,
    lagSelectionCriterion: 'aic',
    searchMode: 'exhaustive',
    forecastMode: 'static',
    boundsCase: 3,
    boundsAlpha: 0.05,
    bgOrder: 1,
    holdoutSize: ds.rowCount >= 40 ? Math.min(8, Math.floor(ds.rowCount * 0.1)) : 0,
    maxCandidatesBudget: 5000,
  };
}

function buildEngineConfig(
  ui: UiModelConfig,
  dateStart: string,
  dateEnd: string,
): OlsSearchConfig | ArdlSearchConfig {
  if (ui.family === 'ols') {
    const terms: OlsRegressorTerm[] = [];
    if (ui.olsIncludeYLags) {
      for (let lag = 1; lag <= ui.olsYMaxLag; lag++) {
        terms.push({
          variable: ui.yVar,
          lag,
          label: `lag(${ui.yVar}, ${lag})`,
        });
      }
    }
    for (const v of ui.candidateVars) {
      terms.push({ variable: v, lag: 0, label: v });
      for (let lag = 1; lag <= ui.olsXMaxLag; lag++) {
        terms.push({
          variable: v,
          lag,
          label: `lag(${v}, ${lag})`,
        });
      }
    }

    const focusTerms = terms
      .filter((t) => ui.focusVars.includes(t.variable))
      .map((t) => t.label);
    const forcedTerms = terms
      .filter((t) => ui.forcedVars.includes(t.variable) && t.lag === 0)
      .map((t) => t.label);

    return {
      family: 'ols',
      yVar: ui.yVar,
      candidateTerms: terms,
      focusTerms,
      forcedTerms,
      minRegressors: Math.min(ui.minRegressors, Math.max(1, terms.length)),
      maxRegressors: Math.min(ui.maxRegressors, Math.max(1, terms.length)),
      bgOrder: ui.bgOrder,
      holdoutSize: ui.holdoutSize,
      dateStart: dateStart || undefined,
      dateEnd: dateEnd || undefined,
      budget: { maxCandidates: ui.maxCandidatesBudget },
    };
  }

  return {
    family: 'ardl',
    objective: ui.ardlObjective,
    yVar: ui.yVar,
    candidateXVars: ui.candidateVars,
    focusVars: ui.focusVars,
    forcedVars: ui.forcedVars,
    minRegressors: Math.min(ui.minRegressors, Math.max(1, ui.candidateVars.length)),
    maxRegressors: Math.min(ui.maxRegressors, Math.max(1, ui.candidateVars.length)),
    minP: ui.minP,
    maxP: ui.maxP,
    minQ: ui.minQ,
    maxQ: ui.maxQ,
    lagSelectionCriterion: ui.lagSelectionCriterion,
    searchMode: ui.searchMode,
    bgOrder: ui.bgOrder,
    holdoutSize: ui.holdoutSize,
    forecastMode: ui.forecastMode,
    boundsCase: ui.boundsCase,
    boundsAlpha: ui.boundsAlpha,
    dateStart: dateStart || undefined,
    dateEnd: dateEnd || undefined,
    budget: { maxCandidates: ui.maxCandidatesBudget },
  };
}

export default function App() {
  const [uploadedFile, setUploadedFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<ParsedTabularPreview | null>(null);
  const [selectedDateColumn, setSelectedDateColumn] = useState<string | null>(null);
  const [dataset, setDataset] = useState<Dataset | null>(null);
  const [parseError, setParseError] = useState<string | null>(null);
  const [dateStart, setDateStart] = useState('');
  const [dateEnd, setDateEnd] = useState('');

  const [modelConfig, setModelConfig] = useState<UiModelConfig | null>(null);
  const [filters, setFilters] = useState<HardFilterConfig>(DEFAULT_HARD_FILTERS);
  const [weights, setWeights] = useState<ScoringWeightConfig>(DEFAULT_SCORING_WEIGHTS);

  const [isRunning, setIsRunning] = useState(false);
  const [progress, setProgress] = useState<ProgressUpdate | null>(null);
  const [runError, setRunError] = useState<string | null>(null);
  const [runResult, setRunResult] = useState<EstimationRunResult | null>(null);

  const workerRef = useRef<EstimationWorkerClient | null>(null);
  useEffect(() => {
    workerRef.current = new EstimationWorkerClient();
    return () => workerRef.current?.terminate();
  }, []);

  const applyParsedPreview = (nextPreview: ParsedTabularPreview) => {
    const dateCol = nextPreview.detectedDateColumn;
    const ds = buildDatasetFromPreview(nextPreview, dateCol);
    setPreview(nextPreview);
    setSelectedDateColumn(dateCol);
    setDataset(ds);
    setDateStart('');
    setDateEnd('');
    setModelConfig(createDefaultUiConfig(ds));
    setRunResult(null);
    setRunError(null);
    setParseError(null);
  };

  const handleFileSelected = async (file: File) => {
    try {
      setParseError(null);
      const nextPreview = await inspectUploadedFile(file);
      setUploadedFile(file);
      applyParsedPreview(nextPreview);
    } catch (err) {
      setParseError(err instanceof Error ? err.message : 'Failed to parse file.');
    }
  };

  const handleSheetChange = async (sheetName: string) => {
    if (!uploadedFile || !preview) return;
    try {
      setParseError(null);
      const nextPreview = await readExcelSheetPreview(
        uploadedFile,
        preview.sheetNames,
        sheetName,
      );
      applyParsedPreview(nextPreview);
    } catch (err) {
      setParseError(err instanceof Error ? err.message : 'Failed to load Excel sheet.');
    }
  };

  const handleDateColumnChange = (col: string | null) => {
    if (!preview) return;
    try {
      setParseError(null);
      const ds = buildDatasetFromPreview(preview, col);
      setSelectedDateColumn(col);
      setDataset(ds);
      setDateStart('');
      setDateEnd('');
      setModelConfig(createDefaultUiConfig(ds));
      setRunResult(null);
    } catch (err) {
      setParseError(err instanceof Error ? err.message : 'Failed to rebuild dataset.');
    }
  };

  const handleLoadSample = () => {
    setUploadedFile(null);
    applyParsedPreview(createSampleMacroPreview());
  };

  const engineConfig = useMemo(() => {
    if (!modelConfig) return null;
    return buildEngineConfig(modelConfig, dateStart, dateEnd);
  }, [modelConfig, dateStart, dateEnd]);

  const searchEstimate = useMemo(() => {
    if (!engineConfig) {
      return { subsetCount: 0, estimatedModels: 0, budget: 5000, exceedsBudget: false };
    }
    return engineConfig.family === 'ols'
      ? estimateOlsSearchSize(engineConfig)
      : estimateArdlSearchSize(engineConfig);
  }, [engineConfig]);

  // Live re-ranking on the main thread whenever filters or weights change.
  const ranked = useMemo(() => {
    if (!runResult) return null;
    return evaluateAndRankModels(runResult, filters, weights);
  }, [runResult, filters, weights]);

  const canRun = Boolean(
    dataset &&
      engineConfig &&
      searchEstimate.estimatedModels > 0 &&
      !searchEstimate.exceedsBudget,
  );

  const handleRun = async () => {
    if (!dataset || !engineConfig || !workerRef.current) return;
    setIsRunning(true);
    setRunError(null);
    setProgress({ completed: 0, total: searchEstimate.subsetCount, phase: 'Starting Web Worker' });
    try {
      const result = await workerRef.current.run(dataset, engineConfig, (update) => {
        setProgress(update);
      });
      setRunResult(result);
    } catch (err) {
      setRunError(err instanceof Error ? err.message : 'Estimation failed.');
    } finally {
      setIsRunning(false);
    }
  };

  const handleCancel = async () => {
    await workerRef.current?.cancel();
    setIsRunning(false);
  };

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-6 py-4">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-indigo-600 text-white">
              <BarChart3 className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-lg font-semibold tracking-tight">
                Econometric Model Selector
              </h1>
              <p className="text-xs text-slate-500">
                Automated OLS &amp; ARDL specification search, diagnostics, cointegration gating &amp; custom ranking
              </p>
            </div>
          </div>
          <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-50 px-3 py-1 text-xs font-medium text-emerald-700">
            <ShieldCheck className="h-3.5 w-3.5" />
            100% Client-Side · GitHub Pages Ready · $0 Cost
          </span>
        </div>
      </header>

      <main className="mx-auto max-w-6xl space-y-6 px-6 py-8">
        <DatasetUploadPanel
          preview={preview}
          dataset={dataset}
          selectedDateColumn={selectedDateColumn}
          dateStart={dateStart}
          dateEnd={dateEnd}
          parseError={parseError}
          onFileSelected={handleFileSelected}
          onSheetChange={handleSheetChange}
          onDateColumnChange={handleDateColumnChange}
          onDateRangeChange={(s, e) => {
            setDateStart(s);
            setDateEnd(e);
          }}
          onLoadSample={handleLoadSample}
        />

        {dataset && modelConfig && (
          <>
            <ModelConfigPanel
              dataset={dataset}
              config={modelConfig}
              searchEstimate={searchEstimate}
              onChange={setModelConfig}
            />

            <CriteriaPanel
              family={modelConfig.family}
              ardlObjective={modelConfig.ardlObjective}
              hasHoldout={modelConfig.holdoutSize > 0}
              boundsAlpha={modelConfig.boundsAlpha}
              filters={filters}
              weights={weights}
              onFiltersChange={setFilters}
              onWeightsChange={setWeights}
            />

            <RunStatusAndPreview
              canRun={canRun}
              isRunning={isRunning}
              progress={progress}
              runError={runError}
              runResult={runResult}
              ranked={ranked}
              filters={filters}
              onRun={handleRun}
              onCancel={handleCancel}
            />
          </>
        )}
      </main>
    </div>
  );
}
