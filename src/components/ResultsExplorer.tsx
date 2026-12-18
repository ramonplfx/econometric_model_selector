import { flexRender, type SortingState } from '@tanstack/react-table';
import {
  getCoreRowModel,
  getFilteredRowModel,
  getPaginationRowModel,
  getSortedRowModel,
  type LegacyColumnDef,
  legacyCreateColumnHelper,
  useLegacyTable,
} from '@tanstack/react-table/legacy';
import { ArrowUpDown, CheckCircle2, Download, Search, XCircle } from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import type { HardFilterConfig, RankedEvaluationResult, RankedModel } from '../engine/scoring/scoringEngine';
import type { EstimationRunResult } from '../engine/types';
import { buildRankedSummaryCsv, triggerCsvDownload } from '../utils/csvExport';
import { ModelInspector } from './ModelInspector';

interface ResultsExplorerProps {
  runResult: EstimationRunResult;
  ranked: RankedEvaluationResult;
  filters: HardFilterConfig;
}

type CategoryTab = 'main' | 'inconclusive' | 'no_cointegration' | 'failed';

const columnHelper = legacyCreateColumnHelper<RankedModel>();

export function ResultsExplorer({
  runResult,
  ranked,
  filters,
}: ResultsExplorerProps) {
  const [activeTab, setActiveTab] = useState<CategoryTab>('main');
  const [sorting, setSorting] = useState<SortingState>([]);
  const [globalFilter, setGlobalFilter] = useState('');
  const [selectedModelId, setSelectedModelId] = useState<number | null>(null);

  const isArdlLongRun =
    runResult.family === 'ardl' && runResult.objective === 'long_run';
  const hasForecast = runResult.nTest > 0;

  const currentRows = useMemo(() => {
    if (activeTab === 'main') return ranked.mainRanked;
    if (activeTab === 'inconclusive') return ranked.inconclusive;
    if (activeTab === 'no_cointegration') return ranked.noCointegration;
    return ranked.failedRestrictions;
  }, [activeTab, ranked]);

  // Keep a valid inspected model selected as tabs/filters change.
  const selectedItem = useMemo(() => {
    if (currentRows.length === 0) return null;
    const match = currentRows.find((r) => r.model.id === selectedModelId);
    return match ?? currentRows[0];
  }, [currentRows, selectedModelId]);

  useEffect(() => {
    setSorting([]);
  }, [activeTab, runResult]);

  const columns = useMemo<LegacyColumnDef<RankedModel, any>[]>(() => {
    const cols: LegacyColumnDef<RankedModel, any>[] = [
      columnHelper.accessor((row) => row.rank ?? Number.MAX_SAFE_INTEGER, {
        id: 'rank',
        header: 'Rank',
        cell: (info) =>
          info.row.original.rank !== null ? (
            <span className="font-semibold text-indigo-700">#{info.row.original.rank}</span>
          ) : (
            <span className="text-slate-400">—</span>
          ),
      }),
      columnHelper.accessor((row) => row.model.formula, {
        id: 'formula',
        header: 'Specification',
        cell: (info) => (
          <div className="max-w-sm truncate font-mono text-[11px] text-slate-800" title={info.getValue()}>
            {info.getValue()}
          </div>
        ),
      }),
      columnHelper.accessor((row) => row.compositeScore ?? -1, {
        id: 'score',
        header: 'Score',
        cell: (info) => {
          const val = info.row.original.compositeScore;
          return val !== null ? (
            <span className="inline-flex rounded bg-indigo-50 px-2 py-0.5 font-mono text-xs font-semibold text-indigo-700">
              {val.toFixed(1)}
            </span>
          ) : (
            <span className="text-slate-400">—</span>
          );
        },
      }),
      columnHelper.accessor((row) => row.model.fitStats.aic, {
        id: 'aic',
        header: 'AIC',
        cell: (info) => <span className="font-mono">{info.getValue().toFixed(2)}</span>,
      }),
      columnHelper.accessor((row) => row.model.fitStats.bic, {
        id: 'bic',
        header: 'BIC',
        cell: (info) => <span className="font-mono">{info.getValue().toFixed(2)}</span>,
      }),
      columnHelper.accessor((row) => row.model.fitStats.adjR2, {
        id: 'adjR2',
        header: 'Adj R²',
        cell: (info) => <span className="font-mono">{info.getValue().toFixed(4)}</span>,
      }),
    ];

    if (hasForecast) {
      cols.push(
        columnHelper.accessor((row) => row.model.forecast?.rmse ?? Infinity, {
          id: 'rmse',
          header: 'Holdout RMSE',
          cell: (info) => {
            const val = info.row.original.model.forecast?.rmse;
            return (
              <span className="font-mono">
                {val !== undefined && Number.isFinite(val) ? val.toFixed(4) : '—'}
              </span>
            );
          },
        }),
      );
    }

    if (isArdlLongRun) {
      cols.push(
        columnHelper.accessor((row) => row.model.boundsTest?.fStatistic ?? -1, {
          id: 'boundsF',
          header: 'Bounds F',
          cell: (info) => {
            const b = info.row.original.model.boundsTest;
            if (!b) return '—';
            const badgeColor =
              b.classification === 'cointegrated'
                ? 'bg-emerald-50 text-emerald-700'
                : b.classification === 'inconclusive'
                  ? 'bg-amber-50 text-amber-800'
                  : 'bg-rose-50 text-rose-700';
            return (
              <span className={`inline-flex rounded px-1.5 py-0.5 font-mono text-[11px] font-medium ${badgeColor}`}>
                {b.fStatistic.toFixed(2)}
              </span>
            );
          },
        }),
      );
    }

    cols.push(
      columnHelper.accessor((row) => row.model.diagnostics.breuschGodfrey.pValue, {
        id: 'bgP',
        header: 'BG p',
        cell: (info) => {
          const p = info.getValue();
          return (
            <span className={`font-mono ${p <= filters.diagAlpha ? 'font-semibold text-rose-600' : 'text-slate-700'}`}>
              {Number.isFinite(p) ? p.toFixed(3) : 'NA'}
            </span>
          );
        },
      }),
      columnHelper.accessor((row) => (row.passedHardFilters ? 1 : 0), {
        id: 'status',
        header: 'Eligibility',
        cell: (info) => {
          const row = info.row.original;
          return row.passedHardFilters ? (
            <span className="inline-flex items-center gap-1 rounded bg-emerald-50 px-2 py-0.5 text-[11px] font-medium text-emerald-700">
              <CheckCircle2 className="h-3 w-3" /> Passed
            </span>
          ) : (
            <span
              className="inline-flex max-w-[220px] items-center gap-1 truncate text-[11px] text-rose-700"
              title={row.failureReasons.join('; ')}
            >
              <XCircle className="h-3 w-3 shrink-0" /> {row.failureReasons[0] ?? 'Failed'}
            </span>
          );
        },
      }),
    );

    return cols;
  }, [hasForecast, isArdlLongRun, filters.diagAlpha]);

  const table = useLegacyTable({
    data: currentRows,
    columns,
    state: {
      sorting,
      globalFilter,
    },
    onSortingChange: setSorting,
    onGlobalFilterChange: setGlobalFilter,
    globalFilterFn: (row, _columnId, filterValue) => {
      const q = String(filterValue).toLowerCase();
      return row.original.model.formula.toLowerCase().includes(q);
    },
    getCoreRowModel: getCoreRowModel(),
    getSortedRowModel: getSortedRowModel(),
    getFilteredRowModel: getFilteredRowModel(),
    getPaginationRowModel: getPaginationRowModel(),
    initialState: {
      pagination: { pageIndex: 0, pageSize: 15 },
    },
  });

  const handleExportSummary = () => {
    const csv = buildRankedSummaryCsv(runResult, ranked);
    const stamp = new Date().toISOString().slice(0, 10);
    triggerCsvDownload(`econometric_${runResult.family}_ranked_summary_${stamp}.csv`, csv);
  };

  return (
    <div className="space-y-6">
      {/* Category Tabs + Filter + Export Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 pb-3">
        <div className="flex flex-wrap gap-2 text-xs">
          <button
            type="button"
            onClick={() => setActiveTab('main')}
            className={`rounded-md px-3 py-1.5 font-semibold transition ${
              activeTab === 'main'
                ? 'bg-indigo-600 text-white'
                : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
            }`}
          >
            {isArdlLongRun ? 'Main Long-Run Ranking' : 'Main Eligible Ranking'} (
            {ranked.mainRanked.length})
          </button>

          {isArdlLongRun && (
            <>
              <button
                type="button"
                onClick={() => setActiveTab('inconclusive')}
                className={`rounded-md px-3 py-1.5 font-semibold transition ${
                  activeTab === 'inconclusive'
                    ? 'bg-amber-600 text-white'
                    : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
                }`}
              >
                Inconclusive Bounds ({ranked.inconclusive.length})
              </button>
              <button
                type="button"
                onClick={() => setActiveTab('no_cointegration')}
                className={`rounded-md px-3 py-1.5 font-semibold transition ${
                  activeTab === 'no_cointegration'
                    ? 'bg-rose-600 text-white'
                    : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
                }`}
              >
                No Cointegration ({ranked.noCointegration.length})
              </button>
            </>
          )}

          <button
            type="button"
            onClick={() => setActiveTab('failed')}
            className={`rounded-md px-3 py-1.5 font-semibold transition ${
              activeTab === 'failed'
                ? 'bg-slate-800 text-white'
                : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
            }`}
          >
            Failed Restrictions ({ranked.failedRestrictions.length})
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="relative">
            <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-400" />
            <input
              type="text"
              value={globalFilter}
              onChange={(e) => setGlobalFilter(e.target.value)}
              placeholder="Filter formula..."
              className="w-44 rounded-lg border border-slate-300 bg-white py-1.5 pl-8 pr-2.5 text-xs focus:border-indigo-500 focus:outline-none"
            />
          </div>

          <button
            type="button"
            disabled={ranked.mainRanked.length === 0}
            onClick={handleExportSummary}
            className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-300 bg-emerald-50 px-3 py-1.5 text-xs font-semibold text-emerald-800 transition hover:bg-emerald-100 disabled:cursor-not-allowed disabled:opacity-40"
          >
            <Download className="h-3.5 w-3.5" />
            Export Ranked Summary CSV ({ranked.mainRanked.length})
          </button>
        </div>
      </div>

      {/* Table */}
      {currentRows.length === 0 ? (
        <div className="rounded-lg border border-dashed border-slate-300 bg-slate-50 p-8 text-center text-xs text-slate-500">
          No models fall into this category under the current hard filters. Adjust any restriction above to re-evaluate instantaneously.
        </div>
      ) : (
        <>
          <div className="overflow-x-auto rounded-lg border border-slate-200">
            <table className="min-w-full divide-y divide-slate-200 text-xs">
              <thead className="bg-slate-50">
                {table.getHeaderGroups().map((hg) => (
                  <tr key={hg.id}>
                    {hg.headers.map((header) => (
                      <th
                        key={header.id}
                        onClick={header.column.getToggleSortingHandler()}
                        className="cursor-pointer select-none px-3 py-2.5 text-left font-semibold text-slate-600 hover:bg-slate-100"
                      >
                        <div className="inline-flex items-center gap-1">
                          {flexRender(header.column.columnDef.header, header.getContext())}
                          <ArrowUpDown className="h-3 w-3 text-slate-400" />
                        </div>
                      </th>
                    ))}
                  </tr>
                ))}
              </thead>
              <tbody className="divide-y divide-slate-100 bg-white">
                {table.getRowModel().rows.map((row) => {
                  const isSelected = selectedItem?.model.id === row.original.model.id;
                  return (
                    <tr
                      key={row.id}
                      onClick={() => setSelectedModelId(row.original.model.id)}
                      className={`cursor-pointer transition ${
                        isSelected
                          ? 'bg-indigo-50/80 ring-1 ring-inset ring-indigo-200'
                          : 'hover:bg-slate-50'
                      }`}
                    >
                      {row.getVisibleCells().map((cell) => (
                        <td key={cell.id} className="whitespace-nowrap px-3 py-2">
                          {flexRender(cell.column.columnDef.cell, cell.getContext())}
                        </td>
                      ))}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {/* Pagination Controls */}
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600">
            <span>
              Click any row to inspect coefficients, diagnostics, and charts · Showing{' '}
              <strong>{table.getRowModel().rows.length}</strong> of{' '}
              <strong>{table.getFilteredRowModel().rows.length}</strong>
            </span>

            <div className="flex items-center gap-2">
              <select
                value={table.getState().pagination.pageSize}
                onChange={(e) => table.setPageSize(Number(e.target.value))}
                className="rounded border border-slate-300 bg-white px-2 py-1 text-xs"
              >
                {[15, 30, 50, 100].map((size) => (
                  <option key={size} value={size}>
                    {size} / page
                  </option>
                ))}
              </select>

              <button
                type="button"
                disabled={!table.getCanPreviousPage()}
                onClick={() => table.previousPage()}
                className="rounded border border-slate-300 bg-white px-2.5 py-1 font-medium disabled:opacity-40"
              >
                Prev
              </button>
              <span>
                Page {table.getState().pagination.pageIndex + 1} of{' '}
                {Math.max(1, table.getPageCount())}
              </span>
              <button
                type="button"
                disabled={!table.getCanNextPage()}
                onClick={() => table.nextPage()}
                className="rounded border border-slate-300 bg-white px-2.5 py-1 font-medium disabled:opacity-40"
              >
                Next
              </button>
            </div>
          </div>
        </>
      )}

      {/* Selected Model Detail Inspector */}
      {selectedItem && (
        <ModelInspector
          item={selectedItem}
          runResult={runResult}
          normalizedWeights={ranked.normalizedWeights}
          filters={filters}
        />
      )}
    </div>
  );
}
