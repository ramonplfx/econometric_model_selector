import { Calendar, Database, FileSpreadsheet, Upload } from 'lucide-react';
import { useRef, type ChangeEvent, type DragEvent } from 'react';
import type { Dataset } from '../engine/types';
import type { ParsedTabularPreview } from '../utils/datasetParser';

interface DatasetUploadPanelProps {
  preview: ParsedTabularPreview | null;
  dataset: Dataset | null;
  selectedDateColumn: string | null;
  dateStart: string;
  dateEnd: string;
  parseError: string | null;
  onFileSelected: (file: File) => void;
  onSheetChange: (sheetName: string) => void;
  onDateColumnChange: (col: string | null) => void;
  onDateRangeChange: (start: string, end: string) => void;
  onLoadSample: () => void;
}

export function DatasetUploadPanel({
  preview,
  dataset,
  selectedDateColumn,
  dateStart,
  dateEnd,
  parseError,
  onFileSelected,
  onSheetChange,
  onDateColumnChange,
  onDateRangeChange,
  onLoadSample,
}: DatasetUploadPanelProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);

  const handleFileInput = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) onFileSelected(file);
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    const file = e.dataTransfer.files?.[0];
    if (file) onFileSelected(file);
  };

  return (
    <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <div className="rounded-lg bg-indigo-50 p-2 text-indigo-600">
            <FileSpreadsheet className="h-5 w-5" />
          </div>
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              1. Dataset Upload &amp; Sample Window
            </h2>
            <p className="text-xs text-slate-500">
              Upload CSV or Excel (.xlsx). All parsing and estimation run locally in your browser.
            </p>
          </div>
        </div>

        <button
          type="button"
          onClick={onLoadSample}
          className="inline-flex items-center gap-1.5 rounded-lg border border-indigo-200 bg-indigo-50 px-3 py-1.5 text-xs font-medium text-indigo-700 transition hover:bg-indigo-100"
        >
          <Database className="h-3.5 w-3.5" />
          Load Sample Macro Dataset
        </button>
      </div>

      <div
        onDragOver={(e) => e.preventDefault()}
        onDrop={handleDrop}
        onClick={() => inputRef.current?.click()}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => {
          if (e.key === 'Enter' || e.key === ' ') inputRef.current?.click();
        }}
        className="mt-4 flex cursor-pointer flex-col items-center justify-center rounded-lg border-2 border-dashed border-slate-300 bg-slate-50/70 px-6 py-6 text-center transition hover:border-indigo-400 hover:bg-indigo-50/30"
      >
        <Upload className="h-6 w-6 text-slate-400" />
        <p className="mt-2 text-sm font-medium text-slate-700">
          {preview ? (
            <>
              Loaded <span className="text-indigo-600">{preview.fileName}</span> — click or drop to replace
            </>
          ) : (
            'Click to browse or drag & drop a .csv or .xlsx file'
          )}
        </p>
        <p className="mt-1 text-xs text-slate-500">
          Rows stay strictly on your device (0 bytes sent over the network)
        </p>
        <input
          ref={inputRef}
          type="file"
          accept=".csv,.txt,.xlsx"
          onChange={handleFileInput}
          className="hidden"
        />
      </div>

      {parseError && (
        <div className="mt-3 rounded-lg border border-rose-200 bg-rose-50 px-4 py-2.5 text-xs text-rose-700">
          {parseError}
        </div>
      )}

      {preview && dataset && (
        <div className="mt-5 space-y-4">
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
            {preview.fileType === 'xlsx' && (
              <div>
                <label className="block text-xs font-medium text-slate-600">
                  Excel Sheet
                </label>
                <select
                  value={preview.activeSheet}
                  onChange={(e) => onSheetChange(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-sm"
                >
                  {preview.sheetNames.map((sheet) => (
                    <option key={sheet} value={sheet}>
                      {sheet}
                    </option>
                  ))}
                </select>
              </div>
            )}

            <div>
              <label className="block text-xs font-medium text-slate-600">
                Date / Time Index Column
              </label>
              <select
                value={selectedDateColumn ?? ''}
                onChange={(e) => onDateColumnChange(e.target.value || null)}
                className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-sm"
              >
                <option value="">None (row index order)</option>
                {preview.headers.map((h) => (
                  <option key={h} value={h}>
                    {h}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="flex items-center gap-1 text-xs font-medium text-slate-600">
                <Calendar className="h-3.5 w-3.5" /> Start Date (optional)
              </label>
              <input
                type="date"
                value={dateStart}
                disabled={!selectedDateColumn}
                onChange={(e) => onDateRangeChange(e.target.value, dateEnd)}
                className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-sm disabled:bg-slate-100 disabled:text-slate-400"
              />
            </div>

            <div>
              <label className="flex items-center gap-1 text-xs font-medium text-slate-600">
                <Calendar className="h-3.5 w-3.5" /> End Date (optional)
              </label>
              <input
                type="date"
                value={dateEnd}
                disabled={!selectedDateColumn}
                onChange={(e) => onDateRangeChange(dateStart, e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-sm disabled:bg-slate-100 disabled:text-slate-400"
              />
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-4 text-xs text-slate-600">
            <span>
              Rows: <strong className="text-slate-900">{dataset.rowCount}</strong>
            </span>
            <span>
              Numeric variables:{' '}
              <strong className="text-slate-900">{dataset.columnNames.length}</strong>
            </span>
            {dataset.dates && dataset.dates.length > 0 && (
              <span>
                Span:{' '}
                <strong className="text-slate-900">
                  {dataset.dates[0]} → {dataset.dates[dataset.dates.length - 1]}
                </strong>
              </span>
            )}
          </div>

          <div className="overflow-x-auto rounded-lg border border-slate-200">
            <table className="min-w-full divide-y divide-slate-200 text-xs">
              <thead className="bg-slate-50">
                <tr>
                  {dataset.dates && (
                    <th className="px-3 py-2 text-left font-semibold text-slate-600">
                      {selectedDateColumn}
                    </th>
                  )}
                  {dataset.columnNames.map((col) => (
                    <th key={col} className="px-3 py-2 text-right font-semibold text-slate-600">
                      {col}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 bg-white">
                {Array.from({ length: Math.min(5, dataset.rowCount) }, (_, r) => (
                  <tr key={r}>
                    {dataset.dates && (
                      <td className="whitespace-nowrap px-3 py-1.5 font-mono text-slate-600">
                        {dataset.dates[r]}
                      </td>
                    )}
                    {dataset.columnNames.map((col) => {
                      const val = dataset.columns[col][r];
                      return (
                        <td
                          key={col}
                          className="whitespace-nowrap px-3 py-1.5 text-right font-mono text-slate-800"
                        >
                          {Number.isFinite(val) ? val.toFixed(3) : 'NA'}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </section>
  );
}
