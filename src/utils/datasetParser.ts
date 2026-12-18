import Papa from 'papaparse';
import readXlsxFile, { readSheet } from 'read-excel-file/browser';
import type { Dataset } from '../engine/types';

export interface ParsedTabularPreview {
  fileName: string;
  fileType: 'csv' | 'xlsx';
  sheetNames: string[];
  activeSheet: string;
  headers: string[];
  /** Raw string/number/Date rows before numeric conversion. */
  rawRows: unknown[][];
  detectedDateColumn: string | null;
}

function normalizeCellDate(value: unknown): string | null {
  if (value instanceof Date && !Number.isNaN(value.getTime())) {
    return value.toISOString().slice(0, 10);
  }
  if (typeof value === 'string') {
    const trimmed = value.trim();
    if (!trimmed) return null;
    if (/^\d{4}-\d{2}-\d{2}/.test(trimmed)) return trimmed.slice(0, 10);
    if (/^\d{4}\/\d{2}\/\d{2}/.test(trimmed)) return trimmed.slice(0, 10).replace(/\//g, '-');
    const dmy = trimmed.match(/^(\d{2})[/-](\d{2})[/-](\d{4})$/);
    if (dmy) return `${dmy[3]}-${dmy[2]}-${dmy[1]}`;
  }
  return null;
}

function parseNumericCell(value: unknown): number {
  if (typeof value === 'number') {
    return Number.isFinite(value) ? value : NaN;
  }
  if (typeof value === 'string') {
    const trimmed = value.trim();
    if (!trimmed || /^(na|nan|null|n\/a|-|\s*)$/i.test(trimmed)) {
      return NaN;
    }
    const cleaned = trimmed.replace(/,/g, '');
    const num = Number(cleaned);
    return Number.isFinite(num) ? num : NaN;
  }
  return NaN;
}

function detectDateColumn(headers: string[], rawRows: unknown[][]): string | null {
  if (rawRows.length === 0) return null;
  const sampleCount = Math.min(10, rawRows.length);

  for (let colIdx = 0; colIdx < headers.length; colIdx++) {
    const name = headers[colIdx].toLowerCase();
    const nameLooksLikeDate =
      name.includes('fecha') ||
      name.includes('date') ||
      name === 'period' ||
      name === 'periodo' ||
      name === 'time';

    let validDates = 0;
    for (let r = 0; r < sampleCount; r++) {
      if (normalizeCellDate(rawRows[r]?.[colIdx]) !== null) {
        validDates++;
      }
    }
    if (validDates >= Math.ceil(sampleCount * 0.7) || (nameLooksLikeDate && validDates > 0)) {
      return headers[colIdx];
    }
  }
  return null;
}

export async function inspectUploadedFile(file: File): Promise<ParsedTabularPreview> {
  const lower = file.name.toLowerCase();
  if (lower.endsWith('.csv') || lower.endsWith('.txt')) {
    const text = await file.text();
    const parsed = Papa.parse<unknown[]>(text, {
      skipEmptyLines: 'greedy',
      dynamicTyping: true,
    });
    const rows = parsed.data;
    if (rows.length < 2) {
      throw new Error('CSV file must include a header row and at least one data row.');
    }
    const headers = rows[0].map((h, i) => String(h ?? `col_${i + 1}`).trim() || `col_${i + 1}`);
    const rawRows = rows.slice(1);
    return {
      fileName: file.name,
      fileType: 'csv',
      sheetNames: ['CSV'],
      activeSheet: 'CSV',
      headers,
      rawRows,
      detectedDateColumn: detectDateColumn(headers, rawRows),
    };
  }

  if (lower.endsWith('.xlsx')) {
    const sheets = await readXlsxFile(file);
    if (sheets.length === 0) {
      throw new Error('Excel workbook contains no readable sheets.');
    }
    const sheetNames = sheets.map((s) => s.sheet);
    const first = sheets[0];
    if (first.data.length < 2) {
      throw new Error(
        `Sheet "${first.sheet}" must include a header row and at least one data row.`,
      );
    }
    const headers = first.data[0].map(
      (h, i) => String(h ?? `col_${i + 1}`).trim() || `col_${i + 1}`,
    );
    const rawRows = first.data.slice(1);
    return {
      fileName: file.name,
      fileType: 'xlsx',
      sheetNames,
      activeSheet: first.sheet,
      headers,
      rawRows,
      detectedDateColumn: detectDateColumn(headers, rawRows),
    };
  }

  throw new Error('Unsupported file type. Please upload a .csv or .xlsx file.');
}

export async function readExcelSheetPreview(
  file: File,
  sheetNames: string[],
  sheetName: string,
): Promise<ParsedTabularPreview> {
  const rows = await readSheet(file, sheetName);
  if (rows.length < 2) {
    throw new Error(`Sheet "${sheetName}" must include a header row and at least one data row.`);
  }
  const headers = rows[0].map((h, i) => String(h ?? `col_${i + 1}`).trim() || `col_${i + 1}`);
  const rawRows = rows.slice(1);
  return {
    fileName: file.name,
    fileType: 'xlsx',
    sheetNames,
    activeSheet: sheetName,
    headers,
    rawRows,
    detectedDateColumn: detectDateColumn(headers, rawRows),
  };
}

export function buildDatasetFromPreview(
  preview: ParsedTabularPreview,
  dateColumn: string | null,
): Dataset {
  const rowCount = preview.rawRows.length;
  const dateIdx = dateColumn ? preview.headers.indexOf(dateColumn) : -1;

  const dates: string[] | undefined =
    dateIdx >= 0
      ? preview.rawRows.map((row, idx) => {
          const parsed = normalizeCellDate(row[dateIdx]);
          return parsed ?? String(row[dateIdx] ?? `row_${idx + 1}`);
        })
      : undefined;

  const columnNames: string[] = [];
  const columns: Record<string, Float64Array> = {};

  preview.headers.forEach((header, colIdx) => {
    if (colIdx === dateIdx) return;
    const arr = new Float64Array(rowCount);
    let finiteCount = 0;
    for (let r = 0; r < rowCount; r++) {
      const num = parseNumericCell(preview.rawRows[r]?.[colIdx]);
      arr[r] = num;
      if (Number.isFinite(num)) finiteCount++;
    }
    if (finiteCount > 0) {
      columnNames.push(header);
      columns[header] = arr;
    }
  });

  if (columnNames.length < 2) {
    throw new Error('Dataset must contain at least 2 numeric columns.');
  }

  return {
    columnNames,
    dates,
    columns,
    rowCount,
  };
}
