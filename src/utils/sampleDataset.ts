import type { ParsedTabularPreview } from './datasetParser';

/**
 * Generates a deterministic monthly macro-financial sample preview (2015-01 to 2023-04,
 * 100 observations) with cointegrated policy rate pass-through, activity, and risk spreads
 * so users can explore both OLS and ARDL Long-Run workflows immediately.
 */
export function createSampleMacroPreview(): ParsedTabularPreview {
  const n = 100;
  const headers = ['fecha', 'tpp_pym', 'tpm', 'igae', 'embi', 'imor'];
  const rawRows: unknown[][] = [];

  let seed = 202604;
  const randn = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    const u1 = Math.max(1e-9, seed / 4294967296);
    seed = (seed * 1664525 + 1013904223) >>> 0;
    const u2 = seed / 4294967296;
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  };

  let tpm = 4.5;
  let igae = 100.0;
  let embi = 210.0;
  let imor = 2.4;
  let tpp = 8.0 + 0.85 * tpm + 0.008 * embi;

  const startYear = 2015;
  const startMonth = 0; // Jan

  for (let t = 0; t < n; t++) {
    const dt = new Date(Date.UTC(startYear, startMonth + t, 1));
    const fecha = dt.toISOString().slice(0, 10);

    if (t > 0) {
      tpm = Math.max(2.0, tpm + 0.03 + randn() * 0.25);
      igae = igae + 0.12 + randn() * 0.65;
      embi = Math.max(120, embi + randn() * 8.0);
      imor = Math.max(1.2, imor + randn() * 0.12);
      tpp =
        1.1 +
        0.58 * tpp +
        0.38 * tpm +
        0.004 * embi -
        0.015 * igae +
        0.18 * imor +
        randn() * 0.14;
    }

    rawRows.push([
      fecha,
      Number(tpp.toFixed(4)),
      Number(tpm.toFixed(4)),
      Number(igae.toFixed(4)),
      Number(embi.toFixed(2)),
      Number(imor.toFixed(4)),
    ]);
  }

  return {
    fileName: 'sample_macro_passthrough.csv',
    fileType: 'csv',
    sheetNames: ['CSV'],
    activeSheet: 'CSV',
    headers,
    rawRows,
    detectedDateColumn: 'fecha',
  };
}
