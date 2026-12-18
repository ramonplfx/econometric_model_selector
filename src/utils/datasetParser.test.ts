import { describe, expect, it } from 'vitest';
import { buildDatasetFromPreview } from './datasetParser';
import { createSampleMacroPreview } from './sampleDataset';

describe('datasetParser and sample macro dataset', () => {
  it('builds a valid Dataset with detected date index from sample preview', () => {
    const preview = createSampleMacroPreview();
    expect(preview.detectedDateColumn).toBe('fecha');

    const ds = buildDatasetFromPreview(preview, preview.detectedDateColumn);
    expect(ds.rowCount).toBe(100);
    expect(ds.dates?.length).toBe(100);
    expect(ds.dates?.[0]).toBe('2015-01-01');
    expect(ds.columnNames).toEqual(['tpp_pym', 'tpm', 'igae', 'embi', 'imor']);
    expect(ds.columns.tpp_pym.length).toBe(100);
  });

  it('handles missing values (NA / blank) as NaN cleanly', () => {
    const ds = buildDatasetFromPreview(
      {
        fileName: 'test.csv',
        fileType: 'csv',
        sheetNames: ['CSV'],
        activeSheet: 'CSV',
        headers: ['fecha', 'y', 'x1'],
        rawRows: [
          ['2020-01-01', 10.5, '1,200.5'],
          ['2020-02-01', 'NA', 1300],
          ['2020-03-01', 11.2, ''],
        ],
        detectedDateColumn: 'fecha',
      },
      'fecha',
    );
    expect(ds.columns.y[0]).toBe(10.5);
    expect(Number.isNaN(ds.columns.y[1])).toBe(true);
    expect(ds.columns.x1[0]).toBe(1200.5);
    expect(Number.isNaN(ds.columns.x1[2])).toBe(true);
  });
});
