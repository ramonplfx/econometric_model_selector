import { describe, expect, it } from 'vitest';
import { fitOls } from './olsCore';

describe('fitOls vs R 4.2.1 stats::lm', () => {
  const y = new Float64Array([
    10.2, 11.5, 12.1, 11.8, 13.4, 14.0, 14.9, 15.2, 16.1, 16.8, 17.5, 18.2,
  ]);
  const x1 = new Float64Array([
    1.0, 1.4, 1.8, 1.6, 2.2, 2.5, 2.9, 3.1, 3.4, 3.8, 4.1, 4.5,
  ]);
  const x2 = new Float64Array([
    5.2, 4.9, 5.5, 6.1, 5.8, 6.4, 6.0, 6.7, 7.1, 6.9, 7.4, 7.8,
  ]);

  it('reproduces coefficients, SEs, t-stats, p-values, R2, F, logLik, AIC, and BIC', () => {
    const res = fitOls([x1, x2], y, ['x1', 'x2']);

    expect(res.isRankDeficient).toBe(false);
    expect(res.n).toBe(12);
    expect(res.kCoef).toBe(3);
    expect(res.dfModel).toBe(2);
    expect(res.dfResidual).toBe(9);

    const expectedCoefs = [8.683472178053, 2.362789313276, -0.116355685428];
    const expectedSes = [0.728764551461, 0.131962899361, 0.166224700929];
    const expectedTs = [11.915332819968, 17.904951503101, -0.69999034306];
    const expectedPs = [8.178407645683e-7, 2.403882339493e-8, 5.016247886274e-1];

    res.coefficients.forEach((c, idx) => {
      expect(c.estimate).toBeCloseTo(expectedCoefs[idx], 9);
      expect(c.stdError).toBeCloseTo(expectedSes[idx], 9);
      expect(c.tStat).toBeCloseTo(expectedTs[idx], 8);
      expect(c.pValue).toBeCloseTo(expectedPs[idx], 9);
    });

    expect(res.r2).toBeCloseTo(0.996401523168, 10);
    expect(res.adjR2).toBeCloseTo(0.995601861649, 10);
    expect(res.sigma).toBeCloseTo(0.170550152554, 10);
    expect(res.fStatistic).toBeCloseTo(1246.029101505045, 7);
    expect(res.fPValue).toBeCloseTo(1.005852267687e-11, 13);
    expect(res.logLik).toBeCloseTo(5.923540543874, 10);
    expect(res.aic).toBeCloseTo(-3.847081087747, 10);
    expect(res.bic).toBeCloseTo(-1.907454488595, 10);
  });

  it('detects exact collinearity cleanly without crashing', () => {
    const x2Collinear = new Float64Array(x1.length);
    for (let i = 0; i < x1.length; i++) {
      x2Collinear[i] = 2 * x1[i] + 3;
    }
    const res = fitOls([x1, x2Collinear], y, ['x1', 'x2_collinear']);
    expect(res.isRankDeficient).toBe(true);
    expect(res.vcov).toBeNull();
  });

  it('remains accurate under high multicollinearity / large offset (QR vs normal equations)', () => {
    const base = new Float64Array([1e6 + 1, 1e6 + 2, 1e6 + 3, 1e6 + 4, 1e6 + 5, 1e6 + 6]);
    const resp = new Float64Array([3, 5, 7, 9, 11, 13]);
    const res = fitOls([base], resp, ['base']);
    expect(res.isRankDeficient).toBe(false);
    expect(res.coefficients[1].estimate).toBeCloseTo(2.0, 7);
    expect(res.coefficients[0].estimate).toBeCloseTo(1 - 2e6, 1);
  });
});
