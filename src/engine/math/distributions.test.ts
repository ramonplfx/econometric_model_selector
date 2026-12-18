import { describe, expect, it } from 'vitest';
import { pchisq, pf, pnorm, pt, twoSidedTPValue } from './distributions';

describe('statistical distributions vs R 4.2.1', () => {
  it('matches R two-sided pt() to 1e-10', () => {
    expect(twoSidedTPValue(2.5, 9)).toBeCloseTo(3.386182768299e-02, 10);
    expect(twoSidedTPValue(-2.5, 9)).toBeCloseTo(3.386182768299e-02, 10);
    expect(pt(0, 10)).toBe(0.5);
    expect(pt(-2.5, 9) * 2).toBeCloseTo(3.386182768299e-02, 10);
  });

  it('matches R pf(..., lower.tail = FALSE) to 1e-10', () => {
    expect(pf(4.2, 3, 18, false)).toBeCloseTo(2.035447512022e-02, 10);
    expect(pf(4.2, 3, 18, true)).toBeCloseTo(1 - 2.035447512022e-02, 10);
  });

  it('matches R pchisq(..., lower.tail = FALSE) to 1e-10', () => {
    expect(pchisq(11.07, 5, false)).toBeCloseTo(5.000961862241e-02, 10);
    expect(pchisq(0, 5, false)).toBe(1);
  });

  it('matches R pnorm() to 1e-10', () => {
    expect(pnorm(-1.96)).toBeCloseTo(2.499789514822e-02, 10);
    expect(pnorm(1.96, false)).toBeCloseTo(2.499789514822e-02, 10);
    expect(pnorm(0)).toBe(0.5);
  });
});
