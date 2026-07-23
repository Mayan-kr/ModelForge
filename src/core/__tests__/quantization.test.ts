import { describe, it, expect } from 'vitest';
import { QUANT_SCHEMES } from '../quantization';
import { computeParams } from '../params';
import { findModel } from '../models';

describe('Quantization schemes', () => {
  const llama = findModel('LLaMA-2 7B')!;
  const totalParams = computeParams(llama).total;

  it('every scheme is smaller than fp32 and no larger than fp32', () => {
    const fp32 = QUANT_SCHEMES.find((s) => s.id === 'fp32')!;
    for (const s of QUANT_SCHEMES) {
      expect(s.bytesPerParam).toBeLessThanOrEqual(fp32.bytesPerParam);
    }
  });

  it('fp16 and bf16 occupy the same memory', () => {
    const fp16 = QUANT_SCHEMES.find((s) => s.id === 'fp16')!;
    const bf16 = QUANT_SCHEMES.find((s) => s.id === 'bf16')!;
    expect(fp16.bytesPerParam).toBe(bf16.bytesPerParam);
  });

  it('4-bit schemes (int4/gptq/awq) all occupy the same 0.5 bytes/param', () => {
    for (const id of ['int4', 'gptq', 'awq']) {
      const s = QUANT_SCHEMES.find((x) => x.id === id)!;
      expect(s.bytesPerParam).toBe(0.5);
    }
  });

  it('computed model memory scales down monotonically as bits decrease', () => {
    const sorted = [...QUANT_SCHEMES].sort((a, b) => b.bits - a.bits);
    for (let i = 1; i < sorted.length; i++) {
      const prevBytes = totalParams * sorted[i - 1].bytesPerParam;
      const curBytes = totalParams * sorted[i].bytesPerParam;
      expect(curBytes).toBeLessThanOrEqual(prevBytes);
    }
  });

  it('GPTQ and AWQ retain more accuracy than naive INT4 at the same bit-width', () => {
    const int4 = QUANT_SCHEMES.find((s) => s.id === 'int4')!;
    const gptq = QUANT_SCHEMES.find((s) => s.id === 'gptq')!;
    const awq = QUANT_SCHEMES.find((s) => s.id === 'awq')!;
    expect(gptq.relativeAccuracy).toBeGreaterThan(int4.relativeAccuracy);
    expect(awq.relativeAccuracy).toBeGreaterThan(int4.relativeAccuracy);
  });
});
