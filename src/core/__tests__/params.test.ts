import { describe, it, expect } from 'vitest';
import { computeParams } from '../params';
import { computeLoRA, DEFAULT_LORA } from '../lora';
import { MODEL_PRESETS, findModel } from '../models';

describe('parameter counting', () => {
  it('matches the published LLaMA-2 7B count (~6.74B)', () => {
    const llama = findModel('LLaMA-2 7B')!;
    const { total } = computeParams(llama);
    // Published: 6.738B. Allow 0.5% tolerance for architectural rounding.
    expect(total).toBeGreaterThan(6.7e9);
    expect(total).toBeLessThan(6.78e9);
  });

  it('matches GPT-2 small (~124M) with tied embeddings', () => {
    const gpt2 = findModel('GPT-2 Small (124M)')!;
    const { total } = computeParams(gpt2);
    expect(total).toBeGreaterThan(1.15e8);
    expect(total).toBeLessThan(1.3e8);
  });

  it('group totals sum to the reported total for every preset', () => {
    for (const m of MODEL_PRESETS) {
      const p = computeParams(m);
      const summed = Object.values(p.byGroup).reduce((a, b) => a + b, 0);
      expect(summed).toBe(p.total);
    }
  });
});

describe('LoRA math', () => {
  it('adds far fewer trainable params than the full model', () => {
    const llama = findModel('LLaMA-2 7B')!;
    const full = computeParams(llama).total;
    const { trainableParams } = computeLoRA(llama, DEFAULT_LORA);
    expect(trainableParams).toBeGreaterThan(0);
    // Attention-only rank-8 LoRA is well under 1% of the model.
    expect(trainableParams / full).toBeLessThan(0.01);
  });

  it('scales linearly with rank', () => {
    const llama = findModel('LLaMA-2 7B')!;
    const r8 = computeLoRA(llama, { ...DEFAULT_LORA, rank: 8 }).trainableParams;
    const r16 = computeLoRA(llama, { ...DEFAULT_LORA, rank: 16 }).trainableParams;
    expect(r16).toBeCloseTo(r8 * 2, -3);
  });
});
