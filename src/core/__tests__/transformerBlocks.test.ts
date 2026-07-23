import { describe, it, expect } from 'vitest';
import { buildBlocks } from '../transformerBlocks';
import { computeParams } from '../params';
import { MODEL_PRESETS, findModel } from '../models';

describe('transformer block decomposition', () => {
  it('block params sum to the exact total for every preset, including bias-using models', () => {
    for (const m of MODEL_PRESETS) {
      const blocks = buildBlocks(m);
      const summed = blocks.reduce((s, b) => s + b.params, 0);
      const total = computeParams(m).total;
      expect(summed).toBe(total);
    }
  });

  it('a bias-using model (GPT-2) actually exercises the bias terms', () => {
    const gpt2 = findModel('GPT-2 Small (124M)')!;
    expect(gpt2.useBias).toBe(true);
    const blocks = buildBlocks(gpt2);
    const attn = blocks.find((b) => b.id === 'attention')!;
    const mlp = blocks.find((b) => b.id === 'mlp')!;
    // Without bias terms, attention would be L·2h² = 12·2·768² = 14,155,776.
    expect(attn.params).toBeGreaterThan(12 * 2 * 768 * 768);
    // Without bias terms, mlp would be L·2·h·d_ff = 12·2·768·3072.
    expect(mlp.params).toBeGreaterThan(12 * 2 * 768 * 3072);
  });

  it("the head block's FLOPs are counted even when embeddings are tied", () => {
    const gpt2 = findModel('GPT-2 Small (124M)')!;
    expect(gpt2.tieEmbeddings).toBe(true);
    const head = buildBlocks(gpt2).find((b) => b.id === 'head')!;
    expect(head.params).toBe(0); // tied -> no new storage
    expect(head.flopsPerToken).toBe(2 * gpt2.vocabSize * gpt2.hiddenSize); // but compute still happens
  });
});
