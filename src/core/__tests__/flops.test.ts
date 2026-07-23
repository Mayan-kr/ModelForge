import { describe, it, expect } from 'vitest';
import { computeFlops, estimateCloudCostUSD, estimateEnergyKWh, estimateTrainingHours } from '../flops';
import { findModel } from '../models';
import { GPUS } from '../gpus';

describe('FLOPs calculator', () => {
  const llama = findModel('LLaMA-2 7B')!;

  it('backward is exactly 2x forward, training is forward+backward', () => {
    const flops = computeFlops({ config: llama, seqLen: 2048, batchSize: 1, datasetTokens: 0, epochs: 0 });
    expect(flops.backwardFlopsPerToken).toBeCloseTo(2 * flops.forwardFlopsPerToken, -3);
    expect(flops.trainFlopsPerToken).toBeCloseTo(flops.forwardFlopsPerToken + flops.backwardFlopsPerToken, -3);
  });

  it('scales total training FLOPs linearly with dataset tokens and epochs', () => {
    const a = computeFlops({ config: llama, seqLen: 2048, batchSize: 1, datasetTokens: 1_000_000, epochs: 1 });
    const b = computeFlops({ config: llama, seqLen: 2048, batchSize: 1, datasetTokens: 2_000_000, epochs: 1 });
    expect(b.totalTrainFlops).toBeCloseTo(2 * a.totalTrainFlops, -3);
  });

  it('produces a plausible training-hours estimate on an A100', () => {
    const flops = computeFlops({ config: llama, seqLen: 2048, batchSize: 8, datasetTokens: 100_000_000, epochs: 3 });
    const a100 = GPUS.find((g) => g.id === 'a100-80')!;
    const hours = estimateTrainingHours(flops.totalTrainFlops, a100.fp16TFLOPs, 0.4);
    expect(hours).toBeGreaterThan(0);
    expect(hours).toBeLessThan(1000); // sanity bound — should not take years for 300M tokens on an A100
  });

  it('energy scales linearly with hours and GPU TDP', () => {
    const h100 = GPUS.find((g) => g.id === 'h100')!;
    expect(estimateEnergyKWh(10, h100)).toBeCloseTo((h100.tdpWatts / 1000) * 10, 5);
    expect(estimateCloudCostUSD(10, h100)).toBeCloseTo(10 * h100.usdPerHour, 5);
  });

  it('counts the LM head matmul even when embeddings are tied', () => {
    // GPT-2 ties its embeddings, so params.total has no separate 'head' entry.
    // The head still performs a real V×H matmul at runtime; FLOPs must reflect that.
    const gpt2 = findModel('GPT-2 Small (124M)')!;
    expect(gpt2.tieEmbeddings).toBe(true);
    const flops = computeFlops({ config: gpt2, seqLen: 1024, batchSize: 1, datasetTokens: 0, epochs: 0 });
    const headFlopsPerToken = 2 * gpt2.vocabSize * gpt2.hiddenSize;
    // matmulFlopsPerToken (2·N) must be at least the head's own contribution.
    const matmulFlopsPerToken = flops.forwardFlopsPerToken - flops.attentionFlopsPerToken;
    expect(matmulFlopsPerToken).toBeGreaterThanOrEqual(headFlopsPerToken);
  });
});
