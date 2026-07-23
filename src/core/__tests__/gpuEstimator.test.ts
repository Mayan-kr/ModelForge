import { describe, it, expect } from 'vitest';
import { maxBatchSize, maxSequenceLength, estimateThroughput, gpuCapacityBytes, type FitScenario } from '../gpuEstimator';
import { findModel } from '../models';
import { GPUS } from '../gpus';
import { DEFAULT_LORA } from '../lora';

describe('GPU fit search', () => {
  const smol = findModel('SmolLM2 135M')!;
  const llama70b = findModel('LLaMA-2 70B')!;

  const scenario: FitScenario = {
    config: smol,
    method: 'lora',
    lora: DEFAULT_LORA,
    weightPrecision: 'bf16',
    optimizer: 'adamw',
    gradientCheckpointing: false,
    flashAttention: true,
    mode: 'training',
  };

  it('a tiny model fits comfortably on a small GPU', () => {
    const rtx3060 = GPUS.find((g) => g.id === 'rtx3060')!;
    const maxBatch = maxBatchSize(scenario, 2048, gpuCapacityBytes(rtx3060));
    expect(maxBatch).toBeGreaterThan(1);
  });

  it('a 70B full fine-tune does not fit on a consumer GPU', () => {
    const rtx4090 = GPUS.find((g) => g.id === 'rtx4090')!;
    const fullScenario: FitScenario = { ...scenario, config: llama70b, method: 'full' };
    const maxBatch = maxBatchSize(fullScenario, 2048, gpuCapacityBytes(rtx4090));
    expect(maxBatch).toBe(0);
  });

  it('larger GPU memory never yields a smaller max batch (monotonic)', () => {
    const a100 = GPUS.find((g) => g.id === 'a100-40')!;
    const h100 = GPUS.find((g) => g.id === 'h100')!;
    const smallCap = maxBatchSize(scenario, 2048, gpuCapacityBytes(a100));
    const bigCap = maxBatchSize(scenario, 2048, gpuCapacityBytes(h100));
    expect(bigCap).toBeGreaterThanOrEqual(smallCap);
  });

  it('max sequence length is monotonic in available memory', () => {
    const a100 = GPUS.find((g) => g.id === 'a100-40')!;
    const h100 = GPUS.find((g) => g.id === 'h100')!;
    const smallCtx = maxSequenceLength(scenario, 1, gpuCapacityBytes(a100));
    const bigCtx = maxSequenceLength(scenario, 1, gpuCapacityBytes(h100));
    expect(bigCtx).toBeGreaterThanOrEqual(smallCtx);
  });
});

describe('Inference throughput estimate', () => {
  it('a higher-bandwidth GPU never yields lower throughput at batch=1', () => {
    const smol = findModel('SmolLM2 135M')!;
    const l4 = GPUS.find((g) => g.id === 'l4')!;
    const h100 = GPUS.find((g) => g.id === 'h100')!;
    const slow = estimateThroughput(smol, 'bf16', l4, 1, 2048);
    const fast = estimateThroughput(smol, 'bf16', h100, 1, 2048);
    expect(fast.tokensPerSec).toBeGreaterThanOrEqual(slow.tokensPerSec);
  });
});
