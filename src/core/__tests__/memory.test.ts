import { describe, it, expect } from 'vitest';
import { computeMemory } from '../memory';
import { computeParams } from '../params';
import { DEFAULT_LORA } from '../lora';
import { findModel } from '../models';
import { bytesPerParam } from '../precision';

describe('memory calculator', () => {
  const llama = findModel('LLaMA-2 7B')!;
  const totalParams = computeParams(llama).total;
  const base = {
    config: llama,
    lora: DEFAULT_LORA,
    optimizer: 'adamw' as const,
    batchSize: 1,
    seqLen: 2048,
    gradientCheckpointing: false,
    flashAttention: true,
    mode: 'training' as const,
  };

  it('full FT costs more VRAM than LoRA, which costs more than QLoRA', () => {
    const full = computeMemory({ ...base, method: 'full', weightPrecision: 'bf16' });
    const lora = computeMemory({ ...base, method: 'lora', weightPrecision: 'bf16' });
    const qlora = computeMemory({ ...base, method: 'qlora', weightPrecision: 'int4' });
    expect(full.totalBytes).toBeGreaterThan(lora.totalBytes);
    expect(lora.totalBytes).toBeGreaterThan(qlora.totalBytes);
  });

  it('QLoRA weight bytes are base·0.5B + adapter·2B with no subtraction artifact', () => {
    const mem = computeMemory({ ...base, method: 'qlora', weightPrecision: 'int4' });
    const trainableParams = mem.trainableParams;
    const weights = mem.buckets.find((b) => b.key === 'weights')!;
    const expected = totalParams * bytesPerParam('int4') + trainableParams * bytesPerParam('bf16');
    expect(weights.bytes).toBeCloseTo(expected, 0);
  });

  it('QLoRA optimizer bucket includes the fp32 master-weight term, matching plain LoRA', () => {
    const lora = computeMemory({ ...base, method: 'lora', weightPrecision: 'bf16' });
    const qlora = computeMemory({ ...base, method: 'qlora', weightPrecision: 'int4' });
    const loraOpt = lora.buckets.find((b) => b.key === 'optimizer')!;
    const qloraOpt = qlora.buckets.find((b) => b.key === 'optimizer')!;
    // Same trainable param count (same LoRA config/model) -> same optimizer bytes,
    // regardless of the base model's precision.
    expect(qloraOpt.bytes).toBeCloseTo(loraOpt.bytes, 0);
    // AdamW (8B) + fp32 master (4B) = 12 bytes per trainable param.
    expect(qloraOpt.bytes).toBeCloseTo(qlora.trainableParams * 12, 0);
  });

  it('full-precision (fp32) full fine-tuning charges no master-weight bytes', () => {
    const mem = computeMemory({ ...base, method: 'full', weightPrecision: 'fp32' });
    const opt = mem.buckets.find((b) => b.key === 'optimizer')!;
    // No mixed precision -> no separate fp32 master copy, just AdamW's 8B state.
    expect(opt.bytes).toBeCloseTo(mem.trainableParams * 8, 0);
  });

  it('inference mode produces a KV-cache bucket instead of gradients/optimizer/activations', () => {
    const mem = computeMemory({ ...base, method: 'lora', weightPrecision: 'bf16', mode: 'inference' });
    const keys = mem.buckets.map((b) => b.key);
    expect(keys).toContain('kvcache');
    expect(keys).not.toContain('gradients');
    expect(keys).not.toContain('optimizer');
    expect(keys).not.toContain('activations');
  });

  it('trainable percent is far lower for LoRA than full fine-tuning', () => {
    const full = computeMemory({ ...base, method: 'full', weightPrecision: 'bf16' });
    const lora = computeMemory({ ...base, method: 'lora', weightPrecision: 'bf16' });
    expect(full.trainablePercent).toBeCloseTo(100, 0);
    expect(lora.trainablePercent).toBeLessThan(1);
  });
});
