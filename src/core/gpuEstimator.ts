import type { FineTuneMethod, GPU, LoRAConfig, ModelConfig, Optimizer, Precision } from './types';
import { computeMemory } from './memory';
import { computeParams } from './params';
import { bytesPerParam } from './precision';
import { computeFlops } from './flops';

/**
 * "Will it fit?" search helpers and inference-throughput estimation.
 *
 * Memory as a function of batch size is exactly affine (no cross term), and
 * memory as a function of sequence length is affine when FlashAttention or
 * gradient checkpointing is on, but quadratic otherwise (the S×S attention
 * score matrix). Rather than special-case the formula shape, both maxima are
 * found by binary search over `computeMemory`, which is correct either way
 * and stays correct if the underlying formula changes.
 */

export interface FitScenario {
  config: ModelConfig;
  method: FineTuneMethod;
  lora: LoRAConfig;
  weightPrecision: Precision;
  optimizer: Optimizer;
  gradientCheckpointing: boolean;
  flashAttention: boolean;
  mode: 'training' | 'inference';
}

function fitsAt(scenario: FitScenario, batchSize: number, seqLen: number, capacityBytes: number): boolean {
  const mem = computeMemory({ ...scenario, batchSize, seqLen });
  return mem.totalBytes <= capacityBytes;
}

/** Largest integer batch size (at a fixed sequence length) that fits in `capacityBytes`. Returns 0 if even batch=1 doesn't fit. */
export function maxBatchSize(scenario: FitScenario, seqLen: number, capacityBytes: number, ceiling = 4096): number {
  if (!fitsAt(scenario, 1, seqLen, capacityBytes)) return 0;
  let lo = 1;
  let hi = ceiling;
  if (fitsAt(scenario, hi, seqLen, capacityBytes)) return hi;
  while (hi - lo > 1) {
    const mid = Math.floor((lo + hi) / 2);
    if (fitsAt(scenario, mid, seqLen, capacityBytes)) lo = mid;
    else hi = mid;
  }
  return lo;
}

/** Largest sequence length (at a fixed batch size) that fits in `capacityBytes`, rounded down to a multiple of 128. Returns 0 if even the shortest length doesn't fit. */
export function maxSequenceLength(scenario: FitScenario, batchSize: number, capacityBytes: number, ceiling = 1_048_576): number {
  const MIN_SEQ = 128;
  if (!fitsAt(scenario, batchSize, MIN_SEQ, capacityBytes)) return 0;
  let lo = MIN_SEQ;
  let hi = ceiling;
  if (fitsAt(scenario, batchSize, hi, capacityBytes)) return hi - (hi % 128);
  while (hi - lo > 128) {
    const mid = Math.floor((lo + hi) / 2 / 128) * 128;
    if (mid === lo) break;
    if (fitsAt(scenario, batchSize, mid, capacityBytes)) lo = mid;
    else hi = mid;
  }
  return lo;
}

export interface ThroughputEstimate {
  tokensPerSec: number;
  bound: 'memory' | 'compute';
  memoryBoundTokensPerSec: number;
  computeBoundTokensPerSec: number;
}

/**
 * Roofline-style inference throughput estimate for autoregressive decoding.
 *
 * Decoding one token streams every weight through the GPU once, so at small
 * batch sizes throughput is bounded by memory bandwidth: more batch reuses
 * the same weight stream, so memory-bound tokens/sec scales ~linearly with
 * batch. FLOPs per token stay roughly fixed per sequence regardless of batch
 * (B sequences → B× the FLOPs and B× the tokens), so the compute-bound
 * ceiling doesn't move with batch. The achieved throughput is the smaller of
 * the two — the same reasoning NVIDIA/MosaicML use for LLM inference sizing.
 */
export function estimateThroughput(
  cfg: ModelConfig,
  weightPrecision: Precision,
  gpu: GPU,
  batchSize: number,
  contextLen: number,
  utilization = 0.6,
): ThroughputEstimate {
  const weightBytes = computeParams(cfg).total * bytesPerParam(weightPrecision);
  const memoryBoundTokensPerSec = (gpu.bandwidthGBs * 1e9 * utilization * batchSize) / weightBytes;

  const flops = computeFlops({ config: cfg, seqLen: contextLen, batchSize: 1, datasetTokens: 0, epochs: 0 });
  const computeBoundTokensPerSec = (gpu.fp16TFLOPs * 1e12 * utilization) / flops.forwardFlopsPerToken;

  const tokensPerSec = Math.min(memoryBoundTokensPerSec, computeBoundTokensPerSec);
  return {
    tokensPerSec,
    bound: memoryBoundTokensPerSec <= computeBoundTokensPerSec ? 'memory' : 'compute',
    memoryBoundTokensPerSec,
    computeBoundTokensPerSec,
  };
}

export function gpuCapacityBytes(gpu: GPU): number {
  return gpu.memoryGB * 1024 ** 3;
}
