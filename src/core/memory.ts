import type {
  FineTuneMethod,
  LoRAConfig,
  ModelConfig,
  Optimizer,
  Precision,
} from './types';
import { bytesPerParam } from './precision';
import { computeParams, kvProjectionDim } from './params';
import { computeLoRA } from './lora';

/**
 * VRAM estimation for training and inference.
 *
 * Total memory is the sum of a handful of independent buckets. Each is derived
 * from first principles so the UI can show *why* a number is what it is:
 *
 *   weights      = P_total · bytes(weight precision)
 *   gradients    = P_trainable · bytes(grad)
 *   optimizer    = P_trainable · (optimizer state bytes + master-weight bytes)
 *   activations  = f(batch, seq, layers, hidden, d_ff, heads)   [training only]
 *   kv_cache     = 2 · L · batch · seq · d_kv · bytes            [inference]
 *   overhead     = fixed CUDA context + fragmentation fraction
 */

/** Empirical constants for the activation model, named so nothing is magic. */
const ACT = {
  /** Number of hidden-width (s·b·h) tensors stored per block for the backward pass. */
  hiddenTensorsPerLayer: 10,
  /** Number of FFN-width (s·b·d_ff) tensors stored per block. */
  ffTensorsPerLayer: 2,
  /** CUDA context + kernels + fragmentation, a fixed floor in bytes (~0.8 GB). */
  fixedOverheadBytes: 0.8 * 1024 ** 3,
  /** Fraction of the working set lost to allocator fragmentation. */
  fragmentationFraction: 0.05,
};

/** Optimizer state bytes per *trainable* parameter (excludes master weights). */
export const OPTIMIZER_STATE_BYTES: Record<Optimizer, number> = {
  adamw: 8, // first + second moment, both FP32 (4 + 4)
  adam8bit: 2, // 8-bit quantized moments (1 + 1)
  sgd: 0, // stateless
  sgd_momentum: 4, // single FP32 momentum buffer
  adafactor: 4, // factored second moment ≈ one FP32 buffer
};

export const OPTIMIZER_LABELS: Record<Optimizer, string> = {
  adamw: 'AdamW (fp32 states)',
  adam8bit: '8-bit Adam (bitsandbytes)',
  sgd: 'SGD',
  sgd_momentum: 'SGD + momentum',
  adafactor: 'Adafactor',
};

export interface MemoryInput {
  config: ModelConfig;
  method: FineTuneMethod;
  lora: LoRAConfig;
  /** Storage precision of the (base) weights. */
  weightPrecision: Precision;
  optimizer: Optimizer;
  batchSize: number;
  seqLen: number;
  gradientCheckpointing: boolean;
  /** FlashAttention avoids materializing the s×s score matrix. */
  flashAttention: boolean;
  mode: 'training' | 'inference';
}

export interface MemoryBucket {
  key: string;
  label: string;
  bytes: number;
  formula: string;
  detail: string;
}

export interface MemoryBreakdown {
  buckets: MemoryBucket[];
  totalBytes: number;
  totalParams: number;
  trainableParams: number;
  trainablePercent: number;
}

/**
 * Size of the artifact you'd actually distribute after training.
 *
 * Full fine-tuning ships the entire model. Every PEFT method here ships only
 * the adapter delta — the base model is assumed already deployed — so this
 * is `trainableParams · bytesPerParam(precision)`.
 */
export function deploymentBytes(
  cfg: ModelConfig,
  method: FineTuneMethod,
  lora: LoRAConfig,
  precision: Precision = 'fp16',
): number {
  const totalParams = computeParams(cfg).total;
  const trainable = trainableParamCount(cfg, method, lora);
  const params = method === 'full' ? totalParams : trainable;
  return params * bytesPerParam(precision);
}

/** Trainable-parameter count for each fine-tuning method. */
export function trainableParamCount(
  cfg: ModelConfig,
  method: FineTuneMethod,
  lora: LoRAConfig,
): number {
  const params = computeParams(cfg);
  const dKV = kvProjectionDim(cfg);
  switch (method) {
    case 'full':
      return params.total;
    case 'lora':
    case 'qlora':
    case 'adalora':
      return computeLoRA(cfg, lora).trainableParams;
    case 'ia3':
      // IA³ learns 3 rescaling vectors per layer (k, v, and FFN inner).
      return cfg.numLayers * (dKV + dKV + cfg.intermediateSize);
    case 'prefix':
      // Prefix tuning: virtual key/value vectors prepended at every layer.
      // Approximate with 20 virtual tokens across K and V.
      return cfg.numLayers * 2 * 20 * dKV;
    case 'prompt':
      // Prompt tuning: soft tokens at the input only (20 virtual tokens).
      return 20 * cfg.hiddenSize;
    default:
      return 0;
  }
}

function weightBytesFor(
  method: FineTuneMethod,
  weightPrecision: Precision,
  totalParams: number,
  trainableParams: number,
): { bytes: number; formula: string; detail: string } {
  // QLoRA freezes the base weights in 4-bit; adapters are new, additional
  // parameters kept in bf16 — not carved out of the base, so no subtraction.
  if (method === 'qlora') {
    const baseBytes = totalParams * bytesPerParam('int4');
    const adapterBytes = trainableParams * bytesPerParam('bf16');
    return {
      bytes: baseBytes + adapterBytes,
      formula: 'P_base · 0.5B + P_adapter · 2B',
      detail: 'Frozen base quantized to NF4 (4-bit); LoRA adapters kept in bf16.',
    };
  }
  const b = bytesPerParam(weightPrecision);
  return {
    bytes: totalParams * b,
    formula: `P_total · ${b}B`,
    detail: `All ${(totalParams / 1e9).toFixed(2)}B weights stored at ${weightPrecision}.`,
  };
}

/** Activation memory during a training forward/backward pass. */
function activationBytes(input: MemoryInput): { bytes: number; formula: string; detail: string } {
  const { config: cfg, batchSize: b, seqLen: s, gradientCheckpointing, flashAttention } = input;
  const h = cfg.hiddenSize;
  const dff = cfg.intermediateSize;
  const L = cfg.numLayers;
  const nH = cfg.numAttentionHeads;
  const actBytes = 2; // activations cached in 16-bit during mixed-precision training

  if (gradientCheckpointing) {
    // Only the block inputs (one s·b·h tensor per layer) are checkpointed;
    // each block's internals are recomputed on the backward pass.
    const bytes = L * s * b * h * actBytes;
    return {
      bytes,
      formula: 'L · s · b · h · 2B',
      detail: 'Gradient checkpointing: only per-block inputs are stored, internals recomputed.',
    };
  }

  const hidden = ACT.hiddenTensorsPerLayer * s * b * h;
  const ff = ACT.ffTensorsPerLayer * s * b * dff;
  // Attention score matrix s×s per head — skipped when FlashAttention is on.
  const scores = flashAttention ? 0 : s * s * b * nH;
  const perLayer = (hidden + ff + scores) * actBytes;
  return {
    bytes: perLayer * L,
    formula: flashAttention
      ? 'L · (10·sbh + 2·sb·d_ff) · 2B'
      : 'L · (10·sbh + 2·sb·d_ff + sb·n_h·s) · 2B',
    detail: flashAttention
      ? 'FlashAttention avoids materializing the s×s scores, saving the quadratic term.'
      : 'Includes the quadratic s×s attention-score matrix (no FlashAttention).',
  };
}

/** KV cache for autoregressive inference. */
function kvCacheBytes(input: MemoryInput): { bytes: number; formula: string; detail: string } {
  const { config: cfg, batchSize: b, seqLen: s, weightPrecision } = input;
  const dKV = kvProjectionDim(cfg);
  const bpp = bytesPerParam(weightPrecision === 'int4' ? 'fp16' : weightPrecision);
  const bytes = 2 * cfg.numLayers * b * s * dKV * bpp;
  return {
    bytes,
    formula: `2 · L · b · s · d_kv · ${bpp}B`,
    detail: 'Cached keys and values for every position; grows linearly with context and batch.',
  };
}

/**
 * Compute the full memory breakdown for a training or inference scenario.
 */
export function computeMemory(input: MemoryInput): MemoryBreakdown {
  const params = computeParams(input.config);
  const totalParams = params.total;
  const trainableParams = trainableParamCount(input.config, input.method, input.lora);

  const buckets: MemoryBucket[] = [];

  // ---- Weights ----------------------------------------------------------
  const w = weightBytesFor(input.method, input.weightPrecision, totalParams, trainableParams);
  buckets.push({ key: 'weights', label: 'Model Weights', bytes: w.bytes, formula: w.formula, detail: w.detail });

  if (input.mode === 'training') {
    // ---- Gradients ------------------------------------------------------
    const gradBytes = trainableParams * 2; // bf16 gradients
    buckets.push({
      key: 'gradients',
      label: 'Gradients',
      bytes: gradBytes,
      formula: 'P_trainable · 2B',
      detail: 'One gradient per trainable parameter (bf16). Frozen weights have none.',
    });

    // ---- Optimizer states ----------------------------------------------
    const stateBytes = OPTIMIZER_STATE_BYTES[input.optimizer];
    // Mixed precision keeps an FP32 master copy of each trainable weight.
    // Under QLoRA the *base* is int4, but the trainable adapters are always
    // bf16 (see weightBytesFor) and so still need a master copy — the check
    // must key off what the trainable params are stored at, not the base.
    const masterBytes =
      input.method === 'qlora' || input.weightPrecision === 'fp16' || input.weightPrecision === 'bf16' ? 4 : 0;
    const optBytes = trainableParams * (stateBytes + masterBytes);
    buckets.push({
      key: 'optimizer',
      label: 'Optimizer States',
      bytes: optBytes,
      formula: `P_trainable · (${stateBytes}B + ${masterBytes}B master)`,
      detail: `${OPTIMIZER_LABELS[input.optimizer]} states${masterBytes ? ' + FP32 master weights' : ''}.`,
    });

    // ---- Activations ----------------------------------------------------
    const act = activationBytes(input);
    buckets.push({ key: 'activations', label: 'Activations', bytes: act.bytes, formula: act.formula, detail: act.detail });
  } else {
    // ---- KV cache (inference) ------------------------------------------
    const kv = kvCacheBytes(input);
    buckets.push({ key: 'kvcache', label: 'KV Cache', bytes: kv.bytes, formula: kv.formula, detail: kv.detail });
  }

  // ---- Overhead / fragmentation ----------------------------------------
  const working = buckets.reduce((s, x) => s + x.bytes, 0);
  const overhead =
    ACT.fixedOverheadBytes + working * ACT.fragmentationFraction;
  buckets.push({
    key: 'overhead',
    label: 'CUDA Context & Buffers',
    bytes: overhead,
    formula: '0.8 GB + 5% · working set',
    detail: 'CUDA context, cuBLAS/cuDNN workspaces, and allocator fragmentation.',
  });

  const totalBytes = buckets.reduce((s, x) => s + x.bytes, 0);

  return {
    buckets,
    totalBytes,
    totalParams,
    trainableParams,
    trainablePercent: totalParams > 0 ? (trainableParams / totalParams) * 100 : 0,
  };
}
