import type { Precision } from './types';

/**
 * Bytes-per-element for each supported numeric format.
 *
 * These drive every memory calculation: a tensor with N elements stored in
 * `p` occupies `N * bytesPerParam(p)` bytes.
 */
export const PRECISION_BYTES: Record<Precision, number> = {
  fp32: 4,
  tf32: 4, // stored as 4 bytes; TF32 only reduces mantissa during matmul
  fp16: 2,
  bf16: 2,
  fp8: 1,
  int8: 1,
  int4: 0.5,
};

/** Human-friendly labels for UI. */
export const PRECISION_LABELS: Record<Precision, string> = {
  fp32: 'FP32 (single)',
  tf32: 'TF32',
  fp16: 'FP16 (half)',
  bf16: 'BF16 (bfloat16)',
  fp8: 'FP8',
  int8: 'INT8',
  int4: 'INT4 (NF4)',
};

/** Longer descriptions for tooltips / Quantization Lab. */
export const PRECISION_INFO: Record<
  Precision,
  { bits: number; note: string; relativeAccuracy: number }
> = {
  fp32: { bits: 32, note: 'Full precision. The reference for accuracy; 2× the memory of half precision.', relativeAccuracy: 1.0 },
  tf32: { bits: 19, note: 'NVIDIA Ampere matmul format. Stored as FP32, computed with a 10-bit mantissa.', relativeAccuracy: 0.999 },
  fp16: { bits: 16, note: 'Half precision. Narrow dynamic range — can overflow without loss scaling.', relativeAccuracy: 0.998 },
  bf16: { bits: 16, note: 'Same exponent range as FP32 with fewer mantissa bits. The default for modern training.', relativeAccuracy: 0.998 },
  fp8: { bits: 8, note: 'Emerging 8-bit float (E4M3/E5M2) on Hopper+. Great for inference, tricky for training.', relativeAccuracy: 0.985 },
  int8: { bits: 8, note: '8-bit integer quantization. ~4× smaller than FP32 with minor accuracy loss.', relativeAccuracy: 0.99 },
  int4: { bits: 4, note: '4-bit (e.g. NF4 in QLoRA). 8× smaller than FP32; dequantized on the fly during compute.', relativeAccuracy: 0.975 },
};

export function bytesPerParam(precision: Precision): number {
  return PRECISION_BYTES[precision];
}
