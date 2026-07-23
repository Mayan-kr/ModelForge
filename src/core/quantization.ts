import { PRECISION_BYTES, PRECISION_INFO } from './precision';

/**
 * Quantization schemes compared in the Quantization Lab.
 *
 * FP32/FP16/BF16/INT8/INT4 are raw numeric formats — their memory math reuses
 * the same `PRECISION_BYTES`/`PRECISION_INFO` tables as the rest of the app,
 * so there is one source of truth for "how many bytes does a param cost."
 *
 * GPTQ, AWQ and GGUF are *quantization methods* rather than numeric formats:
 * they produce ~4-bit weights via different calibration strategies (and, for
 * GGUF, a whole family of bit-depths). Their accuracy-retention and
 * relative-speed figures are illustrative characterizations drawn from
 * commonly reported results in the respective papers/tooling — not something
 * derivable from first principles the way byte counts are — and the UI
 * labels them accordingly.
 */
export type QuantFamily = 'float' | 'int' | 'gptq' | 'awq' | 'gguf';

export interface QuantScheme {
  id: string;
  label: string;
  family: QuantFamily;
  bits: number;
  bytesPerParam: number;
  /** Task accuracy retained relative to an FP16 baseline (1.0 = no loss). Illustrative for gptq/awq/gguf/int4. */
  relativeAccuracy: number;
  /** Inference throughput relative to an FP16 baseline (1.0 = same speed). Illustrative. */
  relativeSpeed: number;
  description: string;
}

export const QUANT_SCHEMES: QuantScheme[] = [
  {
    id: 'fp32',
    label: 'FP32',
    family: 'float',
    bits: 32,
    bytesPerParam: PRECISION_BYTES.fp32,
    relativeAccuracy: PRECISION_INFO.fp32.relativeAccuracy,
    relativeSpeed: 0.5,
    description: 'Full precision reference. Rarely used for inference — 2× the memory of fp16 for no meaningful accuracy gain on well-trained models.',
  },
  {
    id: 'fp16',
    label: 'FP16',
    family: 'float',
    bits: 16,
    bytesPerParam: PRECISION_BYTES.fp16,
    relativeAccuracy: PRECISION_INFO.fp16.relativeAccuracy,
    relativeSpeed: 1.0,
    description: 'The common deployment baseline. Narrow dynamic range versus bf16, but universally supported by inference kernels.',
  },
  {
    id: 'bf16',
    label: 'BF16',
    family: 'float',
    bits: 16,
    bytesPerParam: PRECISION_BYTES.bf16,
    relativeAccuracy: PRECISION_INFO.bf16.relativeAccuracy,
    relativeSpeed: 1.0,
    description: 'Same footprint as fp16 with fp32-like exponent range. Preferred when the hardware supports it.',
  },
  {
    id: 'int8',
    label: 'INT8',
    family: 'int',
    bits: 8,
    bytesPerParam: PRECISION_BYTES.int8,
    relativeAccuracy: PRECISION_INFO.int8.relativeAccuracy,
    relativeSpeed: 1.6,
    description: 'Uniform 8-bit integer quantization. Mature tooling (bitsandbytes, TensorRT) and broadly reliable accuracy.',
  },
  {
    id: 'int4',
    label: 'INT4 (naive)',
    family: 'int',
    bits: 4,
    bytesPerParam: PRECISION_BYTES.int4,
    relativeAccuracy: PRECISION_INFO.int4.relativeAccuracy,
    relativeSpeed: 2.0,
    description: 'Round-to-nearest 4-bit with no calibration. Halves memory again versus INT8 but degrades noticeably without a smarter scheme.',
  },
  {
    id: 'gptq',
    label: 'GPTQ',
    family: 'gptq',
    bits: 4,
    bytesPerParam: 0.5,
    relativeAccuracy: 0.98,
    relativeSpeed: 2.3,
    description: 'One-shot post-training quantization that solves a layer-wise reconstruction problem (optimal brain quantization) instead of naive rounding — much better accuracy than plain INT4 at the same 4-bit footprint.',
  },
  {
    id: 'awq',
    label: 'AWQ',
    family: 'awq',
    bits: 4,
    bytesPerParam: 0.5,
    relativeAccuracy: 0.985,
    relativeSpeed: 2.4,
    description: 'Activation-aware quantization: identifies the small fraction of "salient" weight channels from activation statistics and protects them, skipping GPTQ’s expensive calibration pass.',
  },
  {
    id: 'gguf',
    label: 'GGUF (Q4_K_M)',
    family: 'gguf',
    bits: 4.5,
    bytesPerParam: 0.5625,
    relativeAccuracy: 0.975,
    relativeSpeed: 1.7,
    description: 'llama.cpp’s mixed-precision block format — GGUF is a container for a whole family of quant levels (Q2–Q8); Q4_K_M is the common accuracy/size sweet spot, tuned for fast CPU and hybrid CPU/GPU inference.',
  },
];

export function findQuantScheme(id: string): QuantScheme | undefined {
  return QUANT_SCHEMES.find((q) => q.id === id);
}
