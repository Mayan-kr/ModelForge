import type { FineTuneMethod } from './types';

/**
 * Qualitative profiles for each fine-tuning strategy.
 *
 * Trainable-parameter counts, GPU memory and deployment size are *computed*
 * elsewhere (see `trainableParamCount` / `computeMemory`) from the actual
 * model config — real numbers, not estimates. The fields here (accuracy,
 * complexity, relative speed) are illustrative characterizations drawn from
 * commonly reported trends in the PEFT literature; they intentionally do not
 * pretend to per-model precision, and the UI labels them as such.
 */
export interface MethodProfile {
  id: FineTuneMethod;
  label: string;
  tagline: string;
  /** 1 (low) – 5 (high), relative to full fine-tuning as the ceiling. */
  accuracyScore: number;
  /** 1 (trivial) – 5 (most involved) implementation/tuning complexity. */
  complexityScore: number;
  /** Relative training throughput; 1.0 = full fine-tuning baseline. */
  trainSpeedMultiplier: number;
  /** Relative inference throughput after merging; 1.0 = native forward pass. */
  inferenceSpeedMultiplier: number;
  /** Whether the adapter can be folded back into W for zero-overhead inference. */
  mergeable: boolean;
  notes: string;
}

export const METHOD_PROFILES: Record<FineTuneMethod, MethodProfile> = {
  full: {
    id: 'full',
    label: 'Full Fine-Tuning',
    tagline: 'Every weight is trainable',
    accuracyScore: 5,
    complexityScore: 2,
    trainSpeedMultiplier: 1.0,
    inferenceSpeedMultiplier: 1.0,
    mergeable: true,
    notes: 'The reference point for quality, but the most expensive to train and to store — every checkpoint is a full copy of the model.',
  },
  lora: {
    id: 'lora',
    label: 'LoRA',
    tagline: 'Low-rank adapters on frozen weights',
    accuracyScore: 4,
    complexityScore: 2,
    trainSpeedMultiplier: 1.15,
    inferenceSpeedMultiplier: 1.0,
    mergeable: true,
    notes: 'Matches full fine-tuning closely on most tasks at a fraction of the trainable parameters. Merges into W for zero inference overhead.',
  },
  qlora: {
    id: 'qlora',
    label: 'QLoRA',
    tagline: 'LoRA on a 4-bit quantized base',
    accuracyScore: 4,
    complexityScore: 3,
    trainSpeedMultiplier: 0.85,
    inferenceSpeedMultiplier: 0.97,
    mergeable: true,
    notes: 'Same trainable footprint as LoRA, but the frozen base is stored in 4-bit — dequantized on the fly, which costs some speed for a large memory win.',
  },
  adalora: {
    id: 'adalora',
    label: 'AdaLoRA',
    tagline: 'LoRA with dynamic rank allocation',
    accuracyScore: 4,
    complexityScore: 4,
    trainSpeedMultiplier: 1.0,
    inferenceSpeedMultiplier: 1.0,
    mergeable: true,
    notes: 'Redistributes rank budget across layers during training based on importance, often beating fixed-rank LoRA at the same parameter budget — at the cost of extra bookkeeping.',
  },
  ia3: {
    id: 'ia3',
    label: 'IA³',
    tagline: 'Learned rescaling vectors, no new matrices',
    accuracyScore: 3,
    complexityScore: 2,
    trainSpeedMultiplier: 1.35,
    inferenceSpeedMultiplier: 1.0,
    mergeable: true,
    notes: 'Scales activations with a handful of learned vectors per layer — dramatically fewer parameters than LoRA, at some cost to peak accuracy on harder tasks.',
  },
  prefix: {
    id: 'prefix',
    label: 'Prefix Tuning',
    tagline: 'Virtual key/value tokens at every layer',
    accuracyScore: 3,
    complexityScore: 3,
    trainSpeedMultiplier: 1.2,
    inferenceSpeedMultiplier: 0.93,
    mergeable: false,
    notes: 'Prepends trainable virtual tokens to K/V at each layer. Cannot be merged away — every inference call carries a small extra-context cost.',
  },
  prompt: {
    id: 'prompt',
    label: 'Prompt Tuning',
    tagline: 'Soft tokens at the input only',
    accuracyScore: 2,
    complexityScore: 1,
    trainSpeedMultiplier: 1.3,
    inferenceSpeedMultiplier: 0.98,
    mergeable: false,
    notes: 'The lightest-weight PEFT method — a handful of learned embeddings prepended to the input. Simple, but the least expressive at scale.',
  },
};

export const METHOD_ORDER: FineTuneMethod[] = ['full', 'lora', 'qlora', 'adalora', 'ia3', 'prefix', 'prompt'];
