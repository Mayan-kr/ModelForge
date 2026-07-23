/**
 * Core domain types for ModelForge.
 *
 * These types describe a decoder-only Transformer (the GPT / LLaMA family)
 * and the knobs that drive every calculator in the app. Keeping them in one
 * place means the parameter, memory, FLOPs and LoRA engines all speak the
 * same language.
 */

/** Numerical formats a tensor can be stored in. */
export type Precision =
  | 'fp32'
  | 'tf32'
  | 'fp16'
  | 'bf16'
  | 'int8'
  | 'fp8'
  | 'int4';

/** Feed-forward network flavour. */
export type FFNKind =
  | 'gelu' // classic 2-matrix MLP (up, down)
  | 'swiglu'; // gated 3-matrix MLP (gate, up, down) — LLaMA / Mistral

/** Normalization layer flavour. */
export type NormKind = 'layernorm' | 'rmsnorm';

/** Positional information strategy. */
export type PositionKind = 'learned' | 'rope' | 'alibi' | 'sinusoidal';

/** The optimizer used during training (drives optimizer-state memory). */
export type Optimizer = 'adamw' | 'adam8bit' | 'sgd' | 'sgd_momentum' | 'adafactor';

/**
 * A fully-specified Transformer configuration.
 *
 * All parameter / memory / FLOP math is derived from these fields — there are
 * no magic constants hidden inside the calculators.
 */
export interface ModelConfig {
  /** Human-readable name, e.g. "LLaMA-2 7B". */
  name: string;
  /** Number of Transformer decoder blocks (L). */
  numLayers: number;
  /** Residual-stream / model width (d_model, h). */
  hiddenSize: number;
  /** Number of query attention heads. */
  numAttentionHeads: number;
  /**
   * Number of key/value heads. Equal to numAttentionHeads for classic MHA,
   * smaller for Grouped-Query Attention (GQA), 1 for Multi-Query Attention.
   */
  numKeyValueHeads: number;
  /** Inner dimension of the FFN (d_ff). */
  intermediateSize: number;
  /** Vocabulary size (V). */
  vocabSize: number;
  /** Maximum context / sequence length the model was trained for. */
  maxContext: number;
  /** FFN flavour — controls how many weight matrices the MLP has. */
  ffnKind: FFNKind;
  /** Normalization flavour — RMSNorm has no bias term. */
  normKind: NormKind;
  /** Positional strategy — 'learned' adds a position embedding table. */
  positionKind: PositionKind;
  /** Whether attention/MLP linear layers carry bias vectors. */
  useBias: boolean;
  /** Whether the input embedding and output LM head share weights. */
  tieEmbeddings: boolean;
}

/** A single line item in a parameter breakdown. */
export interface ParamComponent {
  key: string;
  label: string;
  /** Parameter count for this component (across all layers, where relevant). */
  count: number;
  /** Short mathematical formula shown in tooltips. */
  formula: string;
  /** Grouping bucket for charts. */
  group: 'embedding' | 'attention' | 'mlp' | 'norm' | 'head' | 'position';
}

/** Full parameter breakdown for a model. */
export interface ParamBreakdown {
  total: number;
  components: ParamComponent[];
  /** Derived per-group totals for charts. */
  byGroup: Record<ParamComponent['group'], number>;
  /** Convenience: head dimension = hiddenSize / numAttentionHeads. */
  headDim: number;
}

/** Fine-tuning strategies compared across the app. */
export type FineTuneMethod =
  | 'full'
  | 'lora'
  | 'qlora'
  | 'adalora'
  | 'ia3'
  | 'prefix'
  | 'prompt';

/** Which linear projections a PEFT adapter targets. */
export interface LoRATargets {
  q: boolean;
  k: boolean;
  v: boolean;
  o: boolean;
  gate: boolean;
  up: boolean;
  down: boolean;
}

/** LoRA / QLoRA configuration. */
export interface LoRAConfig {
  rank: number;
  alpha: number;
  dropout: number;
  targets: LoRATargets;
  /** QLoRA quantizes the frozen base weights to this precision. */
  basePrecision: Precision;
}

/** A GPU entry for the estimator. */
export interface GPU {
  id: string;
  name: string;
  vendor: 'NVIDIA' | 'AMD';
  /** On-board memory in GB. */
  memoryGB: number;
  /** Memory bandwidth in GB/s. */
  bandwidthGBs: number;
  /** Dense FP16/BF16 tensor-core throughput in TFLOPs. */
  fp16TFLOPs: number;
  /** Approximate cloud rental price in USD/hour (spot-ish, for estimates). */
  usdPerHour: number;
  /** Board power draw under sustained load, in Watts (vendor-published TDP). */
  tdpWatts: number;
  tier: 'consumer' | 'prosumer' | 'datacenter';
}
