import type { LoRAConfig, LoRATargets, ModelConfig } from './types';
import { kvProjectionDim } from './params';

/**
 * LoRA parameter math.
 *
 * A LoRA adapter replaces a weight update ΔW (shape d_out × d_in) with a
 * low-rank product B·A, where A is r × d_in and B is d_out × r. Instead of
 * training d_out·d_in numbers we train only r·(d_in + d_out) — the base
 * weight W stays frozen.
 *
 *   Forward pass:  y = W·x + (alpha / r) · B·(A·x)
 *
 * The base matrix contributes 0 trainable parameters; the two small factors
 * contribute r·(d_in + d_out) each layer, per targeted projection.
 */

export interface TargetMatrix {
  key: keyof LoRATargets;
  label: string;
  dIn: number;
  dOut: number;
}

/** Resolve the shapes of every projection a LoRA adapter can target. */
export function targetMatrices(cfg: ModelConfig): TargetMatrix[] {
  const h = cfg.hiddenSize;
  const dff = cfg.intermediateSize;
  const dKV = kvProjectionDim(cfg);
  return [
    { key: 'q', label: 'Query proj (Wq)', dIn: h, dOut: h },
    { key: 'k', label: 'Key proj (Wk)', dIn: h, dOut: dKV },
    { key: 'v', label: 'Value proj (Wv)', dIn: h, dOut: dKV },
    { key: 'o', label: 'Output proj (Wo)', dIn: h, dOut: h },
    { key: 'gate', label: 'MLP gate', dIn: h, dOut: dff },
    { key: 'up', label: 'MLP up', dIn: h, dOut: dff },
    { key: 'down', label: 'MLP down', dIn: dff, dOut: h },
  ];
}

export interface LoRABreakdown {
  /** Trainable parameters introduced by all adapters. */
  trainableParams: number;
  /** Parameters the equivalent full ΔW would have on the same matrices. */
  fullDeltaParams: number;
  /** trainableParams / fullDeltaParams. */
  compressionRatio: number;
  /** Per-target contribution for charts / tables. */
  perTarget: Array<{
    key: keyof LoRATargets;
    label: string;
    dIn: number;
    dOut: number;
    paramsPerLayer: number;
    totalParams: number;
    enabled: boolean;
  }>;
  /** alpha / rank — the scaling actually applied to B·A at runtime. */
  scaling: number;
}

/**
 * Compute LoRA trainable parameters for a model + adapter configuration.
 */
export function computeLoRA(cfg: ModelConfig, lora: LoRAConfig): LoRABreakdown {
  const { rank: r } = lora;
  const L = cfg.numLayers;

  const perTarget = targetMatrices(cfg).map((m) => {
    const enabled = lora.targets[m.key];
    // Low-rank factors A (r×d_in) and B (d_out×r): r·(d_in + d_out) per layer.
    const paramsPerLayer = enabled ? r * (m.dIn + m.dOut) : 0;
    return {
      key: m.key,
      label: m.label,
      dIn: m.dIn,
      dOut: m.dOut,
      paramsPerLayer,
      totalParams: paramsPerLayer * L,
      enabled,
    };
  });

  const trainableParams = perTarget.reduce((s, t) => s + t.totalParams, 0);

  // What a full-rank ΔW would cost on exactly the enabled matrices.
  const fullDeltaParams =
    perTarget.reduce(
      (s, t) => s + (t.enabled ? t.dIn * t.dOut : 0),
      0,
    ) * L;

  return {
    trainableParams,
    fullDeltaParams,
    compressionRatio: fullDeltaParams > 0 ? trainableParams / fullDeltaParams : 0,
    perTarget,
    scaling: r > 0 ? lora.alpha / r : 0,
  };
}

/** Default LoRA targets — attention-only, the most common recipe. */
export const DEFAULT_LORA_TARGETS: LoRATargets = {
  q: true,
  k: false,
  v: true,
  o: false,
  gate: false,
  up: false,
  down: false,
};

export const DEFAULT_LORA: LoRAConfig = {
  rank: 8,
  alpha: 16,
  dropout: 0.05,
  targets: DEFAULT_LORA_TARGETS,
  basePrecision: 'bf16',
};
