import type { ModelConfig, ParamBreakdown, ParamComponent } from './types';

/**
 * Parameter counting for a decoder-only Transformer.
 *
 * Every number below is derived from the model dimensions in `ModelConfig`.
 * The formulas mirror the actual weight matrices in a GPT/LLaMA block, so the
 * total matches HuggingFace's `num_parameters()` to within rounding for the
 * standard architectures.
 *
 * Notation:
 *   h   = hiddenSize (d_model)
 *   L   = numLayers
 *   V   = vocabSize
 *   d_ff = intermediateSize
 *   n_h = numAttentionHeads
 *   n_kv = numKeyValueHeads
 *   d_head = h / n_h
 *   d_kv = n_kv * d_head   (width of the K and V projections; < h under GQA)
 */
export function computeParams(cfg: ModelConfig): ParamBreakdown {
  const {
    hiddenSize: h,
    numLayers: L,
    vocabSize: V,
    intermediateSize: dff,
    numAttentionHeads: nH,
    numKeyValueHeads: nKV,
    ffnKind,
    normKind,
    positionKind,
    useBias,
    tieEmbeddings,
    maxContext,
  } = cfg;

  const dHead = Math.floor(h / nH);
  const dKV = nKV * dHead; // K and V projection output width
  const biasesEnabled = useBias ? 1 : 0;
  // RMSNorm has a single scale vector; LayerNorm additionally has a bias.
  const normParamsPerLayer = normKind === 'rmsnorm' ? h : 2 * h;

  const components: ParamComponent[] = [];

  // ---- Token embedding table -------------------------------------------
  components.push({
    key: 'embed',
    label: 'Token Embeddings',
    count: V * h,
    formula: 'V · h',
    group: 'embedding',
  });

  // ---- Learned positional embeddings -----------------------------------
  if (positionKind === 'learned') {
    components.push({
      key: 'pos',
      label: 'Positional Embeddings',
      count: maxContext * h,
      formula: 'context · h',
      group: 'position',
    });
  }

  // ---- Attention (per layer, ×L) ---------------------------------------
  // Q: h→h, K: h→d_kv, V: h→d_kv, O: h→h. Biases add one vector per matrix.
  const attnWeights = h * h + h * dKV + h * dKV + h * h;
  const attnBias = biasesEnabled * (h + dKV + dKV + h);
  components.push({
    key: 'attn',
    label: 'Self-Attention (Q,K,V,O)',
    count: L * (attnWeights + attnBias),
    formula: 'L · (2·h² + 2·h·d_kv' + (useBias ? ' + biases' : '') + ')',
    group: 'attention',
  });

  // ---- Feed-forward network (per layer, ×L) ----------------------------
  // GeLU MLP: up (h→d_ff) + down (d_ff→h) = 2·h·d_ff
  // SwiGLU:   gate + up (both h→d_ff) + down (d_ff→h) = 3·h·d_ff
  const ffnMatrices = ffnKind === 'swiglu' ? 3 : 2;
  const mlpWeights = ffnMatrices * h * dff;
  const mlpBias =
    biasesEnabled *
    (ffnKind === 'swiglu' ? 2 * dff + h : dff + h);
  components.push({
    key: 'mlp',
    label: 'Feed-Forward (MLP)',
    count: L * (mlpWeights + mlpBias),
    formula: `L · (${ffnMatrices}·h·d_ff${useBias ? ' + biases' : ''})`,
    group: 'mlp',
  });

  // ---- Normalization layers --------------------------------------------
  // Two per block (pre-attention, pre-MLP) plus one final norm.
  components.push({
    key: 'norm',
    label: `${normKind === 'rmsnorm' ? 'RMSNorm' : 'LayerNorm'} layers`,
    count: L * 2 * normParamsPerLayer + normParamsPerLayer,
    formula: `(2L + 1) · ${normKind === 'rmsnorm' ? 'h' : '2h'}`,
    group: 'norm',
  });

  // ---- Output LM head --------------------------------------------------
  // Tied embeddings reuse the token table, so the head adds no new weights.
  if (!tieEmbeddings) {
    components.push({
      key: 'head',
      label: 'Output Head (LM head)',
      count: V * h,
      formula: 'V · h',
      group: 'head',
    });
  }

  const total = components.reduce((sum, c) => sum + c.count, 0);

  const byGroup = components.reduce(
    (acc, c) => {
      acc[c.group] += c.count;
      return acc;
    },
    {
      embedding: 0,
      attention: 0,
      mlp: 0,
      norm: 0,
      head: 0,
      position: 0,
    } as ParamBreakdown['byGroup'],
  );

  return { total, components, byGroup, headDim: dHead };
}

/** Effective K/V projection width, accounting for GQA/MQA. */
export function kvProjectionDim(cfg: ModelConfig): number {
  const dHead = Math.floor(cfg.hiddenSize / cfg.numAttentionHeads);
  return cfg.numKeyValueHeads * dHead;
}

/**
 * Bias-vector parameters across the attention and MLP linear layers.
 *
 * Zero when `useBias` is false. Excludes normalization params — RMSNorm has
 * no bias at all, and LayerNorm's bias is already folded into the 'norm'
 * group rather than double-counted here.
 */
export function computeBiasParams(cfg: ModelConfig): number {
  if (!cfg.useBias) return 0;
  const h = cfg.hiddenSize;
  const dff = cfg.intermediateSize;
  const dKV = kvProjectionDim(cfg);
  const attnBias = h + dKV + dKV + h; // Q, K, V, O
  const mlpBias = cfg.ffnKind === 'swiglu' ? 2 * dff + h : dff + h;
  return cfg.numLayers * (attnBias + mlpBias);
}
