import type { ModelConfig } from './types';
import { computeParams, kvProjectionDim } from './params';

/**
 * Decompose a Transformer into an ordered list of blocks with the numbers that
 * matter for each: tensor shapes, parameter counts and per-token FLOPs.
 *
 * Shapes are symbolic in batch (B) and sequence (S) so they read like the
 * tensors actually flowing through a forward pass. Per-block FLOPs use the 2·(params)
 * rule for the matmul-bearing blocks plus the sequence-dependent attention term.
 */

export type BlockCategory =
  | 'tokenizer'
  | 'embedding'
  | 'position'
  | 'norm'
  | 'attention'
  | 'residual'
  | 'mlp'
  | 'head';

export interface TransformerBlock {
  id: string;
  name: string;
  category: BlockCategory;
  /** Is this block repeated for every one of the L layers? */
  perLayer: boolean;
  inputShape: string;
  outputShape: string;
  /** Trainable weights in this block (× L already applied for per-layer blocks). */
  params: number;
  paramsFormula: string;
  /** Forward FLOPs per token contributed by this block (summed over layers). */
  flopsPerToken: number;
  purpose: { simple: string; engineer: string; research: string };
}

export function buildBlocks(cfg: ModelConfig): TransformerBlock[] {
  const h = cfg.hiddenSize;
  const L = cfg.numLayers;
  const V = cfg.vocabSize;
  const dff = cfg.intermediateSize;
  const dKV = kvProjectionDim(cfg);
  const p = computeParams(cfg);
  const normParams = cfg.normKind === 'rmsnorm' ? h : 2 * h;
  const ffnMatrices = cfg.ffnKind === 'swiglu' ? 3 : 2;
  const biasesEnabled = cfg.useBias ? 1 : 0;
  const attnBias = biasesEnabled * (h + dKV + dKV + h);
  const mlpBias = biasesEnabled * (cfg.ffnKind === 'swiglu' ? 2 * dff + h : dff + h);

  const blocks: TransformerBlock[] = [];

  blocks.push({
    id: 'tokenizer',
    name: 'Tokenizer',
    category: 'tokenizer',
    perLayer: false,
    inputShape: '"text"',
    outputShape: '[B, S]',
    params: 0,
    paramsFormula: '— (deterministic, no weights)',
    flopsPerToken: 0,
    purpose: {
      simple: 'Chops text into tokens (sub-words) and maps each to an integer id.',
      engineer: 'A BPE/Unigram tokenizer maps a string to a length-S vector of vocab ids. No learned weights.',
      research: 'Reversible sub-word segmentation (BPE/SentencePiece) producing ids in [0, V). Vocabulary size V determines the embedding table width.',
    },
  });

  blocks.push({
    id: 'embedding',
    name: 'Token Embedding',
    category: 'embedding',
    perLayer: false,
    inputShape: '[B, S]',
    outputShape: '[B, S, H]',
    params: V * h,
    paramsFormula: 'V · H',
    flopsPerToken: 0, // a gather, not a matmul
    purpose: {
      simple: 'Looks up a learned vector for every token id.',
      engineer: 'Gathers rows from a V×H table, turning ids into H-dim vectors. A lookup, so ~0 FLOPs.',
      research: 'Embedding matrix E ∈ ℝ^{V×H}; the operation is a row gather E[id], contributing V·H parameters and negligible FLOPs.',
    },
  });

  if (cfg.positionKind === 'learned') {
    blocks.push({
      id: 'position',
      name: 'Positional Embedding',
      category: 'position',
      perLayer: false,
      inputShape: '[B, S, H]',
      outputShape: '[B, S, H]',
      params: cfg.maxContext * h,
      paramsFormula: 'context · H',
      flopsPerToken: 0,
      purpose: {
        simple: 'Adds "where in the sentence" information to each token.',
        engineer: 'Adds a learned position vector to each token embedding so order is preserved.',
        research: 'Learned absolute position table P ∈ ℝ^{context×H}, added to token embeddings. RoPE/ALiBi variants inject position inside attention instead and add no parameters here.',
      },
    });
  }

  blocks.push({
    id: 'ln1',
    name: 'Pre-Attention Norm',
    category: 'norm',
    perLayer: true,
    inputShape: '[B, S, H]',
    outputShape: '[B, S, H]',
    params: L * normParams,
    paramsFormula: cfg.normKind === 'rmsnorm' ? 'L · H' : 'L · 2H',
    flopsPerToken: 0,
    purpose: {
      simple: 'Keeps the numbers in each vector at a stable scale before attention.',
      engineer: `${cfg.normKind === 'rmsnorm' ? 'RMSNorm' : 'LayerNorm'} normalizes each token vector, then rescales with a learned gain${cfg.normKind === 'rmsnorm' ? '' : ' and bias'}.`,
      research: `Pre-norm placement (norm → sublayer → residual). ${cfg.normKind === 'rmsnorm' ? 'RMSNorm omits mean-centering and the bias term.' : 'LayerNorm centers and scales with γ, β.'}`,
    },
  });

  blocks.push({
    id: 'attention',
    name: 'Self-Attention',
    category: 'attention',
    perLayer: true,
    inputShape: '[B, S, H]',
    outputShape: '[B, S, H]',
    params: L * (h * h + 2 * h * dKV + h * h + attnBias),
    paramsFormula: `L · (2H² + 2·H·d_kv${cfg.useBias ? ' + biases' : ''})`,
    // 2·(matmul params) per token + attention score/aggregate term (~4·S·H).
    flopsPerToken: 2 * (h * h + 2 * h * dKV + h * h) + 4 * cfg.hiddenSize * cfg.maxContext,
    purpose: {
      simple: 'Lets every token look at the other tokens and mix in what matters.',
      engineer: `Projects to Q, K, V (K/V width d_kv=${dKV}${dKV < h ? ', GQA' : ''}), computes softmax(QKᵀ/√d)·V, then an output projection. The S×S score matrix is the quadratic cost.`,
      research: 'Multi/grouped-query attention: heads share K,V under GQA. Complexity O(S²·H) dominates at long context; FlashAttention keeps it off-HBM.',
    },
  });

  blocks.push({
    id: 'res1',
    name: 'Residual Add',
    category: 'residual',
    perLayer: true,
    inputShape: '[B, S, H] + [B, S, H]',
    outputShape: '[B, S, H]',
    params: 0,
    paramsFormula: '— (elementwise)',
    flopsPerToken: 0,
    purpose: {
      simple: 'Adds the attention result back onto the original signal so nothing is lost.',
      engineer: 'x = x + Attention(Norm(x)). The skip connection keeps gradients flowing through deep stacks.',
      research: 'Identity shortcut enabling stable optimization of deep residual networks; central to the pre-norm Transformer.',
    },
  });

  blocks.push({
    id: 'ln2',
    name: 'Pre-MLP Norm',
    category: 'norm',
    perLayer: true,
    inputShape: '[B, S, H]',
    outputShape: '[B, S, H]',
    params: L * normParams,
    paramsFormula: cfg.normKind === 'rmsnorm' ? 'L · H' : 'L · 2H',
    flopsPerToken: 0,
    purpose: {
      simple: 'Stabilizes the numbers again before the feed-forward step.',
      engineer: `Second ${cfg.normKind === 'rmsnorm' ? 'RMSNorm' : 'LayerNorm'} in the block, applied before the MLP.`,
      research: 'Pre-norm before the position-wise feed-forward sublayer.',
    },
  });

  blocks.push({
    id: 'mlp',
    name: cfg.ffnKind === 'swiglu' ? 'Feed-Forward (SwiGLU)' : 'Feed-Forward (MLP)',
    category: 'mlp',
    perLayer: true,
    inputShape: '[B, S, H]',
    outputShape: '[B, S, H]',
    params: L * (ffnMatrices * h * dff + mlpBias),
    paramsFormula: `L · (${ffnMatrices}·H·d_ff${cfg.useBias ? ' + biases' : ''})`,
    flopsPerToken: 2 * ffnMatrices * h * dff,
    purpose: {
      simple: 'Each token is passed through a small neural net that transforms it independently.',
      engineer: `Expands H→d_ff=${dff}, applies a non-linearity${cfg.ffnKind === 'swiglu' ? ' (SwiGLU gate)' : ' (GeLU)'}, projects back d_ff→H. Usually the largest parameter block.`,
      research: `Position-wise FFN. ${cfg.ffnKind === 'swiglu' ? 'SwiGLU uses a gated linear unit with 3 matrices (gate, up, down).' : 'Two-layer MLP with GeLU.'} Dominates parameter count at ~${((p.byGroup.mlp / p.total) * 100).toFixed(0)}% of the model.`,
    },
  });

  blocks.push({
    id: 'res2',
    name: 'Residual Add',
    category: 'residual',
    perLayer: true,
    inputShape: '[B, S, H] + [B, S, H]',
    outputShape: '[B, S, H]',
    params: 0,
    paramsFormula: '— (elementwise)',
    flopsPerToken: 0,
    purpose: {
      simple: 'Adds the feed-forward result back onto the running signal.',
      engineer: 'x = x + MLP(Norm(x)). Completes one Transformer block; repeat ×L.',
      research: 'Second residual connection closing the block.',
    },
  });

  blocks.push({
    id: 'finalnorm',
    name: 'Final Norm',
    category: 'norm',
    perLayer: false,
    inputShape: '[B, S, H]',
    outputShape: '[B, S, H]',
    params: normParams,
    paramsFormula: cfg.normKind === 'rmsnorm' ? 'H' : '2H',
    flopsPerToken: 0,
    purpose: {
      simple: 'One last normalization before predicting the next token.',
      engineer: 'Normalizes the final hidden states before the LM head.',
      research: 'Final pre-head normalization standard in GPT/LLaMA decoders.',
    },
  });

  blocks.push({
    id: 'head',
    name: 'Output Head (LM head)',
    category: 'head',
    perLayer: false,
    inputShape: '[B, S, H]',
    outputShape: '[B, S, V]',
    params: cfg.tieEmbeddings ? 0 : V * h,
    paramsFormula: cfg.tieEmbeddings ? 'tied → 0 (reuses E)' : 'V · H',
    flopsPerToken: 2 * V * h,
    purpose: {
      simple: 'Turns each vector into a probability for every possible next token.',
      engineer: `Projects H→V=${V.toLocaleString()} to produce logits over the vocabulary. ${cfg.tieEmbeddings ? 'Weights are tied to the input embedding.' : 'Has its own weight matrix.'}`,
      research: 'Un-embedding / LM head producing logits ∈ ℝ^V; softmax gives the next-token distribution. Weight tying couples it to E.',
    },
  });

  return blocks;
}
