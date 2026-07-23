/**
 * Attention pattern generation for the Attention Visualizer.
 *
 * This app has no model weights and runs no inference — every other module
 * computes exact figures from architecture dimensions. Real attention
 * weights don't exist without a trained model, so this module instead
 * generates deterministic, *illustrative* patterns modeled on well-documented
 * real phenomena from attention-interpretability research (attention sinks,
 * induction/previous-token heads, local windows, positional decay). The UI
 * labels these clearly as illustrative, not a literal model forward pass.
 *
 * Patterns are deterministic per (layer, head, sentence) — no Math.random —
 * so the same inputs always render the same heatmap.
 */

export interface AttentionArchetype {
  id: string;
  label: string;
  description: { simple: string; engineer: string; research: string };
}

export const ATTENTION_ARCHETYPES: AttentionArchetype[] = [
  {
    id: 'sink',
    label: 'Attention sink',
    description: {
      simple: 'Almost every word pays most of its attention to the very first token, regardless of meaning.',
      engineer: 'A large, roughly uniform mass of attention lands on token 0 across most query positions — a well-documented pattern (e.g. StreamingLLM) that seems to act as a "no-op" landing spot for softmax mass.',
      research: 'Consistent with observed attention sinks: early tokens accumulate high attention mass largely independent of content, hypothesized as an artifact of softmax needing somewhere to route probability when no token is strongly relevant.',
    },
  },
  {
    id: 'previous',
    label: 'Previous-token head',
    description: {
      simple: 'Each word mostly looks at the word right before it — useful for copying local sequence patterns.',
      engineer: 'Attention concentrates on position i−1, a building block of induction heads that copy "what usually follows X" patterns from earlier in the context.',
      research: 'Analogous to previous-token heads identified in mechanistic interpretability work — often composes with a later induction head to implement in-context pattern completion.',
    },
  },
  {
    id: 'local',
    label: 'Local window',
    description: {
      simple: 'Each word mainly attends to a small neighborhood of nearby words on both sides.',
      engineer: 'Attention forms a band around the diagonal (i±2 or so) — common in early layers building local syntactic features before later layers integrate long-range context.',
      research: 'A local/windowed attention pattern, similar to what sliding-window attention (e.g. Mistral) enforces structurally and what many early-layer heads learn even under full attention.',
    },
  },
  {
    id: 'decay',
    label: 'Positional decay',
    description: {
      simple: 'Nearby words get more attention than far-away words, with a smooth drop-off by distance.',
      engineer: 'Attention weight falls off roughly exponentially with token distance |i−j| — a soft recency bias rather than a hard window.',
      research: 'A smooth distance-decay profile, qualitatively similar to the recency bias ALiBi bakes in structurally via a linear penalty on attention logits.',
    },
  },
  {
    id: 'self',
    label: 'Self-focused',
    description: {
      simple: 'A word mostly attends to itself, barely mixing in information from anywhere else.',
      engineer: 'Attention mass concentrates on the query\'s own position — common in some heads that mostly pass their input through, deferring mixing to other heads or the residual stream.',
      research: 'Near-identity attention, observed in heads that appear to contribute little beyond preserving the residual — a documented pattern in per-head ablation studies.',
    },
  },
  {
    id: 'broad',
    label: 'Broad context',
    description: {
      simple: 'Attention spreads out fairly evenly across the whole sentence so far, gathering a bit from everywhere.',
      engineer: 'Weights are close to uniform over all valid (causal) positions — aggregating broad context rather than any single token, common for heads feeding summarization-like signals forward.',
      research: 'A near-uniform attention profile, consistent with heads that act as a bag-of-words aggregator over the causal context rather than pinpointing specific positions.',
    },
  },
];

/** Small deterministic hash → [0,1), used only to add stable per-cell texture. */
function hash01(...vals: number[]): number {
  let h = 2166136261;
  for (const v of vals) {
    h = Math.imul(h ^ Math.floor(v * 1000 + 1), 2654435761);
    h ^= h >>> 13;
  }
  return ((h >>> 0) % 100000) / 100000;
}

function rawScore(archetypeId: string, i: number, j: number, n: number): number {
  const dist = i - j; // j <= i always (causal)
  const wobble = (hash01(i, j, n) - 0.5) * 0.6;
  switch (archetypeId) {
    case 'sink':
      return (j === 0 ? 4 : 0) + (i === j ? 1.5 : 0) + wobble;
    case 'previous':
      return (dist === 0 ? 1 : dist === 1 ? 3.2 : -dist * 0.35) + wobble;
    case 'local':
      return -Math.pow(dist / 1.6, 2) + wobble;
    case 'decay':
      return -dist * 0.5 + wobble * 0.5;
    case 'self':
      return (dist === 0 ? 4 : -0.3) + wobble * 0.5;
    case 'broad':
    default:
      return 0.3 + wobble;
  }
}

function softmax(scores: number[]): number[] {
  const max = Math.max(...scores);
  const exps = scores.map((s) => Math.exp(s - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

export interface AttentionResult {
  /** matrix[i][j] = attention weight from query i to key j. Rows sum to 1 over j ≤ i (causal). */
  matrix: number[][];
  archetype: AttentionArchetype;
}

/**
 * Deterministically assigns each (layer, head) an archetype and generates its
 * causal, row-stochastic attention matrix over `n` tokens.
 */
export function computeAttentionMatrix(n: number, layer: number, head: number, numHeads: number): AttentionResult {
  const archetypeIndex = (layer * numHeads + head) % ATTENTION_ARCHETYPES.length;
  const archetype = ATTENTION_ARCHETYPES[archetypeIndex];

  const matrix: number[][] = [];
  for (let i = 0; i < n; i++) {
    const scores: number[] = [];
    for (let j = 0; j <= i; j++) scores.push(rawScore(archetype.id, i, j, n));
    const weights = softmax(scores);
    const row = new Array(n).fill(0);
    for (let j = 0; j <= i; j++) row[j] = weights[j];
    matrix.push(row);
  }

  return { matrix, archetype };
}

/** Splits a sentence into word/punctuation tokens — a rough stand-in for a real BPE tokenizer. */
export function simpleTokenize(text: string): string[] {
  const matches = text.match(/[A-Za-z0-9]+(?:'[A-Za-z]+)?|[.,!?;:]/g);
  return matches ?? [];
}

export const DEFAULT_ATTENTION_SENTENCE = 'The cat sat on the mat because it was tired';

/** Cap the grid so it stays legible and cheap to render. */
export const MAX_ATTENTION_TOKENS = 14;
