import type { FFNKind, ModelConfig, NormKind, PositionKind } from './types';

/**
 * Client for the public HuggingFace Hub API.
 *
 * Both endpoints used here serve permissive CORS to browser `fetch()` calls
 * for public (ungated) repos, so this needs no backend proxy — verified live
 * against `huggingface.co` rather than assumed.
 *
 *   config.json  -> architecture dimensions (layers, hidden size, heads, ...)
 *   /api/models  -> license, download/like counts, the real safetensors
 *                   parameter count (used as a ground-truth cross-check
 *                   against this app's own computeParams()).
 */

const CONFIG_URL = (id: string) => `https://huggingface.co/${id}/resolve/main/config.json`;
const INFO_URL = (id: string) => `https://huggingface.co/api/models/${id}`;
const SAFETENSORS_URL = (id: string) => `https://huggingface.co/${id}/resolve/main/model.safetensors`;

export interface HFModelInfo {
  id: string;
  license: string;
  downloads: number;
  likes: number;
  pipelineTag: string | null;
  gated: boolean;
  architectureClass: string | null;
  /** Real weight count — ground truth, read from the repo rather than computed. */
  realParamCount: number | null;
  /**
   * Non-trainable buffer elements (fixed causal-mask tensors, RoPE frequency
   * tables) excluded from realParamCount. Several older HF architectures
   * (GPT-2, GPT-NeoX) serialize these into the checkpoint as if they were
   * weights, which otherwise makes the "real" total overstate true trainable
   * parameters by a lot — verified against actual safetensors headers for
   * both openai-community/gpt2 (12 × 1024² mask ≈ 9% inflation) and
   * EleutherAI/pythia-160m (12 × 2048² mask ≈ 31% inflation).
   */
  excludedBufferParams: number;
}

/** Tensor names that are always non-trainable buffers regardless of shape. */
const NAMED_BUFFER_PATTERN = /(^|\.)(masked_bias|rotary_emb\.inv_freq)$/;

/** A stored causal-mask buffer: shape [1, 1, S, S]. Real per-neuron biases are always 1-D. */
function isCausalMaskBuffer(shape: number[]): boolean {
  return shape.length === 4 && shape[0] === 1 && shape[1] === 1 && shape[2] === shape[3];
}

/**
 * Reads just the safetensors header (a small JSON preamble, not the weight
 * data) via a ranged request, and sums tensor elements while excluding known
 * non-trainable buffers. Returns null for sharded repos (single-file 404),
 * CORS/network hiccups, or a header too large for the ranged window — the
 * caller falls back to the Hub's own (unfiltered) total in every such case.
 */
async function fetchCleanedSafetensorsParams(modelId: string): Promise<{ realParams: number; excludedBufferParams: number } | null> {
  try {
    const res = await fetch(SAFETENSORS_URL(modelId), {
      headers: { Range: 'bytes=0-1048575' },
      mode: 'cors',
    });
    if (res.status !== 206) return null; // anything else means the server didn't honor the range — bail rather than risk reading a huge body
    const buf = await res.arrayBuffer();
    if (buf.byteLength < 8) return null;
    const headerLen = new DataView(buf).getUint32(0, true);
    if (headerLen <= 0 || 8 + headerLen > buf.byteLength) return null; // header didn't fully fit in the ranged window
    const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 8, headerLen))) as Record<string, { shape: number[] }>;

    let realParams = 0;
    let excludedBufferParams = 0;
    for (const [name, meta] of Object.entries(header)) {
      if (name === '__metadata__') continue;
      const elems = meta.shape.reduce((a, b) => a * b, 1);
      if (NAMED_BUFFER_PATTERN.test(name) || isCausalMaskBuffer(meta.shape)) excludedBufferParams += elems;
      else realParams += elems;
    }
    return { realParams, excludedBufferParams };
  } catch {
    return null;
  }
}

export interface HFFetchResult {
  config: ModelConfig;
  info: HFModelInfo;
  /** The original config.json, for a "view raw" expander. */
  raw: Record<string, unknown>;
  /** ModelConfig fields that had no explicit source field and were inferred from architecture heuristics or a generic default. */
  inferredFields: string[];
}

/** A curated set of real, ungated HuggingFace model IDs known to fetch cleanly. */
export const HF_CURATED_MODELS: { id: string; label: string }[] = [
  { id: 'openai-community/gpt2', label: 'GPT-2 (124M)' },
  { id: 'EleutherAI/gpt-neo-125m', label: 'GPT-Neo 125M' },
  { id: 'EleutherAI/pythia-160m', label: 'Pythia 160M' },
  { id: 'HuggingFaceTB/SmolLM2-135M', label: 'SmolLM2 135M' },
  { id: 'HuggingFaceTB/SmolLM2-360M', label: 'SmolLM2 360M' },
  { id: 'Qwen/Qwen2-0.5B', label: 'Qwen2 0.5B' },
  { id: 'TinyLlama/TinyLlama-1.1B-Chat-v1.0', label: 'TinyLlama 1.1B' },
  { id: 'microsoft/phi-2', label: 'Phi-2 (2.7B)' },
  { id: 'mistralai/Mistral-7B-v0.1', label: 'Mistral 7B' },
  { id: 'NousResearch/Llama-2-7b-hf', label: 'LLaMA-2 7B (mirror)' },
];

class HFFetchError extends Error {}

/** Reads the first present, non-null key from `raw`; records a miss in `inferred` and returns `fallback` otherwise. */
function pick<T>(raw: Record<string, unknown>, keys: string[], fallback: T, fieldName: string, inferred: string[]): T {
  for (const k of keys) {
    const v = raw[k];
    if (v !== undefined && v !== null) return v as T;
  }
  inferred.push(fieldName);
  return fallback;
}

/**
 * Architectures whose linear layers carry bias vectors by convention.
 * Not exposed as a single uniform config flag across HF architectures, so
 * this is a deliberately small, honestly-scoped lookup rather than an
 * attempt to model every family precisely.
 */
const BIAS_DEFAULT_BY_MODEL_TYPE: Record<string, boolean> = {
  gpt2: true,
  gpt_neo: true,
  gpt_neox: true,
  phi: true,
};

/**
 * Normalize a raw HF `config.json` into this app's ModelConfig.
 *
 * Field names vary by architecture family (GPT-2 uses `n_layer`, LLaMA uses
 * `num_hidden_layers`, ...); this reads the common aliases and falls back to
 * sane defaults, tracking which fields it had to guess.
 */
export function normalizeHFConfig(raw: Record<string, unknown>, displayName: string): { config: ModelConfig; inferredFields: string[] } {
  const inferred: string[] = [];
  const modelType = String(raw.model_type ?? '').toLowerCase();

  const numLayers = pick<number>(raw, ['num_hidden_layers', 'n_layer', 'num_layers'], 12, 'numLayers', inferred);
  const hiddenSize = pick<number>(raw, ['hidden_size', 'n_embd', 'd_model'], 768, 'hiddenSize', inferred);
  const numAttentionHeads = pick<number>(raw, ['num_attention_heads', 'n_head', 'num_heads'], 12, 'numAttentionHeads', inferred);
  // Absence means classic multi-head attention (no GQA) — defaulting to numAttentionHeads is
  // architecturally correct, not a guess, so this doesn't count as an inferred field.
  const numKeyValueHeads =
    typeof raw.num_key_value_heads === 'number' ? raw.num_key_value_heads : numAttentionHeads;
  const intermediateSize = pick<number>(raw, ['intermediate_size', 'n_inner', 'ffn_dim'], hiddenSize * 4, 'intermediateSize', inferred);
  const vocabSize = pick<number>(raw, ['vocab_size'], 32000, 'vocabSize', inferred);
  const maxContext = pick<number>(raw, ['max_position_embeddings', 'n_positions', 'n_ctx'], 2048, 'maxContext', inferred);

  const normKind: NormKind = raw.rms_norm_eps !== undefined ? 'rmsnorm' : 'layernorm';

  const activation = String(pick<string>(raw, ['hidden_act', 'activation_function'], 'gelu', 'ffnKind', inferred)).toLowerCase();
  const ffnKind: FFNKind = /glu|silu|swish/.test(activation) ? 'swiglu' : 'gelu';

  const usesRope = raw.rope_theta !== undefined || raw.rotary_pct !== undefined || raw.rotary_emb_base !== undefined;
  const positionKind: PositionKind = usesRope
    ? 'rope'
    : raw.position_embedding_type === 'alibi'
      ? 'alibi'
      : 'learned';
  if (!usesRope && raw.position_embedding_type === undefined) inferred.push('positionKind');

  let useBias: boolean;
  if (typeof raw.attention_bias === 'boolean') useBias = raw.attention_bias;
  else if (typeof raw.qkv_bias === 'boolean') useBias = raw.qkv_bias;
  else {
    useBias = BIAS_DEFAULT_BY_MODEL_TYPE[modelType] ?? false;
    inferred.push('useBias');
  }

  // HF's PretrainedConfig base class defaults tie_word_embeddings to true when
  // a model doesn't override it, so an absent key is a real fact, not a guess.
  const tieEmbeddings = typeof raw.tie_word_embeddings === 'boolean' ? raw.tie_word_embeddings : true;

  const config: ModelConfig = {
    name: displayName,
    numLayers,
    hiddenSize,
    numAttentionHeads,
    numKeyValueHeads,
    intermediateSize,
    vocabSize,
    maxContext,
    ffnKind,
    normKind,
    positionKind,
    useBias,
    tieEmbeddings,
  };

  return { config, inferredFields: inferred };
}

function extractLicense(info: Record<string, unknown>): string {
  const cardData = info.cardData as Record<string, unknown> | undefined;
  if (cardData && typeof cardData.license === 'string') return cardData.license;
  const tags = (info.tags as string[] | undefined) ?? [];
  const licenseTag = tags.find((t) => t.startsWith('license:'));
  if (licenseTag) return licenseTag.slice('license:'.length);
  return 'unknown';
}

/** Fetch and normalize a model's architecture config + metadata from the HF Hub. */
export async function fetchHFModel(modelId: string): Promise<HFFetchResult> {
  const id = modelId.trim().replace(/^\/|\/$/g, '');
  if (!id) {
    throw new HFFetchError('Enter a model ID, e.g. "mistralai/Mistral-7B-v0.1" or the canonical "gpt2".');
  }

  // Fire all three independent requests concurrently rather than chaining them.
  const infoPromise = fetch(INFO_URL(id), { mode: 'cors' });
  const configPromise = fetch(CONFIG_URL(id), { mode: 'cors' });
  const cleanedSafetensorsPromise = fetchCleanedSafetensorsParams(id);

  let infoRes: Response;
  try {
    infoRes = await infoPromise;
  } catch {
    throw new HFFetchError('Network request failed — check your connection and try again.');
  }
  // The Hub API returns 401 (not 404) for a nonexistent ID as well as a private one,
  // to avoid leaking which private repos exist — both read as "not found" to a user.
  if (infoRes.status === 404 || infoRes.status === 401) {
    throw new HFFetchError(`"${id}" wasn't found on the Hugging Face Hub — check the spelling, or it may be a private repo.`);
  }
  if (!infoRes.ok) throw new HFFetchError(`Hub API returned ${infoRes.status} for "${id}".`);
  const infoJson = (await infoRes.json()) as Record<string, unknown>;

  const gated = Boolean(infoJson.gated);

  let configRes: Response;
  try {
    configRes = await configPromise;
  } catch {
    throw new HFFetchError('Network request failed while fetching config.json.');
  }
  if (configRes.status === 401 || configRes.status === 403 || gated) {
    throw new HFFetchError(`"${id}" is a gated model on the Hub and requires authentication. Try an ungated model instead.`);
  }
  if (!configRes.ok) throw new HFFetchError(`Could not fetch config.json for "${id}" (HTTP ${configRes.status}).`);
  const rawConfig = (await configRes.json()) as Record<string, unknown>;

  const { config, inferredFields } = normalizeHFConfig(rawConfig, id);

  const safetensorsSummary = infoJson.safetensors as { total?: number } | undefined;
  const cleaned = await cleanedSafetensorsPromise;
  const architectures = rawConfig.architectures as string[] | undefined;

  const info: HFModelInfo = {
    id,
    license: extractLicense(infoJson),
    downloads: Number(infoJson.downloads ?? 0),
    likes: Number(infoJson.likes ?? 0),
    pipelineTag: (infoJson.pipeline_tag as string) ?? null,
    gated,
    architectureClass: architectures?.[0] ?? (rawConfig.model_type as string) ?? null,
    realParamCount: cleaned?.realParams ?? safetensorsSummary?.total ?? null,
    excludedBufferParams: cleaned?.excludedBufferParams ?? 0,
  };

  return { config, info, raw: rawConfig, inferredFields };
}
