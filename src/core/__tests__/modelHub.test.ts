import { describe, it, expect } from 'vitest';
import { normalizeHFConfig } from '../modelHub';

// Real config.json bodies fetched live from huggingface.co, frozen here so the
// normalizer is tested against ground truth rather than hand-written fixtures.

const PHI2 = {
  architectures: ['PhiForCausalLM'], hidden_act: 'gelu_new', hidden_size: 2560,
  intermediate_size: 10240, layer_norm_eps: 0.00001, max_position_embeddings: 2048,
  model_type: 'phi', num_attention_heads: 32, num_hidden_layers: 32, num_key_value_heads: 32,
  rope_theta: 10000, tie_word_embeddings: false, vocab_size: 51200,
};

const QWEN2_0_5B = {
  architectures: ['Qwen2ForCausalLM'], hidden_act: 'silu', hidden_size: 896,
  intermediate_size: 4864, max_position_embeddings: 131072, model_type: 'qwen2',
  num_attention_heads: 14, num_hidden_layers: 24, num_key_value_heads: 2,
  rms_norm_eps: 0.000001, rope_theta: 1000000, tie_word_embeddings: true, vocab_size: 151936,
};

const PYTHIA_160M = {
  architectures: ['GPTNeoXForCausalLM'], hidden_act: 'gelu', hidden_size: 768,
  intermediate_size: 3072, layer_norm_eps: 0.00001, max_position_embeddings: 2048,
  model_type: 'gpt_neox', num_attention_heads: 12, num_hidden_layers: 12,
  rotary_emb_base: 10000, rotary_pct: 0.25, tie_word_embeddings: false, vocab_size: 50304,
};

const GPT_NEO_125M = {
  activation_function: 'gelu_new', architectures: ['GPTNeoForCausalLM'], hidden_size: 768,
  intermediate_size: null, layer_norm_epsilon: 0.00001, max_position_embeddings: 2048,
  model_type: 'gpt_neo', num_heads: 12, num_layers: 12, vocab_size: 50257,
};

const SMOLLM2_135M = {
  architectures: ['LlamaForCausalLM'], attention_bias: false, hidden_act: 'silu', hidden_size: 576,
  intermediate_size: 1536, max_position_embeddings: 8192, model_type: 'llama',
  num_attention_heads: 9, num_hidden_layers: 30, num_key_value_heads: 3, rms_norm_eps: 0.00001,
  rope_theta: 100000, tie_word_embeddings: true, vocab_size: 49152,
};

const MISTRAL_7B = {
  architectures: ['MistralForCausalLM'], hidden_act: 'silu', hidden_size: 4096,
  intermediate_size: 14336, max_position_embeddings: 32768, model_type: 'mistral',
  num_attention_heads: 32, num_hidden_layers: 32, num_key_value_heads: 8, rms_norm_eps: 0.00001,
  rope_theta: 10000, tie_word_embeddings: false, vocab_size: 32000,
};

describe('normalizeHFConfig against real HF config.json bodies', () => {
  it('Phi-2: standard MHA, gelu MLP, layernorm, rope, bias', () => {
    const { config } = normalizeHFConfig(PHI2, 'phi-2');
    expect(config.numLayers).toBe(32);
    expect(config.hiddenSize).toBe(2560);
    expect(config.numAttentionHeads).toBe(32);
    expect(config.numKeyValueHeads).toBe(32);
    expect(config.ffnKind).toBe('gelu');
    expect(config.normKind).toBe('layernorm');
    expect(config.positionKind).toBe('rope');
    expect(config.tieEmbeddings).toBe(false);
  });

  it('Qwen2-0.5B: GQA, swiglu, rmsnorm, tied embeddings', () => {
    const { config } = normalizeHFConfig(QWEN2_0_5B, 'qwen2-0.5b');
    expect(config.numKeyValueHeads).toBe(2);
    expect(config.numAttentionHeads).toBe(14);
    expect(config.ffnKind).toBe('swiglu');
    expect(config.normKind).toBe('rmsnorm');
    expect(config.tieEmbeddings).toBe(true);
  });

  it('Pythia-160M: rope detected via rotary_emb_base (no rope_theta key)', () => {
    const { config } = normalizeHFConfig(PYTHIA_160M, 'pythia-160m');
    expect(config.positionKind).toBe('rope');
    expect(config.normKind).toBe('layernorm');
    expect(config.ffnKind).toBe('gelu');
  });

  it('GPT-Neo-125M: null intermediate_size falls back, num_layers/num_heads aliases resolve', () => {
    const { config, inferredFields } = normalizeHFConfig(GPT_NEO_125M, 'gpt-neo-125m');
    expect(config.numLayers).toBe(12);
    expect(config.numAttentionHeads).toBe(12);
    expect(config.intermediateSize).toBe(768 * 4); // null in source -> defaulted from hiddenSize
    expect(inferredFields).toContain('intermediateSize');
    // No tie_word_embeddings key present -> HF base-class default of true, not a guess.
    expect(config.tieEmbeddings).toBe(true);
  });

  it('SmolLM2-135M: explicit attention_bias respected over model-type default', () => {
    const { config, inferredFields } = normalizeHFConfig(SMOLLM2_135M, 'smollm2-135m');
    expect(config.useBias).toBe(false);
    expect(inferredFields).not.toContain('useBias');
    expect(config.numKeyValueHeads).toBe(3);
  });

  it('Mistral-7B: matches the MODEL_PRESETS entry dimensions', () => {
    const { config } = normalizeHFConfig(MISTRAL_7B, 'mistral-7b');
    expect(config.numLayers).toBe(32);
    expect(config.hiddenSize).toBe(4096);
    expect(config.intermediateSize).toBe(14336);
    expect(config.numKeyValueHeads).toBe(8);
    expect(config.vocabSize).toBe(32000);
  });
});
