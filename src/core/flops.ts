import type { ModelConfig } from './types';
import { computeParams } from './params';

/**
 * FLOPs and training-time estimation.
 *
 * The workhorse approximation (Kaplan et al. / the "6N" rule):
 *
 *   forward pass  ≈ 2 · N · T   FLOPs
 *   backward pass ≈ 4 · N · T   FLOPs   (roughly 2× the forward)
 *   training step ≈ 6 · N · T   FLOPs
 *
 * where N = number of (matmul) parameters and T = number of tokens processed.
 * The factor of 2 counts one multiply + one add per parameter per token.
 *
 * We add the attention score/So-V term explicitly because it scales with
 * sequence length and is *not* captured by the parameter count.
 */

export interface FlopsInput {
  config: ModelConfig;
  seqLen: number;
  batchSize: number;
  /** Total tokens in the fine-tuning set (for wall-clock estimates). */
  datasetTokens: number;
  epochs: number;
}

export interface FlopsBreakdown {
  /** N used in the 2N rule: parameters that participate in matmuls. */
  matmulParams: number;
  forwardFlopsPerToken: number;
  attentionFlopsPerToken: number;
  trainFlopsPerToken: number;
  /** FLOPs for one training step (batch · seq tokens). */
  trainFlopsPerStep: number;
  /** FLOPs to run the full dataset for the requested epochs. */
  totalTrainFlops: number;
  /** FLOPs to process one sequence at inference (forward only). */
  inferenceFlopsPerSequence: number;
}

export function computeFlops(input: FlopsInput): FlopsBreakdown {
  const { config: cfg, seqLen: s, batchSize: b, datasetTokens, epochs } = input;
  const params = computeParams(cfg);

  // Exclude the embedding lookup (a gather, not a matmul). If embeddings are
  // untied, the output head *is* a matmul and stays counted.
  const matmulParams = params.total - params.byGroup.embedding - params.byGroup.position;

  const forwardFlopsPerToken = 2 * matmulParams;

  // Attention QKᵀ and (softmax)·V both cost ~2 · L · s · d_head · n_head per
  // token = 2 · L · s · h. Combined ≈ 4 · L · s · h per token.
  const attentionFlopsPerToken = 4 * cfg.numLayers * s * cfg.hiddenSize;

  const forwardTotalPerToken = forwardFlopsPerToken + attentionFlopsPerToken;
  // Training = forward + backward ≈ 3× forward.
  const trainFlopsPerToken = 3 * forwardTotalPerToken;

  const tokensPerStep = s * b;
  const trainFlopsPerStep = trainFlopsPerToken * tokensPerStep;
  const totalTrainFlops = trainFlopsPerToken * datasetTokens * epochs;
  const inferenceFlopsPerSequence = forwardTotalPerToken * s;

  return {
    matmulParams,
    forwardFlopsPerToken,
    attentionFlopsPerToken,
    trainFlopsPerToken,
    trainFlopsPerStep,
    totalTrainFlops,
    inferenceFlopsPerSequence,
  };
}

/**
 * Estimate wall-clock training time on a given accelerator.
 *
 * @param totalFlops   total training FLOPs
 * @param peakTFLOPs   device peak (dense fp16/bf16) throughput
 * @param utilization  Model FLOPs Utilization (MFU); 0.3–0.5 is typical
 */
export function estimateTrainingHours(
  totalFlops: number,
  peakTFLOPs: number,
  utilization = 0.4,
): number {
  const effectiveFlopsPerSec = peakTFLOPs * 1e12 * utilization;
  return totalFlops / effectiveFlopsPerSec / 3600;
}
