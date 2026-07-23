import type { GPU, ModelConfig } from './types';
import { computeParams } from './params';

/**
 * FLOPs, training-time, energy and cost estimation.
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
  /** Forward-pass FLOPs for one token (matmuls + attention). */
  forwardFlopsPerToken: number;
  /** The attention QKᵀ/softmax·V slice of the forward pass (scales with sequence length). */
  attentionFlopsPerToken: number;
  /** Backward-pass FLOPs for one token — approximated as 2× the forward pass. */
  backwardFlopsPerToken: number;
  /** forward + backward, per token. */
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

  // The head/output projection always performs a real h→V matmul at runtime,
  // whether or not its weights are tied to the input embedding — tying only
  // affects storage, not compute. Summing attention+mlp+head directly (rather
  // than subtracting embedding/position from the total) avoids silently
  // dropping the head's FLOPs for tied-embedding models (GPT-2, SmolLM2,
  // Gemma, Qwen2, ...), which was undercounting forward FLOPs by up to ~30%.
  const matmulParams = params.byGroup.attention + params.byGroup.mlp + cfg.vocabSize * cfg.hiddenSize;

  const matmulFlopsPerToken = 2 * matmulParams;

  // Attention QKᵀ and (softmax)·V both cost ~2 · L · s · d_head · n_head per
  // token = 2 · L · s · h. Combined ≈ 4 · L · s · h per token.
  const attentionFlopsPerToken = 4 * cfg.numLayers * s * cfg.hiddenSize;

  const forwardFlopsPerToken = matmulFlopsPerToken + attentionFlopsPerToken;
  // Backward pass ≈ 2× the forward pass (one pass for dL/dx, one for dL/dW).
  const backwardFlopsPerToken = 2 * forwardFlopsPerToken;
  const trainFlopsPerToken = forwardFlopsPerToken + backwardFlopsPerToken;

  const tokensPerStep = s * b;
  const trainFlopsPerStep = trainFlopsPerToken * tokensPerStep;
  const totalTrainFlops = trainFlopsPerToken * datasetTokens * epochs;
  const inferenceFlopsPerSequence = forwardFlopsPerToken * s;

  return {
    matmulParams,
    forwardFlopsPerToken,
    attentionFlopsPerToken,
    backwardFlopsPerToken,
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

/** Energy drawn by the GPU over the training run, in kWh — board TDP × hours. */
export function estimateEnergyKWh(hours: number, gpu: GPU): number {
  return (gpu.tdpWatts / 1000) * hours;
}

/** Electricity cost for the run at a given rate (USD per kWh; ~$0.15 is a common US average). */
export function estimateEnergyCostUSD(hours: number, gpu: GPU, usdPerKWh = 0.15): number {
  return estimateEnergyKWh(hours, gpu) * usdPerKWh;
}

/** Cloud rental cost for the run at the GPU's listed hourly rate. */
export function estimateCloudCostUSD(hours: number, gpu: GPU): number {
  return hours * gpu.usdPerHour;
}
