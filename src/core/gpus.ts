import type { GPU } from './types';

/**
 * GPU database for the estimator.
 *
 * Figures are approximate, vendor-published dense FP16/BF16 tensor-core
 * throughput, memory and board TDP. usdPerHour is a rough cloud rental
 * figure for cost estimates, not a live price.
 */
export const GPUS: GPU[] = [
  { id: 'rtx3060', name: 'RTX 3060', vendor: 'NVIDIA', memoryGB: 12, bandwidthGBs: 360, fp16TFLOPs: 51, usdPerHour: 0.2, tdpWatts: 170, tier: 'consumer' },
  { id: 'rtx4060ti', name: 'RTX 4060 Ti 16GB', vendor: 'NVIDIA', memoryGB: 16, bandwidthGBs: 288, fp16TFLOPs: 88, usdPerHour: 0.3, tdpWatts: 165, tier: 'consumer' },
  { id: 'rtx4090', name: 'RTX 4090', vendor: 'NVIDIA', memoryGB: 24, bandwidthGBs: 1008, fp16TFLOPs: 165, usdPerHour: 0.7, tdpWatts: 450, tier: 'prosumer' },
  { id: 'l4', name: 'NVIDIA L4', vendor: 'NVIDIA', memoryGB: 24, bandwidthGBs: 300, fp16TFLOPs: 121, usdPerHour: 0.8, tdpWatts: 72, tier: 'datacenter' },
  { id: 'a100-40', name: 'A100 40GB', vendor: 'NVIDIA', memoryGB: 40, bandwidthGBs: 1555, fp16TFLOPs: 312, usdPerHour: 1.6, tdpWatts: 400, tier: 'datacenter' },
  { id: 'a100-80', name: 'A100 80GB', vendor: 'NVIDIA', memoryGB: 80, bandwidthGBs: 2039, fp16TFLOPs: 312, usdPerHour: 2.0, tdpWatts: 400, tier: 'datacenter' },
  { id: 'l40s', name: 'NVIDIA L40S', vendor: 'NVIDIA', memoryGB: 48, bandwidthGBs: 864, fp16TFLOPs: 362, usdPerHour: 1.1, tdpWatts: 350, tier: 'datacenter' },
  { id: 'h100', name: 'H100 80GB SXM', vendor: 'NVIDIA', memoryGB: 80, bandwidthGBs: 3350, fp16TFLOPs: 990, usdPerHour: 3.0, tdpWatts: 700, tier: 'datacenter' },
  { id: 'mi300x', name: 'AMD MI300X', vendor: 'AMD', memoryGB: 192, bandwidthGBs: 5300, fp16TFLOPs: 1300, usdPerHour: 3.5, tdpWatts: 750, tier: 'datacenter' },
];

export function findGPU(id: string): GPU | undefined {
  return GPUS.find((g) => g.id === id);
}
