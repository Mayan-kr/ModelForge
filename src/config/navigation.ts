import type { LucideIcon } from 'lucide-react';
import {
  Home,
  Boxes,
  PieChart,
  Layers,
  GitCompareArrows,
  Cpu,
  HardDrive,
  Calculator,
  FlaskConical,
  Database,
  Binary,
  Workflow,
  Merge,
  Grid3x3,
  SlidersHorizontal,
} from 'lucide-react';

export interface NavItem {
  id: string;
  label: string;
  path: string;
  icon: LucideIcon;
  /** Which spec module this maps to. */
  module?: number;
  /** false => shown in the nav but not yet implemented. */
  available: boolean;
  /** Short description for tiles on the home page. */
  description?: string;
  group: 'Explore' | 'Estimate' | 'Simulate';
}

/**
 * Single source of truth for routes + sidebar + home tiles.
 *
 * Three flagship modules are live in this build; the rest are declared so the
 * information architecture is complete and each is trivially extensible.
 */
export const NAV_ITEMS: NavItem[] = [
  { id: 'home', label: 'Overview', path: '/', icon: Home, available: true, group: 'Explore' },

  // ---- Explore ----------------------------------------------------------
  {
    id: 'transformer',
    label: 'Transformer Visualizer',
    path: '/transformer',
    icon: Boxes,
    module: 1,
    available: true,
    group: 'Explore',
    description: 'Walk the full decoder stack block by block — shapes, params, FLOPs and memory for each.',
  },
  {
    id: 'params',
    label: 'Parameter Explorer',
    path: '/parameters',
    icon: PieChart,
    module: 2,
    available: false,
    group: 'Explore',
    description: 'See exactly where every weight lives: attention vs MLP vs embeddings.',
  },
  {
    id: 'lora',
    label: 'LoRA Visualizer',
    path: '/lora',
    icon: Layers,
    module: 3,
    available: true,
    group: 'Explore',
    description: 'Watch W freeze and A·B train. Tune rank, alpha and targets and see the savings.',
  },
  {
    id: 'attention',
    label: 'Attention Visualizer',
    path: '/attention',
    icon: Grid3x3,
    module: 13,
    available: false,
    group: 'Explore',
    description: 'Hover tokens and watch the attention heatmap light up.',
  },

  // ---- Estimate ---------------------------------------------------------
  {
    id: 'memory',
    label: 'Memory Calculator',
    path: '/memory',
    icon: Calculator,
    module: 5,
    available: true,
    group: 'Estimate',
    description: 'Break VRAM into weights, gradients, optimizer, activations & KV cache.',
  },
  {
    id: 'compare',
    label: 'Fine-Tuning Compare',
    path: '/compare',
    icon: GitCompareArrows,
    module: 4,
    available: false,
    group: 'Estimate',
    description: 'Full FT vs LoRA vs QLoRA vs IA³ vs prefix/prompt tuning, side by side.',
  },
  {
    id: 'gpu',
    label: 'GPU Estimator',
    path: '/gpu',
    icon: Cpu,
    module: 6,
    available: false,
    group: 'Estimate',
    description: 'Will it fit? Max batch and context per GPU, from a 3060 to an H100.',
  },
  {
    id: 'flops',
    label: 'FLOPs & Cost',
    path: '/flops',
    icon: HardDrive,
    module: 7,
    available: false,
    group: 'Estimate',
    description: 'Training FLOPs, wall-clock hours, energy and cloud cost.',
  },
  {
    id: 'quant',
    label: 'Quantization Lab',
    path: '/quantization',
    icon: Binary,
    module: 10,
    available: false,
    group: 'Estimate',
    description: 'FP32 → INT4: trade memory and speed against accuracy.',
  },

  // ---- Simulate ---------------------------------------------------------
  {
    id: 'timeline',
    label: 'Training Timeline',
    path: '/timeline',
    icon: Workflow,
    module: 11,
    available: false,
    group: 'Simulate',
    description: 'Animate the forward → loss → backward → optimizer pipeline.',
  },
  {
    id: 'merge',
    label: 'Merge LoRA',
    path: '/merge',
    icon: Merge,
    module: 12,
    available: false,
    group: 'Simulate',
    description: 'Fold A·B back into W and prove the math is a no-op at inference.',
  },
  {
    id: 'playground',
    label: 'Playground',
    path: '/playground',
    icon: SlidersHorizontal,
    module: 14,
    available: false,
    group: 'Simulate',
    description: 'Drag every knob and watch params, VRAM and time recompute live.',
  },
  {
    id: 'sandbox',
    label: 'Live Sandbox',
    path: '/sandbox',
    icon: FlaskConical,
    module: 8,
    available: false,
    group: 'Simulate',
    description: 'Run a tiny LoRA fine-tune and stream loss, VRAM and gradient norm.',
  },
  {
    id: 'models',
    label: 'Model Database',
    path: '/models',
    icon: Database,
    module: 9,
    available: false,
    group: 'Explore',
    description: 'Architecture metadata for popular open models, pulled from the Hub.',
  },
];

export const AVAILABLE_ITEMS = NAV_ITEMS.filter((i) => i.available && i.id !== 'home');
