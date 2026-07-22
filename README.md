<div align="center">

# 🔬 ModelForge

### Interactive Transformer, LoRA & Fine-Tuning Simulator

Learn exactly how Large Language Models work internally — and what it costs to train them — **without a GPU**.

_"Figma + VSCode + HuggingFace + NVIDIA Nsight" for LLMs._

</div>

---

## What is this?

ModelForge is an open-source, browser-based educational platform for understanding transformer
internals and fine-tuning economics. Every number is computed **live in your browser** from first
principles — no backend, no telemetry, no waiting.

It's built to answer questions like:

- Why does LoRA save memory? Where are the adapters inserted?
- How many parameters are actually trainable?
- How much VRAM do I need to fine-tune a 7B model? Why can't I train a 70B on a 4090?
- How do optimizer states blow up memory? Why does sequence length increase VRAM?
- What changes at training vs inference time?

## ✨ Live modules

This build ships **three fully-interactive flagship modules** on top of a complete, tested
calculation engine. The remaining modules are declared in the information architecture and share
the same core library.

| Module | What it does |
| ------ | ------------ |
| **1 · Transformer Visualizer** | Walk the decoder stack block-by-block. Click any block for its tensor shapes, parameter count, per-token FLOPs and activation memory. |
| **3 · LoRA Visualizer** | Animated `W + B·A` decomposition. Tune rank, alpha, dropout and target modules; watch the trainable footprint and memory savings update live. |
| **5 · Memory Calculator** | Decompose VRAM into weights, gradients, optimizer states, activations and KV cache. Toggle precision, optimizer, gradient checkpointing & FlashAttention, and check whether it fits a chosen GPU. |

The **Learning Mode** toggle (Simple / Engineer / Research) re-writes every explanation in the app
at the reader's chosen depth.

## 🧮 The calculation engine

All math lives in [`src/core/`](src/core) as pure, framework-free TypeScript — fully unit-tested and
reusable. Nothing is hardcoded; every figure derives from the model dimensions.

| File | Responsibility |
| ---- | -------------- |
| [`params.ts`](src/core/params.ts) | Parameter counting for a decoder-only transformer (matches HF `num_parameters()` for standard architectures). |
| [`lora.ts`](src/core/lora.ts) | LoRA trainable-parameter math and compression ratios. |
| [`memory.ts`](src/core/memory.ts) | Training/inference VRAM: weights, gradients, optimizer, activations, KV cache. |
| [`flops.ts`](src/core/flops.ts) | Forward/backward FLOPs (the 6N rule) and training-time estimates. |
| [`transformerBlocks.ts`](src/core/transformerBlocks.ts) | Per-block decomposition used by the visualizer. |
| [`models.ts`](src/core/models.ts) | Curated presets (GPT-2 → LLaMA-2 70B) from published configs. |
| [`gpus.ts`](src/core/gpus.ts) | GPU database (memory, bandwidth, TFLOPs, cost). |
| [`precision.ts`](src/core/precision.ts) | Bytes-per-element for every numeric format. |

### Key formulas

**Parameters** (per transformer block, ×L layers):

```
Attention   = L · (2H² + 2·H·d_kv)          d_kv = n_kv · (H / n_h)   (GQA-aware)
FFN (GeLU)  = L · 2·H·d_ff
FFN (SwiGLU)= L · 3·H·d_ff
Embedding   = V · H     Head = V · H (0 if tied)     Norm = (2L+1)·H  (RMSNorm)
```

**LoRA** — a full update ΔW (d_out × d_in) is replaced by `B·A`:

```
trainable = Σ_targets  r · (d_in + d_out) · L        y = W·x + (α/r)·B·(A·x)
```

**Training VRAM**:

```
total = weights + gradients + optimizer + activations + overhead
      = P·bytes  +  P_train·2  +  P_train·(state + 4 master)  +  f(B,S,L,H,d_ff)  +  (0.8GB + 5%)
```

AdamW mixed-precision costs **12 bytes per trainable parameter** (two fp32 moments + fp32 master) —
which is why freezing the base weights with LoRA is such a large win.

_Validated:_ the engine reproduces LLaMA-2 7B at **6.74B** parameters and GPT-2 small at ~124M
(see [`src/core/__tests__`](src/core/__tests__)).

## 🛠 Tech stack

**React 18 · TypeScript · Vite · Material UI v6 · Framer Motion · Recharts · Lucide.**
All estimates are client-side — the app deploys as a static site. A FastAPI/PostgreSQL backend
(for the live HuggingFace model database and the training sandbox) is planned but not required.

## 🚀 Getting started

```bash
npm install
npm run dev        # http://localhost:5173
```

Other scripts:

```bash
npm run build      # type-check + production build
npm run typecheck  # tsc --noEmit
npm run test       # vitest (engine unit tests)
```

## 📁 Project structure

```
src/
├── core/                  # framework-free calculation engine (+ tests)
├── theme/                 # MUI dark/glassmorphism design system
├── context/               # LearningMode + shared ModelConfig
├── config/                # navigation / module registry (single source of truth)
├── components/
│   ├── common/            # GlassCard, StatTile, InfoTip, LearningText, ModelPicker …
│   ├── layout/            # AppShell, Sidebar, TopBar, LearningModeToggle
│   └── lora/              # LoRA matrix diagram
└── pages/                 # HomePage + the three flagship module pages
```

## 🗺 Roadmap

The nav lists every planned module (Parameter Explorer, Fine-Tuning Compare, GPU Estimator, FLOPs
& Cost, Quantization Lab, Training Timeline, Merge-LoRA, Playground, Attention Visualizer, Live
Sandbox, Model Database). Each is a thin UI layer over the existing core — the estimator functions
already exist in `src/core`.

## 📄 License

MIT. Educational estimates only — real memory and throughput depend on framework, kernels and
hardware.
