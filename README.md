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

This build ships **ten fully-interactive modules** on top of a complete, tested calculation
engine. The remaining modules are declared in the information architecture and share the same
core library.

| Module | What it does |
| ------ | ------------ |
| **1 · Transformer Visualizer** | Walk the decoder stack block-by-block. Click any block for its tensor shapes, parameter count, per-token FLOPs and activation memory. |
| **2 · Parameter Explorer** | Donut + bar breakdown of every parameter group; drill into the individual Q/K/V/O and MLP matrix shapes. |
| **3 · LoRA Visualizer** | Animated `W + B·A` decomposition. Tune rank, alpha, dropout and target modules; watch the trainable footprint and memory savings update live. |
| **4 · Fine-Tuning Compare** | Full FT vs LoRA vs QLoRA vs AdaLoRA vs IA³ vs prefix/prompt tuning — trainable params and GPU memory computed live, speed/accuracy/complexity as literature-grounded trends. |
| **5 · Memory Calculator** | Decompose VRAM into weights, gradients, optimizer states, activations and KV cache. Toggle precision, optimizer, gradient checkpointing & FlashAttention, and check whether it fits a chosen GPU. |
| **6 · GPU Estimator** | Sweep the whole GPU database (RTX 3060 → H100 → MI300X) against your scenario: can it train, can it infer, max batch, max context, decode throughput. |
| **7 · FLOPs & Cost Calculator** | Forward/backward/training FLOPs, wall-clock training hours, energy (kWh) and cloud rental cost for a full run. |
| **9 · Model Database** | Fetch real architecture metadata for any public model straight from the Hugging Face Hub — no backend, just a browser `fetch()`. Cross-checks this app's computed parameter count against the repo's actual safetensors weights, correcting for non-trainable buffers some checkpoints serialize as if they were parameters. Load any fetched model directly into every other module. |
| **10 · Quantization Lab** | FP32 → INT4, plus GPTQ, AWQ and GGUF — exact computed memory per scheme alongside illustrative accuracy/speed trends. |
| **13 · Attention Visualizer** | Hover any token in a live causal-attention heatmap to see its full attention distribution. Patterns are deterministic, illustrative reconstructions of well-documented real head behaviors (attention sinks, induction heads, local windows) — clearly labeled as such, since this app runs no model weights. |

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
| [`gpus.ts`](src/core/gpus.ts) | GPU database (memory, bandwidth, TFLOPs, TDP, cost). |
| [`precision.ts`](src/core/precision.ts) | Bytes-per-element for every numeric format. |
| [`fineTuneMethods.ts`](src/core/fineTuneMethods.ts) | Qualitative profiles (accuracy/complexity/speed) for all 7 fine-tuning strategies. |
| [`gpuEstimator.ts`](src/core/gpuEstimator.ts) | Max-batch / max-context binary search and roofline inference-throughput model. |
| [`quantization.ts`](src/core/quantization.ts) | FP32→INT4 plus GPTQ/AWQ/GGUF scheme catalog. |
| [`modelHub.ts`](src/core/modelHub.ts) | HuggingFace Hub client: fetches `config.json` + repo metadata, normalizes field-name variance across architecture families into `ModelConfig`, and cross-checks against the real safetensors parameter count. |
| [`attention.ts`](src/core/attention.ts) | Deterministic, illustrative causal-attention pattern generator for the Attention Visualizer. |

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

**Inference throughput** uses a roofline model — memory-bandwidth-bound at small batch (tokens/sec
∝ bandwidth / model size), compute-bound once batch grows enough to saturate FLOPs; the estimate
is the smaller (limiting) of the two.

_Validated:_ the engine reproduces LLaMA-2 7B at **6.74B** parameters and GPT-2 small at ~124M,
plus FLOPs/GPU-fit/quantization/attention/model-hub invariants — 31 tests total
(see [`src/core/__tests__`](src/core/__tests__)). The Model Database's normalizer is tested against
real `config.json` bodies fetched live from six different HF architecture families, and its
parameter cross-check has been hand-verified against actual safetensors headers for GPT-2 and
Pythia down to the exact element.

## 🛠 Tech stack

**React 18 · TypeScript · Vite · Material UI v6 · Framer Motion · Recharts · Lucide.**
Everything, including the Model Database's HuggingFace Hub lookups, runs client-side — the app
deploys as a static site with no backend at all. A FastAPI/PostgreSQL backend (for a cached,
rate-limit-protected Hub proxy at real scale, and the training sandbox) is a possible future
addition, not a requirement.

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
│   ├── lora/              # LoRA matrix diagram
│   └── attention/         # Attention heatmap grid
└── pages/                 # HomePage + the ten live module pages
```

## 🗺 Roadmap

Still on the nav as placeholders: Training Timeline, Merge-LoRA Simulator, Playground, and the
(genuinely GPU-requiring) Live Sandbox. Each is a thin UI layer over the existing core — most of
the estimator math they'd need already exists in `src/core`.

## 📄 License

MIT. Educational estimates only — real memory and throughput depend on framework, kernels and
hardware.
