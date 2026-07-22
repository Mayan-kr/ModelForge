import { useMemo, useState } from 'react';
import {
  Box,
  Chip,
  FormControlLabel,
  MenuItem,
  Slider,
  Stack,
  Switch,
  TextField,
  ToggleButton,
  ToggleButtonGroup,
  Typography,
} from '@mui/material';
import Grid from '@mui/material/Grid2';
import { motion } from 'framer-motion';
import { Cpu } from 'lucide-react';
import { GlassCard } from '@/components/common/GlassCard';
import { PageHeader } from '@/components/common/PageHeader';
import { ModelPicker } from '@/components/common/ModelPicker';
import { LearningText } from '@/components/common/LearningText';
import { InfoTip } from '@/components/common/InfoTip';
import { useModelConfig } from '@/context/ModelConfigContext';
import {
  computeMemory,
  bytesToGB,
  formatBytes,
  formatCount,
  formatPercent,
  GPUS,
  OPTIMIZER_LABELS,
  PRECISION_LABELS,
  type FineTuneMethod,
  type Optimizer,
  type Precision,
} from '@/core';
import { palette, groupColors } from '@/theme/theme';

const METHODS: { id: FineTuneMethod; label: string }[] = [
  { id: 'full', label: 'Full FT' },
  { id: 'lora', label: 'LoRA' },
  { id: 'qlora', label: 'QLoRA' },
  { id: 'ia3', label: 'IA³' },
  { id: 'prefix', label: 'Prefix' },
];

const PRECISIONS: Precision[] = ['fp32', 'bf16', 'fp16', 'int8', 'int4'];
const OPTIMIZERS: Optimizer[] = ['adamw', 'adam8bit', 'sgd_momentum', 'sgd', 'adafactor'];
const SEQ_OPTIONS = [512, 1024, 2048, 4096, 8192, 16384];

export function MemoryPage() {
  const { model, lora } = useModelConfig();
  const [method, setMethod] = useState<FineTuneMethod>('lora');
  const [mode, setMode] = useState<'training' | 'inference'>('training');
  const [weightPrecision, setWeightPrecision] = useState<Precision>('bf16');
  const [optimizer, setOptimizer] = useState<Optimizer>('adamw');
  const [batchSize, setBatchSize] = useState(1);
  const [seqLen, setSeqLen] = useState(2048);
  const [gradientCheckpointing, setGradientCheckpointing] = useState(false);
  const [flashAttention, setFlashAttention] = useState(true);
  const [gpuId, setGpuId] = useState('a100-80');

  const result = useMemo(
    () =>
      computeMemory({
        config: model,
        method,
        lora,
        weightPrecision: method === 'qlora' ? 'int4' : weightPrecision,
        optimizer,
        batchSize,
        seqLen,
        gradientCheckpointing,
        flashAttention,
        mode,
      }),
    [model, method, lora, weightPrecision, optimizer, batchSize, seqLen, gradientCheckpointing, flashAttention, mode],
  );

  const gpu = GPUS.find((g) => g.id === gpuId)!;
  const totalGB = bytesToGB(result.totalBytes);
  const fits = totalGB <= gpu.memoryGB;
  const utilPct = Math.min(100, (totalGB / gpu.memoryGB) * 100);

  return (
    <Box>
      <PageHeader
        eyebrow="Module 5"
        title="Memory Calculator"
        subtitle="Break VRAM into its real components — weights, gradients, optimizer states, activations and KV cache — and check whether it fits your GPU."
        actions={<ModelPicker />}
      />

      <Grid container spacing={3}>
        {/* ---- Controls ---- */}
        <Grid size={{ xs: 12, md: 4 }}>
          <GlassCard>
            <Typography variant="h6" sx={{ mb: 2 }}>
              Scenario
            </Typography>

            <ToggleButtonGroup
              exclusive
              fullWidth
              size="small"
              value={mode}
              onChange={(_, v) => v && setMode(v)}
              sx={{ mb: 2 }}
            >
              <ToggleButton value="training">Training</ToggleButton>
              <ToggleButton value="inference">Inference</ToggleButton>
            </ToggleButtonGroup>

            <Typography variant="caption" sx={{ color: palette.textSecondary }}>Method</Typography>
            <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 0.75, mt: 0.5, mb: 2 }}>
              {METHODS.map((m) => (
                <Chip
                  key={m.id}
                  label={m.label}
                  onClick={() => setMethod(m.id)}
                  sx={{
                    cursor: 'pointer',
                    bgcolor: method === m.id ? `${palette.violet}22` : 'transparent',
                    color: method === m.id ? palette.violet : palette.textSecondary,
                    border: `1px solid ${method === m.id ? palette.violet : palette.border}`,
                  }}
                />
              ))}
            </Box>

            <Stack spacing={2}>
              <TextField
                select
                size="small"
                label="Weight precision"
                value={method === 'qlora' ? 'int4' : weightPrecision}
                disabled={method === 'qlora'}
                onChange={(e) => setWeightPrecision(e.target.value as Precision)}
                helperText={method === 'qlora' ? 'QLoRA fixes the base to NF4 (4-bit)' : undefined}
              >
                {PRECISIONS.map((p) => (
                  <MenuItem key={p} value={p}>{PRECISION_LABELS[p]}</MenuItem>
                ))}
              </TextField>

              {mode === 'training' && (
                <TextField select size="small" label="Optimizer" value={optimizer} onChange={(e) => setOptimizer(e.target.value as Optimizer)}>
                  {OPTIMIZERS.map((o) => (
                    <MenuItem key={o} value={o}>{OPTIMIZER_LABELS[o]}</MenuItem>
                  ))}
                </TextField>
              )}

              <TextField select size="small" label="Sequence length" value={seqLen} onChange={(e) => setSeqLen(Number(e.target.value))}>
                {SEQ_OPTIONS.map((s) => (
                  <MenuItem key={s} value={s}>{s.toLocaleString()} tokens</MenuItem>
                ))}
              </TextField>

              <Box>
                <Typography variant="caption" sx={{ color: palette.textSecondary }}>Batch size: {batchSize}</Typography>
                <Slider value={batchSize} onChange={(_, v) => setBatchSize(v as number)} min={1} max={32} step={1} size="small" />
              </Box>

              {mode === 'training' && (
                <>
                  <FormControlLabel
                    control={<Switch checked={gradientCheckpointing} onChange={(e) => setGradientCheckpointing(e.target.checked)} />}
                    label={<Typography variant="body2">Gradient checkpointing <InfoTip title="Recompute activations in the backward pass instead of storing them — trades compute for memory." /></Typography>}
                  />
                  <FormControlLabel
                    control={<Switch checked={flashAttention} onChange={(e) => setFlashAttention(e.target.checked)} />}
                    label={<Typography variant="body2">FlashAttention <InfoTip title="Avoids materializing the S×S attention score matrix, removing the quadratic activation term." /></Typography>}
                  />
                </>
              )}
            </Stack>
          </GlassCard>
        </Grid>

        {/* ---- Memory stack ---- */}
        <Grid size={{ xs: 12, md: 4 }}>
          <GlassCard sx={{ height: '100%' }}>
            <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', mb: 1 }}>
              <Typography variant="h6">Memory stack</Typography>
              <Typography variant="h5" sx={{ color: fits ? palette.green : palette.rose }}>
                {totalGB.toFixed(1)} GB
              </Typography>
            </Box>
            <Typography variant="caption" sx={{ color: palette.textSecondary }}>
              {formatCount(result.totalParams)} params · {formatPercent(result.trainablePercent)} trainable
            </Typography>

            {/* Stacked bar */}
            <Box sx={{ display: 'flex', height: 320, gap: 2, mt: 2 }}>
              <Box sx={{ width: 56, display: 'flex', flexDirection: 'column-reverse', borderRadius: 2, overflow: 'hidden', border: `1px solid ${palette.border}` }}>
                {result.buckets.map((b) => {
                  const frac = b.bytes / result.totalBytes;
                  const color = (groupColors as Record<string, string>)[b.key] ?? palette.textFaint;
                  return (
                    <Box
                      key={b.key}
                      component={motion.div}
                      animate={{ height: `${frac * 100}%` }}
                      transition={{ duration: 0.5, ease: [0.22, 1, 0.36, 1] }}
                      title={`${b.label}: ${formatBytes(b.bytes)}`}
                      sx={{ background: color, minHeight: frac > 0 ? 3 : 0 }}
                    />
                  );
                })}
              </Box>
              <Stack spacing={0.75} sx={{ flex: 1, justifyContent: 'center' }}>
                {result.buckets.map((b) => {
                  const color = (groupColors as Record<string, string>)[b.key] ?? palette.textFaint;
                  return (
                    <Box key={b.key} sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                      <Box sx={{ width: 10, height: 10, borderRadius: '3px', bgcolor: color, flexShrink: 0 }} />
                      <Typography variant="caption" sx={{ flex: 1, color: palette.textPrimary }}>
                        {b.label}
                        <InfoTip title={<><b>{b.formula}</b><br />{b.detail}</>} />
                      </Typography>
                      <Typography className="mono" variant="caption" sx={{ color: palette.textSecondary }}>
                        {formatBytes(b.bytes)}
                      </Typography>
                    </Box>
                  );
                })}
              </Stack>
            </Box>
          </GlassCard>
        </Grid>

        {/* ---- GPU fit ---- */}
        <Grid size={{ xs: 12, md: 4 }}>
          <GlassCard accent={fits ? palette.green : palette.rose} sx={{ mb: 2 }}>
            <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, mb: 1.5 }}>
              <Cpu size={18} color={palette.cyan} />
              <Typography variant="h6">Does it fit?</Typography>
            </Box>
            <TextField select size="small" fullWidth label="GPU" value={gpuId} onChange={(e) => setGpuId(e.target.value)} sx={{ mb: 2 }}>
              {GPUS.map((g) => (
                <MenuItem key={g.id} value={g.id}>{g.name} · {g.memoryGB} GB</MenuItem>
              ))}
            </TextField>

            <Box sx={{ position: 'relative', height: 14, borderRadius: 7, bgcolor: palette.surface, overflow: 'hidden', mb: 1 }}>
              <Box
                component={motion.div}
                animate={{ width: `${utilPct}%` }}
                transition={{ duration: 0.5 }}
                sx={{ height: '100%', background: fits ? `linear-gradient(90deg, ${palette.green}, ${palette.cyan})` : palette.rose }}
              />
            </Box>
            <Box sx={{ display: 'flex', justifyContent: 'space-between' }}>
              <Typography variant="caption" sx={{ color: palette.textSecondary }}>
                {totalGB.toFixed(1)} / {gpu.memoryGB} GB
              </Typography>
              <Chip
                size="small"
                label={fits ? `Fits · ${(gpu.memoryGB - totalGB).toFixed(1)} GB free` : `Over by ${(totalGB - gpu.memoryGB).toFixed(1)} GB`}
                sx={{ bgcolor: fits ? `${palette.green}22` : `${palette.rose}22`, color: fits ? palette.green : palette.rose }}
              />
            </Box>
          </GlassCard>

          <GlassCard>
            <LearningText
              title={mode === 'training' ? 'Where training memory goes' : 'Where inference memory goes'}
              copy={
                mode === 'training'
                  ? {
                      simple:
                        'Training needs room for the weights, a gradient for each trainable weight, the optimizer’s bookkeeping, and the intermediate activations from the forward pass. LoRA shrinks the middle three by freezing most weights.',
                      engineer:
                        'VRAM = weights + gradients + optimizer states + activations. AdamW alone adds 8 bytes/param (two fp32 moments) plus a 4-byte fp32 master copy — 3× the weights for full FT. Activations scale with batch·seq·layers.',
                      research:
                        'Peak memory ≈ Σ(weights, grads, optimizer, activations, workspace). Optimizer dominates for full FT (12 B/param with AdamW mixed precision); PEFT reduces the trainable set so grads+optimizer become negligible, leaving activations as the lever (checkpointing, FlashAttention).',
                    }
                  : {
                      simple:
                        'Inference just needs the weights plus a growing “KV cache” that remembers earlier tokens so the model doesn’t recompute them.',
                      engineer:
                        'VRAM = weights + KV cache. The cache is 2·L·B·S·d_kv·bytes and grows linearly with context and batch — often the real limit at long context.',
                      research:
                        'Autoregressive decoding caches K,V per layer: 2·L·B·S·d_kv·bytes. GQA/MQA shrink d_kv, and quantized KV caches trade a little accuracy for much longer context.',
                    }
              }
            />
          </GlassCard>
        </Grid>
      </Grid>
    </Box>
  );
}
