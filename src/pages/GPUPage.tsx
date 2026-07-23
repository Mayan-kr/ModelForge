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
  Typography,
} from '@mui/material';
import Grid from '@mui/material/Grid2';
import { Check, X, Gauge, Zap } from 'lucide-react';
import { GlassCard } from '@/components/common/GlassCard';
import { PageHeader } from '@/components/common/PageHeader';
import { ModelPicker } from '@/components/common/ModelPicker';
import { LearningText } from '@/components/common/LearningText';
import { InfoTip } from '@/components/common/InfoTip';
import { useModelConfig } from '@/context/ModelConfigContext';
import {
  estimateThroughput,
  formatCount,
  formatUSD,
  GPUS,
  gpuCapacityBytes,
  maxBatchSize,
  maxSequenceLength,
  OPTIMIZER_LABELS,
  PRECISION_LABELS,
  type FineTuneMethod,
  type Optimizer,
  type Precision,
} from '@/core';
import { palette } from '@/theme/theme';

const METHODS: { id: FineTuneMethod; label: string }[] = [
  { id: 'full', label: 'Full FT' },
  { id: 'lora', label: 'LoRA' },
  { id: 'qlora', label: 'QLoRA' },
];
const PRECISIONS: Precision[] = ['fp32', 'bf16', 'fp16', 'int8'];
const OPTIMIZERS: Optimizer[] = ['adamw', 'adam8bit', 'sgd_momentum'];
const SEQ_OPTIONS = [512, 1024, 2048, 4096, 8192];

const TIER_COLOR: Record<string, string> = {
  consumer: palette.cyan,
  prosumer: palette.violet,
  datacenter: palette.amber,
};

function FitBadge({ ok, label }: { ok: boolean; label: string }) {
  return (
    <Chip
      icon={ok ? <Check size={13} /> : <X size={13} />}
      label={label}
      size="small"
      sx={{
        bgcolor: ok ? `${palette.green}18` : `${palette.rose}18`,
        color: ok ? palette.green : palette.rose,
        '& .MuiChip-icon': { color: 'inherit' },
      }}
    />
  );
}

export function GPUPage() {
  const { model, lora } = useModelConfig();
  const [method, setMethod] = useState<FineTuneMethod>('lora');
  const [precision, setPrecision] = useState<Precision>('bf16');
  const [optimizer, setOptimizer] = useState<Optimizer>('adamw');
  const [seqLen, setSeqLen] = useState(2048);
  const [batchSize, setBatchSize] = useState(1);
  const [gradientCheckpointing, setGradientCheckpointing] = useState(false);
  const [flashAttention, setFlashAttention] = useState(true);

  const scenario = useMemo(
    () => ({
      config: model,
      method,
      lora,
      weightPrecision: (method === 'qlora' ? 'int4' : precision) as Precision,
      optimizer,
      gradientCheckpointing,
      flashAttention,
      mode: 'training' as const,
    }),
    [model, method, lora, precision, optimizer, gradientCheckpointing, flashAttention],
  );

  const rows = useMemo(
    () =>
      GPUS.map((gpu) => {
        const cap = gpuCapacityBytes(gpu);
        const trainFits = maxBatchSize(scenario, seqLen, cap) >= batchSize;
        const inferScenario = { ...scenario, mode: 'inference' as const };
        const inferFits = maxBatchSize(inferScenario, seqLen, cap) >= batchSize;
        const maxBatch = maxBatchSize(scenario, seqLen, cap);
        const maxCtx = maxSequenceLength(scenario, batchSize, cap);
        const throughput = estimateThroughput(model, scenario.weightPrecision, gpu, batchSize, seqLen);
        return { gpu, trainFits, inferFits, maxBatch, maxCtx, throughput };
      }),
    [scenario, seqLen, batchSize, model],
  );

  return (
    <Box>
      <PageHeader
        eyebrow="Module 6"
        title="GPU Estimator"
        subtitle="Will it fit? Sweep the whole GPU database against your model and fine-tuning scenario — max batch size, max context, and expected decode throughput."
        actions={<ModelPicker />}
      />

      <Grid container spacing={3}>
        <Grid size={{ xs: 12, md: 4 }}>
          <GlassCard sx={{ position: 'sticky', top: 88 }}>
            <Typography variant="h6" sx={{ mb: 2 }}>Scenario</Typography>

            <Typography variant="caption" sx={{ color: palette.textSecondary }}>Method</Typography>
            <Box sx={{ display: 'flex', gap: 0.75, mt: 0.5, mb: 2 }}>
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
                value={method === 'qlora' ? 'int4' : precision}
                disabled={method === 'qlora'}
                onChange={(e) => setPrecision(e.target.value as Precision)}
                helperText={method === 'qlora' ? 'QLoRA fixes the base to NF4 (4-bit)' : undefined}
              >
                {PRECISIONS.map((p) => (
                  <MenuItem key={p} value={p}>{PRECISION_LABELS[p]}</MenuItem>
                ))}
              </TextField>

              <TextField select size="small" label="Optimizer" value={optimizer} onChange={(e) => setOptimizer(e.target.value as Optimizer)}>
                {OPTIMIZERS.map((o) => (
                  <MenuItem key={o} value={o}>{OPTIMIZER_LABELS[o]}</MenuItem>
                ))}
              </TextField>

              <TextField select size="small" label="Reference sequence length" value={seqLen} onChange={(e) => setSeqLen(Number(e.target.value))}>
                {SEQ_OPTIONS.map((s) => (
                  <MenuItem key={s} value={s}>{s.toLocaleString()} tokens</MenuItem>
                ))}
              </TextField>

              <Box>
                <Typography variant="caption" sx={{ color: palette.textSecondary }}>Reference batch size: {batchSize}</Typography>
                <Slider value={batchSize} onChange={(_, v) => setBatchSize(v as number)} min={1} max={16} step={1} size="small" />
              </Box>

              <FormControlLabel
                control={<Switch checked={gradientCheckpointing} onChange={(e) => setGradientCheckpointing(e.target.checked)} />}
                label={<Typography variant="body2">Gradient checkpointing</Typography>}
              />
              <FormControlLabel
                control={<Switch checked={flashAttention} onChange={(e) => setFlashAttention(e.target.checked)} />}
                label={<Typography variant="body2">FlashAttention</Typography>}
              />
            </Stack>
          </GlassCard>
        </Grid>

        <Grid size={{ xs: 12, md: 8 }}>
          <Grid container spacing={2}>
            {rows.map(({ gpu, trainFits, inferFits, maxBatch, maxCtx, throughput }, i) => (
              <Grid size={{ xs: 12, sm: 6 }} key={gpu.id}>
                <GlassCard
                  accent={TIER_COLOR[gpu.tier]}
                  motionProps={{ initial: { opacity: 0, y: 10 }, animate: { opacity: 1, y: 0 }, transition: { duration: 0.3, delay: i * 0.03 } }}
                >
                  <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', mb: 1 }}>
                    <Box>
                      <Typography variant="subtitle1" sx={{ fontWeight: 700 }}>{gpu.name}</Typography>
                      <Typography variant="caption" sx={{ color: palette.textFaint }}>
                        {gpu.memoryGB} GB · {gpu.bandwidthGBs.toLocaleString()} GB/s · {gpu.fp16TFLOPs} TFLOPs
                      </Typography>
                    </Box>
                    <Chip label={gpu.tier} size="small" sx={{ bgcolor: `${TIER_COLOR[gpu.tier]}18`, color: TIER_COLOR[gpu.tier], textTransform: 'capitalize' }} />
                  </Box>

                  <Box sx={{ display: 'flex', gap: 0.75, mb: 1.5 }}>
                    <FitBadge ok={trainFits} label="Train" />
                    <FitBadge ok={inferFits} label="Infer" />
                  </Box>

                  <Stack spacing={0.75}>
                    <Box sx={{ display: 'flex', justifyContent: 'space-between' }}>
                      <Typography variant="caption" sx={{ color: palette.textSecondary }}>
                        Max batch @ {seqLen.toLocaleString()} tok <InfoTip title="Largest batch size that fits in this GPU's memory at the reference sequence length, for the current training scenario." />
                      </Typography>
                      <Typography className="mono" variant="caption">{maxBatch > 0 ? maxBatch : '—'}</Typography>
                    </Box>
                    <Box sx={{ display: 'flex', justifyContent: 'space-between' }}>
                      <Typography variant="caption" sx={{ color: palette.textSecondary }}>
                        Max context @ batch {batchSize} <InfoTip title="Longest sequence length that fits, at the reference batch size." />
                      </Typography>
                      <Typography className="mono" variant="caption">{maxCtx > 0 ? formatCount(maxCtx) : '—'}</Typography>
                    </Box>
                    <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                      <Typography variant="caption" sx={{ color: palette.textSecondary }}>
                        Decode throughput <InfoTip title={`Roofline estimate: min(memory-bandwidth-bound, compute-bound). Currently ${throughput.bound}-bound.`} />
                      </Typography>
                      <Box sx={{ display: 'flex', alignItems: 'center', gap: 0.4 }}>
                        {throughput.bound === 'memory' ? <Gauge size={12} color={palette.cyan} /> : <Zap size={12} color={palette.amber} />}
                        <Typography className="mono" variant="caption" sx={{ color: palette.textPrimary }}>
                          {throughput.tokensPerSec >= 1000 ? `${(throughput.tokensPerSec / 1000).toFixed(1)}k` : throughput.tokensPerSec.toFixed(0)} tok/s
                        </Typography>
                      </Box>
                    </Box>
                    <Box sx={{ display: 'flex', justifyContent: 'space-between' }}>
                      <Typography variant="caption" sx={{ color: palette.textSecondary }}>Cloud cost</Typography>
                      <Typography className="mono" variant="caption">{formatUSD(gpu.usdPerHour)}/hr</Typography>
                    </Box>
                  </Stack>
                </GlassCard>
              </Grid>
            ))}
          </Grid>
        </Grid>
      </Grid>

      <Box sx={{ mt: 3 }}>
        <GlassCard>
          <LearningText
            title="How throughput is estimated"
            copy={{
              simple:
                'Generating text one token at a time means the GPU has to stream the entire model out of memory for every single token — so for small batches, the memory speed (bandwidth) is usually what limits you, not raw compute power.',
              engineer:
                'Decoding is memory-bandwidth-bound at low batch: tokens/sec ≈ bandwidth / model-size, and it scales with batch since the weight stream is shared. Once batch grows enough, FLOPs catch up and the GPU becomes compute-bound instead — the estimate takes the smaller (limiting) of the two.',
              research:
                'A standard roofline model for autoregressive inference. Arithmetic intensity is low per-token, so small-batch decode sits left of the roofline ridge (bandwidth-limited); larger batches increase intensity until compute saturates. Both bounds apply a ~60% utilization factor to approximate real achieved throughput versus theoretical peak.',
            }}
          />
        </GlassCard>
      </Box>
    </Box>
  );
}
