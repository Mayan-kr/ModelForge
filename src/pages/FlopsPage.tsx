import { useMemo, useState } from 'react';
import { Box, MenuItem, Slider, Stack, TextField, Typography } from '@mui/material';
import Grid from '@mui/material/Grid2';
import { motion } from 'framer-motion';
import { GlassCard } from '@/components/common/GlassCard';
import { PageHeader } from '@/components/common/PageHeader';
import { ModelPicker } from '@/components/common/ModelPicker';
import { StatTile } from '@/components/common/StatTile';
import { LearningText } from '@/components/common/LearningText';
import { InfoTip } from '@/components/common/InfoTip';
import { useModelConfig } from '@/context/ModelConfigContext';
import {
  computeFlops,
  estimateCloudCostUSD,
  estimateEnergyCostUSD,
  estimateEnergyKWh,
  estimateTrainingHours,
  formatFlops,
  formatHours,
  formatUSD,
  GPUS,
} from '@/core';
import { palette } from '@/theme/theme';

const DATASET_PRESETS = [
  { label: 'Small instruction set (10M tokens)', tokens: 10_000_000 },
  { label: 'Medium dataset (100M tokens)', tokens: 100_000_000 },
  { label: 'Large dataset (1B tokens)', tokens: 1_000_000_000 },
  { label: 'Web-scale slice (10B tokens)', tokens: 10_000_000_000 },
];

export function FlopsPage() {
  const { model } = useModelConfig();
  const [seqLen, setSeqLen] = useState(2048);
  const [batchSize, setBatchSize] = useState(8);
  const [datasetTokens, setDatasetTokens] = useState(100_000_000);
  const [epochs, setEpochs] = useState(3);
  const [gpuId, setGpuId] = useState('a100-80');
  const [utilization, setUtilization] = useState(0.4);

  const gpu = GPUS.find((g) => g.id === gpuId)!;

  const flops = useMemo(
    () => computeFlops({ config: model, seqLen, batchSize, datasetTokens, epochs }),
    [model, seqLen, batchSize, datasetTokens, epochs],
  );

  const hours = estimateTrainingHours(flops.totalTrainFlops, gpu.fp16TFLOPs, utilization);
  const energyKWh = estimateEnergyKWh(hours, gpu);
  const energyCost = estimateEnergyCostUSD(hours, gpu);
  const cloudCost = estimateCloudCostUSD(hours, gpu);

  return (
    <Box>
      <PageHeader
        eyebrow="Module 7"
        title="FLOPs & Cost Calculator"
        subtitle="From raw floating-point operations to wall-clock hours, electricity and cloud rental cost for a full fine-tuning run."
        actions={<ModelPicker />}
      />

      <Grid container spacing={3}>
        <Grid size={{ xs: 12, md: 4 }}>
          <GlassCard sx={{ position: 'sticky', top: 88 }}>
            <Typography variant="h6" sx={{ mb: 2 }}>Training run</Typography>
            <Stack spacing={2}>
              <TextField select size="small" label="Dataset size" value={datasetTokens} onChange={(e) => setDatasetTokens(Number(e.target.value))}>
                {DATASET_PRESETS.map((d) => (
                  <MenuItem key={d.tokens} value={d.tokens}>{d.label}</MenuItem>
                ))}
              </TextField>

              <Box>
                <Typography variant="caption" sx={{ color: palette.textSecondary }}>Epochs: {epochs}</Typography>
                <Slider value={epochs} onChange={(_, v) => setEpochs(v as number)} min={1} max={10} step={1} size="small" />
              </Box>

              <TextField select size="small" label="Sequence length" value={seqLen} onChange={(e) => setSeqLen(Number(e.target.value))}>
                {[512, 1024, 2048, 4096, 8192].map((s) => (
                  <MenuItem key={s} value={s}>{s.toLocaleString()} tokens</MenuItem>
                ))}
              </TextField>

              <Box>
                <Typography variant="caption" sx={{ color: palette.textSecondary }}>Batch size: {batchSize}</Typography>
                <Slider value={batchSize} onChange={(_, v) => setBatchSize(v as number)} min={1} max={64} step={1} size="small" />
              </Box>

              <TextField select size="small" label="GPU" value={gpuId} onChange={(e) => setGpuId(e.target.value)}>
                {GPUS.map((g) => (
                  <MenuItem key={g.id} value={g.id}>{g.name} · {g.fp16TFLOPs} TFLOPs</MenuItem>
                ))}
              </TextField>

              <Box>
                <Typography variant="caption" sx={{ color: palette.textSecondary }}>
                  Model FLOPs utilization: {(utilization * 100).toFixed(0)}% <InfoTip title="Fraction of the GPU's theoretical peak FLOPs actually achieved in practice. 30–50% is typical for well-optimized training." />
                </Typography>
                <Slider value={utilization} onChange={(_, v) => setUtilization(v as number)} min={0.1} max={0.7} step={0.05} size="small" />
              </Box>
            </Stack>
          </GlassCard>
        </Grid>

        <Grid size={{ xs: 12, md: 8 }}>
          <Typography variant="overline" sx={{ color: palette.textFaint }}>Per-token FLOPs</Typography>
          <Grid container spacing={2} sx={{ mt: 0, mb: 3 }}>
            <Grid size={{ xs: 6, md: 3 }}>
              <StatTile label="Forward" value={formatFlops(flops.forwardFlopsPerToken)} accent={palette.cyan} info="Matmul FLOPs (2·N) plus the attention QKᵀ/softmax·V term, per token." />
            </Grid>
            <Grid size={{ xs: 6, md: 3 }}>
              <StatTile label="Backward" value={formatFlops(flops.backwardFlopsPerToken)} accent={palette.violet} info="≈2× the forward pass: one pass to compute dL/dx, one for dL/dW." />
            </Grid>
            <Grid size={{ xs: 6, md: 3 }}>
              <StatTile label="Training (fwd+bwd)" value={formatFlops(flops.trainFlopsPerToken)} accent={palette.amber} info="Total FLOPs to process one token during training — the 6N rule." />
            </Grid>
            <Grid size={{ xs: 6, md: 3 }}>
              <StatTile label="Inference / sequence" value={formatFlops(flops.inferenceFlopsPerSequence)} accent={palette.green} info={`Forward-only FLOPs to process one full ${seqLen.toLocaleString()}-token sequence.`} />
            </Grid>
          </Grid>

          <Typography variant="overline" sx={{ color: palette.textFaint }}>Full training run</Typography>
          <Grid container spacing={2} sx={{ mt: 0, mb: 3 }}>
            <Grid size={{ xs: 6, md: 3 }}>
              <StatTile label="Total training FLOPs" value={formatFlops(flops.totalTrainFlops)} accent={palette.rose} sub={`${(datasetTokens / 1e6).toFixed(0)}M tok × ${epochs} epochs`} />
            </Grid>
            <Grid size={{ xs: 6, md: 3 }}>
              <StatTile label="Estimated time" value={formatHours(hours)} accent={palette.cyan} sub={`on ${gpu.name} @ ${(utilization * 100).toFixed(0)}% MFU`} info="totalFLOPs / (peak TFLOPs × utilization)." />
            </Grid>
            <Grid size={{ xs: 6, md: 3 }}>
              <StatTile label="Energy" value={`${energyKWh.toFixed(2)} kWh`} accent={palette.amber} sub={formatUSD(energyCost) + ' @ $0.15/kWh'} info="Board TDP × training hours." />
            </Grid>
            <Grid size={{ xs: 6, md: 3 }}>
              <StatTile label="Cloud cost" value={formatUSD(cloudCost)} accent={palette.green} sub={`${formatUSD(gpu.usdPerHour)}/hr rental`} info="Training hours × the GPU's hourly cloud rate." />
            </Grid>
          </Grid>

          <GlassCard>
            <Typography variant="h6" sx={{ mb: 1.5 }}>FLOPs breakdown</Typography>
            <Stack spacing={1.25}>
              {[
                { label: 'Forward', value: flops.forwardFlopsPerToken, color: palette.cyan },
                { label: 'Backward', value: flops.backwardFlopsPerToken, color: palette.violet },
              ].map((row) => {
                const pct = (row.value / flops.trainFlopsPerToken) * 100;
                return (
                  <Box key={row.label}>
                    <Box sx={{ display: 'flex', justifyContent: 'space-between', mb: 0.25 }}>
                      <Typography variant="body2">{row.label}</Typography>
                      <Typography className="mono" variant="caption" sx={{ color: row.color }}>{formatFlops(row.value)} · {pct.toFixed(0)}%</Typography>
                    </Box>
                    <Box sx={{ height: 8, borderRadius: 4, bgcolor: palette.surface, overflow: 'hidden' }}>
                      <Box component={motion.div} animate={{ width: `${pct}%` }} transition={{ duration: 0.4 }} sx={{ height: '100%', bgcolor: row.color }} />
                    </Box>
                  </Box>
                );
              })}
            </Stack>
          </GlassCard>
        </Grid>
      </Grid>

      <Box sx={{ mt: 3 }}>
        <GlassCard>
          <LearningText
            title="The 6N rule"
            copy={{
              simple:
                'Roughly speaking, training on one token costs about 6 times the number of parameters in floating-point operations — 2× to look at the token (forward) and about 4× to learn from it (backward). More parameters or more tokens means more FLOPs, in direct proportion.',
              engineer:
                'Forward ≈ 2·N·T, backward ≈ 4·N·T, so training ≈ 6·N·T FLOPs, where N is matmul parameters and T is tokens processed. Attention adds an extra O(L·S·H) term that grows with sequence length, on top of the parameter-driven cost.',
              research:
                'The 6N approximation (Kaplan et al., 2020) treats a forward pass as one multiply-add per parameter per token (2 FLOPs) and backward as roughly 2× forward. It undercounts attention at long context — the QKᵀ/softmax·V term scales with S rather than parameters, which is why it is tracked separately here.',
            }}
          />
        </GlassCard>
      </Box>
    </Box>
  );
}
