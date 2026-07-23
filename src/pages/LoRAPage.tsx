import { useMemo, useState } from 'react';
import {
  Box,
  Chip,
  Divider,
  FormControlLabel,
  Slider,
  Stack,
  Switch,
  Typography,
} from '@mui/material';
import Grid from '@mui/material/Grid2';
import { motion } from 'framer-motion';
import {
  Area,
  AreaChart,
  ResponsiveContainer,
  Tooltip as RTooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { GlassCard } from '@/components/common/GlassCard';
import { PageHeader } from '@/components/common/PageHeader';
import { ModelPicker } from '@/components/common/ModelPicker';
import { StatTile } from '@/components/common/StatTile';
import { LearningText } from '@/components/common/LearningText';
import { InfoTip } from '@/components/common/InfoTip';
import { LoRAMatrixDiagram } from '@/components/lora/LoRAMatrixDiagram';
import { useModelConfig } from '@/context/ModelConfigContext';
import {
  computeLoRA,
  computeParams,
  formatBytes,
  formatCount,
  formatPercent,
  type LoRATargets,
} from '@/core';
import { palette } from '@/theme/theme';

const TARGET_LABELS: { key: keyof LoRATargets; label: string; group: 'attn' | 'mlp' }[] = [
  { key: 'q', label: 'Wq', group: 'attn' },
  { key: 'k', label: 'Wk', group: 'attn' },
  { key: 'v', label: 'Wv', group: 'attn' },
  { key: 'o', label: 'Wo', group: 'attn' },
  { key: 'gate', label: 'MLP gate', group: 'mlp' },
  { key: 'up', label: 'MLP up', group: 'mlp' },
  { key: 'down', label: 'MLP down', group: 'mlp' },
];

/** Illustrative accuracy-vs-rank curve: quick early gains, then saturation. */
function accuracyCurve(enabledTargetCount: number) {
  const ceiling = 0.9 + Math.min(0.09, enabledTargetCount * 0.014); // more targets → higher ceiling
  return [1, 2, 4, 8, 16, 32, 64, 128].map((r) => ({
    rank: r,
    accuracy: +(ceiling * (1 - Math.exp(-r / 12)) * 100).toFixed(1),
  }));
}

export function LoRAPage() {
  const { model, lora, updateLora } = useModelConfig();
  const [enabled, setEnabled] = useState(true);

  const params = useMemo(() => computeParams(model), [model]);
  const breakdown = useMemo(() => computeLoRA(model, lora), [model, lora]);

  const enabledCount = Object.values(lora.targets).filter(Boolean).length;
  const curve = useMemo(() => accuracyCurve(enabledCount), [enabledCount]);

  // Memory saved on gradients + optimizer by freezing (total - trainable) params.
  // bf16 grad (2) + AdamW states (8) + fp32 master (4) = 14 bytes per param not trained.
  const bytesPerTrainedParam = 14;
  const fullOptGradBytes = params.total * bytesPerTrainedParam;
  const loraOptGradBytes = breakdown.trainableParams * bytesPerTrainedParam;
  const saved = fullOptGradBytes - loraOptGradBytes;

  const toggleTarget = (key: keyof LoRATargets) =>
    updateLora({ targets: { ...lora.targets, [key]: !lora.targets[key] } });

  return (
    <Box>
      <PageHeader
        eyebrow="Module 3"
        title="LoRA Visualizer"
        subtitle="Freeze the base weight W and train a low-rank update B·A instead. Tune rank, alpha and target modules, and watch the trainable footprint collapse."
        actions={<ModelPicker />}
      />

      <Grid container spacing={3}>
        {/* ---- Left: diagram + explanation ---- */}
        <Grid size={{ xs: 12, lg: 7 }}>
          <GlassCard accent={palette.violet} sx={{ mb: 2 }}>
            <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', mb: 1 }}>
              <Typography variant="h6">Weight decomposition</Typography>
              <FormControlLabel
                control={<Switch checked={enabled} onChange={(e) => setEnabled(e.target.checked)} />}
                label={enabled ? 'LoRA on' : 'LoRA off'}
                sx={{ mr: 0 }}
              />
            </Box>
            <LoRAMatrixDiagram enabled={enabled} rank={lora.rank} />
            <Box
              component={motion.div}
              key={enabled ? 'on' : 'off'}
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              sx={{ textAlign: 'center', mt: 1 }}
            >
              <Typography className="mono" variant="body2" sx={{ color: palette.cyan }}>
                {enabled ? 'y = W·x + (α/r)·B·(A·x)' : 'y = W·x'}
              </Typography>
              <Typography variant="caption" sx={{ color: palette.textFaint }}>
                {enabled
                  ? `scaling α/r = ${lora.alpha}/${lora.rank} = ${breakdown.scaling.toFixed(2)}`
                  : 'base model, no adapters'}
              </Typography>
            </Box>
          </GlassCard>

          <GlassCard>
            <LearningText
              title="Why LoRA saves memory"
              copy={{
                simple:
                  'Instead of nudging every weight, LoRA freezes the giant weight matrix and learns a tiny pair of side matrices. Fewer weights to train means far less memory for gradients and the optimizer.',
                engineer:
                  'A full update ΔW is d_out×d_in. LoRA factorizes it as B·A with inner dimension r ≪ d, so it trains r·(d_in+d_out) numbers per matrix. Gradients and Adam states scale with trainable params, so freezing the base slashes them.',
                research:
                  'LoRA hypothesizes the task-adaptation update has low intrinsic rank. It parameterizes ΔW = (α/r)·BA, B∈ℝ^{d_out×r}, A∈ℝ^{r×d_in}, keeping W frozen. Optimizer/gradient memory drops from O(|W|) to O(r·d), and adapters merge into W at inference for zero added latency.',
              }}
            />
          </GlassCard>
        </Grid>

        {/* ---- Right: controls + stats ---- */}
        <Grid size={{ xs: 12, lg: 5 }}>
          <GlassCard sx={{ mb: 2 }}>
            <Typography variant="h6" sx={{ mb: 2 }}>
              Adapter configuration
            </Typography>

            <Box sx={{ mb: 2.5 }}>
              <Box sx={{ display: 'flex', justifyContent: 'space-between' }}>
                <Typography variant="body2">Rank (r) <InfoTip title="Inner dimension of the low-rank update. Higher = more capacity and more trainable params." /></Typography>
                <Typography className="mono" variant="body2" sx={{ color: palette.cyan }}>{lora.rank}</Typography>
              </Box>
              <Slider
                value={lora.rank}
                onChange={(_, v) => updateLora({ rank: v as number })}
                min={1}
                max={128}
                step={1}
                marks={[1, 8, 16, 32, 64, 128].map((v) => ({ value: v, label: String(v) }))}
              />
            </Box>

            <Box sx={{ mb: 2.5 }}>
              <Box sx={{ display: 'flex', justifyContent: 'space-between' }}>
                <Typography variant="body2">Alpha (α) <InfoTip title="Scaling factor. The update is multiplied by α/r, decoupling learning-rate scale from rank." /></Typography>
                <Typography className="mono" variant="body2" sx={{ color: palette.cyan }}>{lora.alpha}</Typography>
              </Box>
              <Slider value={lora.alpha} onChange={(_, v) => updateLora({ alpha: v as number })} min={1} max={128} step={1} />
            </Box>

            <Box sx={{ mb: 2 }}>
              <Box sx={{ display: 'flex', justifyContent: 'space-between' }}>
                <Typography variant="body2">Dropout <InfoTip title="Dropout applied to the LoRA path during training for regularization." /></Typography>
                <Typography className="mono" variant="body2" sx={{ color: palette.cyan }}>{lora.dropout.toFixed(2)}</Typography>
              </Box>
              <Slider value={lora.dropout} onChange={(_, v) => updateLora({ dropout: v as number })} min={0} max={0.5} step={0.05} />
            </Box>

            <Divider sx={{ my: 1.5 }} />
            <Typography variant="body2" sx={{ mb: 1 }}>
              Target modules <InfoTip title="Which linear projections get adapters. Attention-only (q,v) is the classic recipe; adding MLP targets more params for more capacity." />
            </Typography>
            <Stack spacing={1}>
              {(['attn', 'mlp'] as const).map((g) => (
                <Box key={g}>
                  <Typography variant="caption" sx={{ color: palette.textFaint, textTransform: 'uppercase', letterSpacing: '0.06em' }}>
                    {g === 'attn' ? 'Attention' : 'MLP'}
                  </Typography>
                  <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 0.75, mt: 0.5 }}>
                    {TARGET_LABELS.filter((t) => t.group === g).map((t) => (
                      <Chip
                        key={t.key}
                        label={t.label}
                        onClick={() => toggleTarget(t.key)}
                        variant={lora.targets[t.key] ? 'filled' : 'outlined'}
                        sx={{
                          cursor: 'pointer',
                          bgcolor: lora.targets[t.key] ? `${palette.green}22` : 'transparent',
                          color: lora.targets[t.key] ? palette.green : palette.textSecondary,
                          borderColor: lora.targets[t.key] ? palette.green : palette.border,
                        }}
                      />
                    ))}
                  </Box>
                </Box>
              ))}
            </Stack>
          </GlassCard>

          <Grid container spacing={2}>
            <Grid size={6}>
              <StatTile
                label="Trainable"
                value={formatCount(breakdown.trainableParams)}
                accent={palette.green}
                sub={formatPercent((breakdown.trainableParams / params.total) * 100) + ' of model'}
                info="Parameters that receive gradient updates with this adapter config."
              />
            </Grid>
            <Grid size={6}>
              <StatTile
                label="Memory saved"
                value={formatBytes(saved)}
                accent={palette.cyan}
                sub="grad + optimizer"
                info="Gradient + AdamW + fp32-master memory avoided by freezing the base weights vs full fine-tuning."
              />
            </Grid>
            <Grid size={6}>
              <StatTile
                label="Compression"
                value={breakdown.compressionRatio > 0 ? `${(1 / breakdown.compressionRatio).toFixed(0)}×` : '—'}
                accent={palette.violet}
                sub="vs full ΔW"
                info="How much smaller the low-rank update is than a full-rank update on the same matrices."
              />
            </Grid>
            <Grid size={6}>
              <StatTile
                label="Base params"
                value={formatCount(params.total)}
                accent={palette.textFaint}
                sub="all frozen ❄"
                info="The full model; none of these are trained under LoRA."
              />
            </Grid>
          </Grid>
        </Grid>

        {/* ---- Bottom: per-target table + accuracy curve ---- */}
        <Grid size={{ xs: 12, lg: 7 }}>
          <GlassCard>
            <Typography variant="h6" sx={{ mb: 1.5 }}>
              Trainable parameters by target
            </Typography>
            <Stack spacing={0.75}>
              {breakdown.perTarget.map((t) => {
                const max = Math.max(...breakdown.perTarget.map((x) => x.totalParams), 1);
                const pct = (t.totalParams / max) * 100;
                return (
                  <Box key={t.key} sx={{ opacity: t.enabled ? 1 : 0.4 }}>
                    <Box sx={{ display: 'flex', justifyContent: 'space-between', mb: 0.25 }}>
                      <Typography variant="caption" sx={{ color: palette.textPrimary }}>
                        {t.label} <span style={{ color: palette.textFaint }}>({t.dOut}×{t.dIn})</span>
                      </Typography>
                      <Typography className="mono" variant="caption" sx={{ color: t.enabled ? palette.green : palette.textFaint }}>
                        {t.enabled ? formatCount(t.totalParams) : 'off'}
                      </Typography>
                    </Box>
                    <Box sx={{ height: 6, borderRadius: 3, bgcolor: palette.surface, overflow: 'hidden' }}>
                      <Box
                        component={motion.div}
                        animate={{ width: `${t.enabled ? pct : 0}%` }}
                        transition={{ duration: 0.4 }}
                        sx={{ height: '100%', background: `linear-gradient(90deg, ${palette.green}, ${palette.cyan})` }}
                      />
                    </Box>
                  </Box>
                );
              })}
            </Stack>
          </GlassCard>
        </Grid>
        <Grid size={{ xs: 12, lg: 5 }}>
          <GlassCard>
            <Typography variant="h6" sx={{ mb: 0.5 }}>
              Accuracy vs rank <InfoTip title="Illustrative: task quality rises quickly with rank, then saturates. Real curves depend on task and data." />
            </Typography>
            <Typography variant="caption" sx={{ color: palette.textFaint }}>illustrative trend</Typography>
            <Box sx={{ height: 180, mt: 1 }}>
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={curve} margin={{ top: 8, right: 8, left: -20, bottom: 0 }}>
                  <defs>
                    <linearGradient id="accFill" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor={palette.violet} stopOpacity={0.5} />
                      <stop offset="100%" stopColor={palette.violet} stopOpacity={0} />
                    </linearGradient>
                  </defs>
                  <XAxis dataKey="rank" scale="log" domain={['dataMin', 'dataMax']} type="number" ticks={[1, 8, 32, 128]} stroke={palette.textFaint} fontSize={11} />
                  <YAxis domain={[0, 100]} stroke={palette.textFaint} fontSize={11} />
                  <RTooltip
                    contentStyle={{
                      background: 'rgba(20,24,34,0.96)',
                      border: `1px solid ${palette.border}`,
                      borderRadius: 10,
                      color: palette.textPrimary,
                    }}
                    itemStyle={{ color: palette.textPrimary }}
                    labelStyle={{ color: palette.textSecondary }}
                    labelFormatter={(l) => `rank ${l}`}
                    formatter={(v) => [`${v}%`, 'accuracy']}
                  />
                  <Area type="monotone" dataKey="accuracy" stroke={palette.violet} strokeWidth={2} fill="url(#accFill)" />
                </AreaChart>
              </ResponsiveContainer>
            </Box>
          </GlassCard>
        </Grid>
      </Grid>
    </Box>
  );
}
