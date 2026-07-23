import { useMemo } from 'react';
import {
  Box,
  Chip,
  LinearProgress,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  Typography,
} from '@mui/material';
import { Link2, Link2Off, Zap } from 'lucide-react';
import { GlassCard } from '@/components/common/GlassCard';
import { PageHeader } from '@/components/common/PageHeader';
import { ModelPicker } from '@/components/common/ModelPicker';
import { LearningText } from '@/components/common/LearningText';
import { InfoTip } from '@/components/common/InfoTip';
import { useModelConfig } from '@/context/ModelConfigContext';
import {
  computeMemory,
  computeParams,
  deploymentBytes,
  formatBytes,
  formatCount,
  formatPercent,
  METHOD_ORDER,
  METHOD_PROFILES,
  trainableParamCount,
} from '@/core';
import { palette } from '@/theme/theme';

const SCORE_COLOR = (score: number) =>
  score >= 4 ? palette.green : score === 3 ? palette.amber : palette.rose;

function ScoreDots({ score }: { score: number }) {
  return (
    <Box sx={{ display: 'flex', gap: 0.4 }}>
      {[1, 2, 3, 4, 5].map((i) => (
        <Box
          key={i}
          sx={{
            width: 7,
            height: 7,
            borderRadius: '50%',
            bgcolor: i <= score ? SCORE_COLOR(score) : palette.surfaceStrong,
          }}
        />
      ))}
    </Box>
  );
}

export function ComparePage() {
  const { model, lora } = useModelConfig();
  const params = useMemo(() => computeParams(model), [model]);

  const rows = useMemo(
    () =>
      METHOD_ORDER.map((id) => {
        const profile = METHOD_PROFILES[id];
        const trainable = trainableParamCount(model, id, lora);
        const mem = computeMemory({
          config: model,
          method: id,
          lora,
          weightPrecision: id === 'qlora' ? 'int4' : 'bf16',
          optimizer: 'adamw',
          batchSize: 1,
          seqLen: 2048,
          gradientCheckpointing: false,
          flashAttention: true,
          mode: 'training',
        });
        const deploy = deploymentBytes(model, id, lora, 'fp16');
        return { id, profile, trainable, mem, deploy };
      }),
    [model, lora],
  );

  const maxMemBytes = Math.max(...rows.map((r) => r.mem.totalBytes));

  return (
    <Box>
      <PageHeader
        eyebrow="Module 4"
        title="Fine-Tuning Comparison"
        subtitle="Every strategy for adapting a pretrained model, side by side — trainable parameters and GPU memory are computed live for the selected model; speed, accuracy and complexity are illustrative trends from the literature."
        actions={<ModelPicker />}
      />

      <GlassCard sx={{ mb: 3, p: 0, overflow: 'hidden' }}>
        <TableContainer sx={{ maxWidth: '100%', overflowX: 'auto' }}>
          <Table size="small" sx={{ minWidth: 920 }}>
            <TableHead>
              <TableRow sx={{ '& th': { borderBottom: `1px solid ${palette.border}`, color: palette.textFaint, fontSize: 11.5, textTransform: 'uppercase', letterSpacing: '0.04em', whiteSpace: 'nowrap' } }}>
                <TableCell>Method</TableCell>
                <TableCell align="right">Trainable Params</TableCell>
                <TableCell sx={{ minWidth: 160 }}>GPU Memory (train)</TableCell>
                <TableCell align="right">Deployment Size</TableCell>
                <TableCell>
                  Training Speed <InfoTip title="Relative to full fine-tuning (1.0×). Illustrative — reflects typical optimizer/memory overhead, not a per-model benchmark." />
                </TableCell>
                <TableCell>
                  Inference Speed <InfoTip title="Relative to a native forward pass after merging (1.0×). Methods that can't merge (prefix/prompt) carry a small permanent cost." />
                </TableCell>
                <TableCell>Accuracy</TableCell>
                <TableCell>Complexity</TableCell>
              </TableRow>
            </TableHead>
            <TableBody>
              {rows.map(({ id, profile, trainable, mem, deploy }) => (
                <TableRow
                  key={id}
                  sx={{
                    '& td': { borderBottom: `1px solid ${palette.border}`, py: 1.25 },
                    '&:hover': { bgcolor: palette.surface },
                  }}
                >
                  <TableCell>
                    <Typography variant="body2" sx={{ fontWeight: 650, color: palette.textPrimary }}>{profile.label}</Typography>
                    <Typography variant="caption" sx={{ color: palette.textFaint }}>{profile.tagline}</Typography>
                  </TableCell>
                  <TableCell align="right">
                    <Typography className="mono" variant="body2">{formatCount(trainable)}</Typography>
                    <Typography variant="caption" sx={{ color: palette.textFaint }}>
                      {formatPercent((trainable / params.total) * 100)}
                    </Typography>
                  </TableCell>
                  <TableCell>
                    <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                      <Typography className="mono" variant="body2" sx={{ minWidth: 60 }}>{formatBytes(mem.totalBytes)}</Typography>
                      <LinearProgress
                        variant="determinate"
                        value={(mem.totalBytes / maxMemBytes) * 100}
                        sx={{
                          flex: 1,
                          height: 5,
                          borderRadius: 3,
                          bgcolor: palette.surface,
                          '& .MuiLinearProgress-bar': { bgcolor: id === 'full' ? palette.rose : palette.cyan, borderRadius: 3 },
                        }}
                      />
                    </Box>
                  </TableCell>
                  <TableCell align="right">
                    <Typography className="mono" variant="body2">{formatBytes(deploy)}</Typography>
                  </TableCell>
                  <TableCell>
                    <Box sx={{ display: 'flex', alignItems: 'center', gap: 0.5 }}>
                      <Zap size={12} color={profile.trainSpeedMultiplier >= 1 ? palette.green : palette.amber} />
                      <Typography variant="caption">{profile.trainSpeedMultiplier.toFixed(2)}×</Typography>
                    </Box>
                  </TableCell>
                  <TableCell>
                    <Box sx={{ display: 'flex', alignItems: 'center', gap: 0.5 }}>
                      {profile.mergeable ? <Link2 size={12} color={palette.green} /> : <Link2Off size={12} color={palette.amber} />}
                      <Typography variant="caption">{profile.inferenceSpeedMultiplier.toFixed(2)}×</Typography>
                    </Box>
                  </TableCell>
                  <TableCell><ScoreDots score={profile.accuracyScore} /></TableCell>
                  <TableCell><ScoreDots score={profile.complexityScore} /></TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </TableContainer>
      </GlassCard>

      <Box sx={{ display: 'flex', gap: 1, mb: 3, flexWrap: 'wrap' }}>
        <Chip icon={<Link2 size={13} />} label="Mergeable — zero inference overhead" size="small" sx={{ bgcolor: `${palette.green}18`, color: palette.green }} />
        <Chip icon={<Link2Off size={13} />} label="Not mergeable — small permanent cost" size="small" sx={{ bgcolor: `${palette.amber}18`, color: palette.amber }} />
      </Box>

      <GlassCard>
        <LearningText
          title="How to read this table"
          copy={{
            simple:
              'Full fine-tuning gets the best quality but costs the most memory and produces a huge file to save. The other rows are cheaper shortcuts — LoRA and QLoRA are the most popular because they come very close to full fine-tuning quality for a fraction of the cost.',
            engineer:
              'Trainable params and GPU memory are computed from the actual model you picked. Speed and accuracy are directional: PEFT methods roughly match full-FT quality on most tasks while training with far less optimizer/gradient memory, because only a small slice of parameters gets gradients and Adam state.',
            research:
              'The reduction in optimizer/gradient memory is exact — it follows directly from trainable-parameter count. Reported accuracy gaps and speed multipliers are aggregated trends from the LoRA, QLoRA, IA³ and prefix-tuning papers; real results vary by task, dataset size and hyperparameters, so treat these as priors to validate empirically, not guarantees.',
          }}
        />
      </GlassCard>
    </Box>
  );
}
