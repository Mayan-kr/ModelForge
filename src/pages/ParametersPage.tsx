import { useMemo, useState } from 'react';
import { Box, Chip, MenuItem, Stack, TextField, Typography } from '@mui/material';
import Grid from '@mui/material/Grid2';
import { AnimatePresence, motion } from 'framer-motion';
import { Cell, Pie, PieChart, ResponsiveContainer, Tooltip as RTooltip } from 'recharts';
import { GlassCard } from '@/components/common/GlassCard';
import { PageHeader } from '@/components/common/PageHeader';
import { ModelPicker } from '@/components/common/ModelPicker';
import { StatTile } from '@/components/common/StatTile';
import { LearningText } from '@/components/common/LearningText';
import { InfoTip } from '@/components/common/InfoTip';
import { useModelConfig } from '@/context/ModelConfigContext';
import {
  buildBlocks,
  computeBiasParams,
  computeParams,
  formatCount,
  formatPercent,
  targetMatrices,
  trainableParamCount,
  type FineTuneMethod,
  type ParamComponent,
} from '@/core';
import { palette, groupColors } from '@/theme/theme';

const GROUP_ORDER: ParamComponent['group'][] = ['mlp', 'attention', 'embedding', 'norm', 'head', 'position'];
const GROUP_LABELS: Record<ParamComponent['group'], string> = {
  embedding: 'Embedding',
  attention: 'Attention',
  mlp: 'Feed-Forward (MLP)',
  norm: 'Normalization',
  head: 'Output Head',
  position: 'Positional',
};

const METHODS: { id: FineTuneMethod; label: string }[] = [
  { id: 'full', label: 'Full Fine-Tuning' },
  { id: 'lora', label: 'LoRA' },
  { id: 'qlora', label: 'QLoRA' },
];

export function ParametersPage() {
  const { model, lora } = useModelConfig();
  const [method, setMethod] = useState<FineTuneMethod>('full');
  const [selectedGroup, setSelectedGroup] = useState<ParamComponent['group']>('attention');

  const params = useMemo(() => computeParams(model), [model]);
  const biasParams = useMemo(() => computeBiasParams(model), [model]);
  const trainable = useMemo(() => trainableParamCount(model, method, lora), [model, method, lora]);
  const frozen = params.total - trainable;
  const blocks = useMemo(() => buildBlocks(model), [model]);
  const matrices = useMemo(() => targetMatrices(model), [model]);

  const pieData = GROUP_ORDER.filter((g) => params.byGroup[g] > 0).map((g) => ({
    name: GROUP_LABELS[g],
    key: g,
    value: params.byGroup[g],
  }));

  const attnMatrices = matrices.filter((m) => ['q', 'k', 'v', 'o'].includes(m.key));
  const mlpMatrices = matrices.filter((m) => ['gate', 'up', 'down'].includes(m.key)).filter((m) => model.ffnKind === 'swiglu' || m.key !== 'gate');

  const drillMatrices = selectedGroup === 'attention' ? attnMatrices : selectedGroup === 'mlp' ? mlpMatrices : null;
  const representativeBlock = blocks.find((b) => b.category === selectedGroup);

  return (
    <Box>
      <PageHeader
        eyebrow="Module 2"
        title="Parameter Explorer"
        subtitle="See exactly where every weight lives — by group, and drill into the individual attention and MLP matrices."
        actions={<ModelPicker />}
      />

      <Grid container spacing={2} sx={{ mb: 3 }}>
        <Grid size={{ xs: 6, md: 3 }}>
          <StatTile label="Total parameters" value={formatCount(params.total)} accent={palette.violet} info="Sum of every weight in the model." />
        </Grid>
        <Grid size={{ xs: 6, md: 3 }}>
          <StatTile label="Trainable" value={formatCount(trainable)} accent={palette.green} sub={formatPercent((trainable / params.total) * 100)} info="Parameters that receive gradient updates under the selected fine-tuning method." />
        </Grid>
        <Grid size={{ xs: 6, md: 3 }}>
          <StatTile label="Frozen" value={formatCount(frozen)} accent={palette.textFaint} sub={formatPercent((frozen / params.total) * 100)} info="Parameters held fixed — untouched by the optimizer." />
        </Grid>
        <Grid size={{ xs: 6, md: 3 }}>
          <StatTile label="Bias parameters" value={model.useBias ? formatCount(biasParams) : '0'} accent={palette.amber} sub={model.useBias ? 'attn + MLP biases' : 'no bias terms'} info="Bias vectors on the attention and MLP linear layers. RMSNorm/SwiGLU architectures often use none." />
        </Grid>
      </Grid>

      <Box sx={{ mb: 2, display: 'flex', alignItems: 'center', gap: 1.5 }}>
        <Typography variant="body2" sx={{ color: palette.textSecondary }}>Fine-tuning method</Typography>
        <TextField select size="small" value={method} onChange={(e) => setMethod(e.target.value as FineTuneMethod)} sx={{ minWidth: 200 }}>
          {METHODS.map((m) => (
            <MenuItem key={m.id} value={m.id}>{m.label}</MenuItem>
          ))}
        </TextField>
      </Box>

      <Grid container spacing={3}>
        {/* ---- Donut + group bars ---- */}
        <Grid size={{ xs: 12, md: 5 }}>
          <GlassCard sx={{ mb: 2 }}>
            <Typography variant="h6" sx={{ mb: 1 }}>Parameter distribution</Typography>
            <Box sx={{ height: 220 }}>
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={pieData}
                    dataKey="value"
                    nameKey="name"
                    innerRadius={55}
                    outerRadius={85}
                    paddingAngle={2}
                    onClick={(d) => setSelectedGroup(d.key as ParamComponent['group'])}
                    cursor="pointer"
                  >
                    {pieData.map((d) => (
                      <Cell
                        key={d.key}
                        fill={groupColors[d.key as keyof typeof groupColors]}
                        stroke={selectedGroup === d.key ? '#fff' : 'transparent'}
                        strokeWidth={selectedGroup === d.key ? 2 : 0}
                        opacity={selectedGroup === d.key ? 1 : 0.85}
                      />
                    ))}
                  </Pie>
                  <RTooltip
                    contentStyle={{
                      background: 'rgba(20,24,34,0.96)',
                      border: `1px solid ${palette.border}`,
                      borderRadius: 10,
                      color: palette.textPrimary,
                    }}
                    itemStyle={{ color: palette.textPrimary }}
                    labelStyle={{ color: palette.textSecondary }}
                    formatter={(v: number) => formatCount(v)}
                  />
                </PieChart>
              </ResponsiveContainer>
            </Box>

            <Stack spacing={1} sx={{ mt: 1 }}>
              {GROUP_ORDER.filter((g) => params.byGroup[g] > 0).map((g) => {
                const pct = (params.byGroup[g] / params.total) * 100;
                const active = g === selectedGroup;
                return (
                  <Box
                    key={g}
                    onClick={() => setSelectedGroup(g)}
                    sx={{
                      cursor: 'pointer',
                      p: 1,
                      borderRadius: 2,
                      border: `1px solid ${active ? groupColors[g] : 'transparent'}`,
                      bgcolor: active ? `${groupColors[g]}14` : 'transparent',
                      transition: 'background .15s, border-color .15s',
                    }}
                  >
                    <Box sx={{ display: 'flex', justifyContent: 'space-between', mb: 0.25 }}>
                      <Box sx={{ display: 'flex', alignItems: 'center', gap: 0.75 }}>
                        <Box sx={{ width: 9, height: 9, borderRadius: '50%', bgcolor: groupColors[g] }} />
                        <Typography variant="body2" sx={{ color: palette.textPrimary }}>{GROUP_LABELS[g]}</Typography>
                      </Box>
                      <Typography className="mono" variant="caption" sx={{ color: palette.textSecondary }}>
                        {formatCount(params.byGroup[g])} · {pct.toFixed(1)}%
                      </Typography>
                    </Box>
                    <Box sx={{ height: 5, borderRadius: 3, bgcolor: palette.surface, overflow: 'hidden' }}>
                      <Box
                        component={motion.div}
                        animate={{ width: `${pct}%` }}
                        transition={{ duration: 0.4 }}
                        sx={{ height: '100%', bgcolor: groupColors[g] }}
                      />
                    </Box>
                  </Box>
                );
              })}
            </Stack>
          </GlassCard>
        </Grid>

        {/* ---- Drill-down ---- */}
        <Grid size={{ xs: 12, md: 7 }}>
          <GlassCard accent={groupColors[selectedGroup]}>
            <AnimatePresence mode="wait">
              <Box key={selectedGroup} component={motion.div} initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -8 }} transition={{ duration: 0.22 }}>
                <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, mb: 1 }}>
                  <Box sx={{ width: 10, height: 10, borderRadius: '50%', bgcolor: groupColors[selectedGroup] }} />
                  <Typography variant="h6">{GROUP_LABELS[selectedGroup]}</Typography>
                  <Chip size="small" label={formatCount(params.byGroup[selectedGroup])} sx={{ bgcolor: `${groupColors[selectedGroup]}22`, color: groupColors[selectedGroup] }} />
                </Box>

                {representativeBlock && (
                  <LearningText title="What it does" copy={representativeBlock.purpose} />
                )}

                {drillMatrices && (
                  <>
                    <Typography variant="body2" sx={{ mt: 2.5, mb: 1, color: palette.textSecondary }}>
                      Weight matrices <InfoTip title="Shape is d_out × d_in. Parameter count is per-layer × L layers." />
                    </Typography>
                    <Stack spacing={1}>
                      {drillMatrices.map((m) => {
                        const perLayer = m.dOut * m.dIn;
                        const total = perLayer * model.numLayers;
                        const max = Math.max(...drillMatrices.map((x) => x.dOut * x.dIn * model.numLayers));
                        const pct = (total / max) * 100;
                        return (
                          <Box key={m.key}>
                            <Box sx={{ display: 'flex', justifyContent: 'space-between', mb: 0.25 }}>
                              <Typography variant="body2" className="mono" sx={{ color: palette.textPrimary }}>
                                {m.label} <span style={{ color: palette.textFaint }}>({m.dOut} × {m.dIn})</span>
                              </Typography>
                              <Typography className="mono" variant="caption" sx={{ color: groupColors[selectedGroup] }}>
                                {formatCount(total)}
                              </Typography>
                            </Box>
                            <Box sx={{ height: 6, borderRadius: 3, bgcolor: palette.surface, overflow: 'hidden' }}>
                              <Box
                                component={motion.div}
                                animate={{ width: `${pct}%` }}
                                transition={{ duration: 0.4 }}
                                sx={{ height: '100%', bgcolor: groupColors[selectedGroup] }}
                              />
                            </Box>
                          </Box>
                        );
                      })}
                    </Stack>
                  </>
                )}

                {!drillMatrices && (
                  <Box sx={{ mt: 2.5, p: 2, borderRadius: 2, bgcolor: palette.surface }}>
                    <Typography className="mono" variant="caption" sx={{ color: palette.textSecondary }}>
                      {params.components.find((c) => c.group === selectedGroup)?.formula ?? '—'}
                    </Typography>
                  </Box>
                )}
              </Box>
            </AnimatePresence>
          </GlassCard>
        </Grid>
      </Grid>
    </Box>
  );
}
