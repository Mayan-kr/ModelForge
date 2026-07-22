import { useMemo, useState } from 'react';
import { Box, Chip, Divider, Stack, Typography } from '@mui/material';
import Grid from '@mui/material/Grid2';
import { AnimatePresence, motion } from 'framer-motion';
import { ChevronRight, Repeat } from 'lucide-react';
import { GlassCard } from '@/components/common/GlassCard';
import { PageHeader } from '@/components/common/PageHeader';
import { ModelPicker } from '@/components/common/ModelPicker';
import { LearningText } from '@/components/common/LearningText';
import { InfoTip } from '@/components/common/InfoTip';
import { useModelConfig } from '@/context/ModelConfigContext';
import { useLearningMode } from '@/context/LearningModeContext';
import {
  buildBlocks,
  computeParams,
  formatBytes,
  formatCount,
  formatFlops,
  type BlockCategory,
  type TransformerBlock,
} from '@/core';
import { palette, groupColors } from '@/theme/theme';

const CATEGORY_COLOR: Record<BlockCategory, string> = {
  tokenizer: palette.textFaint,
  embedding: groupColors.embedding,
  position: groupColors.position,
  norm: groupColors.norm,
  attention: groupColors.attention,
  residual: palette.textFaint,
  mlp: groupColors.mlp,
  head: groupColors.head,
};

/** Rough activation bytes for one block at the given batch/seq (bf16). */
function blockActivationBytes(block: TransformerBlock, cfg: ReturnType<typeof useModelConfig>['model'], b: number, s: number): number {
  const H = cfg.hiddenSize;
  const bytes = 2;
  switch (block.category) {
    case 'mlp':
      return b * s * cfg.intermediateSize * bytes;
    case 'attention':
      return (b * s * H + b * cfg.numAttentionHeads * s * s) * bytes;
    case 'head':
      return b * s * cfg.vocabSize * bytes;
    case 'tokenizer':
      return b * s * 4;
    default:
      return b * s * H * bytes;
  }
}

function BlockRow({
  block,
  selected,
  onSelect,
  index,
}: {
  block: TransformerBlock;
  selected: boolean;
  onSelect: () => void;
  index: number;
}) {
  const color = CATEGORY_COLOR[block.category];
  return (
    <Box
      component={motion.button}
      onClick={onSelect}
      initial={{ opacity: 0, x: -12 }}
      animate={{ opacity: 1, x: 0 }}
      transition={{ delay: index * 0.025, duration: 0.35 }}
      whileHover={{ x: 4 }}
      sx={{
        all: 'unset',
        cursor: 'pointer',
        display: 'flex',
        alignItems: 'center',
        gap: 1.5,
        width: '100%',
        boxSizing: 'border-box',
        px: 1.75,
        py: 1.25,
        borderRadius: 2.5,
        border: `1px solid ${selected ? color : palette.border}`,
        background: selected ? `${color}1A` : palette.surface,
        backdropFilter: 'blur(8px)',
        transition: 'border-color .15s, background .15s',
      }}
    >
      <Box sx={{ width: 6, height: 34, borderRadius: 3, bgcolor: color, flexShrink: 0 }} />
      <Box sx={{ flex: 1, minWidth: 0 }}>
        <Box sx={{ display: 'flex', alignItems: 'center', gap: 0.75 }}>
          <Typography variant="body2" sx={{ fontWeight: 650, color: palette.textPrimary }}>
            {block.name}
          </Typography>
          {block.perLayer && (
            <Chip
              icon={<Repeat size={11} />}
              label="×L"
              size="small"
              sx={{ height: 18, fontSize: 10, bgcolor: palette.surfaceStrong, color: palette.textSecondary, '& .MuiChip-icon': { ml: 0.5 } }}
            />
          )}
        </Box>
        <Typography className="mono" variant="caption" sx={{ color: palette.textFaint, fontSize: 11 }}>
          {block.inputShape} → {block.outputShape}
        </Typography>
      </Box>
      <Typography variant="caption" sx={{ color: palette.textSecondary, textAlign: 'right', flexShrink: 0 }}>
        {block.params > 0 ? formatCount(block.params) : '—'}
      </Typography>
      <ChevronRight size={16} color={selected ? color : palette.textFaint} />
    </Box>
  );
}

function DetailPanel({ block }: { block: TransformerBlock }) {
  const { model } = useModelConfig();
  const { level } = useLearningMode();
  const color = CATEGORY_COLOR[block.category];
  const [batch, seq] = [1, 2048];
  const act = blockActivationBytes(block, model, batch, seq);

  const rows: { label: string; value: string; info?: string }[] = [
    { label: 'Input shape', value: block.inputShape, info: 'B = batch, S = sequence length, H = hidden size.' },
    { label: 'Output shape', value: block.outputShape },
    { label: 'Parameters', value: block.params > 0 ? `${formatCount(block.params)}  (${block.paramsFormula})` : block.paramsFormula },
    {
      label: 'Forward FLOPs / token',
      value: block.flopsPerToken > 0 ? formatFlops(block.flopsPerToken) : '≈ 0 (no matmul)',
      info: 'Uses the 2·(params) rule per token, plus the S-dependent attention term.',
    },
    {
      label: `Activations @ B=1, S=2048`,
      value: formatBytes(act),
      info: 'Approximate memory this block contributes to the backward pass.',
    },
  ];

  return (
    <AnimatePresence mode="wait">
      <Box
        key={block.id}
        component={motion.div}
        initial={{ opacity: 0, y: 10 }}
        animate={{ opacity: 1, y: 0 }}
        exit={{ opacity: 0, y: -8 }}
        transition={{ duration: 0.25 }}
      >
        <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, mb: 1.5 }}>
          <Box sx={{ width: 10, height: 10, borderRadius: '50%', bgcolor: color }} />
          <Typography variant="h6">{block.name}</Typography>
          {block.perLayer && (
            <Chip label={`repeats ×${model.numLayers}`} size="small" sx={{ bgcolor: `${color}22`, color }} />
          )}
        </Box>

        <LearningText title="What it does" copy={block.purpose} />

        <Divider sx={{ my: 2 }} />

        <Stack spacing={1.25}>
          {rows.map((r) => (
            <Box key={r.label} sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', gap: 2 }}>
              <Typography variant="caption" sx={{ color: palette.textSecondary, whiteSpace: 'nowrap' }}>
                {r.label}
                {r.info && <InfoTip title={r.info} />}
              </Typography>
              <Typography className="mono" variant="body2" sx={{ color: palette.textPrimary, textAlign: 'right' }}>
                {r.value}
              </Typography>
            </Box>
          ))}
        </Stack>

        {level === 'research' && block.category === 'attention' && (
          <GlassCard sx={{ mt: 2, p: 1.5, bgcolor: palette.surfaceStrong }}>
            <Typography className="mono" variant="caption" sx={{ color: palette.cyan }}>
              Attention(Q,K,V) = softmax(QKᵀ / √d_head) · V
            </Typography>
          </GlassCard>
        )}
      </Box>
    </AnimatePresence>
  );
}

export function TransformerPage() {
  const { model } = useModelConfig();
  const blocks = useMemo(() => buildBlocks(model), [model]);
  const params = useMemo(() => computeParams(model), [model]);
  const [selectedId, setSelectedId] = useState<string>('attention');
  const selected = blocks.find((b) => b.id === selectedId) ?? blocks[0];

  const totalFlopsPerToken = blocks.reduce((s, b) => s + b.flopsPerToken, 0);

  return (
    <Box>
      <PageHeader
        eyebrow="Module 1"
        title="Transformer Visualizer"
        subtitle="Walk the decoder stack top to bottom. Click any block to inspect its tensor shapes, parameters, FLOPs and memory footprint."
        actions={<ModelPicker />}
      />

      <Grid container spacing={2} sx={{ mb: 3 }}>
        <Grid size={{ xs: 6, md: 3 }}>
          <GlassCard sx={{ p: 1.75 }}>
            <Typography variant="caption" sx={{ color: palette.textSecondary }}>Layers (L)</Typography>
            <Typography variant="h5">{model.numLayers}</Typography>
          </GlassCard>
        </Grid>
        <Grid size={{ xs: 6, md: 3 }}>
          <GlassCard sx={{ p: 1.75 }}>
            <Typography variant="caption" sx={{ color: palette.textSecondary }}>Hidden (H)</Typography>
            <Typography variant="h5">{model.hiddenSize.toLocaleString()}</Typography>
          </GlassCard>
        </Grid>
        <Grid size={{ xs: 6, md: 3 }}>
          <GlassCard sx={{ p: 1.75 }}>
            <Typography variant="caption" sx={{ color: palette.textSecondary }}>Parameters</Typography>
            <Typography variant="h5">{formatCount(params.total)}</Typography>
          </GlassCard>
        </Grid>
        <Grid size={{ xs: 6, md: 3 }}>
          <GlassCard sx={{ p: 1.75 }}>
            <Typography variant="caption" sx={{ color: palette.textSecondary }}>
              Fwd FLOPs / token <InfoTip title="Sum of every block's forward FLOPs for a single token." />
            </Typography>
            <Typography variant="h5">{formatFlops(totalFlopsPerToken)}</Typography>
          </GlassCard>
        </Grid>
      </Grid>

      <Grid container spacing={3}>
        <Grid size={{ xs: 12, md: 6, lg: 7 }}>
          <Typography variant="overline" sx={{ color: palette.textFaint }}>
            Forward pass · top → bottom
          </Typography>
          <Stack spacing={1} sx={{ mt: 1 }}>
            {blocks.map((b, i) => (
              <BlockRow key={b.id} block={b} index={i} selected={b.id === selected.id} onSelect={() => setSelectedId(b.id)} />
            ))}
          </Stack>
        </Grid>
        <Grid size={{ xs: 12, md: 6, lg: 5 }}>
          <Box sx={{ position: 'sticky', top: 88 }}>
            <GlassCard accent={CATEGORY_COLOR[selected.category]}>
              <DetailPanel block={selected} />
            </GlassCard>
          </Box>
        </Grid>
      </Grid>
    </Box>
  );
}
