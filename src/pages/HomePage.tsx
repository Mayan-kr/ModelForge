import { Box, Chip, Typography } from '@mui/material';
import Grid from '@mui/material/Grid2';
import { Link } from 'react-router-dom';
import { motion } from 'framer-motion';
import { ArrowRight, Sparkles } from 'lucide-react';
import { GlassCard } from '@/components/common/GlassCard';
import { StatTile } from '@/components/common/StatTile';
import { NAV_ITEMS } from '@/config/navigation';
import { useModelConfig } from '@/context/ModelConfigContext';
import { computeParams, computeMemory, DEFAULT_LORA, formatBytes, formatCount, formatPercent } from '@/core';
import { palette, groupColors } from '@/theme/theme';

function Hero() {
  return (
    <GlassCard sx={{ p: { xs: 3, md: 5 }, mb: 4 }} accent={palette.violet}>
      <Chip
        icon={<Sparkles size={14} />}
        label="Interactive · No GPU required"
        size="small"
        sx={{ mb: 2, bgcolor: `${palette.violet}22`, color: palette.violet }}
      />
      <Typography variant="h2" sx={{ maxWidth: 820, mb: 1.5, fontSize: { xs: 32, md: 46 } }}>
        See exactly how an LLM works —{' '}
        <Box component="span" sx={{ background: `linear-gradient(90deg, ${palette.violet}, ${palette.cyan})`, WebkitBackgroundClip: 'text', WebkitTextFillColor: 'transparent' }}>
          and what it costs to train.
        </Box>
      </Typography>
      <Typography variant="body1" sx={{ color: palette.textSecondary, maxWidth: 660, mb: 3, fontSize: 16.5 }}>
        ModelForge is an interactive Transformer, LoRA &amp; fine-tuning simulator. Walk the
        architecture block by block, watch LoRA freeze and adapt weights, and estimate VRAM,
        FLOPs and cost — all computed live in your browser.
      </Typography>
      <Box sx={{ display: 'flex', gap: 1.5, flexWrap: 'wrap' }}>
        <Box
          component={Link}
          to="/transformer"
          sx={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: 0.75,
            px: 2.5,
            py: 1.25,
            borderRadius: 2.5,
            background: `linear-gradient(135deg, ${palette.violet}, ${palette.cyan})`,
            color: '#fff',
            fontWeight: 650,
            textDecoration: 'none',
            boxShadow: `0 8px 30px ${palette.violet}44`,
          }}
        >
          Explore the Transformer <ArrowRight size={17} />
        </Box>
        <Box
          component={Link}
          to="/memory"
          sx={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: 0.75,
            px: 2.5,
            py: 1.25,
            borderRadius: 2.5,
            border: `1px solid ${palette.border}`,
            color: palette.textPrimary,
            fontWeight: 650,
            textDecoration: 'none',
            '&:hover': { borderColor: palette.cyan },
          }}
        >
          Estimate VRAM
        </Box>
      </Box>
    </GlassCard>
  );
}

/** A live snapshot of the currently-selected model, computed on the fly. */
function LiveSnapshot() {
  const { model } = useModelConfig();
  const params = computeParams(model);
  const fullTrain = computeMemory({
    config: model,
    method: 'full',
    lora: DEFAULT_LORA,
    weightPrecision: 'bf16',
    optimizer: 'adamw',
    batchSize: 1,
    seqLen: 2048,
    gradientCheckpointing: false,
    flashAttention: true,
    mode: 'training',
  });
  const loraTrain = computeMemory({
    config: model,
    method: 'lora',
    lora: DEFAULT_LORA,
    weightPrecision: 'bf16',
    optimizer: 'adamw',
    batchSize: 1,
    seqLen: 2048,
    gradientCheckpointing: false,
    flashAttention: true,
    mode: 'training',
  });
  return (
    <Box sx={{ mb: 4 }}>
      <Typography variant="overline" sx={{ color: palette.textFaint }}>
        Live · {model.name}
      </Typography>
      <Grid container spacing={2} sx={{ mt: 0 }}>
        <Grid size={{ xs: 6, md: 3 }}>
          <StatTile label="Parameters" value={formatCount(params.total)} accent={groupColors.attention} info="Total weights across embeddings, attention, MLP and norms." />
        </Grid>
        <Grid size={{ xs: 6, md: 3 }}>
          <StatTile label="Full FT VRAM" value={formatBytes(fullTrain.totalBytes)} accent={palette.rose} sub="AdamW · bf16 · seq 2048" info="Weights + gradients + optimizer + activations for full fine-tuning." />
        </Grid>
        <Grid size={{ xs: 6, md: 3 }}>
          <StatTile label="LoRA VRAM" value={formatBytes(loraTrain.totalBytes)} accent={groupColors.embedding} sub="rank 8 · attention-only" info="Same model, but only the adapters train." />
        </Grid>
        <Grid size={{ xs: 6, md: 3 }}>
          <StatTile label="Trainable (LoRA)" value={formatPercent(loraTrain.trainablePercent)} accent={palette.green} sub={`${formatCount(loraTrain.trainableParams)} params`} info="Fraction of the model that receives gradient updates." />
        </Grid>
      </Grid>
    </Box>
  );
}

function ModuleCard({ item, index }: { item: (typeof NAV_ITEMS)[number]; index: number }) {
  const Icon = item.icon;
  const inner = (
    <GlassCard
      interactive={item.available}
      accent={item.available ? palette.violet : palette.textFaint}
      motionProps={{
        initial: { opacity: 0, y: 14 },
        animate: { opacity: 1, y: 0 },
        transition: { duration: 0.4, delay: index * 0.03 },
      }}
      sx={{ height: '100%', opacity: item.available ? 1 : 0.6 }}
    >
      <Box sx={{ display: 'flex', alignItems: 'center', gap: 1.25, mb: 1.5 }}>
        <Box sx={{ width: 40, height: 40, borderRadius: 2, display: 'grid', placeItems: 'center', bgcolor: palette.surfaceStrong, color: item.available ? palette.cyan : palette.textFaint }}>
          <Icon size={20} />
        </Box>
        {item.module && (
          <Chip label={`Module ${item.module}`} size="small" sx={{ height: 20, fontSize: 10.5, bgcolor: palette.surface, color: palette.textFaint }} />
        )}
        {!item.available && <Chip label="soon" size="small" sx={{ height: 20, fontSize: 10.5, bgcolor: palette.surface, color: palette.textFaint }} />}
      </Box>
      <Typography variant="h6" sx={{ mb: 0.5, fontSize: 16 }}>
        {item.label}
      </Typography>
      <Typography variant="body2" sx={{ color: palette.textSecondary, lineHeight: 1.55 }}>
        {item.description}
      </Typography>
    </GlassCard>
  );

  if (!item.available) return inner;
  return (
    <Box component={Link} to={item.path} sx={{ textDecoration: 'none', display: 'block', height: '100%' }}>
      {inner}
    </Box>
  );
}

export function HomePage() {
  const modules = NAV_ITEMS.filter((i) => i.id !== 'home' && i.description);
  const liveCount = modules.filter((i) => i.available).length;
  return (
    <Box>
      <Hero />
      <LiveSnapshot />
      <Box component={motion.div} initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.1 }}>
        <Typography variant="h5" sx={{ mb: 0.5 }}>
          Modules
        </Typography>
        <Typography variant="body2" sx={{ color: palette.textSecondary, mb: 2.5 }}>
          {liveCount} of {modules.length} modules are live. The rest share the same calculation core and land next.
        </Typography>
        <Grid container spacing={2}>
          {modules.map((item, i) => (
            <Grid size={{ xs: 12, sm: 6, md: 4 }} key={item.id}>
              <ModuleCard item={item} index={i} />
            </Grid>
          ))}
        </Grid>
      </Box>
    </Box>
  );
}
