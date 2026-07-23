import { useState } from 'react';
import {
  Box,
  Button,
  Chip,
  Link as MuiLink,
  Stack,
  TextField,
  Typography,
} from '@mui/material';
import Grid from '@mui/material/Grid2';
import { Link as RouterLink } from 'react-router-dom';
import { motion } from 'framer-motion';
import { CheckCircle2, Download, ExternalLink, Heart, Search, TriangleAlert } from 'lucide-react';
import { GlassCard } from '@/components/common/GlassCard';
import { PageHeader } from '@/components/common/PageHeader';
import { StatTile } from '@/components/common/StatTile';
import { useModelConfig } from '@/context/ModelConfigContext';
import {
  computeParams,
  fetchHFModel,
  formatCount,
  HF_CURATED_MODELS,
  type HFFetchResult,
} from '@/core';
import { palette, groupColors } from '@/theme/theme';

const FIELD_LABELS: Record<string, string> = {
  numLayers: 'layer count',
  hiddenSize: 'hidden size',
  numAttentionHeads: 'attention heads',
  intermediateSize: 'FFN inner size',
  vocabSize: 'vocabulary size',
  maxContext: 'context length',
  ffnKind: 'FFN activation family',
  positionKind: 'positional scheme',
  useBias: 'linear-layer bias',
};

function formatNumber(n: number): string {
  return n.toLocaleString();
}

export function ModelsPage() {
  const { setModel } = useModelConfig();
  const [query, setQuery] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<HFFetchResult | null>(null);
  const [loaded, setLoaded] = useState(false);

  const runFetch = async (id: string) => {
    setLoading(true);
    setError(null);
    setLoaded(false);
    try {
      const r = await fetchHFModel(id);
      setResult(r);
      setQuery(id);
    } catch (e) {
      setResult(null);
      setError(e instanceof Error ? e.message : 'Something went wrong fetching this model.');
    } finally {
      setLoading(false);
    }
  };

  const computed = result ? computeParams(result.config) : null;
  const realParams = result?.info.realParamCount ?? null;
  const deltaPct = computed && realParams ? ((computed.total - realParams) / realParams) * 100 : null;

  return (
    <Box>
      <PageHeader
        eyebrow="Module 9"
        title="Model Database"
        subtitle="Fetch real architecture metadata directly from the Hugging Face Hub — no backend, no download, just a browser request to config.json."
      />

      <GlassCard sx={{ mb: 2 }}>
        <Box sx={{ display: 'flex', gap: 1.5, flexWrap: 'wrap', alignItems: 'flex-start' }}>
          <TextField
            size="small"
            label="Hugging Face model ID"
            placeholder="e.g. mistralai/Mistral-7B-v0.1"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && query.trim() && runFetch(query)}
            sx={{ flex: 1, minWidth: 260 }}
          />
          <Button
            variant="contained"
            startIcon={<Search size={16} />}
            disabled={loading || !query.trim()}
            onClick={() => runFetch(query)}
            sx={{ background: `linear-gradient(135deg, ${palette.violet}, ${palette.cyan})` }}
          >
            {loading ? 'Fetching…' : 'Fetch'}
          </Button>
        </Box>

        <Typography variant="caption" sx={{ color: palette.textFaint, display: 'block', mt: 1.5, mb: 0.75 }}>
          Or try a known-public model:
        </Typography>
        <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 0.75 }}>
          {HF_CURATED_MODELS.map((m) => (
            <Chip
              key={m.id}
              label={m.label}
              size="small"
              onClick={() => runFetch(m.id)}
              disabled={loading}
              sx={{
                cursor: 'pointer',
                bgcolor: result?.info.id === m.id ? `${palette.violet}22` : palette.surface,
                color: result?.info.id === m.id ? palette.violet : palette.textSecondary,
                border: `1px solid ${result?.info.id === m.id ? palette.violet : palette.border}`,
              }}
            />
          ))}
        </Box>
      </GlassCard>

      {error && (
        <GlassCard sx={{ mb: 2, borderColor: `${palette.rose}55` }} accent={palette.rose}>
          <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
            <TriangleAlert size={16} color={palette.rose} />
            <Typography variant="body2" sx={{ color: palette.textPrimary }}>{error}</Typography>
          </Box>
        </GlassCard>
      )}

      {result && (
        <Box component={motion.div} initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.3 }}>
          <GlassCard sx={{ mb: 2 }} accent={palette.violet}>
            <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: 1.5, mb: 2 }}>
              <Box>
                <Typography variant="h6">{result.info.id}</Typography>
                <Stack direction="row" spacing={1} sx={{ mt: 0.5, flexWrap: 'wrap' }}>
                  <Chip size="small" label={result.info.architectureClass ?? 'unknown architecture'} sx={{ bgcolor: palette.surfaceStrong, color: palette.textSecondary }} />
                  <Chip size="small" label={`license: ${result.info.license}`} sx={{ bgcolor: `${palette.amber}18`, color: palette.amber }} />
                  {result.info.pipelineTag && (
                    <Chip size="small" label={result.info.pipelineTag} sx={{ bgcolor: palette.surfaceStrong, color: palette.textSecondary }} />
                  )}
                </Stack>
              </Box>
              <Stack direction="row" spacing={2}>
                <Box sx={{ display: 'flex', alignItems: 'center', gap: 0.5, color: palette.textSecondary }}>
                  <Download size={14} /> <Typography variant="caption">{formatNumber(result.info.downloads)}</Typography>
                </Box>
                <Box sx={{ display: 'flex', alignItems: 'center', gap: 0.5, color: palette.textSecondary }}>
                  <Heart size={14} /> <Typography variant="caption">{formatNumber(result.info.likes)}</Typography>
                </Box>
                <MuiLink
                  href={`https://huggingface.co/${result.info.id}`}
                  target="_blank"
                  rel="noreferrer"
                  sx={{ display: 'flex', alignItems: 'center', gap: 0.5, color: palette.cyan, fontSize: 12.5 }}
                >
                  Hub page <ExternalLink size={12} />
                </MuiLink>
              </Stack>
            </Box>

            <Grid container spacing={1.5}>
              <Grid size={{ xs: 6, md: 3 }}>
                <StatTile label="Layers" value={result.config.numLayers} accent={groupColors.attention} />
              </Grid>
              <Grid size={{ xs: 6, md: 3 }}>
                <StatTile label="Hidden size" value={result.config.hiddenSize.toLocaleString()} accent={groupColors.mlp} />
              </Grid>
              <Grid size={{ xs: 6, md: 3 }}>
                <StatTile
                  label="Attention heads"
                  value={result.config.numAttentionHeads}
                  sub={result.config.numKeyValueHeads !== result.config.numAttentionHeads ? `${result.config.numKeyValueHeads} KV heads (GQA)` : 'no GQA'}
                  accent={groupColors.attention}
                />
              </Grid>
              <Grid size={{ xs: 6, md: 3 }}>
                <StatTile label="Context length" value={result.config.maxContext.toLocaleString()} accent={groupColors.position} />
              </Grid>
              <Grid size={{ xs: 6, md: 3 }}>
                <StatTile label="Vocabulary size" value={result.config.vocabSize.toLocaleString()} accent={groupColors.embedding} />
              </Grid>
              <Grid size={{ xs: 6, md: 3 }}>
                <StatTile
                  label="Computed params"
                  value={computed ? formatCount(computed.total) : '—'}
                  accent={palette.green}
                  info="Parameter count derived from this app's own computeParams() engine, using the fetched architecture dimensions."
                />
              </Grid>
              <Grid size={{ xs: 6, md: 3 }}>
                <StatTile
                  label="Real params (safetensors)"
                  value={realParams ? formatCount(realParams) : 'not published'}
                  accent={palette.cyan}
                  info="Ground-truth weight count, read from the repo's own safetensors header rather than computed. Non-trainable buffers (e.g. a fixed attention mask) are excluded when detectable."
                />
              </Grid>
              <Grid size={{ xs: 6, md: 3 }}>
                <StatTile
                  label="Engine accuracy"
                  value={deltaPct !== null ? `${deltaPct >= 0 ? '+' : ''}${deltaPct.toFixed(2)}%` : '—'}
                  accent={deltaPct !== null && Math.abs(deltaPct) < 1 ? palette.green : palette.amber}
                  sub="computed vs real"
                  info="How far this app's computed parameter count is from the real, reported total — the calculation engine's own accuracy check."
                />
              </Grid>
            </Grid>

            {result.info.excludedBufferParams > 0 && (
              <Box sx={{ mt: 2, p: 1.5, borderRadius: 2, bgcolor: palette.surface, display: 'flex', gap: 1, alignItems: 'flex-start' }}>
                <CheckCircle2 size={14} color={palette.green} style={{ marginTop: 2, flexShrink: 0 }} />
                <Typography variant="caption" sx={{ color: palette.textSecondary }}>
                  Excluded {formatCount(result.info.excludedBufferParams)} non-trainable buffer elements from the real count — this checkpoint
                  serializes a fixed causal-mask (and/or RoPE frequency table) alongside its actual weights, which some tools count as parameters.
                </Typography>
              </Box>
            )}

            {result.inferredFields.length > 0 && (
              <Box sx={{ mt: 2, p: 1.5, borderRadius: 2, bgcolor: palette.surface, display: 'flex', gap: 1, alignItems: 'flex-start' }}>
                <TriangleAlert size={14} color={palette.amber} style={{ marginTop: 2, flexShrink: 0 }} />
                <Typography variant="caption" sx={{ color: palette.textSecondary }}>
                  This repo's config.json didn't specify {result.inferredFields.map((f) => FIELD_LABELS[f] ?? f).join(', ')} explicitly — a reasonable default was used.
                </Typography>
              </Box>
            )}

            <Box sx={{ mt: 2.5, display: 'flex', alignItems: 'center', gap: 1.5 }}>
              <Button
                variant="outlined"
                startIcon={<CheckCircle2 size={16} />}
                onClick={() => {
                  setModel(result.config);
                  setLoaded(true);
                }}
                sx={{ borderColor: palette.violet, color: palette.violet }}
              >
                Load into simulator
              </Button>
              {loaded && (
                <Typography variant="caption" sx={{ color: palette.green }}>
                  Loaded — open{' '}
                  <MuiLink component={RouterLink} to="/transformer" sx={{ color: palette.green, fontWeight: 650 }}>
                    Transformer Visualizer
                  </MuiLink>{' '}
                  or any other module to explore it.
                </Typography>
              )}
            </Box>
          </GlassCard>
        </Box>
      )}

      {!result && !error && (
        <GlassCard sx={{ textAlign: 'center', py: 5 }}>
          <Search size={28} color={palette.textFaint} style={{ margin: '0 auto 12px' }} />
          <Typography variant="body2" sx={{ color: palette.textFaint }}>
            Enter a model ID or pick one above to fetch its real architecture from the Hub.
          </Typography>
        </GlassCard>
      )}
    </Box>
  );
}
