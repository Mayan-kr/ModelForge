import { useMemo, useState } from 'react';
import { Box, Chip, Slider, Stack, TextField, Typography } from '@mui/material';
import Grid from '@mui/material/Grid2';
import { AnimatePresence, motion } from 'framer-motion';
import { AlertTriangle } from 'lucide-react';
import { GlassCard } from '@/components/common/GlassCard';
import { PageHeader } from '@/components/common/PageHeader';
import { ModelPicker } from '@/components/common/ModelPicker';
import { LearningText } from '@/components/common/LearningText';
import { InfoTip } from '@/components/common/InfoTip';
import { AttentionHeatmap } from '@/components/attention/AttentionHeatmap';
import { useModelConfig } from '@/context/ModelConfigContext';
import { useLearningMode } from '@/context/LearningModeContext';
import {
  computeAttentionMatrix,
  simpleTokenize,
  DEFAULT_ATTENTION_SENTENCE,
  MAX_ATTENTION_TOKENS,
} from '@/core';
import { palette } from '@/theme/theme';

export function AttentionPage() {
  const { model } = useModelConfig();
  const { level } = useLearningMode();
  const [sentence, setSentence] = useState(DEFAULT_ATTENTION_SENTENCE);
  const [layer, setLayer] = useState(0);
  const [head, setHead] = useState(0);
  const [hoveredQuery, setHoveredQuery] = useState<number | null>(null);

  const allTokens = useMemo(() => simpleTokenize(sentence), [sentence]);
  const truncated = allTokens.length > MAX_ATTENTION_TOKENS;
  const tokens = truncated ? allTokens.slice(0, MAX_ATTENTION_TOKENS) : allTokens;

  const { matrix, archetype } = useMemo(
    () => computeAttentionMatrix(tokens.length || 1, layer, head, model.numAttentionHeads),
    [tokens.length, layer, head, model.numAttentionHeads],
  );

  const attended = hoveredQuery !== null ? matrix[hoveredQuery] : null;
  const topAttended =
    attended &&
    attended
      .map((w, j) => ({ token: tokens[j], weight: w, j }))
      .filter((x) => x.weight > 0.001)
      .sort((a, b) => b.weight - a.weight)
      .slice(0, 5);

  return (
    <Box>
      <PageHeader
        eyebrow="Module 13"
        title="Attention Visualizer"
        subtitle="Hover a token to see exactly what it attends to. Patterns are illustrative — modeled on real, well-documented head behaviors, not a live model forward pass."
        actions={<ModelPicker />}
      />

      <GlassCard sx={{ mb: 3 }}>
        <TextField
          fullWidth
          size="small"
          label="Sentence"
          value={sentence}
          onChange={(e) => setSentence(e.target.value)}
          helperText={truncated ? `Showing the first ${MAX_ATTENTION_TOKENS} tokens (${allTokens.length} total) to keep the grid legible.` : ' '}
        />
      </GlassCard>

      <Grid container spacing={3}>
        <Grid size={{ xs: 12, lg: 8 }}>
          <GlassCard accent={palette.violet}>
            <Box sx={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', mb: 2, flexWrap: 'wrap', gap: 1 }}>
              <Typography variant="h6">Attention heatmap</Typography>
              <Chip
                label={archetype.label}
                size="small"
                sx={{ bgcolor: `${palette.violet}22`, color: palette.violet, fontWeight: 650 }}
              />
            </Box>

            {tokens.length === 0 ? (
              <Typography variant="body2" sx={{ color: palette.textFaint }}>
                Type a sentence above to generate a heatmap.
              </Typography>
            ) : (
              <AttentionHeatmap tokens={tokens} matrix={matrix} hoveredQuery={hoveredQuery} onHoverToken={setHoveredQuery} />
            )}

            <Stack direction="row" spacing={3} sx={{ mt: 3 }}>
              <Box sx={{ flex: 1 }}>
                <Typography variant="caption" sx={{ color: palette.textSecondary }}>
                  Layer {layer + 1} / {model.numLayers}
                </Typography>
                <Slider
                  value={layer}
                  onChange={(_, v) => setLayer(v as number)}
                  min={0}
                  max={Math.max(0, model.numLayers - 1)}
                  size="small"
                />
              </Box>
              <Box sx={{ flex: 1 }}>
                <Typography variant="caption" sx={{ color: palette.textSecondary }}>
                  Head {head + 1} / {model.numAttentionHeads}
                </Typography>
                <Slider
                  value={head}
                  onChange={(_, v) => setHead(v as number)}
                  min={0}
                  max={Math.max(0, model.numAttentionHeads - 1)}
                  size="small"
                />
              </Box>
            </Stack>

            {level === 'research' && (
              <GlassCard sx={{ mt: 2, p: 1.5, bgcolor: palette.surfaceStrong }}>
                <Typography className="mono" variant="caption" sx={{ color: palette.cyan }}>
                  Attention(Q,K,V) = softmax(QKᵀ/√d_head + causal_mask) · V
                </Typography>
              </GlassCard>
            )}
          </GlassCard>
        </Grid>

        <Grid size={{ xs: 12, lg: 4 }}>
          <GlassCard sx={{ mb: 2 }} accent={palette.cyan}>
            <Typography variant="h6" sx={{ mb: 1 }}>
              Attends to <InfoTip title="Hover any query token in the heatmap to see its full attention distribution here." />
            </Typography>
            <AnimatePresence mode="wait">
              {topAttended && topAttended.length > 0 ? (
                <Box key={hoveredQuery} component={motion.div} initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
                  <Typography variant="body2" sx={{ mb: 1.5, color: palette.textSecondary }}>
                    "{tokens[hoveredQuery!]}" attends most to:
                  </Typography>
                  <Stack spacing={1}>
                    {topAttended.map(({ token, weight, j }) => (
                      <Box key={j}>
                        <Box sx={{ display: 'flex', justifyContent: 'space-between', mb: 0.25 }}>
                          <Typography className="mono" variant="body2">{token}</Typography>
                          <Typography className="mono" variant="caption" sx={{ color: palette.cyan }}>
                            {(weight * 100).toFixed(1)}%
                          </Typography>
                        </Box>
                        <Box sx={{ height: 5, borderRadius: 3, bgcolor: palette.surface, overflow: 'hidden' }}>
                          <Box
                            component={motion.div}
                            animate={{ width: `${weight * 100}%` }}
                            transition={{ duration: 0.3 }}
                            sx={{ height: '100%', bgcolor: palette.cyan }}
                          />
                        </Box>
                      </Box>
                    ))}
                  </Stack>
                </Box>
              ) : (
                <Typography variant="body2" sx={{ color: palette.textFaint }}>
                  Hover a token on the left of the grid to inspect its attention distribution.
                </Typography>
              )}
            </AnimatePresence>
          </GlassCard>

          <GlassCard>
            <LearningText title={archetype.label} copy={archetype.description} />
          </GlassCard>
        </Grid>

        <Grid size={12}>
          <GlassCard>
            <Box sx={{ display: 'flex', alignItems: 'flex-start', gap: 1, mb: 1.5 }}>
              <AlertTriangle size={16} color={palette.amber} style={{ marginTop: 2, flexShrink: 0 }} />
              <Typography variant="body2" sx={{ color: palette.textSecondary }}>
                These patterns are synthetic, not measured from a real forward pass — this app runs no model weights.
                Each (layer, head) deterministically maps to one of six archetypal patterns documented in attention
                interpretability research, so the same sentence always renders the same way.
              </Typography>
            </Box>
            <LearningText
              title="Why attention is causal"
              copy={{
                simple:
                  'A decoder predicts the next word using only the words that came before it — it can\'t peek ahead, so a token never attends to anything later in the sentence. That\'s the empty diagonal you see in the top-right of the grid.',
                engineer:
                  'Causal (autoregressive) masking sets attention scores for j > i to −∞ before the softmax, zeroing their weight. This is what makes training on full sequences equivalent to predicting every next-token in parallel — each position only ever sees its own past.',
                research:
                  'The causal mask enforces the autoregressive factorization p(x) = Πᵢ p(xᵢ | x<ᵢ). Implemented as an additive mask on pre-softmax logits (upper-triangular −∞), it lets teacher forcing compute all positions\' losses in a single forward pass without information leakage from future tokens.',
              }}
            />
          </GlassCard>
        </Grid>
      </Grid>
    </Box>
  );
}
