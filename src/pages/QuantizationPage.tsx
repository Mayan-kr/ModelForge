import { useMemo } from 'react';
import {
  Box,
  Chip,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  Typography,
} from '@mui/material';
import { motion } from 'framer-motion';
import { GlassCard } from '@/components/common/GlassCard';
import { PageHeader } from '@/components/common/PageHeader';
import { ModelPicker } from '@/components/common/ModelPicker';
import { LearningText } from '@/components/common/LearningText';
import { InfoTip } from '@/components/common/InfoTip';
import { useModelConfig } from '@/context/ModelConfigContext';
import { computeParams, formatBytes, formatPercent, QUANT_SCHEMES, type QuantFamily } from '@/core';
import { palette } from '@/theme/theme';

const FAMILY_COLOR: Record<QuantFamily, string> = {
  float: palette.violet,
  int: palette.cyan,
  gptq: palette.amber,
  awq: palette.green,
  gguf: palette.rose,
};

const FAMILY_LABEL: Record<QuantFamily, string> = {
  float: 'Floating point',
  int: 'Integer',
  gptq: 'GPTQ',
  awq: 'AWQ',
  gguf: 'GGUF',
};

function MiniBar({ value, max, color, label }: { value: number; max: number; color: string; label: string }) {
  const pct = Math.max(2, (value / max) * 100);
  return (
    <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, minWidth: 130 }}>
      <Box sx={{ flex: 1, height: 6, borderRadius: 3, bgcolor: palette.surface, overflow: 'hidden' }}>
        <Box component={motion.div} animate={{ width: `${pct}%` }} transition={{ duration: 0.4 }} sx={{ height: '100%', bgcolor: color }} />
      </Box>
      <Typography className="mono" variant="caption" sx={{ color: palette.textSecondary, minWidth: 44, textAlign: 'right' }}>
        {label}
      </Typography>
    </Box>
  );
}

export function QuantizationPage() {
  const { model } = useModelConfig();
  const params = useMemo(() => computeParams(model), [model]);
  const fp16Bytes = params.total * 2;

  const rows = QUANT_SCHEMES.map((s) => ({
    scheme: s,
    bytes: params.total * s.bytesPerParam,
  }));

  return (
    <Box>
      <PageHeader
        eyebrow="Module 10"
        title="Quantization Lab"
        subtitle="FP32 down to INT4, plus GPTQ, AWQ and GGUF. Memory is computed exactly from the selected model; accuracy and speed are illustrative trends from each method's published results."
        actions={<ModelPicker />}
      />

      <GlassCard sx={{ mb: 3, p: 0, overflow: 'hidden' }}>
        <TableContainer sx={{ maxWidth: '100%', overflowX: 'auto' }}>
          <Table size="small" sx={{ minWidth: 860 }}>
            <TableHead>
              <TableRow sx={{ '& th': { borderBottom: `1px solid ${palette.border}`, color: palette.textFaint, fontSize: 11.5, textTransform: 'uppercase', letterSpacing: '0.04em', whiteSpace: 'nowrap' } }}>
                <TableCell>Scheme</TableCell>
                <TableCell align="right">Bits</TableCell>
                <TableCell align="right">Memory</TableCell>
                <TableCell align="right">vs FP16</TableCell>
                <TableCell>
                  Accuracy retained <InfoTip title="Relative to an FP16 baseline (100%). Illustrative for INT4/GPTQ/AWQ/GGUF — actual retention depends heavily on model, task and calibration data." />
                </TableCell>
                <TableCell>
                  Relative speed <InfoTip title="Inference throughput relative to FP16 (1.0×). Illustrative — depends on kernel maturity and hardware." />
                </TableCell>
              </TableRow>
            </TableHead>
            <TableBody>
              {rows.map(({ scheme, bytes }) => {
                const vsFp16 = ((fp16Bytes - bytes) / fp16Bytes) * 100;
                return (
                  <TableRow key={scheme.id} sx={{ '& td': { borderBottom: `1px solid ${palette.border}`, py: 1.25 }, '&:hover': { bgcolor: palette.surface } }}>
                    <TableCell>
                      <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                        <Box sx={{ width: 8, height: 8, borderRadius: '50%', bgcolor: FAMILY_COLOR[scheme.family] }} />
                        <Box>
                          <Typography variant="body2" sx={{ fontWeight: 650 }}>{scheme.label}</Typography>
                          <Typography variant="caption" sx={{ color: palette.textFaint, display: 'block', maxWidth: 340 }}>
                            {scheme.description}
                          </Typography>
                        </Box>
                      </Box>
                    </TableCell>
                    <TableCell align="right"><Typography className="mono" variant="body2">{scheme.bits}</Typography></TableCell>
                    <TableCell align="right"><Typography className="mono" variant="body2">{formatBytes(bytes)}</Typography></TableCell>
                    <TableCell align="right">
                      <Typography className="mono" variant="body2" sx={{ color: vsFp16 > 0 ? palette.green : vsFp16 < 0 ? palette.rose : palette.textFaint }}>
                        {vsFp16 === 0 ? '—' : `${vsFp16 > 0 ? '−' : '+'}${Math.abs(vsFp16).toFixed(0)}%`}
                      </Typography>
                    </TableCell>
                    <TableCell>
                      <MiniBar value={scheme.relativeAccuracy} max={1} color={FAMILY_COLOR[scheme.family]} label={formatPercent(scheme.relativeAccuracy * 100)} />
                    </TableCell>
                    <TableCell>
                      <MiniBar value={scheme.relativeSpeed} max={2.5} color={FAMILY_COLOR[scheme.family]} label={`${scheme.relativeSpeed.toFixed(1)}×`} />
                    </TableCell>
                  </TableRow>
                );
              })}
            </TableBody>
          </Table>
        </TableContainer>
      </GlassCard>

      <Box sx={{ display: 'flex', gap: 1, mb: 3, flexWrap: 'wrap' }}>
        {(Object.keys(FAMILY_LABEL) as QuantFamily[]).map((f) => (
          <Chip key={f} label={FAMILY_LABEL[f]} size="small" sx={{ bgcolor: `${FAMILY_COLOR[f]}18`, color: FAMILY_COLOR[f] }} />
        ))}
      </Box>

      <GlassCard>
        <LearningText
          title="Why quantize at all"
          copy={{
            simple:
              'Every weight in the model is a number. Storing that number with fewer bits makes the whole model smaller and faster to run — the trade-off is that fewer bits means less precision, which can very slightly change the model’s answers.',
            engineer:
              'Bytes-per-parameter scale memory directly: dropping from fp16 to 4-bit roughly quarters model size. Naive rounding loses accuracy fast below 8 bits; GPTQ and AWQ recover most of that loss by calibrating which weights matter most, which is why they dominate INT4 in practice.',
            research:
              'GPTQ solves a layer-wise quadratic reconstruction problem (approximating optimal brain surgeon/compression) to choose weight roundings that minimize output error. AWQ instead protects the ~1% of channels with the largest activation magnitudes, skipping GPTQ’s expensive Hessian-based calibration for comparable results. GGUF is not a numeric format so much as a container: it packages block-wise scale/zero-point quantization (K-quants) at multiple bit depths for llama.cpp’s CPU/GPU inference engine.',
          }}
        />
      </GlassCard>
    </Box>
  );
}
