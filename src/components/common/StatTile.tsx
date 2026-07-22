import { Box, Typography } from '@mui/material';
import { motion } from 'framer-motion';
import type { ReactNode } from 'react';
import { GlassCard } from './GlassCard';
import { InfoTip } from './InfoTip';
import { palette } from '@/theme/theme';

interface StatTileProps {
  label: string;
  value: ReactNode;
  sub?: ReactNode;
  accent?: string;
  info?: ReactNode;
  icon?: ReactNode;
}

/**
 * A compact metric readout: big number, small label, optional sublabel and an
 * info tooltip. The workhorse of every dashboard-style panel.
 */
export function StatTile({ label, value, sub, accent = palette.violet, info, icon }: StatTileProps) {
  return (
    <GlassCard sx={{ p: 2 }} accent={accent}>
      <Box sx={{ display: 'flex', alignItems: 'center', gap: 0.5, mb: 0.5 }}>
        {icon && <Box sx={{ color: accent, display: 'inline-flex' }}>{icon}</Box>}
        <Typography variant="caption" sx={{ textTransform: 'uppercase', letterSpacing: '0.06em', fontWeight: 600 }}>
          {label}
        </Typography>
        {info && <InfoTip title={info} />}
      </Box>
      <Typography
        component={motion.div}
        key={String(value)}
        initial={{ opacity: 0.4 }}
        animate={{ opacity: 1 }}
        transition={{ duration: 0.25 }}
        variant="h4"
        sx={{ fontVariantNumeric: 'tabular-nums', color: palette.textPrimary, lineHeight: 1.1 }}
      >
        {value}
      </Typography>
      {sub && (
        <Typography variant="caption" sx={{ color: palette.textSecondary, display: 'block', mt: 0.5 }}>
          {sub}
        </Typography>
      )}
    </GlassCard>
  );
}
