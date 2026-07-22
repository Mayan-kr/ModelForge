import { Box, Chip, Typography } from '@mui/material';
import { motion } from 'framer-motion';
import type { ReactNode } from 'react';
import { palette } from '@/theme/theme';

/**
 * Consistent title block for every module page: eyebrow chip, big title,
 * one-line subtitle, and an optional actions slot (e.g. a model picker).
 */
export function PageHeader({
  eyebrow,
  title,
  subtitle,
  actions,
}: {
  eyebrow: string;
  title: string;
  subtitle: ReactNode;
  actions?: ReactNode;
}) {
  return (
    <Box
      sx={{
        display: 'flex',
        alignItems: { xs: 'flex-start', md: 'flex-end' },
        justifyContent: 'space-between',
        flexDirection: { xs: 'column', md: 'row' },
        gap: 2,
        mb: 3,
      }}
    >
      <Box
        component={motion.div}
        initial={{ opacity: 0, y: 10 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.4 }}
      >
        <Chip
          label={eyebrow}
          size="small"
          sx={{
            mb: 1.25,
            bgcolor: `${palette.violet}22`,
            color: palette.violet,
            border: `1px solid ${palette.violet}44`,
          }}
        />
        <Typography variant="h3" sx={{ mb: 0.75 }}>
          {title}
        </Typography>
        <Typography variant="body1" sx={{ color: palette.textSecondary, maxWidth: 680 }}>
          {subtitle}
        </Typography>
      </Box>
      {actions && <Box sx={{ display: 'flex', gap: 1.5, alignItems: 'center' }}>{actions}</Box>}
    </Box>
  );
}
