import { Box, Typography } from '@mui/material';
import { AnimatePresence, motion } from 'framer-motion';
import type { ReactNode } from 'react';
import { GraduationCap } from 'lucide-react';
import { useLearningMode, type LearningLevel } from '@/context/LearningModeContext';
import { palette } from '@/theme/theme';

export type LearningCopy = Record<LearningLevel, ReactNode>;

/**
 * Renders an explanation at the depth selected in the global Learning Mode
 * toggle (Module 15). Pass one string/node per level.
 */
export function LearningText({ copy, title }: { copy: LearningCopy; title?: string }) {
  const { level } = useLearningMode();
  return (
    <Box
      sx={{
        borderLeft: `2px solid ${palette.violet}66`,
        pl: 2,
        py: 0.5,
      }}
    >
      {title && (
        <Box sx={{ display: 'flex', alignItems: 'center', gap: 0.75, mb: 0.5 }}>
          <GraduationCap size={15} color={palette.violet} />
          <Typography variant="caption" sx={{ fontWeight: 700, letterSpacing: '0.04em', textTransform: 'uppercase' }}>
            {title}
          </Typography>
        </Box>
      )}
      <AnimatePresence mode="wait">
        <Typography
          key={level}
          component={motion.p}
          initial={{ opacity: 0, y: 4 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0, y: -4 }}
          transition={{ duration: 0.2 }}
          variant="body2"
          sx={{ color: palette.textSecondary, lineHeight: 1.65, m: 0 }}
        >
          {copy[level]}
        </Typography>
      </AnimatePresence>
    </Box>
  );
}
