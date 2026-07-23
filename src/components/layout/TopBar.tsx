import { Box, Link as MuiLink, Typography } from '@mui/material';
import { Github, BookOpen } from 'lucide-react';
import { LearningModeToggle } from './LearningModeToggle';
import { palette } from '@/theme/theme';

/**
 * Sticky top bar: the global Learning Mode toggle plus quick links. Model
 * selection lives in each page header where it's contextual.
 */
export function TopBar() {
  return (
    <Box
      sx={{
        position: 'sticky',
        top: 0,
        zIndex: 10,
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        gap: 2,
        px: { xs: 2, md: 4 },
        py: 1.5,
        borderBottom: `1px solid ${palette.border}`,
        background: 'rgba(11,14,20,0.6)',
        backdropFilter: 'blur(18px)',
      }}
    >
      <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
        <BookOpen size={16} color={palette.textFaint} />
        <Typography variant="body2" sx={{ color: palette.textSecondary }}>
          Reading level
        </Typography>
      </Box>
      <Box sx={{ display: 'flex', alignItems: 'center', gap: 2 }}>
        <LearningModeToggle />
        <MuiLink
          href="https://github.com/Mayan-kr"
          target="_blank"
          rel="noreferrer"
          sx={{ color: palette.textSecondary, display: 'inline-flex', '&:hover': { color: palette.textPrimary } }}
        >
          <Github size={18} />
        </MuiLink>
      </Box>
    </Box>
  );
}
