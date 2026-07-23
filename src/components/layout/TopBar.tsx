import { Box, IconButton, Link as MuiLink, Typography } from '@mui/material';
import { Github, BookOpen, Menu } from 'lucide-react';
import { LearningModeToggle } from './LearningModeToggle';
import { palette } from '@/theme/theme';

/**
 * Sticky top bar: the global Learning Mode toggle plus quick links. Model
 * selection lives in each page header where it's contextual. Below the `md`
 * breakpoint, a hamburger button opens the slide-over nav drawer.
 */
export function TopBar({ onMenuClick }: { onMenuClick: () => void }) {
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
        <IconButton
          onClick={onMenuClick}
          size="small"
          aria-label="Open navigation menu"
          sx={{ display: { xs: 'inline-flex', md: 'none' }, color: palette.textSecondary, mr: 0.5 }}
        >
          <Menu size={19} />
        </IconButton>
        <BookOpen size={16} color={palette.textFaint} />
        <Typography variant="body2" sx={{ color: palette.textSecondary, display: { xs: 'none', sm: 'inline' } }}>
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
