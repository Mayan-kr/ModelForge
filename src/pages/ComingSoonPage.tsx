import { Box, Chip, Typography } from '@mui/material';
import { Link } from 'react-router-dom';
import { ArrowLeft, Hammer } from 'lucide-react';
import { GlassCard } from '@/components/common/GlassCard';
import { PageHeader } from '@/components/common/PageHeader';
import type { NavItem } from '@/config/navigation';
import { palette } from '@/theme/theme';

/**
 * Themed placeholder for modules that are declared in the information
 * architecture but not yet implemented. Keeps the nav honest while the three
 * flagship modules carry the build.
 */
export function ComingSoonPage({ item }: { item: NavItem }) {
  const Icon = item.icon;
  return (
    <Box>
      <PageHeader
        eyebrow={item.module ? `Module ${item.module}` : 'Module'}
        title={item.label}
        subtitle={item.description ?? 'This module is on the roadmap.'}
      />
      <GlassCard sx={{ p: 6, textAlign: 'center' }} accent={palette.amber}>
        <Box
          sx={{
            width: 64,
            height: 64,
            borderRadius: 3,
            mx: 'auto',
            mb: 2,
            display: 'grid',
            placeItems: 'center',
            bgcolor: `${palette.amber}18`,
            color: palette.amber,
          }}
        >
          <Icon size={28} />
        </Box>
        <Chip
          icon={<Hammer size={13} />}
          label="On the roadmap"
          size="small"
          sx={{ mb: 2, bgcolor: `${palette.amber}18`, color: palette.amber }}
        />
        <Typography variant="h6" sx={{ mb: 1 }}>
          {item.label} is coming soon
        </Typography>
        <Typography variant="body2" sx={{ color: palette.textSecondary, maxWidth: 520, mx: 'auto', mb: 3 }}>
          The calculation engine that powers this module already ships in the core library — the
          interactive UI is the next build. Explore the live modules meanwhile.
        </Typography>
        <Box
          component={Link}
          to="/"
          sx={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: 0.75,
            color: palette.cyan,
            textDecoration: 'none',
            fontWeight: 600,
            fontSize: 14,
          }}
        >
          <ArrowLeft size={16} /> Back to overview
        </Box>
      </GlassCard>
    </Box>
  );
}
