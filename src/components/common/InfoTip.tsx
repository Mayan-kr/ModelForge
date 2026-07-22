import { Tooltip, Box } from '@mui/material';
import { HelpCircle } from 'lucide-react';
import type { ReactNode } from 'react';
import { palette } from '@/theme/theme';

/**
 * A small "?" affordance that reveals a concept explanation on hover.
 * Every visualization in the app is expected to carry these.
 */
export function InfoTip({ title, size = 15 }: { title: ReactNode; size?: number }) {
  return (
    <Tooltip title={title} arrow placement="top">
      <Box
        component="span"
        sx={{
          display: 'inline-flex',
          alignItems: 'center',
          color: palette.textFaint,
          cursor: 'help',
          ml: 0.5,
          verticalAlign: 'middle',
          transition: 'color .15s',
          '&:hover': { color: palette.cyan },
        }}
      >
        <HelpCircle size={size} />
      </Box>
    </Tooltip>
  );
}
