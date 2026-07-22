import { Box, ToggleButton, ToggleButtonGroup, Tooltip } from '@mui/material';
import { useLearningMode, LEARNING_LEVELS } from '@/context/LearningModeContext';
import { palette } from '@/theme/theme';

/**
 * The global difficulty switch (Module 15). Sits in the top bar and retints
 * every LearningText block on the page.
 */
export function LearningModeToggle() {
  const { level, setLevel } = useLearningMode();
  return (
    <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
      <ToggleButtonGroup
        exclusive
        size="small"
        value={level}
        onChange={(_, v) => v && setLevel(v)}
        sx={{
          bgcolor: palette.surface,
          borderRadius: 2,
          p: 0.4,
          '& .MuiToggleButton-root': {
            border: 'none',
            borderRadius: '8px !important',
            px: 1.5,
            py: 0.4,
            color: palette.textSecondary,
            fontSize: 12.5,
            '&.Mui-selected': {
              bgcolor: palette.violet,
              color: '#fff',
              '&:hover': { bgcolor: palette.violet },
            },
          },
        }}
      >
        {LEARNING_LEVELS.map((l) => (
          <Tooltip key={l.id} title={l.hint} arrow>
            <ToggleButton value={l.id}>{l.label}</ToggleButton>
          </Tooltip>
        ))}
      </ToggleButtonGroup>
    </Box>
  );
}
