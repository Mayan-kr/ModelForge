import { Box, Typography } from '@mui/material';
import { alpha } from '@mui/material/styles';
import { motion } from 'framer-motion';
import { palette } from '@/theme/theme';

interface AttentionHeatmapProps {
  tokens: string[];
  matrix: number[][];
  hoveredQuery: number | null;
  onHoverToken: (index: number | null) => void;
}

const CELL = 34;
const LABEL_COL = 92;

/**
 * An interactive N×N causal attention heatmap.
 *
 * Rows are query tokens, columns are key tokens. Hovering a row label
 * highlights that query's full attention distribution; hovering a cell shows
 * its exact weight. Cells above the diagonal are masked out (causal decoder —
 * a token cannot attend to positions after itself).
 */
export function AttentionHeatmap({ tokens, matrix, hoveredQuery, onHoverToken }: AttentionHeatmapProps) {
  const n = tokens.length;

  return (
    <Box sx={{ overflowX: 'auto', pb: 1 }}>
      <Box sx={{ display: 'inline-block', minWidth: LABEL_COL + n * CELL }}>
        {/* Column header row: key tokens */}
        <Box sx={{ display: 'flex', pl: `${LABEL_COL}px` }}>
          {tokens.map((tok, j) => (
            <Box
              key={j}
              sx={{
                width: CELL,
                flexShrink: 0,
                display: 'flex',
                justifyContent: 'center',
              }}
            >
              <Typography
                className="mono"
                variant="caption"
                sx={{
                  display: 'inline-block',
                  transform: 'rotate(-40deg) translateX(-4px)',
                  transformOrigin: 'left center',
                  whiteSpace: 'nowrap',
                  color: palette.textFaint,
                  fontSize: 10.5,
                }}
              >
                {tok}
              </Typography>
            </Box>
          ))}
        </Box>

        {/* Rows: one per query token */}
        {tokens.map((rowTok, i) => {
          const isHoveredRow = hoveredQuery === i;
          return (
            <Box key={i} sx={{ display: 'flex', alignItems: 'center' }}>
              <Box
                onMouseEnter={() => onHoverToken(i)}
                onMouseLeave={() => onHoverToken(null)}
                sx={{
                  width: LABEL_COL,
                  flexShrink: 0,
                  pr: 1,
                  textAlign: 'right',
                  cursor: 'pointer',
                }}
              >
                <Typography
                  className="mono"
                  variant="caption"
                  sx={{
                    color: isHoveredRow ? palette.cyan : palette.textSecondary,
                    fontWeight: isHoveredRow ? 700 : 500,
                    fontSize: 11.5,
                  }}
                >
                  {rowTok}
                </Typography>
              </Box>
              {matrix[i].map((weight, j) => {
                const masked = j > i;
                const dimmed = hoveredQuery !== null && hoveredQuery !== i;
                return (
                  <Box
                    key={j}
                    title={masked ? undefined : `"${rowTok}" → "${tokens[j]}": ${(weight * 100).toFixed(1)}%`}
                    onMouseEnter={() => !masked && onHoverToken(i)}
                    sx={{
                      width: CELL,
                      height: CELL,
                      flexShrink: 0,
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      border: `1px solid ${palette.bg}`,
                    }}
                  >
                    {masked ? (
                      <Box
                        sx={{
                          width: '100%',
                          height: '100%',
                          background: `repeating-linear-gradient(135deg, transparent, transparent 4px, ${palette.surface} 4px, ${palette.surface} 5px)`,
                        }}
                      />
                    ) : (
                      <Box
                        component={motion.div}
                        animate={{
                          backgroundColor: alpha(palette.violet, dimmed ? weight * 0.25 : weight),
                          opacity: dimmed ? 0.5 : 1,
                        }}
                        transition={{ duration: 0.25 }}
                        sx={{ width: '100%', height: '100%' }}
                      />
                    )}
                  </Box>
                );
              })}
            </Box>
          );
        })}
      </Box>
    </Box>
  );
}
