import { Box } from '@mui/material';
import { AnimatePresence, motion } from 'framer-motion';
import { Snowflake, Flame } from 'lucide-react';
import { palette } from '@/theme/theme';

/**
 * A schematic of the LoRA decomposition.
 *
 *   y = W·x  +  (α/r)·B·(A·x)
 *       └frozen┘   └── trainable low-rank path ──┘
 *
 * The frozen base matrix W is drawn full-size; the adapters A (r×d_in) and
 * B (d_out×r) are drawn to scale so the "thinness" of rank r is obvious.
 */
export function LoRAMatrixDiagram({ enabled, rank }: { enabled: boolean; rank: number }) {
  const W = 120; // px size of the square base matrix
  const rWidth = Math.max(6, Math.min(34, (rank / 64) * W)); // visual width of rank dimension

  const Label = ({ x, y, text, color = palette.textSecondary }: { x: number; y: number; text: string; color?: string }) => (
    <text x={x} y={y} fill={color} fontSize={11} fontFamily="JetBrains Mono, monospace" textAnchor="middle">
      {text}
    </text>
  );

  return (
    <Box sx={{ width: '100%', overflowX: 'auto' }}>
      <svg viewBox="0 0 460 220" width="100%" style={{ maxWidth: 560, display: 'block', margin: '0 auto' }}>
        <defs>
          <linearGradient id="wGrad" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0" stopColor={palette.violet} stopOpacity={0.85} />
            <stop offset="1" stopColor={palette.violet} stopOpacity={0.5} />
          </linearGradient>
          <linearGradient id="aGrad" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0" stopColor={palette.green} stopOpacity={0.95} />
            <stop offset="1" stopColor={palette.cyan} stopOpacity={0.7} />
          </linearGradient>
          <marker id="arrow" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto">
            <path d="M0,0 L8,4 L0,8 Z" fill={palette.textFaint} />
          </marker>
        </defs>

        {/* ---- Frozen base matrix W ---- */}
        <g transform="translate(30, 40)">
          <rect width={W} height={W} rx={8} fill="url(#wGrad)" stroke={palette.violet} strokeWidth={1.5} />
          <Label x={W / 2} y={W / 2 - 4} text="W" color="#fff" />
          <Label x={W / 2} y={W / 2 + 14} text="frozen" color="rgba(255,255,255,0.75)" />
          <Label x={W / 2} y={W + 18} text="d_out × d_in" />
          <g transform={`translate(${W - 16}, 8)`}>
            <Snowflake x={0} y={0} width={14} height={14} color="#dbeafe" />
          </g>
        </g>

        {/* ---- + sign ---- */}
        <text x={185} y={108} fill={palette.textSecondary} fontSize={26} textAnchor="middle">
          +
        </text>

        {/* ---- LoRA adapters B·A ---- */}
        <AnimatePresence>
          {enabled && (
            <motion.g
              initial={{ opacity: 0, scale: 0.7 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0, scale: 0.7 }}
              transition={{ duration: 0.4, ease: [0.22, 1, 0.36, 1] }}
              style={{ transformOrigin: '320px 100px' }}
            >
              {/* B: d_out × r (tall, thin) */}
              <g transform="translate(215, 40)">
                <rect width={rWidth} height={W} rx={4} fill="url(#aGrad)" stroke={palette.green} strokeWidth={1.5} />
                <Label x={rWidth / 2} y={W + 18} text="B" color={palette.green} />
                <Label x={rWidth / 2} y={W + 32} text="d_out×r" />
              </g>

              {/* × */}
              <text x={215 + rWidth + 22} y={108} fill={palette.textFaint} fontSize={18} textAnchor="middle">
                ×
              </text>

              {/* A: r × d_in (short, wide) */}
              <g transform={`translate(${215 + rWidth + 44}, ${40 + W / 2 - rWidth / 2})`}>
                <rect width={W} height={rWidth} rx={4} fill="url(#aGrad)" stroke={palette.green} strokeWidth={1.5} />
                <Label x={W / 2} y={rWidth + 16} text="A" color={palette.green} />
                <Label x={W / 2} y={rWidth + 30} text="r×d_in" />
              </g>

              {/* rank annotation */}
              <motion.text
                key={rank}
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                x={215 + rWidth + 44 + W / 2}
                y={30}
                fill={palette.cyan}
                fontSize={12}
                fontFamily="JetBrains Mono, monospace"
                textAnchor="middle"
              >
                rank r = {rank}
              </motion.text>
              <g transform={`translate(${215 + rWidth + 44 + W - 16}, ${40 + W / 2 - rWidth / 2 - 24})`}>
                <Flame x={0} y={0} width={14} height={14} color={palette.amber} />
              </g>
            </motion.g>
          )}
        </AnimatePresence>
      </svg>
    </Box>
  );
}
