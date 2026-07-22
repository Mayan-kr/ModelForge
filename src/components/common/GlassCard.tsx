import { Box, type BoxProps } from '@mui/material';
import { motion, type HTMLMotionProps } from 'framer-motion';
import { glass, palette } from '@/theme/theme';

type GlassCardProps = Omit<BoxProps, 'ref'> & {
  /** Adds a subtle hover lift + glow. */
  interactive?: boolean;
  /** Accent colour for the top border glow. */
  accent?: string;
  motionProps?: Omit<HTMLMotionProps<'div'>, 'ref'>;
};

/**
 * The primary surface of the app: a translucent, blurred glass panel with an
 * optional accent glow. Used for every card, panel and stat container.
 */
export function GlassCard({ interactive, accent, motionProps, sx, children, ...rest }: GlassCardProps) {
  return (
    <Box
      component={motion.div}
      initial={motionProps ? undefined : { opacity: 0, y: 8 }}
      animate={motionProps ? undefined : { opacity: 1, y: 0 }}
      transition={{ duration: 0.4, ease: [0.22, 1, 0.36, 1] }}
      whileHover={
        interactive
          ? { y: -3, boxShadow: `0 12px 40px ${accent ?? palette.violet}22` }
          : undefined
      }
      {...motionProps}
      sx={{
        ...glass,
        borderRadius: 3,
        p: 2.5,
        position: 'relative',
        overflow: 'hidden',
        transition: 'border-color .2s ease',
        ...(accent && {
          '&::before': {
            content: '""',
            position: 'absolute',
            top: 0,
            left: 0,
            right: 0,
            height: 2,
            background: `linear-gradient(90deg, transparent, ${accent}, transparent)`,
            opacity: 0.8,
          },
        }),
        ...(interactive && {
          cursor: 'pointer',
          '&:hover': { borderColor: `${accent ?? palette.violet}66` },
        }),
        ...sx,
      }}
      {...rest}
    >
      {children}
    </Box>
  );
}
