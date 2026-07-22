import { createTheme, alpha } from '@mui/material/styles';

/**
 * ModelForge design system.
 *
 * A dark, glassmorphic theme inspired by Linear / Vercel / NVIDIA Nsight:
 * deep near-black canvas, a violet→cyan accent, translucent surfaces and
 * soft glows. All spacing/typography flows through MUI so components stay
 * consistent.
 */

export const palette = {
  bg: '#0B0E14',
  bgElevated: '#11151F',
  surface: 'rgba(255,255,255,0.04)',
  surfaceStrong: 'rgba(255,255,255,0.07)',
  border: 'rgba(255,255,255,0.10)',
  violet: '#7C5CFF',
  cyan: '#22D3EE',
  green: '#34D399',
  amber: '#FBBF24',
  rose: '#FB7185',
  blue: '#60A5FA',
  textPrimary: '#EAECEF',
  textSecondary: '#9AA4B2',
  textFaint: '#5B6472',
};

/** Semantic colours used to tint the parameter/memory groups consistently. */
export const groupColors = {
  embedding: palette.cyan,
  attention: palette.violet,
  mlp: palette.blue,
  norm: palette.green,
  head: palette.amber,
  position: palette.rose,
  // memory buckets
  weights: palette.violet,
  gradients: palette.cyan,
  optimizer: palette.amber,
  activations: palette.green,
  kvcache: palette.blue,
  overhead: palette.textFaint,
};

export const theme = createTheme({
  palette: {
    mode: 'dark',
    background: {
      default: palette.bg,
      paper: palette.bgElevated,
    },
    primary: { main: palette.violet },
    secondary: { main: palette.cyan },
    success: { main: palette.green },
    warning: { main: palette.amber },
    error: { main: palette.rose },
    info: { main: palette.blue },
    text: {
      primary: palette.textPrimary,
      secondary: palette.textSecondary,
    },
    divider: palette.border,
  },
  shape: { borderRadius: 14 },
  typography: {
    fontFamily:
      '"Inter", "SF Pro Display", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif',
    h1: { fontWeight: 700, letterSpacing: '-0.02em' },
    h2: { fontWeight: 700, letterSpacing: '-0.02em' },
    h3: { fontWeight: 700, letterSpacing: '-0.015em' },
    h4: { fontWeight: 650, letterSpacing: '-0.01em' },
    h5: { fontWeight: 650 },
    h6: { fontWeight: 600 },
    button: { fontWeight: 600, textTransform: 'none' },
    caption: { color: palette.textSecondary },
  },
  components: {
    MuiCssBaseline: {
      styleOverrides: {
        body: {
          backgroundColor: palette.bg,
          backgroundImage: `radial-gradient(1200px 600px at 15% -10%, ${alpha(
            palette.violet,
            0.16,
          )}, transparent 60%), radial-gradient(1000px 500px at 100% 0%, ${alpha(
            palette.cyan,
            0.12,
          )}, transparent 55%)`,
          backgroundRepeat: 'no-repeat',
          minHeight: '100vh',
        },
        '*::-webkit-scrollbar': { width: 10, height: 10 },
        '*::-webkit-scrollbar-thumb': {
          background: alpha('#fff', 0.12),
          borderRadius: 8,
        },
        '*::-webkit-scrollbar-thumb:hover': { background: alpha('#fff', 0.2) },
      },
    },
    MuiPaper: {
      styleOverrides: {
        root: {
          backgroundImage: 'none',
        },
      },
    },
    MuiTooltip: {
      styleOverrides: {
        tooltip: {
          backgroundColor: 'rgba(20,24,34,0.96)',
          border: `1px solid ${palette.border}`,
          backdropFilter: 'blur(10px)',
          fontSize: 12.5,
          lineHeight: 1.5,
          maxWidth: 320,
          padding: '10px 12px',
        },
        arrow: { color: 'rgba(20,24,34,0.96)' },
      },
    },
    MuiButton: {
      defaultProps: { disableElevation: true },
      styleOverrides: {
        root: { borderRadius: 10 },
      },
    },
    MuiChip: {
      styleOverrides: {
        root: { fontWeight: 600, borderRadius: 8 },
      },
    },
  },
});

/** Glassmorphism surface style used by cards and panels. */
export const glass = {
  background: palette.surface,
  border: `1px solid ${palette.border}`,
  backdropFilter: 'blur(16px)',
  WebkitBackdropFilter: 'blur(16px)',
};
