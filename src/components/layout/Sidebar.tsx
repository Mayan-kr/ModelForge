import { Box, Chip, Typography } from '@mui/material';
import { NavLink } from 'react-router-dom';
import { motion } from 'framer-motion';
import { NAV_ITEMS, type NavItem } from '@/config/navigation';
import { palette } from '@/theme/theme';

const GROUPS: NavItem['group'][] = ['Explore', 'Estimate', 'Simulate'];

export const SIDEBAR_WIDTH = 264;

function Logo() {
  return (
    <Box sx={{ display: 'flex', alignItems: 'center', gap: 1.25, px: 2.5, py: 2.5 }}>
      <Box
        sx={{
          width: 34,
          height: 34,
          borderRadius: 2,
          background: `linear-gradient(135deg, ${palette.violet}, ${palette.cyan})`,
          display: 'grid',
          placeItems: 'center',
          boxShadow: `0 6px 20px ${palette.violet}55`,
        }}
      >
        <Box sx={{ width: 14, height: 14, borderRadius: '50%', border: '2.5px solid #0B0E14' }} />
      </Box>
      <Box>
        <Typography sx={{ fontWeight: 800, letterSpacing: '-0.02em', lineHeight: 1 }}>ModelForge</Typography>
        <Typography variant="caption" sx={{ color: palette.textFaint, fontSize: 10.5 }}>
          Transformer &amp; LoRA Simulator
        </Typography>
      </Box>
    </Box>
  );
}

function NavRow({ item }: { item: NavItem }) {
  const Icon = item.icon;
  const content = (active: boolean) => (
    <Box
      sx={{
        display: 'flex',
        alignItems: 'center',
        gap: 1.25,
        px: 1.5,
        py: 1,
        mx: 1.25,
        borderRadius: 2,
        position: 'relative',
        color: active ? palette.textPrimary : palette.textSecondary,
        bgcolor: active ? palette.surfaceStrong : 'transparent',
        opacity: item.available ? 1 : 0.55,
        transition: 'background .15s, color .15s',
        '&:hover': { bgcolor: palette.surface, color: palette.textPrimary },
      }}
    >
      {active && (
        <Box
          component={motion.div}
          layoutId="nav-active"
          sx={{
            position: 'absolute',
            left: -1.25,
            top: 8,
            bottom: 8,
            width: 3,
            borderRadius: 4,
            background: `linear-gradient(${palette.violet}, ${palette.cyan})`,
          }}
        />
      )}
      <Icon size={17} />
      <Typography variant="body2" sx={{ fontWeight: active ? 650 : 500, flex: 1 }}>
        {item.label}
      </Typography>
      {!item.available && (
        <Chip
          label="soon"
          size="small"
          sx={{ height: 17, fontSize: 9.5, bgcolor: palette.surface, color: palette.textFaint }}
        />
      )}
    </Box>
  );

  if (!item.available) {
    return <Box sx={{ cursor: 'not-allowed' }}>{content(false)}</Box>;
  }
  return (
    <NavLink to={item.path} style={{ textDecoration: 'none' }} end={item.path === '/'}>
      {({ isActive }) => content(isActive)}
    </NavLink>
  );
}

export function Sidebar() {
  const home = NAV_ITEMS.find((i) => i.id === 'home')!;
  return (
    <Box
      component="nav"
      sx={{
        width: SIDEBAR_WIDTH,
        flexShrink: 0,
        height: '100vh',
        position: 'sticky',
        top: 0,
        borderRight: `1px solid ${palette.border}`,
        background: 'rgba(11,14,20,0.72)',
        backdropFilter: 'blur(18px)',
        display: 'flex',
        flexDirection: 'column',
        overflowY: 'auto',
      }}
    >
      <Logo />
      <NavRow item={home} />
      {GROUPS.map((group) => (
        <Box key={group} sx={{ mt: 2 }}>
          <Typography
            variant="caption"
            sx={{
              px: 3,
              color: palette.textFaint,
              textTransform: 'uppercase',
              letterSpacing: '0.08em',
              fontWeight: 700,
              fontSize: 10.5,
            }}
          >
            {group}
          </Typography>
          <Box sx={{ mt: 0.75, display: 'flex', flexDirection: 'column', gap: 0.25 }}>
            {NAV_ITEMS.filter((i) => i.group === group && i.id !== 'home').map((item) => (
              <NavRow key={item.id} item={item} />
            ))}
          </Box>
        </Box>
      ))}
      <Box sx={{ flex: 1 }} />
      <Typography variant="caption" sx={{ px: 3, py: 2, color: palette.textFaint, fontSize: 10.5 }}>
        Client-side estimates · v0.1
      </Typography>
    </Box>
  );
}
