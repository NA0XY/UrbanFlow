import { Platform } from 'react-native';

export const colors = {
  background: '#0A0A0F',
  surface: '#111118',
  card: '#16161F',
  border: '#1E1E2E',
  neonGreen: '#00FF87',
  cyberBlue: '#00D4FF',
  amber: '#FFB020',
  danger: '#FF4D6D',
  muted: '#5A5A7A',
  text: '#C8C8E8',
  offline: '#8D8DA3',
  shimmer: '#202030'
};

export const spacing = {
  xs: 6,
  sm: 10,
  md: 16,
  lg: 20,
  xl: 28
};

export const radius = {
  sm: 12,
  md: 18,
  lg: 24,
  pill: 999
};

export const typography = {
  mono: 'ShareTechMono_400Regular',
  fallbackMono: Platform.select({
    ios: 'Menlo',
    android: 'monospace',
    default: 'monospace'
  })
};

export const glow = (color, opacity = 0.45) => ({
  shadowColor: color,
  shadowOpacity: opacity,
  shadowRadius: 12,
  shadowOffset: { width: 0, height: 0 },
  elevation: 6
});
