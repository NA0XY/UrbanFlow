import React, { useEffect, useMemo, useRef } from 'react';
import { Animated, StyleSheet, Text, View } from 'react-native';

import { colors, glow, radius, spacing, typography } from '../theme';

function formatValue(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return '--';
  }
  return Number(value).toFixed(4);
}

function renderDelta(delta, trend) {
  if (delta === null || delta === undefined || Number.isNaN(Number(delta))) {
    return { label: 'Δ --', color: colors.muted };
  }

  const numeric = Number(delta);
  const isPositive = numeric >= 0;
  const arrow = isPositive ? '▲' : '▼';
  const absValue = Math.abs(numeric).toFixed(4);

  if (trend === 'lower-is-better') {
    return {
      label: `${arrow} ${absValue}`,
      color: isPositive ? colors.danger : colors.neonGreen
    };
  }

  return {
    label: `${arrow} ${absValue}`,
    color: isPositive ? colors.neonGreen : colors.danger
  };
}

export default function MetricCard({ title, value, delta, trend, subtitle }) {
  const flash = useRef(new Animated.Value(0)).current;

  useEffect(() => {
    const animation = Animated.sequence([
      Animated.timing(flash, {
        toValue: 1,
        duration: 160,
        useNativeDriver: true
      }),
      Animated.timing(flash, {
        toValue: 0,
        duration: 340,
        useNativeDriver: true
      })
    ]);
    animation.start();

    return () => {
      animation.stop();
    };
  }, [flash, value]);

  const deltaInfo = useMemo(() => renderDelta(delta, trend), [delta, trend]);

  return (
    <View style={styles.wrapper}>
      <Animated.View style={[styles.flash, { opacity: flash }]} />
      <Text style={styles.title}>{title}</Text>
      <Text style={styles.value}>{formatValue(value)}</Text>
      <View style={styles.footer}>
        <Text style={[styles.delta, { color: deltaInfo.color }]}>{deltaInfo.label}</Text>
        <Text style={styles.subtitle}>{subtitle || ''}</Text>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  wrapper: {
    flex: 1,
    minHeight: 126,
    backgroundColor: colors.card,
    borderColor: colors.border,
    borderWidth: 1,
    borderRadius: radius.md,
    padding: spacing.md,
    overflow: 'hidden',
    ...glow(colors.cyberBlue, 0.12)
  },
  flash: {
    ...StyleSheet.absoluteFillObject,
    backgroundColor: colors.cyberBlue
  },
  title: {
    color: colors.muted,
    fontFamily: typography.mono,
    fontSize: 12,
    letterSpacing: 1,
    marginBottom: spacing.sm
  },
  value: {
    color: colors.text,
    fontFamily: typography.mono,
    fontSize: 24,
    marginBottom: spacing.md
  },
  footer: {
    marginTop: 'auto'
  },
  delta: {
    fontFamily: typography.mono,
    fontSize: 13
  },
  subtitle: {
    color: colors.muted,
    fontFamily: typography.mono,
    fontSize: 11,
    marginTop: spacing.xs
  }
});
