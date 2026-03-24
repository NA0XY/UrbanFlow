import React, { useEffect, useRef } from 'react';
import { Animated, StyleSheet, Text, View } from 'react-native';

import { colors, glow, radius, spacing, typography } from '../theme';

function percentValue(current, total) {
  if (!total || !current) {
    return 0;
  }
  return Math.max(0, Math.min(1, Number(current) / Number(total)));
}

export default function BatchProgress({ batch, totalBatches }) {
  const progress = percentValue(batch, totalBatches);
  const animatedValue = useRef(new Animated.Value(progress)).current;

  useEffect(() => {
    const animation = Animated.timing(animatedValue, {
      toValue: progress,
      duration: 500,
      useNativeDriver: false
    });
    animation.start();

    return () => {
      animation.stop();
    };
  }, [animatedValue, progress]);

  const width = animatedValue.interpolate({
    inputRange: [0, 1],
    outputRange: ['0%', '100%']
  });

  return (
    <View style={styles.wrapper}>
      <View style={styles.header}>
        <Text style={styles.label}>
          BATCH {batch ?? '--'} / {totalBatches ?? '--'}
        </Text>
        <Text style={styles.percent}>{Math.round(progress * 100)}%</Text>
      </View>
      <View style={styles.track}>
        <Animated.View style={[styles.fill, { width }, glow(colors.neonGreen, 0.6)]} />
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  wrapper: {
    backgroundColor: colors.card,
    borderColor: colors.border,
    borderWidth: 1,
    borderRadius: radius.md,
    padding: spacing.md,
    marginBottom: spacing.md
  },
  header: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    marginBottom: spacing.sm
  },
  label: {
    color: colors.text,
    fontFamily: typography.mono,
    fontSize: 14
  },
  percent: {
    color: colors.neonGreen,
    fontFamily: typography.mono,
    fontSize: 14
  },
  track: {
    height: 14,
    backgroundColor: colors.surface,
    borderRadius: radius.pill,
    overflow: 'hidden',
    borderColor: colors.border,
    borderWidth: 1
  },
  fill: {
    height: '100%',
    backgroundColor: colors.neonGreen,
    borderRadius: radius.pill
  }
});
