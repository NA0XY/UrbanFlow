import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Animated, StyleSheet, Text, View } from 'react-native';

import { colors, glow, radius, spacing, typography } from '../theme';

function getStatusPresentation(status, offline, hasUrl, hasData) {
  if (!hasUrl) {
    return { label: 'IDLE', color: colors.offline };
  }
  if (offline || status === 'error') {
    return { label: 'OFFLINE', color: colors.danger };
  }
  if (!hasData) {
    return { label: 'CONNECTING', color: colors.offline };
  }
  if (status === 'training') {
    return { label: 'TRAINING ACTIVE', color: colors.neonGreen };
  }
  if (status === 'evaluating') {
    return { label: 'EVALUATING', color: colors.amber };
  }
  if (status === 'checkpointing') {
    return { label: 'CHECKPOINTING', color: colors.amber };
  }
  if (status === 'done') {
    return { label: 'DONE', color: colors.cyberBlue };
  }
  return { label: 'ONLINE', color: colors.offline };
}

function formatAge(lastSuccessAt) {
  if (!lastSuccessAt) {
    return 'Updated --';
  }
  const seconds = Math.max(0, Math.floor((Date.now() - lastSuccessAt) / 1000));
  return `Updated ${seconds}s ago`;
}

export default function MonitorStatusBar({ status, offline, lastSuccessAt, hasUrl, hasData }) {
  const pulse = useRef(new Animated.Value(0.45)).current;
  const [tick, setTick] = useState(0);
  const presentation = useMemo(
    () => getStatusPresentation(status, offline, hasUrl, hasData),
    [status, offline, hasUrl, hasData]
  );

  useEffect(() => {
    const id = setInterval(() => setTick((value) => value + 1), 1000);
    return () => clearInterval(id);
  }, []);

  useEffect(() => {
    const animation = Animated.loop(
      Animated.sequence([
        Animated.timing(pulse, {
          toValue: 1,
          duration: 700,
          useNativeDriver: true
        }),
        Animated.timing(pulse, {
          toValue: 0.35,
          duration: 700,
          useNativeDriver: true
        })
      ])
    );
    animation.start();

    return () => {
      animation.stop();
    };
  }, [pulse]);

  return (
    <View style={styles.wrapper}>
      <View style={styles.left}>
        <Animated.View
          style={[
            styles.dot,
            { backgroundColor: presentation.color, opacity: pulse, transform: [{ scale: pulse }] },
            glow(presentation.color)
          ]}
        />
        <Text style={styles.statusText}>{presentation.label}</Text>
      </View>
      <Text key={tick} style={styles.updatedText}>
        {formatAge(lastSuccessAt)}
      </Text>
    </View>
  );
}

const styles = StyleSheet.create({
  wrapper: {
    backgroundColor: colors.surface,
    borderColor: colors.border,
    borderWidth: 1,
    borderRadius: radius.md,
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.sm,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    marginBottom: spacing.md
  },
  left: {
    flexDirection: 'row',
    alignItems: 'center'
  },
  dot: {
    width: 12,
    height: 12,
    borderRadius: 999,
    marginRight: spacing.sm
  },
  statusText: {
    color: colors.text,
    fontFamily: typography.mono,
    fontSize: 14,
    letterSpacing: 1
  },
  updatedText: {
    color: colors.muted,
    fontFamily: typography.mono,
    fontSize: 12
  }
});
