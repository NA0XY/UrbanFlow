import React from 'react';
import { StyleSheet, Text, View } from 'react-native';

import { colors, radius, spacing, typography } from '../theme';

function formatMetric(value, digits = 0) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return '--';
  }
  return Number(value).toFixed(digits);
}

export default function EpochCounter({ epoch, totalEpochs, lr }) {
  return (
    <View style={styles.wrapper}>
      <Text style={styles.label}>TRAIN LOOP</Text>
      <Text style={styles.epochText}>
        EPOCH {formatMetric(epoch)} / {formatMetric(totalEpochs)}
      </Text>
      <Text style={styles.lrText}>lr: {lr === null || lr === undefined ? '--' : Number(lr).toPrecision(4)}</Text>
    </View>
  );
}

const styles = StyleSheet.create({
  wrapper: {
    backgroundColor: colors.card,
    borderColor: colors.border,
    borderWidth: 1,
    borderRadius: radius.lg,
    padding: spacing.lg,
    marginBottom: spacing.md
  },
  label: {
    color: colors.cyberBlue,
    fontFamily: typography.mono,
    fontSize: 12,
    letterSpacing: 2,
    marginBottom: spacing.sm
  },
  epochText: {
    color: colors.text,
    fontFamily: typography.mono,
    fontSize: 34,
    letterSpacing: 2
  },
  lrText: {
    color: colors.muted,
    fontFamily: typography.mono,
    fontSize: 13,
    marginTop: spacing.sm
  }
});
