import React, { useMemo, useState } from 'react';
import { ScrollView, StyleSheet, Text, TouchableOpacity, View } from 'react-native';

import { colors, radius, spacing, typography } from '../theme';

function formatMetric(value, digits = 4) {
  return value === null || value === undefined ? '--' : Number(value).toFixed(digits);
}

export default function EpochResults({ epochs }) {
  const [showAll, setShowAll] = useState(false);
  const items = useMemo(() => {
    const list = Array.isArray(epochs) ? [...epochs].reverse() : [];
    return showAll ? list : list.slice(0, 12);
  }, [epochs, showAll]);

  return (
    <View style={styles.wrapper}>
      <View style={styles.headerRow}>
        <Text style={styles.title}>EPOCH OUTPUTS</Text>
        <TouchableOpacity onPress={() => setShowAll((value) => !value)} style={styles.toggle}>
          <Text style={styles.toggleText}>{showAll ? 'SHOW LATEST' : 'SHOW ALL'}</Text>
        </TouchableOpacity>
      </View>

      {!items.length ? (
        <Text style={styles.placeholder}>Waiting for epoch checkpoints…</Text>
      ) : (
        <ScrollView horizontal showsHorizontalScrollIndicator={false}>
          <View>
            <View style={styles.tableHeader}>
              <Text style={[styles.cell, styles.headerCell]}>EPOCH</Text>
              <Text style={[styles.cell, styles.headerCell]}>TRAIN</Text>
              <Text style={[styles.cell, styles.headerCell]}>VAL</Text>
              <Text style={[styles.cell, styles.headerCell]}>F1</Text>
              <Text style={[styles.cell, styles.headerCell]}>THR</Text>
              <Text style={[styles.cell, styles.headerCell]}>F1@0.50</Text>
            </View>
            {items.map((item, index) => (
              <View key={`${item?.epoch || 'epoch'}-${index}`} style={styles.row}>
                <Text style={styles.cell}>{item?.epoch ?? '--'}</Text>
                <Text style={styles.cell}>{formatMetric(item?.train_loss)}</Text>
                <Text style={styles.cell}>{formatMetric(item?.val_loss)}</Text>
                <Text style={styles.cell}>{formatMetric(item?.f1, 3)}</Text>
                <Text style={styles.cell}>{formatMetric(item?.best_threshold, 2)}</Text>
                <Text style={styles.cell}>{formatMetric(item?.f1_at_0_5, 3)}</Text>
              </View>
            ))}
          </View>
        </ScrollView>
      )}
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
  headerRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    marginBottom: spacing.sm
  },
  title: {
    color: colors.text,
    fontFamily: typography.mono,
    fontSize: 16
  },
  toggle: {
    borderWidth: 1,
    borderColor: colors.cyberBlue,
    borderRadius: radius.pill,
    paddingHorizontal: spacing.sm,
    paddingVertical: 6
  },
  toggleText: {
    color: colors.cyberBlue,
    fontFamily: typography.fallbackMono,
    fontSize: 10
  },
  placeholder: {
    color: colors.muted,
    fontFamily: typography.mono
  },
  tableHeader: {
    flexDirection: 'row',
    borderBottomWidth: 1,
    borderBottomColor: colors.border,
    paddingBottom: spacing.xs
  },
  row: {
    flexDirection: 'row',
    borderBottomWidth: 1,
    borderBottomColor: colors.border,
    paddingVertical: spacing.xs
  },
  cell: {
    width: 86,
    color: colors.text,
    fontFamily: typography.fallbackMono,
    fontSize: 11
  },
  headerCell: {
    color: colors.neonGreen
  }
});
