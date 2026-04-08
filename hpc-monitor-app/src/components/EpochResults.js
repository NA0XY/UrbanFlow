import React, { useEffect, useMemo, useState } from 'react';
import { Image, Linking, ScrollView, StyleSheet, Text, TouchableOpacity, View } from 'react-native';

import { colors, radius, spacing, typography } from '../theme';

function formatMetric(value, digits = 4) {
  return value === null || value === undefined ? '--' : Number(value).toFixed(digits);
}

export default function EpochResults({ epochs }) {
  const [showAll, setShowAll] = useState(false);
  const [selectedEpoch, setSelectedEpoch] = useState(null);
  const items = useMemo(() => {
    const list = Array.isArray(epochs) ? [...epochs].reverse() : [];
    return showAll ? list : list.slice(0, 12);
  }, [epochs, showAll]);
  const selectedItem = useMemo(() => {
    if (!items.length) {
      return null;
    }
    if (selectedEpoch === null) {
      return items[0];
    }
    return items.find((item) => item?.epoch === selectedEpoch) || items[0];
  }, [items, selectedEpoch]);

  useEffect(() => {
    if (items.length && selectedEpoch === null) {
      setSelectedEpoch(items[0]?.epoch ?? null);
    }
  }, [items, selectedEpoch]);

  const openLink = async (url) => {
    if (!url) {
      return;
    }
    try {
      await Linking.openURL(url);
    } catch (_err) {
      // keep the app quiet if the device cannot open the URL
    }
  };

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
              <TouchableOpacity
                key={`${item?.epoch || 'epoch'}-${index}`}
                style={[
                  styles.row,
                  selectedItem?.epoch === item?.epoch ? styles.rowSelected : null,
                ]}
                onPress={() => setSelectedEpoch(item?.epoch ?? null)}
              >
                <Text style={styles.cell}>{item?.epoch ?? '--'}</Text>
                <Text style={styles.cell}>{formatMetric(item?.train_loss)}</Text>
                <Text style={styles.cell}>{formatMetric(item?.val_loss)}</Text>
                <Text style={styles.cell}>{formatMetric(item?.f1, 3)}</Text>
                <Text style={styles.cell}>{formatMetric(item?.best_threshold, 2)}</Text>
                <Text style={styles.cell}>{formatMetric(item?.f1_at_0_5, 3)}</Text>
              </TouchableOpacity>
            ))}
          </View>
        </ScrollView>
      )}

      {selectedItem?.artifacts?.graph_png?.url ? (
        <View style={styles.previewWrapper}>
          <View style={styles.headerRow}>
            <Text style={styles.previewTitle}>SELECTED EPOCH VISUAL</Text>
            <Text style={styles.previewEpoch}>EPOCH {selectedItem?.epoch ?? '--'}</Text>
          </View>
          <Image
            source={{ uri: selectedItem.artifacts.graph_png.url }}
            style={styles.previewImage}
            resizeMode="contain"
          />
          <View style={styles.actionsRow}>
            <TouchableOpacity style={styles.actionButton} onPress={() => openLink(selectedItem?.artifacts?.graph_png?.url)}>
              <Text style={styles.actionText}>OPEN IMAGE</Text>
            </TouchableOpacity>
            <TouchableOpacity style={styles.actionButton} onPress={() => openLink(selectedItem?.artifacts?.h3_map_html?.url)}>
              <Text style={styles.actionText}>OPEN MAP</Text>
            </TouchableOpacity>
          </View>
          <Text style={styles.pathText}>
            {selectedItem?.artifacts?.graph_png?.local_exists
              ? 'Artifact source: local experiment output'
              : (selectedItem?.artifacts?.graph_png?.drive_path || 'Artifact source unavailable')}
          </Text>
        </View>
      ) : null}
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
  rowSelected: {
    backgroundColor: colors.surface
  },
  cell: {
    width: 86,
    color: colors.text,
    fontFamily: typography.fallbackMono,
    fontSize: 11
  },
  headerCell: {
    color: colors.neonGreen
  },
  previewWrapper: {
    marginTop: spacing.md,
    borderTopWidth: 1,
    borderTopColor: colors.border,
    paddingTop: spacing.md
  },
  previewTitle: {
    color: colors.text,
    fontFamily: typography.mono,
    fontSize: 14
  },
  previewEpoch: {
    color: colors.cyberBlue,
    fontFamily: typography.fallbackMono,
    fontSize: 11
  },
  previewImage: {
    width: '100%',
    height: 220,
    backgroundColor: '#050a0d',
    borderRadius: radius.sm,
    marginTop: spacing.sm,
    marginBottom: spacing.sm
  },
  actionsRow: {
    flexDirection: 'row',
    gap: spacing.sm,
    marginBottom: spacing.xs
  },
  actionButton: {
    borderWidth: 1,
    borderColor: colors.cyberBlue,
    borderRadius: radius.pill,
    paddingHorizontal: spacing.sm,
    paddingVertical: 8
  },
  actionText: {
    color: colors.cyberBlue,
    fontFamily: typography.fallbackMono,
    fontSize: 11
  },
  pathText: {
    color: colors.muted,
    fontFamily: typography.fallbackMono,
    fontSize: 10
  }
});
