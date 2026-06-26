import React from 'react';
import { ScrollView, StyleSheet, Text, View } from 'react-native';

import { colors, radius, spacing, typography } from '../theme';

function eventColor(item) {
  const eventName = `${item?.event || item?.phase || ''}`.toLowerCase();
  if (eventName.includes('error') || eventName.includes('interrupt')) {
    return colors.danger;
  }
  if (eventName.includes('checkpoint') || eventName.includes('completed')) {
    return colors.cyberBlue;
  }
  if (eventName.includes('val') || eventName.includes('evaluat')) {
    return colors.amber;
  }
  return colors.neonGreen;
}

function eventLabel(item) {
  const eventName = item?.event || item?.phase || 'unknown';
  const epoch = item?.epoch ? `E${item.epoch}` : null;
  return [eventName, epoch].filter(Boolean).join(' ');
}

export default function LiveTimeline({ events }) {
  const items = Array.isArray(events) ? events.slice(-12).reverse() : [];

  return (
    <View style={styles.wrapper}>
      <Text style={styles.title}>LIVE TIMELINE</Text>
      {!items.length ? (
        <Text style={styles.placeholder}>Waiting for live events…</Text>
      ) : (
        <ScrollView horizontal showsHorizontalScrollIndicator={false}>
          <View style={styles.row}>
            {items.map((item, index) => (
              <View key={`${item?.timestamp || 'event'}-${index}`} style={styles.item}>
                <View style={[styles.dot, { backgroundColor: eventColor(item) }]} />
                <View style={styles.line} />
                <Text style={styles.label} numberOfLines={2}>
                  {eventLabel(item)}
                </Text>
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
  title: {
    color: colors.text,
    fontFamily: typography.mono,
    fontSize: 16,
    marginBottom: spacing.sm
  },
  placeholder: {
    color: colors.muted,
    fontFamily: typography.mono
  },
  row: {
    flexDirection: 'row',
    alignItems: 'flex-start',
    paddingTop: spacing.sm
  },
  item: {
    width: 92,
    marginRight: spacing.sm,
    alignItems: 'center'
  },
  dot: {
    width: 14,
    height: 14,
    borderRadius: radius.pill,
    marginBottom: spacing.xs
  },
  line: {
    width: 2,
    height: 22,
    backgroundColor: colors.border,
    marginBottom: spacing.xs
  },
  label: {
    color: colors.text,
    fontFamily: typography.fallbackMono,
    fontSize: 10,
    textAlign: 'center'
  }
});
