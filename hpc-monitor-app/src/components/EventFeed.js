import React from 'react';
import { StyleSheet, Text, View } from 'react-native';

import { colors, radius, spacing, typography } from '../theme';

function eventTone(item) {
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

function shortTime(value) {
  if (!value) {
    return '--';
  }
  const parsed = new Date(value);
  if (Number.isNaN(parsed.getTime())) {
    return '--';
  }
  return parsed.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

export default function EventFeed({ events }) {
  const items = Array.isArray(events) ? events.slice(-10).reverse() : [];

  return (
    <View style={styles.wrapper}>
      <Text style={styles.title}>RECENT EVENTS</Text>
      {!items.length ? (
        <Text style={styles.placeholder}>Waiting for runtime logs…</Text>
      ) : (
        items.map((item, index) => (
          <View key={`${item?.timestamp || 'row'}-${index}`} style={styles.row}>
            <View style={[styles.marker, { backgroundColor: eventTone(item) }]} />
            <View style={styles.body}>
              <Text style={styles.eventText} numberOfLines={1}>
                {item?.event || item?.phase || 'unknown'}
              </Text>
              <Text style={styles.metaText} numberOfLines={1}>
                {[item?.epoch ? `epoch ${item.epoch}` : null, item?.batch_idx ? `batch ${item.batch_idx}/${item?.num_batches || '--'}` : null]
                  .filter(Boolean)
                  .join('  |  ') || 'no batch info'}
              </Text>
            </View>
            <Text style={styles.timeText}>{shortTime(item?.timestamp)}</Text>
          </View>
        ))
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
    alignItems: 'center',
    paddingVertical: spacing.xs,
    borderBottomWidth: 1,
    borderBottomColor: colors.border
  },
  marker: {
    width: 10,
    height: 10,
    borderRadius: radius.pill,
    marginRight: spacing.sm
  },
  body: {
    flex: 1
  },
  eventText: {
    color: colors.text,
    fontFamily: typography.fallbackMono,
    fontSize: 12
  },
  metaText: {
    color: colors.muted,
    fontFamily: typography.fallbackMono,
    fontSize: 10,
    marginTop: 2
  },
  timeText: {
    color: colors.cyberBlue,
    fontFamily: typography.fallbackMono,
    fontSize: 10,
    marginLeft: spacing.sm
  }
});
