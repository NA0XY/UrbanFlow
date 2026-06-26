import React from 'react';
import { StyleSheet, Text, View, useWindowDimensions } from 'react-native';
import { VictoryAxis, VictoryChart, VictoryLegend, VictoryLine, VictoryTheme } from 'victory-native';

import { colors, radius, spacing, typography } from '../theme';

function lastFifty(series) {
  return Array.isArray(series) ? series.slice(-50) : [];
}

function toSeries(values) {
  return values.map((value, index) => ({
    x: index + 1,
    y: value
  }));
}

export default function F1Chart({ trainF1, valF1 }) {
  const { width } = useWindowDimensions();
  const trainSeries = toSeries(lastFifty(trainF1));
  const valSeries = toSeries(lastFifty(valF1));
  const hasData = trainSeries.length > 0 || valSeries.length > 0;

  if (!hasData) {
    return (
      <View style={styles.wrapper}>
        <Text style={styles.title}>F1 SCORE</Text>
        <View style={styles.placeholder}>
          <Text style={styles.placeholderText}>Waiting for data…</Text>
        </View>
      </View>
    );
  }

  return (
    <View style={styles.wrapper}>
      <Text style={styles.title}>F1 SCORE</Text>
      <VictoryChart
        width={Math.max(300, width - 32)}
        height={240}
        padding={{ top: 16, right: 24, bottom: 42, left: 48 }}
        theme={VictoryTheme.material}
        style={{
          background: { fill: colors.card }
        }}
      >
        <VictoryAxis
          style={{
            axis: { stroke: colors.border },
            ticks: { stroke: colors.border, size: 4 },
            tickLabels: { fill: colors.muted, fontSize: 10, fontFamily: typography.fallbackMono },
            grid: { stroke: colors.border, opacity: 0.22 }
          }}
        />
        <VictoryAxis
          dependentAxis
          style={{
            axis: { stroke: colors.border },
            ticks: { stroke: colors.border, size: 4 },
            tickLabels: { fill: colors.muted, fontSize: 10, fontFamily: typography.fallbackMono },
            grid: { stroke: colors.border, opacity: 0.22 }
          }}
        />
        <VictoryLine data={trainSeries} style={{ data: { stroke: colors.neonGreen, strokeWidth: 2 } }} interpolation="monotoneX" />
        <VictoryLine data={valSeries} style={{ data: { stroke: colors.amber, strokeWidth: 2 } }} interpolation="monotoneX" />
        <VictoryLegend
          x={60}
          y={210}
          orientation="horizontal"
          gutter={18}
          style={{
            labels: { fill: colors.text, fontSize: 11, fontFamily: typography.fallbackMono }
          }}
          data={[
            { name: 'TRAIN F1', symbol: { fill: colors.neonGreen } },
            { name: 'VAL F1', symbol: { fill: colors.amber } }
          ]}
        />
      </VictoryChart>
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
    paddingVertical: spacing.xl,
    alignItems: 'center',
    justifyContent: 'center'
  },
  placeholderText: {
    color: colors.muted,
    fontFamily: typography.mono
  }
});
