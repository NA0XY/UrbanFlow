import React, { useEffect, useMemo, useState } from 'react';
import {
  Animated,
  SafeAreaView,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  TouchableOpacity,
  View
} from 'react-native';
import { StatusBar as ExpoStatusBar } from 'expo-status-bar';
import AsyncStorage from '@react-native-async-storage/async-storage';
import { ShareTechMono_400Regular, useFonts } from '@expo-google-fonts/share-tech-mono';

import { normalizeBaseUrl } from './src/api';
import usePoller from './src/usePoller';
import { colors, glow, radius, spacing, typography } from './src/theme';
import MonitorStatusBar from './src/components/StatusBar';
import EpochCounter from './src/components/EpochCounter';
import BatchProgress from './src/components/BatchProgress';
import MetricCard from './src/components/MetricCard';
import LossChart from './src/components/LossChart';
import F1Chart from './src/components/F1Chart';

const STORAGE_KEY = 'hpc-monitor:last-url';

function toNumberOrNull(value) {
  if (value === null || value === undefined || value === '') {
    return null;
  }
  const numeric = Number(value);
  return Number.isFinite(numeric) ? numeric : null;
}

function ensureArray(value) {
  return Array.isArray(value) ? value.map((item) => toNumberOrNull(item)).filter((item) => item !== null) : [];
}

function normalizeMetrics(payload) {
  const history = payload?.history || {};

  return {
    epoch: toNumberOrNull(payload?.epoch),
    total_epochs: toNumberOrNull(payload?.total_epochs),
    batch: toNumberOrNull(payload?.batch),
    total_batches: toNumberOrNull(payload?.total_batches),
    train_loss: toNumberOrNull(payload?.train_loss),
    val_loss: toNumberOrNull(payload?.val_loss),
    train_f1: toNumberOrNull(payload?.train_f1),
    val_f1: toNumberOrNull(payload?.val_f1),
    best_val_loss: toNumberOrNull(payload?.best_val_loss),
    best_epoch: toNumberOrNull(payload?.best_epoch),
    lr: toNumberOrNull(payload?.lr),
    status: payload?.status || null,
    history: {
      train_loss: ensureArray(history?.train_loss),
      val_loss: ensureArray(history?.val_loss),
      train_f1: ensureArray(history?.train_f1),
      val_f1: ensureArray(history?.val_f1)
    }
  };
}

function computeDelta(series, fallbackCurrent, previousValue) {
  if (series.length >= 2) {
    return series[series.length - 1] - series[series.length - 2];
  }
  if (fallbackCurrent !== null && previousValue !== null && previousValue !== undefined) {
    return fallbackCurrent - previousValue;
  }
  return null;
}

function bestValF1(history, current) {
  const values = [...history.val_f1];
  if (current !== null) {
    values.push(current);
  }
  if (!values.length) {
    return null;
  }
  return Math.max(...values);
}

function SkeletonBlock({ height }) {
  const opacity = React.useRef(new Animated.Value(0.35)).current;

  React.useEffect(() => {
    const animation = Animated.loop(
      Animated.sequence([
        Animated.timing(opacity, {
          toValue: 0.85,
          duration: 700,
          useNativeDriver: true
        }),
        Animated.timing(opacity, {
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
  }, [opacity]);

  return <Animated.View style={[styles.skeleton, { height, opacity }]} />;
}

export default function App() {
  const [fontsLoaded] = useFonts({ ShareTechMono_400Regular });
  const [inputUrl, setInputUrl] = useState('');
  const [connectedUrl, setConnectedUrl] = useState('');
  const { data, previousData, loading, failCount, lastSuccessAt, offline } = usePoller(connectedUrl, 5000);

  useEffect(() => {
    let cancelled = false;

    AsyncStorage.getItem(STORAGE_KEY).then((savedUrl) => {
      if (cancelled) {
        return;
      }
      if (savedUrl) {
        setInputUrl(savedUrl);
        setConnectedUrl(savedUrl);
      }
    });

    return () => {
      cancelled = true;
    };
  }, []);

  const metrics = useMemo(() => normalizeMetrics(data || {}), [data]);
  const previousMetrics = useMemo(() => normalizeMetrics(previousData || {}), [previousData]);
  const activeFont = fontsLoaded ? typography.mono : typography.fallbackMono;

  const handleConnect = async () => {
    const normalized = normalizeBaseUrl(inputUrl);
    setInputUrl(normalized);
    setConnectedUrl(normalized);
    await AsyncStorage.setItem(STORAGE_KEY, normalized);
  };

  const trainLossDelta = computeDelta(metrics.history.train_loss, metrics.train_loss, previousMetrics.train_loss);
  const valLossDelta = computeDelta(metrics.history.val_loss, metrics.val_loss, previousMetrics.val_loss);
  const bestKnownValF1 = bestValF1(metrics.history, metrics.val_f1);

  return (
    <SafeAreaView style={styles.safeArea}>
      <ExpoStatusBar style="light" />
      <ScrollView contentContainerStyle={styles.content}>
        <Text style={[styles.header, { fontFamily: activeFont }]}>REMOTE TRAIN MONITOR</Text>

        <View style={styles.urlBar}>
          <TextInput
            value={inputUrl}
            onChangeText={setInputUrl}
            placeholder="paste ngrok url…"
            placeholderTextColor={colors.muted}
            autoCapitalize="none"
            autoCorrect={false}
            style={[styles.input, { fontFamily: activeFont }]}
          />
          <TouchableOpacity onPress={handleConnect} style={styles.connectButton}>
            <Text style={[styles.connectText, { fontFamily: activeFont }]}>CONNECT</Text>
          </TouchableOpacity>
        </View>

        <MonitorStatusBar
          status={metrics.status}
          offline={offline}
          lastSuccessAt={lastSuccessAt}
          hasUrl={!!connectedUrl}
          hasData={!!data}
        />

        {loading && !data ? (
          <>
            <SkeletonBlock height={140} />
            <SkeletonBlock height={88} />
            <View style={styles.grid}>
              <SkeletonBlock height={126} />
              <SkeletonBlock height={126} />
            </View>
            <View style={styles.grid}>
              <SkeletonBlock height={126} />
              <SkeletonBlock height={126} />
            </View>
            <SkeletonBlock height={280} />
            <SkeletonBlock height={280} />
          </>
        ) : (
          <>
            <EpochCounter epoch={metrics.epoch} totalEpochs={metrics.total_epochs} lr={metrics.lr} />
            <BatchProgress batch={metrics.batch} totalBatches={metrics.total_batches} />

            <View style={styles.grid}>
              <MetricCard
                title="TRAIN LOSS"
                value={metrics.train_loss}
                delta={trainLossDelta}
                trend="lower-is-better"
                subtitle=""
              />
              <MetricCard
                title="VAL LOSS"
                value={metrics.val_loss}
                delta={valLossDelta}
                trend="lower-is-better"
                subtitle={metrics.best_val_loss !== null ? `BEST: ${metrics.best_val_loss.toFixed(4)}` : ''}
              />
            </View>

            <View style={styles.grid}>
              <MetricCard title="TRAIN F1" value={metrics.train_f1} delta={null} trend="higher-is-better" subtitle="" />
              <MetricCard
                title="VAL F1"
                value={metrics.val_f1}
                delta={null}
                trend="higher-is-better"
                subtitle={bestKnownValF1 !== null ? `BEST: ${bestKnownValF1.toFixed(3)}` : ''}
              />
            </View>

            <LossChart trainLoss={metrics.history.train_loss} valLoss={metrics.history.val_loss} />
            <F1Chart trainF1={metrics.history.train_f1} valF1={metrics.history.val_f1} />

            {offline ? <Text style={[styles.footerText, { fontFamily: activeFont }]}>OFFLINE after {failCount} failed polls.</Text> : null}
          </>
        )}
      </ScrollView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  safeArea: {
    flex: 1,
    backgroundColor: colors.background
  },
  content: {
    padding: spacing.md,
    paddingBottom: spacing.xl
  },
  header: {
    color: colors.neonGreen,
    fontSize: 18,
    letterSpacing: 2,
    marginBottom: spacing.md
  },
  urlBar: {
    flexDirection: 'row',
    alignItems: 'center',
    marginBottom: spacing.md
  },
  input: {
    flex: 1,
    backgroundColor: colors.surface,
    borderWidth: 1,
    borderColor: colors.border,
    borderRadius: radius.pill,
    color: colors.text,
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.sm,
    marginRight: spacing.sm,
    fontSize: 14
  },
  connectButton: {
    backgroundColor: colors.neonGreen,
    borderRadius: radius.pill,
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.sm,
    borderWidth: 1,
    borderColor: colors.neonGreen,
    ...glow(colors.neonGreen)
  },
  connectText: {
    color: colors.background,
    fontSize: 13,
    letterSpacing: 1
  },
  grid: {
    flexDirection: 'row',
    gap: spacing.md,
    marginBottom: spacing.md
  },
  skeleton: {
    backgroundColor: colors.shimmer,
    borderColor: colors.border,
    borderWidth: 1,
    borderRadius: radius.md,
    marginBottom: spacing.md
  },
  footerText: {
    color: colors.danger,
    fontSize: 12,
    marginTop: spacing.sm
  }
});
