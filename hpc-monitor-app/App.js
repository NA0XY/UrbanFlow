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
import LiveTimeline from './src/components/LiveTimeline';
import EventFeed from './src/components/EventFeed';
import EpochResults from './src/components/EpochResults';

const STORAGE_KEY = 'hpc-monitor:last-url';
const TOKEN_STORAGE_KEY = 'hpc-monitor:last-token';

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

function ensureObjectArray(value) {
  return Array.isArray(value) ? value.filter((item) => item && typeof item === 'object') : [];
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
    best_f1: toNumberOrNull(payload?.best_f1),
    best_thr_f1: toNumberOrNull(payload?.best_thr_f1),
    best_threshold: toNumberOrNull(payload?.best_threshold),
    f1_at_0_5: toNumberOrNull(payload?.f1_at_0_5),
    lr: toNumberOrNull(payload?.lr),
    status: payload?.status || null,
    cluster_host: payload?.cluster_host || null,
    current_fold: toNumberOrNull(payload?.current_fold),
    runtime_seconds: toNumberOrNull(payload?.runtime_seconds),
    checkpoint_count: toNumberOrNull(payload?.checkpoint_count),
    batch_size: toNumberOrNull(payload?.batch_size),
    train_years: payload?.train_years || null,
    val_years: payload?.val_years || null,
    last_event: payload?.last_event || null,
    last_event_time: payload?.last_event_time || null,
    metrics_file: payload?.metrics_file || null,
    server_time: payload?.server_time || null,
    file_found: payload?.file_found ?? null,
    drift_report: payload?.drift_report || null,
    recent_events: ensureObjectArray(payload?.recent_events),
    epoch_results: ensureObjectArray(payload?.epoch_results),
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

function formatDuration(totalSeconds) {
  if (totalSeconds === null || totalSeconds === undefined) {
    return '--';
  }

  const value = Math.max(0, Math.floor(totalSeconds));
  const hours = Math.floor(value / 3600);
  const minutes = Math.floor((value % 3600) / 60);
  const seconds = value % 60;

  if (hours > 0) {
    return `${String(hours).padStart(2, '0')}:${String(minutes).padStart(2, '0')}:${String(seconds).padStart(2, '0')}`;
  }

  return `${String(minutes).padStart(2, '0')}:${String(seconds).padStart(2, '0')}`;
}

function formatEventTime(value) {
  if (!value) {
    return '--';
  }

  const parsed = new Date(value);
  if (Number.isNaN(parsed.getTime())) {
    return '--';
  }

  return parsed.toLocaleTimeString([], {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit'
  });
}

function formatRelativeTime(value) {
  if (!value) {
    return '--';
  }

  const parsed = new Date(value);
  if (Number.isNaN(parsed.getTime())) {
    return '--';
  }

  const diffSeconds = Math.max(0, Math.floor((Date.now() - parsed.getTime()) / 1000));
  if (diffSeconds < 60) {
    return `${diffSeconds}s ago`;
  }

  const diffMinutes = Math.floor(diffSeconds / 60);
  if (diffMinutes < 60) {
    return `${diffMinutes}m ago`;
  }

  const diffHours = Math.floor(diffMinutes / 60);
  if (diffHours < 24) {
    return `${diffHours}h ago`;
  }

  const diffDays = Math.floor(diffHours / 24);
  return `${diffDays}d ago`;
}

function truncatePath(value) {
  if (!value) {
    return '--';
  }

  const normalized = String(value).replace(/\\/g, '/');
  const parts = normalized.split('/').filter(Boolean);
  if (parts.length <= 3) {
    return normalized;
  }

  return `.../${parts.slice(-3).join('/')}`;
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
  const [inputToken, setInputToken] = useState('');
  const [connectedToken, setConnectedToken] = useState('');
  const [runtimeTick, setRuntimeTick] = useState(0);
  const { data, previousData, loading, failCount, lastSuccessAt, offline } = usePoller(connectedUrl, connectedToken);

  useEffect(() => {
    let cancelled = false;

    Promise.all([
      AsyncStorage.getItem(STORAGE_KEY),
      AsyncStorage.getItem(TOKEN_STORAGE_KEY)
    ]).then(([savedUrl, savedToken]) => {
      if (cancelled) {
        return;
      }
      if (savedUrl) {
        setInputUrl(savedUrl);
        setConnectedUrl(savedUrl);
      }
      if (savedToken) {
        setInputToken(savedToken);
        setConnectedToken(savedToken);
      }
    });

    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    const timer = setInterval(() => {
      setRuntimeTick((value) => value + 1);
    }, 1000);

    return () => {
      clearInterval(timer);
    };
  }, []);

  const metrics = useMemo(() => normalizeMetrics(data || {}), [data]);
  const previousMetrics = useMemo(() => normalizeMetrics(previousData || {}), [previousData]);
  const activeFont = fontsLoaded ? typography.mono : typography.fallbackMono;

  const handleConnect = async () => {
    const normalized = normalizeBaseUrl(inputUrl);
    setInputUrl(normalized);
    setConnectedUrl(normalized);
    setConnectedToken(inputToken.trim());
    await AsyncStorage.setItem(STORAGE_KEY, normalized);
    await AsyncStorage.setItem(TOKEN_STORAGE_KEY, inputToken.trim());
  };

  const trainLossDelta = computeDelta(metrics.history.train_loss, metrics.train_loss, previousMetrics.train_loss);
  const valLossDelta = computeDelta(metrics.history.val_loss, metrics.val_loss, previousMetrics.val_loss);
  const bestKnownValF1 = bestValF1(metrics.history, metrics.val_f1);
  const lastSuccessTimestamp = lastSuccessAt ? new Date(lastSuccessAt).getTime() : null;
  const secondsSinceLastPoll =
    lastSuccessTimestamp && !Number.isNaN(lastSuccessTimestamp)
      ? Math.max(0, Math.floor((Date.now() - lastSuccessTimestamp) / 1000))
      : 0;
  const liveRuntime = metrics.runtime_seconds !== null ? metrics.runtime_seconds + secondsSinceLastPoll : null;
  const splitLabel = [metrics.train_years, metrics.val_years].some(Boolean)
    ? `${metrics.train_years || '--'} -> ${metrics.val_years || '--'}`
    : null;
  const eventAge = formatRelativeTime(metrics.last_event_time);
  const serverAge = formatRelativeTime(metrics.server_time);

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
        <View style={styles.urlBar}>
          <TextInput
            value={inputToken}
            onChangeText={setInputToken}
            placeholder="monitor token"
            placeholderTextColor={colors.muted}
            autoCapitalize="none"
            autoCorrect={false}
            style={[styles.input, { fontFamily: activeFont }]}
          />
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
            <View style={styles.liveCard}>
              <View style={styles.liveHeaderRow}>
                <Text style={[styles.liveTitle, { fontFamily: activeFont }]}>CLUSTER LIVE OPS</Text>
                <Text style={[styles.liveSync, { fontFamily: activeFont }]}>
                  {metrics.file_found === false ? 'FILE MISSING' : `SYNC ${serverAge}`}
                </Text>
              </View>

              <View style={styles.liveRow}>
                <View style={styles.liveMetric}>
                  <Text style={[styles.liveLabel, { fontFamily: activeFont }]}>NODE</Text>
                  <Text style={[styles.liveValue, { fontFamily: activeFont }]} numberOfLines={1}>
                    {metrics.cluster_host || '--'}
                  </Text>
                </View>
                <View style={styles.liveMetric}>
                  <Text style={[styles.liveLabel, { fontFamily: activeFont }]}>RUNTIME</Text>
                  <Text style={[styles.liveValue, { fontFamily: activeFont }]}>
                    {formatDuration(liveRuntime)}
                  </Text>
                </View>
              </View>

              <View style={styles.liveRow}>
                <View style={styles.liveMetric}>
                  <Text style={[styles.liveLabel, { fontFamily: activeFont }]}>FOLD</Text>
                  <Text style={[styles.liveValue, { fontFamily: activeFont }]}>
                    {metrics.current_fold !== null ? String(metrics.current_fold) : '--'}
                  </Text>
                </View>
                <View style={styles.liveMetric}>
                  <Text style={[styles.liveLabel, { fontFamily: activeFont }]}>SPLIT</Text>
                  <Text style={[styles.liveValue, { fontFamily: activeFont }]} numberOfLines={1}>
                    {splitLabel || '--'}
                  </Text>
                </View>
              </View>

              <View style={styles.liveRow}>
                <View style={styles.liveMetric}>
                  <Text style={[styles.liveLabel, { fontFamily: activeFont }]}>LAST EVENT</Text>
                  <Text style={[styles.liveValue, { fontFamily: activeFont }]} numberOfLines={1}>
                    {metrics.last_event || '--'}
                  </Text>
                </View>
                <View style={styles.liveMetric}>
                  <Text style={[styles.liveLabel, { fontFamily: activeFont }]}>EVENT TIME</Text>
                  <Text style={[styles.liveValue, { fontFamily: activeFont }]}>
                    {formatEventTime(metrics.last_event_time)}
                  </Text>
                </View>
              </View>

              <View style={styles.liveRow}>
                <View style={styles.liveMetric}>
                  <Text style={[styles.liveLabel, { fontFamily: activeFont }]}>EVENT AGE</Text>
                  <Text style={[styles.liveValue, { fontFamily: activeFont }]}>
                    {eventAge}
                  </Text>
                </View>
                <View style={styles.liveMetric}>
                  <Text style={[styles.liveLabel, { fontFamily: activeFont }]}>SERVER</Text>
                  <Text style={[styles.liveValue, { fontFamily: activeFont }]}>
                    {formatEventTime(metrics.server_time)}
                  </Text>
                </View>
              </View>
            </View>

            <View style={styles.opsCard}>
              <Text style={[styles.liveTitle, { fontFamily: activeFont }]}>RUN STATE</Text>
              <View style={styles.liveRow}>
                <View style={styles.liveMetric}>
                  <Text style={[styles.liveLabel, { fontFamily: activeFont }]}>BATCH SIZE</Text>
                  <Text style={[styles.liveValue, { fontFamily: activeFont }]}>
                    {metrics.batch_size !== null ? String(metrics.batch_size) : '--'}
                  </Text>
                </View>
                <View style={styles.liveMetric}>
                  <Text style={[styles.liveLabel, { fontFamily: activeFont }]}>CHECKPOINTS</Text>
                  <Text style={[styles.liveValue, { fontFamily: activeFont }]}>
                    {metrics.checkpoint_count !== null ? String(metrics.checkpoint_count) : '--'}
                  </Text>
                </View>
              </View>

              <View style={styles.liveMetric}>
                <Text style={[styles.liveLabel, { fontFamily: activeFont }]}>METRICS FILE</Text>
                <Text style={[styles.liveValueSmall, { fontFamily: activeFont }]} numberOfLines={2}>
                  {truncatePath(metrics.metrics_file)}
                </Text>
              </View>
              {metrics.drift_report ? (
                <View style={styles.liveMetric}>
                  <Text style={[styles.liveLabel, { fontFamily: activeFont }]}>DRIFT</Text>
                  <Text style={[styles.liveValueSmall, { fontFamily: activeFont }]} numberOfLines={3}>
                    {JSON.stringify(metrics.drift_report)}
                  </Text>
                </View>
              ) : null}
            </View>
            <BatchProgress batch={metrics.batch} totalBatches={metrics.total_batches} />
            <LiveTimeline events={metrics.recent_events} />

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
                subtitle={
                  bestKnownValF1 !== null || metrics.best_thr_f1 !== null || metrics.f1_at_0_5 !== null || metrics.best_threshold !== null
                    ? [
                        bestKnownValF1 !== null ? `BEST ${bestKnownValF1.toFixed(3)}` : null,
                        metrics.best_thr_f1 !== null ? `BEST-THR ${metrics.best_thr_f1.toFixed(3)}` : null,
                        metrics.f1_at_0_5 !== null ? `F1@0.50 ${metrics.f1_at_0_5.toFixed(3)}` : null,
                        metrics.best_threshold !== null ? `THR ${metrics.best_threshold.toFixed(2)}` : null
                      ]
                        .filter(Boolean)
                        .join('  |  ')
                    : ''
                }
              />
            </View>

            <LossChart trainLoss={metrics.history.train_loss} valLoss={metrics.history.val_loss} />
            <F1Chart trainF1={metrics.history.train_f1} valF1={metrics.history.val_f1} />
            <EpochResults epochs={metrics.epoch_results} />
            <EventFeed events={metrics.recent_events} />

            {offline ? <Text style={[styles.footerText, { fontFamily: activeFont }]}>OFFLINE after {failCount} failed stream checks.</Text> : null}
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
  liveCard: {
    backgroundColor: colors.card,
    borderColor: colors.border,
    borderWidth: 1,
    borderRadius: radius.md,
    padding: spacing.md,
    marginBottom: spacing.md,
    ...glow(colors.cyberBlue)
  },
  opsCard: {
    backgroundColor: colors.surface,
    borderColor: colors.border,
    borderWidth: 1,
    borderRadius: radius.md,
    padding: spacing.md,
    marginBottom: spacing.md
  },
  liveHeaderRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    marginBottom: spacing.sm
  },
  liveTitle: {
    color: colors.neonGreen,
    fontSize: 13,
    letterSpacing: 1
  },
  liveSync: {
    color: colors.cyberBlue,
    fontSize: 11,
    letterSpacing: 1
  },
  liveRow: {
    flexDirection: 'row',
    gap: spacing.md,
    marginBottom: spacing.sm
  },
  liveMetric: {
    flex: 1
  },
  liveLabel: {
    color: colors.muted,
    fontSize: 11,
    letterSpacing: 1,
    marginBottom: 6
  },
  liveValue: {
    color: colors.text,
    fontSize: 14
  },
  liveValueSmall: {
    color: colors.text,
    fontSize: 12,
    lineHeight: 18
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



