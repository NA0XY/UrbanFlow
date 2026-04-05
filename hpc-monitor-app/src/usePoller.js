import { useEffect, useRef, useState } from 'react';
import EventSource from 'react-native-sse';

import { buildMetricsStreamUrl, fetchHealth } from './api';

export default function usePoller(url, token = '') {
  const [data, setData] = useState(null);
  const [previousData, setPreviousData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [failCount, setFailCount] = useState(0);
  const [lastSuccessAt, setLastSuccessAt] = useState(null);
  const latestDataRef = useRef(null);

  useEffect(() => {
    latestDataRef.current = data;
  }, [data]);

  useEffect(() => {
    if (!url) {
      setData(null);
      setPreviousData(null);
      setLoading(false);
      setError(null);
      setFailCount(0);
      setLastSuccessAt(null);
      return undefined;
    }

    let cancelled = false;
    let source = null;

    const connect = async () => {
      setLoading(true);
      try {
        await fetchHealth(url);
        if (cancelled) {
          return;
        }

        source = new EventSource(buildMetricsStreamUrl(url, token), {
          pollingInterval: 0,
        });

        source.addEventListener('message', (event) => {
          if (cancelled) {
            return;
          }
          try {
            const nextData = JSON.parse(event.data);
            setPreviousData(latestDataRef.current);
            setData(nextData);
            setError(null);
            setFailCount(0);
            setLastSuccessAt(Date.now());
            setLoading(false);
          } catch (parseError) {
            setError(parseError);
          }
        });

        source.addEventListener('error', (streamError) => {
          if (cancelled) {
            return;
          }
          setError(streamError);
          setFailCount((count) => count + 1);
          setLoading(false);
        });
      } catch (healthError) {
        if (cancelled) {
          return;
        }
        setError(healthError);
        setFailCount((count) => count + 1);
        setLoading(false);
      }
    };

    connect();

    return () => {
      cancelled = true;
      if (source) {
        source.close();
      }
    };
  }, [url, token]);

  return {
    data,
    previousData,
    loading,
    error,
    failCount,
    lastSuccessAt,
    offline: !!url && failCount >= 1,
  };
}
