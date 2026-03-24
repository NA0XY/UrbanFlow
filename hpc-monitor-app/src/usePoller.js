import { useEffect, useRef, useState } from 'react';

import { fetchMetrics } from './api';

export default function usePoller(url, intervalMs = 5000) {
  const [data, setData] = useState(null);
  const [previousData, setPreviousData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [failCount, setFailCount] = useState(0);
  const [lastSuccessAt, setLastSuccessAt] = useState(null);
  const intervalRef = useRef(null);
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

    const poll = async (isInitial = false) => {
      if (isInitial) {
        setLoading(true);
      }

      try {
        const nextData = await fetchMetrics(url);
        if (cancelled) {
          return;
        }
        setPreviousData(latestDataRef.current);
        setData(nextData);
        setError(null);
        setFailCount(0);
        setLastSuccessAt(Date.now());
      } catch (err) {
        if (cancelled) {
          return;
        }
        setError(err);
        setFailCount((count) => count + 1);
      } finally {
        if (!cancelled && isInitial) {
          setLoading(false);
        }
      }
    };

    poll(true);
    intervalRef.current = setInterval(() => {
      poll(false);
    }, intervalMs);

    return () => {
      cancelled = true;
      if (intervalRef.current) {
        clearInterval(intervalRef.current);
        intervalRef.current = null;
      }
    };
  }, [url, intervalMs]);

  return {
    data,
    previousData,
    loading,
    error,
    failCount,
    lastSuccessAt,
    offline: !!url && failCount >= 3
  };
}
