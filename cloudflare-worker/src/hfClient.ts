import type { Env, PredictionRow } from './types';

export type HfProxyResult =
  | { kind: 'success'; rows: PredictionRow[] }
  | { kind: 'waking'; estimatedTime: number; upstreamStatus: number }
  | { kind: 'error'; upstreamStatus: number; message: string };

export async function proxyPrediction(
  env: Env,
  payload: { city: string; year: number; target_timestamp: string },
  options: { estimatedWarmupSeconds: number; requestTimeoutMs: number }
): Promise<HfProxyResult> {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), options.requestTimeoutMs);
  let response: Response;
  try {
    response = await fetch(`${env.HF_BASE_URL.replace(/\/$/, '')}/predict`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${env.HF_SECRET_TOKEN}`,
      },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });
  } catch {
    return {
      kind: 'waking',
      estimatedTime: options.estimatedWarmupSeconds,
      upstreamStatus: 504,
    };
  } finally {
    clearTimeout(timeoutId);
  }

  if (response.ok) {
    const rows = (await response.json()) as PredictionRow[];
    return { kind: 'success', rows };
  }

  if ([429, 503, 504].includes(response.status)) {
    let estimatedTime = options.estimatedWarmupSeconds;
    try {
      const body = (await response.json()) as { estimated_time?: number };
      estimatedTime = body.estimated_time ?? estimatedTime;
    } catch {
      // noop
    }
    return {
      kind: 'waking',
      estimatedTime,
      upstreamStatus: response.status,
    };
  }

  if (response.status === 500) {
    const text = (await response.text()).trim();
    if (!text || text === 'Internal Server Error') {
      return {
        kind: 'waking',
        estimatedTime: options.estimatedWarmupSeconds,
        upstreamStatus: response.status,
      };
    }
    return {
      kind: 'error',
      upstreamStatus: response.status,
      message: text,
    };
  }

  const message = await response.text();
  return {
    kind: 'error',
    upstreamStatus: response.status,
    message,
  };
}
