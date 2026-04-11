import type { Env, PredictionRow } from './types';

export type HfProxyResult =
  | { kind: 'success'; rows: PredictionRow[] }
  | { kind: 'waking'; estimatedTime: number; upstreamStatus: number }
  | { kind: 'error'; upstreamStatus: number; message: string };

export async function proxyPrediction(
  env: Env,
  payload: { city: string; year: number; target_timestamp: string },
  options: { estimatedWarmupSeconds: number }
): Promise<HfProxyResult> {
  const response = await fetch(`${env.HF_BASE_URL.replace(/\/$/, '')}/predict`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${env.HF_SECRET_TOKEN}`,
    },
    body: JSON.stringify(payload),
  });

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

  const message = await response.text();
  return {
    kind: 'error',
    upstreamStatus: response.status,
    message,
  };
}
