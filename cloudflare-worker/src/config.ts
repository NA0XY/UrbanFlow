import rawPlatformConfig from '../../configs/web_platform.json';
import type { Env } from './types';

function parseNumber(value: string | undefined, fallback: number) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

export function getWorkerConfig(env: Env) {
  return {
    defaultCity: (env.DEFAULT_CITY || rawPlatformConfig.defaultCity).toLowerCase(),
    supportedCities: rawPlatformConfig.supportedCities.map((city) => city.toLowerCase()),
    retryInMs: parseNumber(env.PREDICT_RETRY_IN_MS, rawPlatformConfig.coldStart.retryInMs),
    hfTimeoutMs: parseNumber(env.HF_TIMEOUT_MS, 30000),
    estimatedWarmupSeconds: rawPlatformConfig.coldStart.defaultEstimatedTimeSeconds,
    rateLimit: parseNumber(env.PREDICT_RATE_LIMIT, rawPlatformConfig.worker.predictRateLimit),
    rateWindowSeconds: parseNumber(env.PREDICT_RATE_WINDOW_SECONDS, rawPlatformConfig.worker.predictRateWindowSeconds),
    savedMapsPrefix: env.SAVE_ARTIFACT_PREFIX || rawPlatformConfig.storage.savedMapsPrefix,
    mapArtifactTtlSeconds: parseNumber(env.MAP_ARTIFACT_TTL_SECONDS, rawPlatformConfig.worker.mapArtifactTtlSeconds),
  };
}
