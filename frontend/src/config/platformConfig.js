import rawPlatformConfig from '../../../configs/web_platform.json';

const DEFAULT_API_BASE = 'http://localhost:8787';

function parseNumber(value, fallback) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

const platformConfig = {
  ...rawPlatformConfig,
  defaultCity: (import.meta.env.VITE_DEFAULT_CITY ?? rawPlatformConfig.defaultCity).toLowerCase(),
  defaultYear: parseNumber(import.meta.env.VITE_DEFAULT_YEAR, rawPlatformConfig.defaultYear),
  defaultBaseDate: import.meta.env.VITE_DEFAULT_BASE_DATE ?? rawPlatformConfig.defaultBaseDate,
  defaultTargetHour: parseNumber(import.meta.env.VITE_DEFAULT_TARGET_HOUR, rawPlatformConfig.defaultTargetHour),
  apiBase: import.meta.env.VITE_WORKER_API_BASE ?? DEFAULT_API_BASE,
  mapboxToken: import.meta.env.VITE_MAPBOX_TOKEN ?? '',
};

export default platformConfig;
