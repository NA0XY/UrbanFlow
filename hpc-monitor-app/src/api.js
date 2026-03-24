const DEFAULT_TIMEOUT_MS = 7000;

export function normalizeBaseUrl(url) {
  const trimmed = `${url || ''}`.trim().replace(/\/+$/, '');
  if (!trimmed) {
    return '';
  }
  return trimmed.replace(/\/metrics$/i, '');
}

export async function fetchMetrics(url, timeoutMs = DEFAULT_TIMEOUT_MS) {
  const baseUrl = normalizeBaseUrl(url);
  if (!baseUrl) {
    throw new Error('Missing API URL');
  }

  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const response = await fetch(`${baseUrl}/metrics`, {
      method: 'GET',
      headers: {
        Accept: 'application/json'
      },
      signal: controller.signal
    });

    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }

    const payload = await response.json();
    if (!payload || typeof payload !== 'object') {
      throw new Error('Invalid JSON payload');
    }

    return payload;
  } finally {
    clearTimeout(timeoutId);
  }
}
