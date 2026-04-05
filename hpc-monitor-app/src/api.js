const DEFAULT_TIMEOUT_MS = 7000;

export function normalizeBaseUrl(url) {
  const trimmed = `${url || ''}`.trim().replace(/\/+$/, '');
  if (!trimmed) {
    return '';
  }
  return trimmed.replace(/\/metrics(?:\/stream)?$/i, '');
}

export function buildMetricsStreamUrl(url, token = '') {
  const baseUrl = normalizeBaseUrl(url);
  if (!baseUrl) {
    return '';
  }
  const encodedToken = encodeURIComponent((token || '').trim());
  return encodedToken ? `${baseUrl}/metrics/stream?token=${encodedToken}` : `${baseUrl}/metrics/stream`;
}

export async function fetchHealth(url, timeoutMs = DEFAULT_TIMEOUT_MS) {
  const baseUrl = normalizeBaseUrl(url);
  if (!baseUrl) {
    throw new Error('Missing API URL');
  }

  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const response = await fetch(`${baseUrl}/health`, {
      method: 'GET',
      headers: {
        Accept: 'application/json',
      },
      signal: controller.signal,
    });

    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }

    return response.json();
  } finally {
    clearTimeout(timeoutId);
  }
}
