export function corsHeaders(origin: string) {
  return {
    'Access-Control-Allow-Origin': origin,
    'Access-Control-Allow-Methods': 'GET,POST,OPTIONS',
    'Access-Control-Allow-Headers': 'Content-Type,Authorization',
  };
}

export function buildJsonResponse<T>(body: T, status = 200, origin?: string) {
  const headers = new Headers({ 'Content-Type': 'application/json' });
  if (origin) {
    Object.entries(corsHeaders(origin)).forEach(([key, value]) => headers.set(key, value));
  }
  return new Response(JSON.stringify(body), { status, headers });
}

function wildcardToRegExp(pattern: string): RegExp {
  const escaped = pattern
    .replace(/[.+?^${}()|[\]\\]/g, '\\$&')
    .replace(/\*/g, '.*');
  return new RegExp(`^${escaped}$`, 'i');
}

export function resolveCorsOrigin(requestOrigin: string | undefined, allowedOriginConfig: string): string {
  const allowed = allowedOriginConfig
    .split(',')
    .map((value) => value.trim())
    .filter(Boolean);

  if (!allowed.length) {
    return '*';
  }

  const incoming = (requestOrigin ?? '').trim();
  if (!incoming) {
    return allowed[0];
  }

  if (allowed.includes('*')) {
    return incoming;
  }

  const matches = allowed.some((rule) => {
    if (rule.includes('*')) {
      return wildcardToRegExp(rule).test(incoming);
    }
    return rule.toLowerCase() === incoming.toLowerCase();
  });

  return matches ? incoming : allowed[0];
}

export function getClientKey(request: Request): string {
  const cfConnectingIp = request.headers.get('CF-Connecting-IP');
  const xForwardedFor = request.headers.get('X-Forwarded-For');
  return cfConnectingIp || xForwardedFor?.split(',')[0]?.trim() || 'anonymous';
}

export async function gzipJson(payload: unknown): Promise<ArrayBuffer> {
  const stream = new Blob([JSON.stringify(payload)]).stream().pipeThrough(new CompressionStream('gzip'));
  return await new Response(stream).arrayBuffer();
}
