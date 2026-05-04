import { Hono } from 'hono';
import type { Env } from './types';
import { buildJsonResponse, corsHeaders, getClientKey, resolveCorsOrigin } from './utils';
import { predictRequestSchema, saveMapSchema } from './validation';
import { enforceRateLimit } from './rateLimit';
import { proxyPrediction } from './hfClient';
import { getSavedMap, getSavedMapArtifact, listSavedMaps, saveMapArtifact } from './savedMaps';
import { getWorkerConfig } from './config';

const app = new Hono<{ Bindings: Env }>();

app.use('*', async (c, next) => {
  const origin = resolveCorsOrigin(c.req.header('Origin'), c.env.ALLOWED_ORIGIN);
  if (c.req.method === 'OPTIONS') {
    return new Response(null, { status: 204, headers: corsHeaders(origin) });
  }
  await next();
  c.res.headers.set('Access-Control-Allow-Origin', origin);
  c.res.headers.set('Access-Control-Allow-Methods', 'GET,POST,OPTIONS');
  c.res.headers.set('Access-Control-Allow-Headers', 'Content-Type,Authorization');
});

app.get('/health', (c) => {
  const config = getWorkerConfig(c.env);
  return c.json({
    status: 'ok',
    service: 'urbanflow-api',
    inference_upstream: c.env.HF_BASE_URL,
    default_city: config.defaultCity,
    supported_cities: config.supportedCities,
  });
});

app.post('/api/predict', async (c) => {
  const config = getWorkerConfig(c.env);
  const payload = await c.req.json().catch(() => null);
  const parsed = predictRequestSchema.safeParse(payload);
  if (!parsed.success) {
    return buildJsonResponse(
      { error: 'Invalid request payload', details: parsed.error.flatten() },
      400,
      c.env.ALLOWED_ORIGIN
    );
  }

  if (!config.supportedCities.includes(parsed.data.city.toLowerCase())) {
    return buildJsonResponse(
      { error: `Unsupported city '${parsed.data.city}'`, supported_cities: config.supportedCities },
      400,
      c.env.ALLOWED_ORIGIN
    );
  }

  const actorKey = getClientKey(c.req.raw);
  const rateResult = await enforceRateLimit(c.env, actorKey, 'predict', {
    limit: config.rateLimit,
    windowSeconds: config.rateWindowSeconds,
  });
  if (!rateResult.allowed) {
    return buildJsonResponse(
      {
        status: 'rate_limited',
        retry_in: config.rateWindowSeconds * 1000,
      },
      429,
      c.env.ALLOWED_ORIGIN
    );
  }

  const result = await proxyPrediction(c.env, parsed.data, {
    estimatedWarmupSeconds: config.estimatedWarmupSeconds,
    requestTimeoutMs: config.hfTimeoutMs,
  });
  if (result.kind === 'waking') {
    return buildJsonResponse(
      { status: 'waking_up', retry_in: config.retryInMs, estimated_time: result.estimatedTime },
      202,
      c.env.ALLOWED_ORIGIN
    );
  }

  if (result.kind === 'error') {
    return buildJsonResponse(
      { error: 'Inference upstream failed', upstream_status: result.upstreamStatus, detail: result.message },
      502,
      c.env.ALLOWED_ORIGIN
    );
  }

  return buildJsonResponse(result.rows, 200, c.env.ALLOWED_ORIGIN);
});

app.post('/api/maps', async (c) => {
  if (!c.env.ARTIFACTS) {
    return buildJsonResponse(
      { error: 'Saved maps are unavailable: R2 binding ARTIFACTS is not configured.' },
      503,
      c.env.ALLOWED_ORIGIN
    );
  }

  const config = getWorkerConfig(c.env);
  const payload = await c.req.json().catch(() => null);
  const parsed = saveMapSchema.safeParse(payload);
  if (!parsed.success) {
    return buildJsonResponse(
      { error: 'Invalid save map payload', details: parsed.error.flatten() },
      400,
      c.env.ALLOWED_ORIGIN
    );
  }

  const saved = await saveMapArtifact(c.env, {
    userId: parsed.data.user_id,
    city: parsed.data.city,
    year: parsed.data.year,
    targetTimestamp: parsed.data.target_timestamp,
    avgRisk: parsed.data.avg_risk,
    rows: parsed.data.prediction_rows,
  }, { artifactPrefix: config.savedMapsPrefix });

  return buildJsonResponse(
    {
      status: 'saved',
      id: saved.id,
      created_at: saved.created_at,
      artifact_key: saved.artifact_key,
      artifact_url: `/api/maps/${saved.id}/artifact`,
    },
    201,
    c.env.ALLOWED_ORIGIN
  );
});

app.get('/api/maps', async (c) => {
  const rows = await listSavedMaps(c.env);
  return buildJsonResponse(rows, 200, c.env.ALLOWED_ORIGIN);
});

app.get('/api/maps/:id', async (c) => {
  const record = await getSavedMap(c.env, c.req.param('id'));
  if (!record) {
    return buildJsonResponse({ error: 'Saved map not found' }, 404, c.env.ALLOWED_ORIGIN);
  }

  return buildJsonResponse(
    {
      ...record,
      artifact_url: `/api/maps/${record.id}/artifact`,
    },
    200,
    c.env.ALLOWED_ORIGIN
  );
});

app.get('/api/maps/:id/artifact', async (c) => {
  if (!c.env.ARTIFACTS) {
    return buildJsonResponse(
      { error: 'Artifacts are unavailable: R2 binding ARTIFACTS is not configured.' },
      503,
      c.env.ALLOWED_ORIGIN
    );
  }

  const record = await getSavedMap(c.env, c.req.param('id'));
  if (!record) {
    return buildJsonResponse({ error: 'Saved map not found' }, 404, c.env.ALLOWED_ORIGIN);
  }
  const artifact = await getSavedMapArtifact(c.env, record.artifact_key);
  if (!artifact) {
    return buildJsonResponse({ error: 'Artifact missing in R2' }, 404, c.env.ALLOWED_ORIGIN);
  }

  const headers = new Headers();
  headers.set('Content-Type', artifact.httpMetadata?.contentType || 'application/json');
  if (artifact.httpMetadata?.contentEncoding) {
    headers.set('Content-Encoding', artifact.httpMetadata.contentEncoding);
  }
  Object.entries(corsHeaders(c.env.ALLOWED_ORIGIN)).forEach(([key, value]) => headers.set(key, value));
  return new Response(artifact.body, { status: 200, headers });
});

export default app;
