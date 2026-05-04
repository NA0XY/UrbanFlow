import assert from 'node:assert/strict';
import { afterEach, describe, it } from 'node:test';

import app from '../.tmp-test-build/worker.mjs';

const originalFetch = globalThis.fetch;

afterEach(() => {
  globalThis.fetch = originalFetch;
});

class MockStatement {
  constructor(db, sql) {
    this.db = db;
    this.sql = sql.replace(/\s+/g, ' ').trim().toUpperCase();
    this.args = [];
  }

  bind(...args) {
    this.args = args;
    return this;
  }

  async run() {
    if (this.sql.startsWith('DELETE FROM RATE_LIMIT_EVENTS')) {
      const [actorKey, routeKey, windowStart] = this.args;
      this.db.rateLimitEvents = this.db.rateLimitEvents.filter(
        (event) => !(event.actor_key === actorKey && event.route_key === routeKey && event.created_at < windowStart)
      );
      return { success: true };
    }

    if (this.sql.startsWith('INSERT INTO RATE_LIMIT_EVENTS')) {
      const [id, actorKey, routeKey, createdAt] = this.args;
      this.db.rateLimitEvents.push({
        id,
        actor_key: actorKey,
        route_key: routeKey,
        created_at: createdAt,
      });
      return { success: true };
    }

    if (this.sql.startsWith('INSERT INTO SAVED_MAPS')) {
      const [
        id,
        userId,
        city,
        year,
        targetTimestamp,
        avgRisk,
        artifactKey,
        artifactFormat,
        artifactSizeBytes,
        createdAt,
      ] = this.args;
      this.db.savedMaps.push({
        id,
        user_id: userId,
        city,
        year,
        target_timestamp: targetTimestamp,
        avg_risk: avgRisk,
        artifact_key: artifactKey,
        artifact_format: artifactFormat,
        artifact_size_bytes: artifactSizeBytes,
        created_at: createdAt,
      });
      return { success: true };
    }

    throw new Error(`Unhandled SQL run: ${this.sql}`);
  }

  async first() {
    if (this.sql.startsWith('SELECT COUNT(*) AS COUNT FROM RATE_LIMIT_EVENTS')) {
      const [actorKey, routeKey, windowStart] = this.args;
      const count = this.db.rateLimitEvents.filter(
        (event) => event.actor_key === actorKey && event.route_key === routeKey && event.created_at >= windowStart
      ).length;
      return { count };
    }

    if (this.sql.includes('FROM SAVED_MAPS') && this.sql.includes('WHERE ID = ?1')) {
      const [id] = this.args;
      return this.db.savedMaps.find((record) => record.id === id) ?? null;
    }

    throw new Error(`Unhandled SQL first: ${this.sql}`);
  }

  async all() {
    if (this.sql.includes('FROM SAVED_MAPS') && this.sql.includes('ORDER BY CREATED_AT DESC')) {
      return {
        results: [...this.db.savedMaps].sort((left, right) => right.created_at.localeCompare(left.created_at)),
      };
    }

    throw new Error(`Unhandled SQL all: ${this.sql}`);
  }
}

class MockD1Database {
  constructor() {
    this.rateLimitEvents = [];
    this.savedMaps = [];
  }

  prepare(sql) {
    return new MockStatement(this, sql);
  }
}

class MockR2Bucket {
  constructor() {
    this.objects = new Map();
  }

  async put(key, body, options = {}) {
    this.objects.set(key, { body, httpMetadata: options.httpMetadata, customMetadata: options.customMetadata });
    return null;
  }

  async get(key) {
    return this.objects.get(key) ?? null;
  }
}

function createTestEnv(overrides = {}) {
  const db = new MockD1Database();
  const artifacts = new MockR2Bucket();
  return {
    db,
    artifacts,
    env: {
      DB: db,
      ARTIFACTS: artifacts,
      ALLOWED_ORIGIN: 'http://localhost:5173',
      DEFAULT_CITY: 'bengaluru',
      HF_BASE_URL: 'https://hf.example',
      HF_SECRET_TOKEN: 'test-secret',
      PREDICT_RATE_LIMIT: '5',
      PREDICT_RETRY_IN_MS: '5000',
      PREDICT_RATE_WINDOW_SECONDS: '60',
      SAVE_ARTIFACT_PREFIX: 'saved-maps',
      MAP_ARTIFACT_TTL_SECONDS: '86400',
      ...overrides,
    },
  };
}

function predictRequest(body, headers = {}) {
  return {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'CF-Connecting-IP': '203.0.113.8',
      ...headers,
    },
    body: JSON.stringify(body),
  };
}

function validPredictPayload() {
  return {
    city: 'bengaluru',
    year: 2024,
    target_timestamp: '2024-08-15T14:00:00Z',
  };
}

describe('UrbanFlow Worker edge API', () => {
  it('rejects invalid prediction payloads before proxying', async () => {
    const { env } = createTestEnv();

    const response = await app.request('/api/predict', predictRequest({ city: 'bengaluru' }), env);
    const body = await response.json();

    assert.equal(response.status, 400);
    assert.equal(body.error, 'Invalid request payload');
  });

  it('rejects unsupported cities from shared config', async () => {
    const { env } = createTestEnv();

    const response = await app.request(
      '/api/predict',
      predictRequest({ ...validPredictPayload(), city: 'unknown-city' }),
      env
    );
    const body = await response.json();

    assert.equal(response.status, 400);
    assert.match(body.error, /Unsupported city/);
    assert.deepEqual(body.supported_cities, ['bengaluru', 'mumbai', 'chennai', 'delhi', 'hyderabad']);
  });

  for (const upstreamStatus of [429, 503, 504]) {
    it(`translates upstream ${upstreamStatus} into 202 waking_up`, async () => {
      const { env } = createTestEnv();
      globalThis.fetch = async () =>
        new Response(JSON.stringify({ error: 'Model loading', estimated_time: 42 }), {
          status: upstreamStatus,
          headers: { 'Content-Type': 'application/json' },
        });

      const response = await app.request('/api/predict', predictRequest(validPredictPayload()), env);
      const body = await response.json();

      assert.equal(response.status, 202);
      assert.deepEqual(body, { status: 'waking_up', retry_in: 5000, estimated_time: 42 });
    });
  }

  it('proxies successful predictions with the private Hugging Face token', async () => {
    const { env } = createTestEnv();
    const rows = [{ h3: '8961892abcfffff', p: 0.85, d: 0.2, u: 0.05 }];

    globalThis.fetch = async (url, init) => {
      assert.equal(url, 'https://hf.example/predict');
      assert.equal(init.headers.Authorization, 'Bearer test-secret');
      assert.equal(init.headers['Content-Type'], 'application/json');
      assert.deepEqual(JSON.parse(init.body), validPredictPayload());
      return new Response(JSON.stringify(rows), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      });
    };

    const response = await app.request('/api/predict', predictRequest(validPredictPayload()), env);

    assert.equal(response.status, 200);
    assert.deepEqual(await response.json(), rows);
  });

  it('enforces the configured prediction rate limit per client', async () => {
    const { env } = createTestEnv({ PREDICT_RATE_LIMIT: '2' });
    globalThis.fetch = async () =>
      new Response(JSON.stringify([{ h3: '8961892abcfffff', p: 0.4, d: 0.1, u: 0.02 }]), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      });

    assert.equal((await app.request('/api/predict', predictRequest(validPredictPayload()), env)).status, 200);
    assert.equal((await app.request('/api/predict', predictRequest(validPredictPayload()), env)).status, 200);

    const response = await app.request('/api/predict', predictRequest(validPredictPayload()), env);
    const body = await response.json();

    assert.equal(response.status, 429);
    assert.deepEqual(body, { status: 'rate_limited', retry_in: 60000 });
  });

  it('stores saved-map payloads in R2 and metadata in D1', async () => {
    const { env, db, artifacts } = createTestEnv();
    const rows = [{ h3: '8961892abcfffff', p: 0.85, d: 0.2, u: 0.05 }];
    const savePayload = {
      city: 'bengaluru',
      year: 2024,
      target_timestamp: '2024-08-15T14:00:00Z',
      avg_risk: 0.85,
      prediction_rows: rows,
    };

    const saveResponse = await app.request('/api/maps', predictRequest(savePayload), env);
    const saveBody = await saveResponse.json();

    assert.equal(saveResponse.status, 201);
    assert.equal(db.savedMaps.length, 1);
    assert.equal(artifacts.objects.size, 1);
    assert.equal(db.savedMaps[0].artifact_key, saveBody.artifact_key);
    assert.equal(db.savedMaps[0].artifact_format, 'json.gz');
    assert.match(saveBody.artifact_key, /^saved-maps\/bengaluru\/2024\/.+\.json\.gz$/);

    const listResponse = await app.request('/api/maps', { method: 'GET' }, env);
    assert.equal(listResponse.status, 200);
    assert.equal((await listResponse.json()).length, 1);

    const detailResponse = await app.request(`/api/maps/${saveBody.id}`, { method: 'GET' }, env);
    const detailBody = await detailResponse.json();
    assert.equal(detailResponse.status, 200);
    assert.equal(detailBody.artifact_url, `/api/maps/${saveBody.id}/artifact`);

    const artifactResponse = await app.request(`/api/maps/${saveBody.id}/artifact`, { method: 'GET' }, env);
    assert.equal(artifactResponse.status, 200);
    assert.equal(artifactResponse.headers.get('Content-Type'), 'application/json');
    assert.equal(artifactResponse.headers.get('Content-Encoding'), 'gzip');
  });
});
