import type { Env, PredictionRow, SaveMapRecord } from './types';
import { gzipJson } from './utils';

const INSERT_SQL = `
  INSERT INTO saved_maps (
    id, user_id, city, year, target_timestamp, avg_risk,
    artifact_key, artifact_format, artifact_size_bytes, created_at
  ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
`;

const LIST_SQL = `
  SELECT id, user_id, city, year, target_timestamp, avg_risk,
         artifact_key, artifact_format, artifact_size_bytes, created_at
  FROM saved_maps
  ORDER BY created_at DESC
`;

const GET_SQL = `
  SELECT id, user_id, city, year, target_timestamp, avg_risk,
         artifact_key, artifact_format, artifact_size_bytes, created_at
  FROM saved_maps
  WHERE id = ?1
`;

export async function saveMapArtifact(
  env: Env,
  input: {
    userId?: string | null;
    city: string;
    year: number;
    targetTimestamp: string;
    avgRisk: number;
    rows: PredictionRow[];
  },
  options: { artifactPrefix: string }
) {
  if (!env.ARTIFACTS) {
    throw new Error('R2 binding ARTIFACTS is not configured.');
  }

  const id = crypto.randomUUID();
  const createdAt = new Date().toISOString();
  const artifactKey = `${options.artifactPrefix}/${input.city}/${input.year}/${id}.json.gz`;
  const compressed = await gzipJson(input.rows);

  await env.ARTIFACTS.put(artifactKey, compressed, {
    httpMetadata: {
      contentType: 'application/json',
      contentEncoding: 'gzip',
    },
    customMetadata: {
      city: input.city,
      year: String(input.year),
      target_timestamp: input.targetTimestamp,
      created_at: createdAt,
    },
  });

  await env.DB.prepare(INSERT_SQL)
    .bind(
      id,
      input.userId ?? null,
      input.city,
      input.year,
      input.targetTimestamp,
      input.avgRisk,
      artifactKey,
      'json.gz',
      compressed.byteLength,
      createdAt
    )
    .run();

  return {
    id,
    artifact_key: artifactKey,
    created_at: createdAt,
  };
}

export async function listSavedMaps(env: Env): Promise<SaveMapRecord[]> {
  const result = await env.DB.prepare(LIST_SQL).all<SaveMapRecord>();
  return result.results || [];
}

export async function getSavedMap(env: Env, id: string): Promise<SaveMapRecord | null> {
  const result = await env.DB.prepare(GET_SQL).bind(id).first<SaveMapRecord>();
  return result ?? null;
}

export async function getSavedMapArtifact(env: Env, artifactKey: string): Promise<R2ObjectBody | null> {
  if (!env.ARTIFACTS) {
    return null;
  }
  return await env.ARTIFACTS.get(artifactKey);
}
