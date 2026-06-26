export type PredictionRow = {
  h3: string;
  p: number;
  d: number;
  u: number;
};

export type Env = {
  DB: D1Database;
  ARTIFACTS?: R2Bucket;
  ALLOWED_ORIGIN: string;
  DEFAULT_CITY: string;
  HF_BASE_URL: string;
  HF_SECRET_TOKEN: string;
  HF_TIMEOUT_MS?: string;
  PREDICT_RATE_LIMIT: string;
  PREDICT_RETRY_IN_MS: string;
  PREDICT_RATE_WINDOW_SECONDS: string;
  SAVE_ARTIFACT_PREFIX: string;
  MAP_ARTIFACT_TTL_SECONDS: string;
};

export type SaveMapRecord = {
  id: string;
  user_id: string | null;
  city: string;
  year: number;
  target_timestamp: string;
  avg_risk: number;
  artifact_key: string;
  artifact_format: string;
  artifact_size_bytes: number | null;
  created_at: string;
};
