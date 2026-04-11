CREATE TABLE IF NOT EXISTS saved_maps (
  id TEXT PRIMARY KEY,
  user_id TEXT,
  city TEXT NOT NULL,
  year INTEGER NOT NULL,
  target_timestamp TEXT NOT NULL,
  avg_risk REAL NOT NULL,
  artifact_key TEXT NOT NULL,
  artifact_format TEXT NOT NULL DEFAULT 'json.gz',
  artifact_size_bytes INTEGER,
  created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_saved_maps_city_created_at
  ON saved_maps(city, created_at DESC);

CREATE TABLE IF NOT EXISTS rate_limit_events (
  id TEXT PRIMARY KEY,
  actor_key TEXT NOT NULL,
  route_key TEXT NOT NULL,
  created_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_rate_limit_actor_route
  ON rate_limit_events(actor_key, route_key, created_at);
