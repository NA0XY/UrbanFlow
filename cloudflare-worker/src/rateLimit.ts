import type { Env } from './types';

const DELETE_SQL = `
  DELETE FROM rate_limit_events
  WHERE actor_key = ?1 AND route_key = ?2 AND created_at < ?3
`;

const COUNT_SQL = `
  SELECT COUNT(*) AS count
  FROM rate_limit_events
  WHERE actor_key = ?1 AND route_key = ?2 AND created_at >= ?3
`;

const INSERT_SQL = `
  INSERT INTO rate_limit_events (id, actor_key, route_key, created_at)
  VALUES (?1, ?2, ?3, ?4)
`;

export async function enforceRateLimit(
  env: Env,
  actorKey: string,
  routeKey: string
): Promise<{ allowed: boolean; remaining: number; resetAt: number }> {
  const limit = Number(env.PREDICT_RATE_LIMIT || '5');
  const windowSeconds = Number(env.PREDICT_RATE_WINDOW_SECONDS || '60');
  const nowSeconds = Math.floor(Date.now() / 1000);
  const windowStart = nowSeconds - windowSeconds;

  await env.DB.prepare(DELETE_SQL).bind(actorKey, routeKey, windowStart).run();
  const countResult = await env.DB.prepare(COUNT_SQL).bind(actorKey, routeKey, windowStart).first<{ count: number }>();
  const currentCount = Number(countResult?.count || 0);

  if (currentCount >= limit) {
    return {
      allowed: false,
      remaining: 0,
      resetAt: nowSeconds + windowSeconds,
    };
  }

  const eventId = crypto.randomUUID();
  await env.DB.prepare(INSERT_SQL).bind(eventId, actorKey, routeKey, nowSeconds).run();
  return {
    allowed: true,
    remaining: Math.max(limit - currentCount - 1, 0),
    resetAt: nowSeconds + windowSeconds,
  };
}
