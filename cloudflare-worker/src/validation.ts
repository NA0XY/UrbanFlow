import { z } from 'zod';

export const predictRequestSchema = z.object({
  city: z.string().trim().min(1),
  year: z.number().int().min(2000).max(2100),
  target_timestamp: z.string().datetime({ offset: true }),
});

export const saveMapSchema = z.object({
  user_id: z.string().trim().min(1).optional().nullable(),
  city: z.string().trim().min(1),
  year: z.number().int().min(2000).max(2100),
  target_timestamp: z.string().datetime({ offset: true }),
  avg_risk: z.number().min(0).max(1),
  prediction_rows: z.array(
    z.object({
      h3: z.string().min(1),
      p: z.number(),
      d: z.number(),
      u: z.number(),
    })
  ).min(1),
});
