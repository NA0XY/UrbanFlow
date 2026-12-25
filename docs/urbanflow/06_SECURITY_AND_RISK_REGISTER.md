# UrbanFlow Security And Risk Register

## 1. Security Boundaries

UrbanFlow has four main trust boundaries:

1. Public frontend to Cloudflare Worker.
2. Cloudflare Worker to private Hugging Face runtime.
3. Hugging Face runtime to private Dataset artifacts.
4. Operator clients to HPC monitor API.

## 2. Implemented Controls

| Control | Location | Status |
| --- | --- | --- |
| Request validation | Worker Zod schemas | Implemented |
| Prediction rate limiting | Worker and D1 events | Implemented |
| Private HF bearer forwarding | Worker to HF runtime | Implemented |
| Runtime authentication | HF FastAPI auth module | Implemented |
| Dynamic CORS allowlist | Worker config | Implemented |
| HPC monitor token auth | Monitor API | Implemented |
| Legacy admin-event auth | Local backend | Implemented |
| Optional Redis cache | Local backend | Implemented |

## 3. Security Risks

| ID | Risk | Severity | Evidence | Corrective action |
| --- | --- | --- | --- | --- |
| SEC-01 | Saved-map routes are public and may expose caller-supplied map records | Medium | Worker saved-map routes | Decide whether maps are public showcase artifacts or user-private data; add ownership checks if private |
| SEC-02 | HPC monitor query tokens may leak through URLs, logs, or browser history | Medium | Monitor SSE support | Prefer bearer headers; shorten token lifetime where feasible |
| SEC-03 | Tracked secret-reference documents may accidentally accumulate real credentials | High | `docs/HF_SPACE_SECRETS_VALUES.md`, `docs/R2_CREDENTIAL_CARDS.md` | Audit, redact, rotate any exposed values, and replace with placeholders |
| SEC-04 | Public health responses may reveal upstream metadata | Low | Worker health route | Return only necessary diagnostics in production |
| SEC-05 | Shared inference secret scope may exceed least privilege | Medium | HF runtime and Worker secret path | Use narrowly scoped tokens and rotate regularly |

This audit does not claim that tracked credential-reference files contain active secrets. It identifies them as mandatory redaction-review targets.

## 4. Data And Model Risks

| ID | Risk | Severity | Evidence | Corrective action |
| --- | --- | --- | --- | --- |
| DATA-01 | Local `2016` yearly tensor mirror is corrupt or truncated | High | Archive spot-check | Rebuild or remirror; validate full manifest |
| DATA-02 | Weak labels may be mistaken for empirical ground truth | High | Hazard engine and report drift | Use precise language and add empirical evaluation |
| DATA-03 | Bengaluru-specific assumptions leak into multi-city claims | High | Config and runtime readiness | Publish city readiness gates |
| DATA-04 | Empirical adapter depends on volatile snippets and hard-coded fallbacks | Medium | Empirical validation module | Add durable event datasets and provenance |
| DATA-05 | Hazard-depth-like output may be overinterpreted | High | Dormant or weak regression supervision | Hide, relabel, or calibrate output before operational use |

## 5. Platform Risks

| ID | Risk | Severity | Evidence | Corrective action |
| --- | --- | --- | --- | --- |
| PLAT-01 | Runtime city support is narrower than UI configuration | High | HF warmup and load behavior | Load city artifacts on demand or restrict UI |
| PLAT-02 | Older docs describe R2 model storage | Medium | Runbook drift | Update docs and deployment scripts |
| PLAT-03 | Transitional frontend contains synthetic visual experiments | Medium | Untracked landing work | Separate demo data from live inference clearly |
| PLAT-04 | Frontend bundles are large | Low | Production build warnings | Add dynamic imports and chunk splitting |
| PLAT-05 | `main` and `newarch` diverge | Medium | Git graph | Reconcile branches and tag release |

## 6. Research Risks

| ID | Risk | Severity | Evidence | Corrective action |
| --- | --- | --- | --- | --- |
| RES-01 | Fold variance may be hidden by reporting only best score | High | Nine-fold metrics | Report full fold table and temporal-shift analysis |
| RES-02 | Full physics claims exceed the implemented heuristic | High | Model loss implementation | Describe physics term accurately |
| RES-03 | Drainage-network claims exceed surface-edge artifacts | Medium | Edge builder | Separate node infrastructure features from actual graph topology |
| RES-04 | Experiment runner does not yet provide complete ablations | Medium | Experiment orchestration | Implement true feature and architecture removals |
| RES-05 | Bibliographic claims from conversation export are unverified | Medium | Gemini export | Validate every reference before formal submission |

## 7. Risk Acceptance Rules

Do not classify UrbanFlow as operationally production-ready until:

1. city-level artifact readiness is explicit;
2. weak-label limitations are documented in the UI and report;
3. cache integrity is verified;
4. live deployment smoke tests pass;
5. saved-map privacy expectations are decided;
6. credential-reference files are audited;
7. and empirical evaluation has a stable dataset and protocol.

