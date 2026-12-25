# UrbanFlow Documentation Set

**Audit baseline:** `newarch` at `b5807b0`  
**Documentation generated:** 2026-06-03  
**System status:** Research prototype with an implemented Bengaluru training workflow and an edge-oriented hosted inference architecture.

This documentation set records the current implementation, its historical evolution, and its known limitations. It intentionally distinguishes implemented behavior from partial work, retained legacy paths, and future plans.

## Reading Guide

| Document | Primary audience | Purpose |
| --- | --- | --- |
| [01_SYSTEM_OVERVIEW.md](01_SYSTEM_OVERVIEW.md) | Evaluators, architects, maintainers | Scope, users, architecture, and subsystem map |
| [02_DATA_AND_MODEL.md](02_DATA_AND_MODEL.md) | ML engineers, researchers | Geospatial pipeline, weak labels, model architecture, training, and evaluation |
| [03_PLATFORM_API_AND_DEPLOYMENT.md](03_PLATFORM_API_AND_DEPLOYMENT.md) | Backend and platform engineers | API contracts, Worker, Hugging Face runtime, D1, R2, and frontend boundary |
| [04_HISTORY_AND_DECISIONS.md](04_HISTORY_AND_DECISIONS.md) | Historians, reviewers, maintainers | Commit-backed timeline, architecture pivots, and abandoned approaches |
| [05_OPERATIONS_RUNBOOK.md](05_OPERATIONS_RUNBOOK.md) | Operators, future developers | Environment rules, reproducible workflows, checks, deployment, and recovery |
| [06_SECURITY_AND_RISK_REGISTER.md](06_SECURITY_AND_RISK_REGISTER.md) | Reviewers, maintainers | Security controls, known risks, technical debt, and corrective actions |
| [07_TRACEABILITY_MATRIX.md](07_TRACEABILITY_MATRIX.md) | Evaluators, auditors | Claim-to-source map and evidence classification |
| [08_ROADMAP.md](08_ROADMAP.md) | Project owners, researchers | Prioritized continuation plan |
| [UrbanFlow_Technical_Handover.docx](UrbanFlow_Technical_Handover.docx) | Submission and handover readers | Generated Word version of the complete handover |

## Evidence Policy

Every major claim is classified as one of:

- **Implemented:** supported by source code or local artifacts.
- **Partially implemented:** meaningful code exists, but the end-to-end workflow is incomplete.
- **Scaffolded:** interface or placeholder exists without a complete production workflow.
- **Legacy:** retained for compatibility or local use, but not the primary architecture.
- **Aspirational:** discussed or planned, but not implemented.
- **Unknown:** the available repository and history do not establish the fact.

The supplied Gemini export is used as a record of design discussion and intent. It is not treated as proof that a feature exists.

## Canonical Scope

The primary audited repository is:

```text
D:\Code\Major Project\Geospatial-Urban-Flood-Analytics
```

The active Git line is `newarch`. The separately developed frontend under `D:\aib\UrbanFlow` should be treated as a successor integration surface and inspected independently before a final frontend handover. This documentation therefore emphasizes API contracts and system behavior instead of transient visual implementation details.

## Immediate Attention Items

1. Rebuild or replace the corrupt local `2016` yearly tensor-cache mirror.
2. Align multi-city declarations with actual artifact and hosted-runtime readiness.
3. Reconcile older R2 model-artifact documentation with the implemented private Hugging Face Dataset path.
4. Describe SCS-CN outputs as weak supervision, not empirical ground truth.
5. Treat hazard-depth-like output as experimental until its supervision and calibration are strengthened.

