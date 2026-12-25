# UrbanFlow Roadmap

## 1. Roadmap Principle

The next phase should prioritize evidence quality and operational truthfulness before feature breadth. UrbanFlow already contains enough moving parts for a strong research platform. The highest-value work is to make every public claim reproducible and calibrated.

## 2. Phase A: Reproducibility Repair

**Priority:** Immediate

1. Rebuild or remirror the `2016` yearly tensor cache.
2. Validate every yearly cache artifact.
3. Restore a functioning repository-local `.venv`.
4. Run the full Python test suite.
5. Persist canonical artifact checksums.
6. Record the exact model snapshot and configuration used for reports.

**Exit criteria:** A clean Bengaluru rebuild or inference smoke path succeeds from validated artifacts.

## 3. Phase B: Documentation And Runtime Reconciliation

**Priority:** Immediate

1. Update older R2 artifact references.
2. Publish explicit city readiness states.
3. Restrict the UI to cities with usable hosted artifacts.
4. Label hazard-depth-like output as experimental or hide it.
5. Replace stock frontend documentation.
6. Reconcile `main` and `newarch`, then create a release tag.

**Exit criteria:** Repository docs, UI labels, runtime behavior, and deploy scripts tell the same story.

## 4. Phase C: Empirical Evaluation

**Priority:** High

1. Build a durable observed-event dataset with provenance.
2. Separate training weak labels from evaluation labels.
3. Evaluate hotspot precision, recall, calibration, and temporal robustness.
4. Measure performance by rainfall regime and season.
5. Report all folds, not only the best fold.
6. Verify bibliography and scientific claims before submission.

**Exit criteria:** A stable empirical evaluation report can be reproduced independently.

## 5. Phase D: Multi-City Readiness

**Priority:** High

For each additional city:

1. Complete city configuration and boundaries.
2. Build static graph artifacts.
3. Extract weather history.
4. Build yearly caches.
5. Train or validate model strategy.
6. Add runtime loading support.
7. Add one hosted smoke test.
8. Publish city-specific limitations.

Suggested order:

1. Mumbai
2. Chennai
3. Hyderabad
4. Delhi

**Exit criteria:** Each advertised city passes the same readiness gate as Bengaluru.

## 6. Phase E: Model Research

**Priority:** Medium

1. Implement true feature-group ablations.
2. Compare GCN and GAT paths.
3. Evaluate hierarchical graph support.
4. Evaluate Open-Meteo versus IMERG consistently.
5. Calibrate uncertainty.
6. Decide whether hazard regression is retained, retrained, or removed.
7. Add controlled hyperparameter search only after evaluation stability improves.

## 7. Phase F: Operational Productization

**Priority:** Future

1. Define municipal data-sharing and alerting requirements.
2. Decide saved-map privacy semantics.
3. Add user or organization ownership if required.
4. Add live sensor adapters.
5. Add alert channels.
6. Add incident logging and SLA monitoring.
7. Conduct security review and load testing.

**Exit criteria:** Operational claims are backed by deployment, monitoring, security, and empirical evidence.

