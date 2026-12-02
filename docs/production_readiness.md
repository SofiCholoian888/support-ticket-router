# Production readiness assessment

**Status: not ready for production use.** This repository is an educational project and demonstrates an intent-classification workflow. Current results support further supervised evaluation, not unattended customer support decisions.

## Evidence limits

- The Bitext dataset is synthetic/template-generated and does not establish performance on real customer messages.
- There is no independent, locked external benchmark. The author-created fixtures are development checks and were added after model selection.
- The phase-4 candidate is provisional. Validation results are for development decisions and must not be presented as independent evidence. Keep the blind test unopened until the model, preprocessing, thresholds, and evaluation plan are frozen.
- The earlier cache-hot MiniLM timings and incomplete artifact sizes were invalid for selection; CI run #27 replaced them with uncached single-text timing and a size that includes pinned encoder assets. Those hosted-runner measurements remain unsuitable as production SLOs.

## Safe use today

Use local demonstrations or supervised experiments only. Require a human to review every prediction. Do not automatically accept, reject, prioritize, or route customer tickets from these scores. Multi-intent and risk indicators are heuristic signals and need human review. The category should be derived from the selected intent according to the source taxonomy.

## Before deployment

1. Collect consented, de-identified messages representative of the intended customers and languages. Obtain independent annotations from at least two reviewers and adjudicate disagreements.
2. Freeze preprocessing, taxonomy, candidate model, confidence policy, and analysis plan; then evaluate once on a separately held-out, locked test set.
3. Measure per-intent and per-category precision/recall with uncertainty, calibration, abstention coverage, and the cost of false classifications against a human-review baseline.
4. Define explicit confidence thresholds and escalation rules with domain owners. Keep human approval for high-impact or uncertain cases.
5. Harden the service before exposing it: add authentication and authorization, rate limits, network controls, secret management, retention limits, and operational monitoring. The current API is unauthenticated and should not be exposed publicly.
6. Measure cold-start and sustained throughput, p50/p95/p99 latency, memory use, and the complete deployable artifact size on the target environment.
7. Establish model and data provenance, rollback procedures, feedback review, incident handling, and periodic drift checks.

Until these requirements are met and independently reviewed, treat this as a learning project rather than a production-ready ticket router.
