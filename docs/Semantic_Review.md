# Task-level semantic acceptance

Semantic review is part of normal main-assistant sequential and DAG task
completion. No startup environment flag is required. Direct/simple turns,
ordinary workers and explorer reports are unchanged.

The backend reaches the resumable `checking` state after the last stage,
closes any remaining swarm, and runs configured deterministic file/command
acceptance checks. A failed check or already partial stage makes the task
partial without starting a further model review. Otherwise one bounded
semantic review runs before the terminal status/checkpoint and final
workspace manifest are recorded. No review consumes stage, retry,
decomposition or ordinary tool budgets; the main toolkit remains static.

## CPU service lifecycle

Uses the shared LFM3 explorer service and existing `agents.json` explorer
configuration (including the setup.sh path/environment overrides). If not
resident, the existing service starts or connects on demand using its normal
startup timeout. The model remains resident until app shutdown. It does not
load a GPU model, create a worker or start a swarm. If explorers are disabled,
configuration is invalid, startup fails, or no idle slot is available, review
is unavailable and never steals a session. Cancellation leaves the task
checking/resumable rather than recording a verdict from an interrupted call.

## Evidence and limits

The review sees up to five success criteria and five bounded evidence
excerpts. Actual passed backend checks are prioritized; other excerpts come
from successful, cited completion receipts in completed stages/nodes of
the current task, with implementation/testing prioritized and stage coverage
where possible. Missing evidence is not invented. Valid citation IDs and
nonempty reasons are required for positive/negative conclusions.
A JSON response is validated against the actual criterion and evidence IDs.
The response allowance is 512 tokens with a 25-second inference request
deadline (separate from configured CPU startup timeout). Incompleteness,
invalid output or unavailable service does not count as semantic contradiction.
Excerpts may be truncated; small-model assessments are not proofs.

## Combined acceptance policy

| Deterministic result | Semantic result | Final status with all stages done |
|---|---|---|
| Failed | Skipped | Partial |
| Passed | Contradicted | Completed, semantic_review_conflict |
| Passed | Supported, insufficient, unavailable | Completed |
| No explicit checks | Contradicted | Partial, semantic_review_unresolved |
| No explicit checks | Supported, insufficient, unavailable | Completed |

Any prior partial stage remains partial regardless of the reviewer. The
semantic result is persisted in task completion alongside deterministic
verification results, and a `semantic_review_<status>` flag is emitted.
Supported cannot override failed deterministic checks or promote partial
work. A contradiction without deterministic confirmation can conservatively
downgrade a task; when deterministic checks pass it is a conflict flag, not
an authoritative veto. No extra recovery/retry is automatically initiated.

The existing CPU inference monitor receives reviewer request measurements.
`cpu.semantic_review_s` includes successful service acquisition and request
time; `cpu.explorer.ensure_s` measures service acquisition/startup separately.
Terminal and task-control logs expose the outcome. Tool schemas, worker
limits and engine KV-cache ownership are unchanged.

Offline tests cover both plan paths, cold-start and warm-slot admission,
citation validation, failure handling, static schema, and the status matrix.
Live CPU model loading and inference should be retested after installation.

## Workstation validation

1. Configure the shared CPU service with the same `--explorer-server` and
   `--explorer-model` options used by explorers. No experimental environment
   variable is necessary. Start with the normal app launcher.
2. On a fresh app session, complete a small two- or four-stage planned task
   with at least one successful tool receipt, without delegating an explorer.
   Expect CPU startup/ensure and a subsequent semantic-review verdict.
3. Repeat a comparable task while the service is warm. Confirm that it
   does not reload weights, alter GPU allocation, or rerun per-node reviews.
4. Check a deliberately failing deterministic acceptance case: it must
   remain partial without a CPU review. Compare semantic conflict/insufficient
   cases through offline tests and carefully controlled live examples.
5. Interrupt a review or startup and resume the saved checking task. Ensure
   an interrupted request is not recorded as completed.

```bash
.venv/bin/python -m unittest discover -s tests -p test_semantic_review.py -v
```

The earlier warm advisory path was live-observed at 5.282 seconds with a
supported verdict after an explorer swarm closed. This is not live validation
of the integrated cold-start/status policy, which still needs testing and
does not guarantee correct semantic judgments.
