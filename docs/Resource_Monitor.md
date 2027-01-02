# Resource monitor and execution overhead

## Lifecycle and model identity

One daemon thread starts at FastAPI lifespan startup, before pending Observer finalization. It terminates and drains its queues on graceful shutdown, after the model/explorer services close. The monitor itself is deterministic Python code; the separate semantic reviewer uses the existing CPU explorer model. The monitor polls only running engines: llama.cpp /models, Basalt /v1/models and Strata /health. It does not call start or load and does not acquire the GPU resource lease. A successful resource-manager load also sends a model-loaded event. Missing or inaccessible state is not a new loaded model; elapsed polling time is reported as stale. CPU helpers have independent identities.

Profiles live in `$XDG_STATE_HOME/personal-assistant/resource_profiles` (fallback `~/.local/state/personal-assistant/resource_profiles`). Filenames contain the engine-reported model name (sanitized) and a short collision-resistant suffix; the original name is in JSON. Engine, configuration file digest, configured GPU selection, runtime directory and local hardware fingerprint separate profiles within that model. Manual changes to weight files without a config change may require resetting the profile; the monitor does not hash gigabytes of model weights. CPU helper configuration is separated too. Failed, cancelled, partial and successful operations use separate series.

## Producer/consumer protocol

`resource_monitor.report(metric, value, identity=..., outcome=..., group=...)` enqueues numeric observations. `measure` and `timed` cover synchronous operation durations. Inference spans capture identity before the request and associate start/end events, peak simultaneous requests, prompt size bucket and native usage/timing metadata when present. Producers don't perform statistical learning or write profiles. The 4096-sample bounded queue drops new timing samples under exceptional overload; a drop counter is visible. Start/end/load events use a separate reliable, low-volume queue. Python threads cannot execute while an extension holds the GIL; already queued samples survive that interval and are processed when scheduling resumes. A process kill can lose unflushed samples. All timestamps for durations use monotonic clocks.

Automatic hardware sampling uses /proc/stat and /proc/meminfo, plus NVIDIA's nvidia-smi if present (bounded timeout; absence is supported). Active interval 2s, idle 8s; model identity polling 8s. Hardware series capture system-wide utilization, available RAM and per-GPU memory, utilization, power and temperature conditioned on observed active GPU/CPU request counts. These are workstation samples, not exact per-process allocations. Manual event hooks include model load, assistant/Observer inference, fork/standard worker inference, worker assignment/snapshot/integration, live swarm control actions, sandbox lock/command times, ordinary tool execution, prompt-time recall, CPU reranker load/ranking, CPU explorer startup and requests, web packing, CPU semantic acceptance and task elapsed time. Missing metrics remain absent. The monitor does not fabricate token usage or engine cache hit ratios; TTFT includes request/queue/prefill overhead; native prefill and decode rates are reported separately. Streaming delivery rate is a fallback only when usage and real delta timing are available.

## Learning algorithms

For the first five observations in each series, use a rolling median and MAD-based variance. Thereafter, for observed x, estimate m, variance v, alpha = 0.20:

- Raw innovation d = x - m.
- Clip d to ±max(3 sqrt(v), 0.25 m, epsilon), unless three consecutive outliers have the same direction. On sustained change, use the original innovation and alpha = 0.50.
- Update m = m + alpha d; v = (1 - alpha)(v + alpha d²).
- Preserve the unmodified last 32 measurements, lifetime count/min/max, rolling median and nearest-rank p90. Persist outlier streak and bound across events/restarts. Confidence is low before five samples, during candidate regime changes or for CV above 0.25; high after at least 32 stable low-CV samples, otherwise medium. This is a heuristic reliability label, not a calibrated probability.

Example: after observing five 45s completions, a 50s completion changes the estimate to 46s. An isolated large spike contributes to the raw tail but does not dominate the forecast; sustained changed timings adapt more quickly. Model/configuration, operation, outcome, role, peak concurrent sessions and prompt-length bucket are separated where appropriate. Actual peak concurrency is not necessarily constant concurrency. Comparisons use the same role, rate type and context bucket with at least five samples at both concurrency levels, so a slow fork is not simply compared to a short standard request. A ratio below 0.8 flags observed per-session slowdown, not a prohibition on delegation: independent CPU/network work and concurrent GPU work can still overlap.

JSON files are replaced atomically every 30s when dirty and on shutdown. Limits and coefficients are at the top of `assistant/src/resources/resource_monitor.py`. The monitor runs on CPU alongside existing helpers. It is not a scheduler, does not manipulate KV cache or context, and cannot modify engine allocation.

## Model tool

`resource_status(scope="all")` returns a snapshot, current identity if known, age marker, resource figures, confidence/counts, selected estimated durations and throughput comparisons. Scopes: all, hardware, inference, swarm, background, tools. Use before expensive delegation or investigating abnormal latency, not for continuous polling. The recommendation is advisory, explicitly not a gate. It consumes a normal admitted call in planned execution but contributes no weighted pre-task routing points.

## Other optimization changes

- **Parallel independent reads:** main request enables parallel tool declarations (configurable `ALLOW_PARALLEL_TOOL_REQUESTS`). Only contiguous web/memory reads run concurrently in the ordinary executor, up to four threads; each gets the original execution ContextVar and existing access checks. Results retain original order and call IDs. Mutations, dependency-sensitive operations, desktop, task and swarm controls retain their existing separate policies/barriers. CPU reranking still uses its resident manager lock. Worker/explorer templates remain unchanged. Engines that emit one call at a time receive no batch speedup; disable the main declaration flag for an incompatible engine.
- **Online web evidence:** no Observer call or GPU-model swap. Small results remain intact; above 8000 estimated evidence tokens use source-preserving passage extraction, lexical shortlist and Ettin CPU ranking, at most 32 candidates per batch, 4096 estimated token target. Lexical selection on ranker failure. This is extractive evidence selection, not generative summarization. URLs and tool/query association remain. The model should consider missing passages and source quality.
- **Adaptive thinking:** after a short successful inspection, cap routine/explore reasoning to 512 tokens. For nonstalled exploration, implementation, diagnosis, planning, verification or recovery decisions with 1–3 remaining admitted calls, multiply the phase budget by 1.2 once. Use the actual DAG node/stage pool allowance, including retries; exclude completion windows, pending recovery decisions, repeated actions and final delivery. Existing 8192 reasoning maximum, context reserve and pinned engine-supported effort stay intact. The old positional thinking cap is retired; callers use the backend-owned adaptive budget and fixed effort policy.
- **Prior-task observations:** `inspect_previous_task_cache(query="", sections=..., max_tokens=2000)` retrieves structured repository discoveries, command/test observations, checkpoint summaries and candidate integration records scoped to the same chat and sandbox identity. Standard/fork workers can read the parent's current and previous task evidence from their own workspace. Four task manifests per chat, 80 entries each, 1.5MB cap per chat, estimated output cap 256–6000. Hash bounded known files with no-follow opens; mark changed/unverified files. Observations are historical (inspection and hash occur after actual execution), not proof of source correctness. Whole-tree/branch snapshots aren't a substitute for fresh inspection; no full repo scan/hash per tool call. Known changed files are not an exhaustive diff. Stage summaries are reported checkpoints, not independent verification. The cache is stored under XDG state in task_knowledge, rebound on chat save and deleted with the chat. No automatic stage skipping or prompt-history rewrite. All operational limits are at module tops.

## Testing and scope

Regression tests exercise queue/persistence, outlier learning and regime adaptation, isolation, concurrency comparisons, stale file hashes, cache scope, CPU evidence fallback, ordered read concurrency and near-exhaustion budget calculations. Selected live Nano/Qwen tasks have exercised the monitor, planned harness and task cache; the observations are workload-specific, not a controlled speed comparison. Critical-path scheduling and formal benchmarking remain deferred.


## Live-test corrections

The stream arrival interval is not a decode clock: coalesced SSE deltas can arrive almost simultaneously. Native decode rates remain based exclusively on engine metrics. The conservative delivery rate uses the whole request duration (including TTFT), and is omitted for insufficient or burst-dominated streaming. End-to-end tokens/s is reported separately when token usage is available, including for non-streaming responses with no decode measurement. Neither is a native decode metric. Unknown-context comparisons are excluded.

Existing profiles are migrated lazily once: previous delivery-rate and mixed web-packing timing series are discarded, while other estimates are rebuilt from their retained raw observation windows (up to 32 samples). Thus their counts describe the rebuilt window after migration, not all historical samples. New measurements retain the estimator state, including consecutive same-direction outlier counters. No manual deletion of profile files is necessary.

Real evidence packing uses web.pack_s; small web reads with no packing use web.pack_skipped_s; unrelated calls emit neither. Parallel read batches report wall time, cumulative call time, overlap time, overlap fraction, and peak active executor calls, using monotonic intervals. These measure executor overlap (including network waits and shared CPU locks), not simultaneous computation. The terminal also emits a PARALLEL READS line.

The task cache now captures a terminal completed/partial-task manifest under the existing sandbox lock after final combined acceptance and swarm cleanup. It is bounded to 128 files, 2048 enumerated entries, 12 directory levels, and 8 MB total hashed bytes (2 MB per file). Symlinks, unsafe/oversized files and unreadable bytes are not followed or guessed. Stored metadata includes relative paths, SHA-256, size, mtime and historical acceptance results. Query reports separately label comparisons to the individual observation and to the final task snapshot. A missing or unreadable path is unverified, and unscanned paths/new files are not inferred. Old tasks do not acquire retroactive completion baselines. The manifest is not a full Git diff or semantic validation and may be truncated by limits.

### Live-test follow-up: coverage and generation health

The bounded report distributes slots among metric families (model, inference,
parallel tools, swarm, web, memory, ordinary tools, CPU background, etc.).
It favors distinct metrics before extra context buckets and includes coverage
counts plus unavailable/omitted priority metric names. Use the narrower
`inference`, `tools`, `swarm` or `background` scope when necessary.
`model.acquire_s` records turn-preparation acquisition, including waiting for
residency; only `model.load_s` measures explicit loads. Neither is native
prefill. Native decode and prefill rates require engine timings; delivery and
end-to-end rates are full-request rates. Engine-reported cached-token zero
does not establish that the engine failed to reuse cached state.

The main assistant now checks separate text and reasoning streams using a
bounded character window. Long repeated sequences and sustained mixed-script
noise with rapid script transitions and high punctuation/digit density can
stop a physical response. This is a heuristic (not a semantic judge), and
ordinary multilingual output is not sufficient to trigger it. The response is
closed using the existing streaming cleanup; incomplete tool calls are never
executed, an active task is paused with its checkpoint, and the user can
resume. Already streamed text is not retracted. Worker, explorer and Observer
streams are unchanged. No engine-side cache state is modified by this feature.
The `resource_status` result interpretation budget is capped at 1536 for
non-planned main turns without active recovery flags (existing menu ceiling
still applies). Normal planned implementation and recovery budgets are unchanged.

## Semantic acceptance measurements

The final planned-task acceptance pipeline reuses the CPU explorer model
on demand (including when no explorer ran in the current task). The monitor
records `cpu.explorer.ensure_s` for service acquisition/startup; successful
admissions produce `cpu.semantic_review_s` including acquisition and review.
The native prompt/decode timings reported by the CPU inference service are
also captured when exposed; do not subtract estimates from the wall time
and call the difference a native timing. The main GPU model remains resident.

A warm-service live EWMA task on Qwen4 35B-A3B finished a previous advisory
review in 5.282 seconds, including a CPU request with 454 prompt tokens and
144 output tokens at 32.54 token/s native decode. This establishes that the
service could be reused after swarm closure, not a cold-start benchmark or
a measure of semantic accuracy. The integrated reviewer now runs once at
task closure with a 512-token response allowance. A cold service may add
startup time. See [Semantic Review](Semantic_Review.md) for the combined
status policy. Semantic review is not an automatic resource scheduler.

## Focused regression commands

```bash
.venv/bin/python -m unittest discover -s tests -p test_harness_optimization.py -v
.venv/bin/python -m unittest discover -s tests -p test_optimization_live_fixes.py -v
.venv/bin/python -m unittest discover -s tests -p test_harness_live_round2.py -v
.venv/bin/python -m unittest discover -s tests -p test_semantic_review.py -v
```

Historical tests from removed runtime paths can fail on the unmodified
baseline. Reproduce failures on the same baseline before attributing them
to new changes. These offline tests do not certify actual model quality,
native slot allocation or cold startup performance.
