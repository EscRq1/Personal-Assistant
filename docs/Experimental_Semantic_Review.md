# Experimental CPU semantic completion review

Optional follow-on to the resource-monitor optimization patch. This feature is **off by default**. Enable for a backend run:

```bash
ASSISTANT_EXPERIMENTAL_SEMANTIC_REVIEW=1 ./start.sh --strata
```

Use the usual engine flag if not using Strata. No engine-specific code, new model, setup package or registry is required. It reuses the existing configured LFM3 explorer server only if the service has already been started/connected during this backend process. It deliberately will not launch that server on its own. The reviewer does not consume a planned execution call, retry, decomposition reserve, or explorer assignment. It tries one free physical slot and never queues behind an active slot lease. The main task must have no active swarm. If the explorer server is unconfigured, down, or its slot unavailable, the review is skipped/unavailable.

On an explicit, deterministically accepted completion of a high-importance DAG node or final delivery stage, the backend may request at most two reviews per turn. It snapshots up to five successful current-attempt tool excerpts referenced by the completion and up to five criteria before the task advances. It never sends whole conversation history or executes tools. The CPU request uses max 384 generation tokens and a nominal 18s request deadline (transport timeout limitations apply); no retries, no forced changes to execution. The response is parsed and bound to real criterion and receipt IDs. Unsupported/unreviewed items are classified as insufficient. The model's actual semantic opinion remains advisory and can be wrong; supported is not independently proven satisfaction.

The result is attached to the normal task-control tool response under semantic_review (supported/contradicted/insufficient/unavailable). The existing authoritative receipts, contract/check validation, final task status, gates and budget counters remain unchanged. The CPU request's duration and native inference telemetry go through the monitor; terminal logs show verdict and elapsed time. No change to the main toolkit schemas or prompt history. Compare overhead and usefulness on real tasks before enabling routinely; a 1.7B model can miss bugs even with valid citations.

Turn it off simply by omitting the environment variable; reverse only this patch to remove the implementation. Constants are at the top of resources/semantic_review.py. The actual LFM3 live quality, latency, and behavior on the installed server are not verified here.

The diagnostic follow-up records enabled-review skips (ineligible completion, active swarm, missing eligible evidence) and unavailable warm CPU service or slot in the terminal. A skipped/unavailable review remains advisory and does not load the CPU service or alter task acceptance.
