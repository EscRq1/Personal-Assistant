# Tool architecture and execution policies

[README](../README.md) · [Runtime](Application_Runtime.md) · [Harness](Adaptive_Harness.md) · [Swarm](Live_Swarm.md)

The current architecture is **distributed by execution domain**. The main model sees a combined, request-stable catalog, but there is no separate universal tool gateway, monolithic executor, or dispatcher IPC round trip. Static schemas and argument checks stay with the module that owns the action.

| Domain | Entry / schemas | Execution and policy owner |
| --- | --- | --- |
| General assistant tools | `tools/tool_registry.py` | `tools/execute.py`, Controller methods and concrete implementations |
| Planned-task controls | `adaptive_routing/agent_control.py` TASK_TOOLS | AgentControl, task_plan, dag_plan |
| Live swarm controls | `swarm/live_swarm.py`, `agent_orchestrator.py` | LiveSwarm command queue, WorkerPool, session/workspace managers |
| Worker tools | `agent_runtime.py`, `agent_protocol.py`, `worker_chat.py` | WorkerRuntime, sandbox tools, worker checks and peer messages |
| Sandbox and packages | `sandbox/tools.py`, `package_requests.py` | SandboxManager, Docker execution, package and upload validation |
| Desktop | `tools/desktop_tools.py`, `desktop/models.py` | DesktopManager + private worker IPC, frame/target checks and workflows |
| Observer extraction | `memory/observer_graph.py` | Backend validates sourced facts, bounds extraction and commits graph updates |
| Observer redundancy review | `memory/graph_maintenance.py` | Backend offers pending pairs and validates/commits review decisions |

## Main execution path

`ToolController` in assistant.py merges streamed tool-call deltas, finalizes structured names/argument dictionaries and assembles the available catalog from the domains. Structured calls are model-emitted function name + JSON args, not ordinary text containing a command. `tools/execute.py` handles general tool calls. Task and swarm controls enter their dedicated state machines instead.

An active task requires matching `stage_id` and a concise `summary` for ordinary actions. Runtime admission checks the current stage, permissions, remaining budget and completion/recovery restrictions. Rejected calls do not execute or consume an ordinary stage call. Static schemas should not be changed at every state transition: stable tool definitions reduce unnecessary prompt-prefix invalidation. Use backend state notices for dynamic permissions, active stage and remaining allowance.

General convergence is monitored through request-local AgentControl signals for failure, repetition, elapsed time and lack of progress. Planned execution coordinates convergence with exact-exhaustion completion windows and node recovery. Workers have their own iteration/deadline, progress/check and repair rules plus scheduler supervision. Observer extraction has its own bounded rounds/error/stagnation recovery; graph maintenance reviews a bounded batch at shutdown. No domain should infer successful completion merely from a model's text.

### Independent read batches

The main ordinary executor can run up to four contiguous independent `web_call`
and `memory_call` operations concurrently. Each retains request context,
permission checks, original receipt ID and output order. Other tools remain
serial barriers; task-control calls, swarm lifecycle controls and desktop
operations retain their domain admission rules. This is neither recursive
agent delegation nor simultaneous mutation of a workspace. An active task
still charges each admitted call, not a single call per thread batch. The
monitor records wall time, cumulative time, overlap and peak executor activity.

### Resource and prior-task tools

- `resource_status(scope="all")` reads learned engine/model-specific telemetry.
  Available scopes are all, hardware, inference, swarm, background and tools.
  It is advisory; it neither changes slots nor starts a model. It is neutral
  for weighted pre-task routing but counts if admitted into a planned stage.
- `inspect_previous_task_cache(query="", sections=..., max_tokens=2000)`
  retrieves bounded prior task observations in the current chat and workspace.
  Standard/fork workers may read parent's current and previous observations.
  The allowance is 256–6000 estimated tokens. Historical receipts and file
  hashes are not proof that code still works; inspect stale files and rerun
  tests as necessary.

Final task acceptance is a backend-owned operation, not an additional
model-callable tool. It combines deterministic checks with one CPU semantic
review of bounded current-task evidence. See [Semantic Review](Semantic_Review.md).
No tool schema is swapped during this transition.

## Access controls

Web, explicit memory recall and desktop access are separately gated. Run settings can grant them for the turn, or the model can request the corresponding approval. Denied/expired approvals must not be retried repeatedly. Package downloads and premature task cancellation also require approval through their dedicated workflows. Electron's main process forwards trusted local approval decisions; do not expose these endpoints to untrusted web apps.

Extended RAG is not the permission for memory_call. It controls automatic prompt-time retrieval only. Main web and memory calls use CPU evidence selection without draining a live swarm. Explorer workers use their own read-only web/memory retrieval loops and evidence-checked reports within LiveSwarm. Use current-chat search for facts already in the current conversation and explicit memory_call for historical recall when permitted. All three main recall tools expose an estimated evidence cap of 500–24000 tokens; the static schema requests a model-selected budget (legacy default 4000). Raw archived turns are available via FTS5 and direct turn retrieval, with no Observer compaction.

## Web and current-chat tools

- Web: `tools/web_search.py` uses bounded search/fetch and HTML extraction with URL validation, public-address checks, redirect/byte/time limits, robots handling and rate limiting. Web content is untrusted evidence, not tool instructions. Long web results are packed extractively using CPU Ettin or lexical fallback, without Observer. Inspect source URLs and uncertainty.
- Current-chat search: `tools/current_chat_search.py` indexes/selects live conversation turns and permits targeted retrieval by turn index. It is separate from archived episodic search.
- Token estimation: `tools/estimate_tokens.py` uses a tokenizer if supplied, otherwise a character/structure heuristic. Estimated limits are not exact engine token counts.
- Notebook writes replace the notebook rather than append automatically; preserve existing entries you want to keep. Layered memory only packs retrieved context, not permanent notes.

## Repository inspection

Rebuild the sandbox image using the Docker command in setup, restart the backend and start a fresh sandbox session. Extract uploaded archives before searching. The main assistant explores its original workspace. Use `swarm_exec` for the combined worker candidate. Workers retain their shell tools.

- Use `sandbox_exec` for discovery, regex searches, targeted text reads and history. For example, run `rg --files assistant/src | head -60` or `rg -n 'cancel_event|stop_active_generation' assistant/src/main.py`. Ripgrep respects ignore files by default. Limit output before returning it to the model.
- Use `repo_inspect` for syntax queries. Keep reading on the main conversation and give workers focused implementation or test assignments with relevant findings.

| Operation | Result |
| --- | --- |
| `outline`, `imports` | Declarations with ranges or import statements |
| `definition`, `references` | Candidate definitions or identifier occurrences for a bare name |
| `callers`, `callees` | Call sites with scope and target. Callees default to focused filtering and report how many calls were hidden |
| `read` | Numbered lines from a file. Use offset 40 and limit 10 for lines 41–50 |
| `tree`, `search` | File paths or literal matches with line numbers |
| `batch` | One to six independent operations in one sandbox invocation, returned in order |

For example, this retrieves a definition, filters its calls and reads two ranges.

```json
{
  "operation": "batch",
  "operations": [
    {"operation": "definition", "path": "assistant/src/main.py", "query": "process_query", "include_source": true},
    {"operation": "callees", "path": "assistant/src/main.py", "query": "process_query", "exclude_calls": ["append", "json.loads"]},
    {"operation": "read", "path": "assistant/src/main.py", "offset": 40, "limit": 10},
    {"operation": "read", "path": "assistant/src/assistant.py", "offset": 120, "limit": 8}
  ]
}
```

Use `operation: "batch"` with an `operations` array. Set `path`, `query`, `offset` or `limit` on the batch to supply defaults. Each item can override them. Paths always start at the workspace root, including overrides. For compatibility the backend accepts `action` or `op` for `operation`, infers batch from `operations`, and accepts a single operation object or a JSON-encoded array. Conflicting aliases and nested batches are rejected.

For `callees`, the default `callee_filter: "focused"` hides common calls such as Python `print`, `len`, `json.loads` and collection methods such as `items.append`. Filtering uses names and can hide user-defined calls. Use `callee_filter: "all"` to disable automatic filtering. Optional `exclude_calls` applies in either mode and accepts exact targets or bare names. The `filtered` count reflects matches skipped during the scan, including any traversal before the requested page.

Use workspace-relative paths. Pages default to 50 rows and accept 1–100. Use `next_offset` to continue the same query. With `include_source`, definition rows append an object with `source` and `read_offset`. If the latter is non-null, use it as the offset of a new `read` on that file. Source previews contain whole lines. Use a targeted shell command for very long lines.

Single queries return up to 8,000 bytes, or 12,000 with source. A batch shares 24,000 bytes and passes unused space to later queries. Inspection JSON gets first use of the sandbox output allowance. Regular shell commands retain the even split between stdout and stderr. Adjacent lookups of the same file reuse its contents and syntax tree within the call. Invalid arguments reject the batch before execution. A missing file produces an error for that item only. Narrow the path or retry separately if `scan_limit` is true. A call can visit 10,000 files and read 64 MiB. Recursive scans skip links and common generated directories. Content queries skip binary files and files over 2 MiB.

Tree-sitter supports Python, JavaScript/JSX, TypeScript/TSX, C and C++. Verify dynamic calls, aliases and overloaded names in source. The inspection helper runs inside the sandbox without importing project code.
## Changing a tool

Update the static schema, implementation argument checks, relevant prompts, receipts/logging and tests together. For a helper installed in the sandbox image rebuild the image. Keep schema limits aligned with hard executor caps (the three primary recall schemas share the 500–24,000 estimated-token policy in `tools/retrieval_limits.py`). Preserve the runtime safety boundary; document mismatches instead of interpreting schema visibility as authorization.

See [Resource monitor and execution overhead](Resource_Monitor.md) for the new resource and prior-task observation tools and independent read batches.
