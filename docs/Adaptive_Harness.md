# Adaptive execution harness

The controller is shared Python code, not another model or resident slot. The main assistant remains in slot 0. Worker delegation is optional and unchanged. Observer requests are not adaptive; they keep their existing dedicated policies.

## Main graph

```mermaid
flowchart TD
    U[User request / update] --> I[Adaptive inference within menu ceilings]
    I --> D{Model response}
    D -->|Direct answer| F[Finalize]
    D -->|Ordinary tool| T[Existing tool dispatch]
    D -->|begin_task| P[Structured objective, plan, criteria]
    P --> C[Checkpoint and choose next effort]
    T --> S[Observe output / evaluate signals]
    S -->|Complexity threshold| P2[Promote to structured mode]
    P2 --> C
    S -->|Normal progress or repair| C
    C --> K[Append evidence / compact old observations if necessary]
    K --> I
    D -->|complete_task| V[Optional sandbox acceptance checks]
    V -->|Failed| S
    V -->|Passed or partial| C
    S -->|Convergence stop / user iteration ceiling| R[Final response without tools]
    R --> F
```

A direct answer does not need to call a router or task tool. The first inference uses the selected ceiling for unknown requests; high-precision trivial greetings and acknowledgements downshift to low/256; short, plain definition requests downshift to medium/2048. The model calls `begin_task` alone for a substantive task. The controller also promotes tool-based work automatically when weighted routing evidence crosses its configured threshold. Promotion does not spawn workers. A conservative initial rule also routes explicit multi-component software patch requests directly into structured mode. A structured but undeclared task now has a mandatory initialization gate: the next round exposes only `begin_task` and accepts only a standalone declaration with nonempty steps and criteria. Other or malformed calls are never dispatched. If the model ignores the gate, the backend creates a provisional task locally and resumes normal dispatch, without another planning retry. The model can refine this provisional declaration once. If no tool rounds remain, the backend initializes locally without raising the user's budget. The checkpoint records `task_declared`, `task_origin` (model/backend/worker), `task_initialization_required`, `task_initialized_by_gate`, and `backend_task_initialized` as applicable. Duplicate or missing engine tool call IDs are normalized before dispatch so repeated IDs cannot suppress the runtime call counter. The three task control tools count against the existing tool-round limit.

Optional structured checks are command/file checks in the original main sandbox using the existing worker acceptance-check implementation. Do not use main acceptance checks for an unadopted worker candidate. Commands must run with sandbox restrictions; they cannot grant new capabilities. A passing check does not prove all prose criteria are met. An incomplete structured task is recorded as unverified, and unmet executable checks produce a warning.

## Inference policy

The control menu is still the authority. The menu effort and thinking-token budget are per-inference upper bounds, not a whole-turn token budget. A worker also respects its configured `reasoning_effort`, `enable_thinking`, and optional `thinking_budget` in agents.json. The tighter worker/menu ceiling wins. Existing worker slot and iteration configuration is unchanged.

| Phase | Proposed effort | Proposed thinking tokens |
|---|---|---:|
| Routine action | low | 256 |
| Explore | low | 768 |
| Plan | high | 4096 |
| Implement | medium | 2048 |
| Diagnose | high | 4096 |
| Recover | xhigh | 8192 |
| Verify | low | 512 |
| Finalize | low | 512 |

These are proposals, clamped to user limits; e.g. high + 8192 yields recover at high + 8192, explore at low + 768, and verify at low + 512. A zero budget requests no reasoning; -1 means no user budget ceiling. No separate classification inference. Engine/model support for effort and budget fields is required; the controller does not forcibly interrupt internal reasoning at a token boundary. Existing engines and runtime endpoints are unchanged.

## Model-specific reasoning capability negotiation

Before the first inference on each loaded model, the router queries read-only metadata
for the **resident** model. No additional model is loaded and no generation probe runs.
Llama.cpp and Strata first try `GET /props?model=<actual-id>`; Basalt first tries
`GET /v1/models`. The alternate endpoint is tried if the first lacks a complete list.
Llama.cpp's `chat_template_caps.reasoning_effort_levels` (minus rejected values) and
Basalt's `reasoning.supported_efforts` are recognized, alongside explicit equivalent
metadata fields. For Strata, the actual ID returned by its native server is used, not
the app alias unless the two coincide.

Use the global menu order `low < medium < high < xhigh < max` (also recognize the
engine-specific `minimal` tier below low, and `none` for off). The effective maximum
is the greatest advertised positive effort not exceeding the chosen menu value:

| Model tiers | Menu | Effective maximum |
|---|---|---|
| low, medium, xhigh | high | medium |
| low, high, max | xhigh | high |
| low, high, max | medium | low |
| low, high, max | max | max |

The phase's desired effort is then floored to a feasible supported value. If the
phase wants less than the smallest feasible positive tier, use that smallest tier
without exceeding the menu. Workers additionally retain their existing role-based
effort and budget limits. Thinking-token caps are independent of the effort mapping.
If no positive tier fits, request thinking disabled with zero budget; send the
literal `none` only when advertised. A model that forcibly reasons or ignores the
request fields cannot be guaranteed to stop thinking by the harness.

Metadata is cached per server process and model alias, shared by main/worker clients,
and invalidated before model reload or process replacement. Unknown metadata can
be retried after 30 seconds. Normal adaptive rounds perform no further metadata
requests while that cache is valid.

Not every engine version publishes a complete tier list. When it does not, the
discovery order is an explicit app-owned fallback file, an inferred literal
reject-guard in the server-provided chat template (never execute the template
locally), then a narrowly scoped Nano or Qwen4 family fallback. Explicit engine
metadata always wins. These fallbacks are logged as inferred/configured rather
than advertised. A remaining unknown or explicitly unsupported model requests
thinking off instead of silently sending an unsupported positive tier. Configure
an older server with a sidecar next to its config, e.g.
`strata_models.json.reasoning.json`:

```json
{
  "Mistral 5 Nano": ["low", "high", "max"],
  "Qwen4 35B-A3B": ["low", "medium", "high", "xhigh"]
}
```

Keys must match the app's aliases. Use `models.ini.reasoning.json` for llama.cpp or
`basalt_config.json.reasoning.json` for Basalt when those are the native config
filenames. No existing profile files or control menu values are modified.

The terminal logs `[REASONING CAPS]` once on discovery and
`[REASONING POLICY]` for each main inference. Task and worker checkpoints store
`reasoning_capabilities`, `effective_effort_ceiling` and `last_policy`.
Explicit negative declarations are distinguished from missing metadata. These
are capability negotiation and request limits, not verification of any model's
internal reasoning behavior.

Engine metadata references:
[llama.cpp server documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md),
[Basalt model effort metadata](https://github.com/jesdga95/basalt/blob/main/docs/changelog/0.7.3.md),
[Strata metadata and thinking options](https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md).

## Weighted adaptive routing

Successful and genuinely failed tool operations count once per observed result. Approval denial,
cancellation, not-executed calls, invalid arguments and task-control/status operations do not add
routing weight. General web/memory research alone remains lightweight even after many tool calls,
high token use, or elapsed time. Those generic thresholds remain available for convergence and
resource diagnostics; they no longer trigger structured mode by themselves.

| Tool | Routing points |
|---|---:|
| sandbox_exec / swarm_exec | 3 |
| repo_inspect | 2 |
| desktop_act / request_package | 1 |
| delegate_worker / delegate_workers | 2 |
| web_call / memory_call / read-only lookups / unknown tools | 0 |
| Both execution and repo_inspect in the last 12 non-meta attempted tools | +6 (once) |

Default threshold: **12**. Four sandbox executions, six repository inspections, or a mix of
two sandbox executions and one repository inspection reach it. One sandbox execution plus
one repository inspection scores 11; the next weighted action may trigger initialization.
Six sandbox executions and two inspections score 28, although routing will have triggered
earlier. The base accumulates within the current request revision; the mixed bonus is recent
and never stacks. Structured mode does not revert when the mixed bonus expires.

The next inference uses the existing mandatory initialization gate, never an advisory-only
prompt. The terminal prints `[AGENT ROUTING]` with score, threshold, tool counts, mixed bonus,
mode and task declaration status. The same breakdown is stored in the task checkpoint under
`routing`. Weights and thresholds are heuristic starting values, configurable in code.

## Signals and progress

`Thresholds` in `assistant/src/agent_control.py` defines the initial defaults:

| Signal | Default trigger |
|---|---|
| routing_score_threshold | 12 weighted routing points (main assistant only) |
| mixed_execution_inspection | execution and repo inspection in recent routing window |
| round_threshold | 5 model rounds |
| tool_call_threshold | 8 observed tool results |
| generated_token_threshold | 6000 generated tokens (estimated if SSE usage absent) |
| consecutive_failures | 2 consecutive tool failures |
| repeated_action / repeated_observation | same call / same call and exact result twice |
| stagnation | 4 rounds without a new successful observation |
| elapsed_threshold | 180 seconds on a tool-based turn |
| path_threshold | 6 distinct explicit path arguments (not verified modified files) |
| convergence_stop | 8 rounds without new successful evidence AND repeated observations or consecutive failures |
| context_compacted / context_pressure | estimated prompt exceeds 24k tokens |
| context_capacity_stop | worker estimated input and response reserve exceed per-worker context hint |

Other flags distinguish failed sandbox execution/repository inspection, timeouts, denied approvals, cancellation, truncated outputs, repository scan limits, failed acceptance, user changes, invalid control operations and unverified completion. Historical flags remain available even if a current failure is resolved. The controller deduplicates notices and reduces repeated unchanged calls; progress reports alone do not establish actual successful execution. Thresholds are tunable in code and are not statistically calibrated. Main convergence stop does not override an active swarm's existing drain protocol.

The health score is an operational heuristic, not a calibrated probability that the answer is correct. Evidence includes command exit status, changed observations, validation results and tool errors; neither arbitrary output changes nor positive exit status imply semantic correctness.

## Context and cache

- Reuse stable histories and append board updates only when meaningful state changes.
- Worker budget and deadline reminders are appended at milestones instead of replaced every round.
- Preserve initial instructions, user turns, assistant calls, paired tool messages and recent evidence.
- At 24k estimated tokens, compact older large eligible observations to stable head/tail previews with IDs. Original in-turn observations remain recoverable through `read_task_observation`. Existing worker output caps still apply.
- No extra model-based summarization and no engine KV allocation/reset commands. A one-time compaction necessarily invalidates the suffix's KV cache. Matching prefix components are a diagnostic, not a KV hit rate. Tool schema changes and existing desktop image retirement can also invalidate engine cache.
- Main context is a soft threshold; worker context is checked against its configured size with an approximate count and response reserve. Token estimates are not exact model tokenization.

## Persistent task state

Structured and tool-based main tasks checkpoint atomically under
`${XDG_STATE_HOME:-$HOME/.local/state}/personal-assistant/tasks/`.
All state files contain local task metadata (objective, criteria, findings, signals, verification and completion). Direct answers do not create task files. Chat saving rebinds draft context IDs; chat deletion removes matching main task checkpoints.

To explicitly continue a previous incomplete task in the same conversation, the model calls `begin_task` with `resume_latest: true`. It restores the most recent matching structured checkpoint among the newest 200 files, not past tool execution authority. It never reruns old commands, inherits previous approval, or treats previous verification as current. The existing sandbox workspace is independently managed; files must be re-inspected. Previous observation contents are not automatically restored across turns. A new user update invalidates the existing plan, acceptance and completion.

Worker state is written as `adaptive_task.json` alongside existing assignment journals. Explicit worker resume continues to use the existing `resume_from` mechanism and saved workspace, with a fresh controller. Worker checks may be attempted before accepting `finish_task`, leaving up to two repair attempts within the original iteration limit, then the existing final acceptance gate remains authoritative. Worker errors or convergence stops preserve partial work and reports.

## Validation and tuning

Run:

```bash
python -m unittest discover -s tests -p test_agent_control.py -v
python -m unittest discover -s tests -p test_reasoning_capabilities.py -v
python -m unittest discover -s tests
```

Compare matched tasks before and after: elapsed time, completion quality and test outcomes; number of rounds and tool calls; measured or estimated generated tokens; cached tokens when the server exposes them; convergence stops and failed/partial rates. Reproduce on each enabled engine and model with actual streaming usage. Avoid optimizing only decode tokens/s: repeated prefills, unnecessary tool work and model-load switches can dominate end-to-end latency.
