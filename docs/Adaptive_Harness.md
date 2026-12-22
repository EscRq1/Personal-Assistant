# Adaptive execution harness

The controller is shared Python code, not another model or resident slot. The main assistant remains in slot 0. Worker delegation is optional and unchanged. Observer requests are not adaptive; they keep their existing dedicated policies.

## Main graph

```mermaid
flowchart TD
    U[User request / update] --> I[Adaptive inference within menu ceilings]
    I --> D{Model response}
    D -->|Direct answer| F[Finalize]
    D -->|Ordinary tool| T[Existing tool dispatch]
    D -->|begin_task| P[Ordered stage plan, criteria and priorities]
    P --> C[Checkpoint and select active stage]
    D -->|Structured tool call| G{Stage ID and quota gate}
    G -->|Admitted and charged| T
    G -->|Rejected| S
    T --> S[Observe output and convergence signals]
    S -->|Weighted routing threshold| P2[Require begin_task]
    P2 --> I
    S -->|Stage limit reached| A[Checkpoint forced_partial and advance]
    D -->|marked_current_stage_done| B[Checkpoint done and advance]
    A --> C
    B --> C
    C -->|More stages| I
    C -->|All stages done| V[Optional sandbox acceptance checks]
    V -->|Pass| F
    V -->|Failure| R[Partial final response]
    C -->|Final stage forced or earlier partial| R
    S -->|Convergence stop or user iteration ceiling| H[Pause and persist]
    D -->|stop_task| H
    D -->|cancel_task| Q{User approval}
    Q -->|Decline| I
    Q -->|Approve| X[Close cancelled task]
    H --> F
    X --> F
    R --> F

```

Normal conversation and lightweight tool execution are the default; neither multiple
calls nor worker delegation inherently requires a structured task. The model should
voluntarily call `begin_task` only for a genuinely large deliverable with distinct
substantial stages (for example, implementation, integration and verification).
Questions, research, ordinary edits, small experiments and worker/capability smoke
tests stay lightweight. A narrow short-prompt probe rule hides voluntary
`begin_task` for obvious agent smoke tests and rejects undeclared calls of that name
in that case; real runtime complexity can still trigger the mandatory gate.
The initial backend rule is reserved for explicit multi-component patch deliverables
(200+ characters, at least three distinct modification keywords including the patch
request, and software context). Other tasks can start normally and escalate on actual
runtime evidence. An append after a closed task does not recreate its previous plan.

A structured but undeclared task has a mandatory initialization gate: the next round
exposes only `begin_task` and accepts a standalone declaration with nonempty stages
and criteria. Other or malformed calls are never dispatched. If the model ignores the
gate, the backend creates a fallback task locally and resumes normal dispatch, without
another planning retry. The fallback has concrete inspection, implementation,
verification and delivery stages; it cannot be reinitialized to reset budgets. If
no tool rounds remain, the backend initializes locally without raising the user's
budget. Task declaration flags and unique call-ID normalization are unchanged.
All task control tools count against the existing tool-round limit.


### Stage quotas and task lifecycle

The main task plan has 2–6 major stages, each with a stable ID, phase, priority and title.
Every ordinary tool invocation (including swarm controls, access requests and individual
members of a batch) requires a matching `stage_id` and action `summary`. Metadata is
not passed to the underlying executor. The backend charges admitted calls before execution,
so execution failures and cancellation cannot refund quotas. A batch that would exceed
the remaining quota is rejected atomically.

| Priority | Tool calls |
|---|---:|
| 0 – highest | 30 |
| 1 | 18 |
| 2 | 10 |
| 3 – lowest | 5 |

Phase ceilings also apply: exploration 18, implementation 30, verification 10, delivery
5, planning 10 and diagnosis 18. The lower cap wins. One major exploration stage is
allowed; subsequent stages have at most three ancillary inspection calls. Detection covers
`repo_inspect` and recognizable read-only shell commands, not arbitrary shell/Python
semantics. Repair work can occur in the current implementation or verification stage,
within its original quota. Backward stage transitions and quota resets are not supported.

The backend warns when five calls remain (or four for a five-call stage) and as they
decrease. After the last admitted call's observation, the stage is automatically flagged
`forced_partial`, checkpointed and advanced. Five rejected/non-progressing rounds also
force advancement. An explicit `marked_current_stage_done` before exhaustion advances
with status `done`. Forced advancement never means success. If any stage was forced,
final task status is partial. Successful final advancement closes the task without asking
permission; it is deliberately distinct from cancellation.

- `task_checkpoint`: record a summary, next action and optional observed evidence IDs
  (up to three explicit milestones per stage); automatic checkpoints also record stage transitions.
- `update_task`: only authorized once per applied user append or resumed new turn. Can
  change future pending stages, objective and criteria, but never reset current/previous budgets.
- `stop_task`: pause and preserve state. Global tool-round or convergence exhaustion also pauses.
- `resume_task`: explicit same-chat continuation on a new turn. Restores quotas, stage position
  and milestones, not previous tool permissions or verification claims.
- `cancel_task`: early termination requires direct user's approval via the existing
  approval broker; decline or expiry leaves the task active. Existing files are not deleted.
- `complete_task`: legacy name is rejected for an active stage plan; use stage advancement.

Optional structured command/file checks run after all stages are marked done in the original
main sandbox using the existing acceptance-check implementation. Checks are persisted as
pending until they finish; failure yields partial, and passing tests do not prove every prose
criterion. The global user tool-round ceiling remains authoritative. Workers retain their
assignment-specific iteration quotas and progress checks; they do not receive the main
assistant's stage metadata.

### Task observability

The thinking bubble displays successful task initialization and stage advancements, identifying
whether the model called `begin_task` or the backend supplied its fallback plan, and whether
the model marked the stage `done` or the backend forced `forced_partial` advancement.
Advancement notes show stage call usage, destination and per-tool admitted call counts,
including failed or interrupted attempts charged to the stage budget. The counts persist
across resumes; older journals without sufficient evidence label unidentifiable calls
`unknown`. Rejected calls and task-control calls (which do not consume the stage quota)
are not included in these counts. Ordinary tool and worker telemetry are unchanged. All task-control requests, results, rejected actions, stage
budget warnings, automatic milestones, stage transitions, acceptance checks and terminal
task statuses are printed to the backend terminal as `[TASK][model|backend][name][status]`.
Model calls include their call ID for request/result correlation and bounded summaries;
raw arguments and full persistent state are not dumped. Automatic events are attributed
to the backend, not presented as tool calls emitted by the model.

## Inference policy

The control menu is still the authority. The menu effort and thinking-token budget are per-inference upper bounds, not a whole-turn token budget. A worker also respects its configured `reasoning_effort`, `enable_thinking`, and optional `thinking_budget` in agents.json. The tighter worker/menu ceiling wins. Existing worker slot and iteration configuration is unchanged.

| Phase | Proposed effort | Proposed thinking tokens |
|---|---|---:|
| Routine action | low | 192 |
| Explore | low | 640 |
| Plan | high | 3072 |
| Implement | medium | 1792 |
| Diagnose | high | 3072 |
| Recover | high | 6144 |
| Verify | low | 384 |
| Finalize | low | 384 |

These proposals are clamped to the user and worker limits. For general first-round
direct requests the controller proposes high/6144 (even when the menu is unlimited),
medium/1536 for simple definitions and explicit agent smoke probes, and low/192
for greetings. Explicit demanding direct reasoning such as proofs and derivations
can use the selected effort with up to 8192 thinking tokens. Recovery defaults to
high/6144; xhigh is reserved for compounded stagnation and at least three consecutive
failures. A zero budget requests no reasoning; -1 means no user budget ceiling,
not an unlimited controller proposal. No extra classification inference is used.
Engine/model capability negotiation remains authoritative and the controller does
not forcibly interrupt internal reasoning at a token boundary.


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
| desktop_act / request_package / delegate_worker / delegate_workers | 0 |
| web_call / memory_call / read-only lookups / unknown tools | 0 |
| Both execution and repo_inspect in the last 12 non-meta attempted tools | +5 (once) |

Default threshold: **18**. Six sandbox executions, nine repository inspections,
or three executions plus two inspections reach it. Two executions and one
inspection score 13 and stay lightweight. Six executions plus two inspections
score 27. Both the base and mixed bonus use the recent 12-call window, so scattered
isolated calls do not indefinitely accumulate into a forced task. Lifetime counts
and weighted base are retained for diagnostics; structured mode does not revert
when the recent score falls.


The next inference uses the existing mandatory initialization gate, never an advisory-only
prompt. The terminal prints `[AGENT ROUTING]` with score, threshold, tool counts, mixed bonus,
mode and task declaration status. The same breakdown is stored in the task checkpoint under
`routing`. Weights and thresholds are heuristic starting values, configurable in code.

## Signals and progress

`Thresholds` in `assistant/src/agent_control.py` defines the initial defaults:

| Signal | Default trigger |
|---|---|
| routing_score_threshold | 18 weighted recent routing points (main assistant only) |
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
| context_pressure | estimated prompt and response reserve exceed supplied context size |
| context_capacity_stop | worker estimated input and response reserve exceed per-worker context hint |

Other flags distinguish failed sandbox execution/repository inspection, timeouts, denied approvals, cancellation, truncated outputs, repository scan limits, failed acceptance, user changes, invalid control operations and unverified completion. Historical flags remain available even if a current failure is resolved. The controller deduplicates notices and reduces repeated unchanged calls; progress reports alone do not establish actual successful execution. Thresholds are tunable in code and are not statistically calibrated. Main convergence stop does not override an active swarm's existing drain protocol.

The health score is an operational heuristic, not a calibrated probability that the answer is correct. Evidence includes command exit status, changed observations, validation results and tool errors; neither arbitrary output changes nor positive exit status imply semantic correctness.

## Context and cache

- Reuse stable histories and append board updates only when meaningful state changes.
- Worker budget and deadline reminders are appended at milestones instead of replaced every round.
- Preserve all submitted messages and tool-call/result pairs. Tool outputs retain their original per-call limits; the controller never retroactively projects or archives them.
- KV and prefix caching belong exclusively to the selected engine. Native cache hints and engine-reported usage remain intact. Changes to tool schemas, reasoning templates, and desktop image retirement can still invalidate an engine prefix.
- The main assistant relies on engine context limits. Workers stop explicitly when the estimated input and response reserve exceed their configured context hint; the full transcript remains available for a focused follow-up. Token estimates are not exact model tokenization.

## Persistent task state

Structured and tool-based main tasks checkpoint atomically under
`${XDG_STATE_HOME:-$HOME/.local/state}/personal-assistant/tasks/`.
All state files contain local task metadata (objective, criteria, findings, signals, verification and completion). Direct answers do not create task files. Chat saving rebinds draft context IDs; chat deletion removes matching main task checkpoints.

To explicitly continue a previous unfinished staged task in the same conversation,
the model calls `resume_task`. The latest checkpoint restores the logical task ID,
stage counters and milestones. A terminal completed/partial/cancelled task is not
resumed; create a new task instead. Pre-stage legacy task journals lack enforceable
quotas and cannot be resumed with this controller. The existing sandbox workspace is
independently managed; past observations and approvals are not replayed. A user append
authorizes one pending-plan revision without modifying already used budgets.


Worker state is written as `adaptive_task.json` alongside existing assignment journals. Explicit worker resume continues to use the existing `resume_from` mechanism and saved workspace, with a fresh controller. Worker checks may be attempted before accepting `finish_task`, leaving up to two repair attempts within the original iteration limit, then the existing final acceptance gate remains authoritative. Worker errors or convergence stops preserve partial work and reports.

## Validation and tuning

Run:

```bash
python -m unittest discover -s tests -p test_agent_control.py -v
python -m unittest discover -s tests -p test_task_plan.py -v
python -m unittest discover -s tests -p test_reasoning_capabilities.py -v
python -m unittest discover -s tests
```

Compare matched tasks before and after: elapsed time, completion quality and test outcomes; number of rounds and tool calls; measured or estimated generated tokens; cached tokens when the server exposes them; convergence stops and failed/partial rates. Reproduce on each enabled engine and model with actual streaming usage. Avoid optimizing only decode tokens/s: repeated prefills, unnecessary tool work and model-load switches can dominate end-to-end latency.
