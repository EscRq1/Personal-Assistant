# Adaptive execution harness

The execution controller itself is shared Python code, not another model or resident slot. Final semantic acceptance is a separate bounded CPU model request. The main assistant remains in slot 0. Worker delegation is optional and unchanged. Observer requests are not adaptive; they keep their existing dedicated policies.

## Overview and controls

The harness separates three concerns: **routing** decides whether a formal plan is
needed; **adaptive inference** pins the model-compatible reasoning effort for the turn and selects
a thinking-token budget for each generation; **execution control** enforces stage membership,
quotas, verification and checkpointing. None requires a separate classifier LLM.

| Run setting | Adaptive routing on (default) | Adaptive routing off |
|---|---|---|
| Main execution | Direct, lightweight or planned | Direct or ordinary tool calls |
| Manual tool-round input | Disabled/dimmed; saved value retained | Editable; exact per-turn cap |
| Weighted routing and advisory | Enabled | Disabled |
| Task-control tools, stage gates and late penalties | Enabled when applicable | Hidden and rejected by backend |
| Main adaptive convergence stop | Enabled outside active swarms | Disabled |
| Main streaming generation-health detection | Enabled | Enabled |
| Final semantic acceptance | Planned main tasks only | No planned main tasks |
| Adaptive reasoning and engine capability clamping | Enabled | Enabled |
| Tool permissions, cancellation, worker assignment limits | Unchanged | Unchanged |

The manual cap counts model rounds with tool calls, not individual batch members.
Zero allows a direct answer without tool execution. When routing is enabled the
main loop has **no user-set global iteration cap**; routing, active stage quotas
and convergence checks regulate it instead. When disabled, the chosen manual
cap applies even if workers are delegated; the controller does not silently
increase it. Worker-specific limits and the worker session/drain protocol remain
independent. Routing settings are persisted in Run settings and snapshotted at
the start of each logical turn; changing the switch affects future requests.
Turning routing off does not delete saved tasks, but it disables their resumption
until routing is enabled again.

### Components

| Component | Responsibility |
|---|---|
| `assistant.py` | Main inference/tool loop; routing receipts; mandatory gate; manual limit; swarm dispatch |
| `agent_control.py` | Request-scoped scoring, signals, reasoning policy, stages and checkpoint lifecycle |
| `routing_intent.py` | Non-executing command-intent classification and base weights |
| `resources/resource_monitor.py` | Background measurement and advisory cost profiles |
| `adaptive_routing/task_cache.py` | Current/previous task observations and bounded final file manifests |
| `adaptive_routing/execution_journal.py` | Durable main-turn tool intent/receipts, scoped archived output and work presentation |
| `resources/generation_health.py` | Main text/reasoning degradation detection |
| `resources/semantic_review.py` | Shared CPU final task acceptance signal |
| `task_plan.py` | Stage validation, priority/phase caps and ancillary inspection rules |
| `reasoning_capabilities.py` / `shared_model_client.py` | Engine effort discovery, clamping and shared inference contract |
| `agent_runtime.py` / `live_swarm.py` | Worker inference/progress, assignment isolation and collection |
| `run_settings.py` / `main.py` / Electron Run menu | Persisted settings and per-turn backend authority |

## Main graph

```mermaid
flowchart TD
    U[User request / update] --> M{Adaptive routing enabled?}
    M -->|No| L[Ordinary execution with manual round cap]
    L --> LF[Final answer]
    M -->|Yes| I[Adaptive inference within menu ceilings]
    I --> D{Model response}
    D -->|Direct answer| F[Finalize]
    D -->|Ordinary tool| T[Existing tool dispatch]
    D -->|begin_task| P[Ordered stage plan, criteria and priorities]
    P --> C[Checkpoint and select active stage]
    D -->|Structured tool call| G{Stage ID and quota gate}
    G -->|Admitted and charged| T
    G -->|Rejected| S
    T --> S[Observe output and convergence signals]
    S -->|10 points, once| W[Suggest begin_task and warn of penalty]
    W --> I
    S -->|20 points| P2[Require begin_task; apply late penalty if warned]
    P2 --> I
    S -->|Stage limit or planned convergence| CV[Completion validation: no ordinary tools]
    CV -->|Valid completion| B
    CV -->|Explicit partial or validation exhausted| A[Checkpoint forced_partial and advance]
    D -->|marked_current_stage_done| B[Checkpoint done and advance]
    A --> C
    B --> C
    C -->|More stages| I
    C -->|Final stage resolved| V[Checking: deterministic sandbox acceptance]
    V -->|Failed check or partial stage| R[Partial final response]
    V -->|Eligible fully done task| SV[Bounded CPU semantic acceptance]
    SV --> K[Combine deterministic and semantic signals]
    K -->|Completed| F
    K -->|Partial| R
    S -->|Unplanned convergence stop| H[Pause and persist]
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
accepts only `begin_task` as a standalone declaration with nonempty stages
and criteria. Other or malformed calls are never dispatched. If the model ignores the
gate, the backend creates a fallback task locally and resumes normal dispatch, without
another planning retry. The normal fallback has inspection, implementation,
verification and delivery stages; the penalized fallback may omit or cap
exploration. A plan cannot be reinitialized to reset budgets. If convergence
stops the turn during mandatory initialization, the backend creates and pauses
the fallback without another inference round. Task-control calls do not consume
ordinary stage tool quotas.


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

For sequential tasks, the backend warns when five calls remain (or four for a five-call stage) and as they
decrease. At exact exhaustion, both sequential stages and DAG node attempts enter
**completion validation**, not automatic partial completion. The advertised toolkit
and tool choice remain static for the turn; dispatcher admission allows only
`marked_current_stage_done`, `marked_current_stage_partial`, pause and approved cancellation.
No further ordinary calls, retries or inspection allowance are granted in this window.

The backend reports the eligible observed evidence IDs, whether the latest
admitted receipt succeeded, and the remaining submission attempts. Three rejected
or non-progressing completion rounds are allowed; repeatedly checking the state
does not consume attempts. Failed submissions consume no execution budget.
If the model explicitly reports partial, or all three validation submissions fail,
a sequential stage advances as `forced_partial`; a DAG node follows its
importance-based partial recovery policy (retry/decomposition choices if available).
Five rejected/non-progressing rounds during ordinary execution still trigger the
existing forced recovery policy. The validation window and admitted evidence
receipts are persisted and restored without refilling budgets or attempts.

### Planned convergence coordination

Convergence is scoped to the current sequential stage or DAG node attempt.
Three consecutive tool failures produce a warning; five close the attempt for
completion validation, even if unused calls remain. The existing eight-round
no-progress test (repeated observations or consecutive failures) can also close
an attempt. Gates are evaluated between tool batches; they do not interrupt an
already admitted batch. Exact quota exhaustion takes precedence and receives
the usual three completion submissions. Successful new evidence clears the
failure streak; new stages, nodes, retries and explicit resume reset local
convergence signals without losing lifetime call totals, evidence or history.

A convergence window has `completion_validation.reason = "convergence"`.
Ordinary tools are blocked, but successful current-attempt evidence can still
complete work. A partial report or three invalid submissions uses existing
recovery: sequential stages advance partial; low-importance DAG nodes advance
partial; medium/high nodes require a model-selected retry or decomposition.
Only exhausted recovery options, repeatedly rejected recovery requests, manual
limits or explicit pause can halt the planned task. Unused allowance on a
closed attempt is not artificially charged or refunded. A paused validation
window remains closed to execution on resume, preserving its remaining
submissions. The model-visible tool catalog and tool choice are unchanged.

Unplanned turns and workers keep the original convergence stop. While an
ordinary swarm is active, the planned convergence gate is deferred until the
swarm drains (existing stage budget and rejection limits still apply).

A done report for work with admitted calls must cite successful receipts belonging
to the current stage or DAG attempt. The backend rejects missing, fabricated,
cross-stage/attempt, failed, cancelled, denied or rejected evidence, and requires
the latest admitted execution to have a successful receipt. Retry attempts cannot
reuse old-attempt evidence. No-tool stages can be marked done as
`no_execution_evidence` (for example when no additional work was needed), not as
verified execution. Successful receipt validation is recorded as
`receipts_verified`; it does not prove semantic correctness. The existing optional
task-level acceptance checks still verify concrete file/command criteria at final
completion. Forced advancement never means success; if any stage was forced,
final task status is partial. Final advancement enters backend acceptance before
terminal closure, without asking permission; it is deliberately distinct from
cancellation. Main-assistant planned tasks include a bounded CPU semantic acceptance
signal even without explicit deterministic checks, using the existing shared service
on demand. See [Semantic Review](Semantic_Review.md) for the status matrix,
startup behavior and failure handling.

#### DAG budget pools

Sequential task plans retain the **100-call** global ceiling (including future
stage revisions). DAG plans instead have a **145-call** aggregate ceiling:

| Budget pool | Maximum | Charged for |
|---|---:|---|
| Ordinary stages | 100 | Initial attempts in ordinary stages |
| Decomposition | 20 | Initial attempts in the one decomposition stage |
| Shared retry reserve | 25 | All retry attempts, including decomposition children |

The backend still assigns each stage and node its own smaller quota. A 100-call
ordinary ceiling does not guarantee 100 allocated calls: the existing canonical
stage caps (18, 30, 10, 5) and node allocation rules still apply. Unused calls in
one pool do not replenish another. The pre-task 20-point routing score and
forced-initialization penalty are unchanged.

A retry receives at most the previous attempt allowance minus two calls (the
existing refactor exception remains), capped by the remaining shared retry
reserve and aggregate budget. At most two retries per node and one decomposition
per DAG remain allowed. Retry attempts do not consume the stage's ordinary quota,
so an otherwise exhausted stage can still recover its current node without
starving its siblings. Non-exploration retries may perform up to three ancillary
inspection calls per attempt, separately from ordinary stage inspection quotas.
The two protected recovery pools provide up to 45 calls in total, not a
fungible 45-call retry allowance. A decomposition is available once even after
the 25-call retry reserve is exhausted.

#### Model-selected mandatory DAG recovery

Low-importance partial nodes may still advance under the existing dependency
policy. Exhausted medium/high-importance nodes enter mandatory recovery and
block further ordinary execution; the backend does not automatically choose
between retry and decomposition. The model receives the available options and
their effective allowances in the stage notice and `dag_recovery` task state:

- `retry_node(node_id, stage_id?, summary?)`: continue the same node from its
  checkpoint, with the normal reduced allowance. The two-retry limit still applies.
- `decompose_node(node_id, children, stage_id?, summary?)`: spend the one
  decomposition opportunity on 2–3 children. Each child inherits the parent's
  prerequisites and at least its importance; parent requirements are preserved
  collectively. All former successors wait for the children, including successors
  in the same ordinary stage. The recovery substage runs immediately, then the
  suspended ordinary stage resumes with its original counters and allocations.

If only one option remains the backend admits only that option (and pause or
approved cancellation). If neither remains, it pauses rather than falsely
advancing an unresolved important node. A recovery substage cannot be decomposed
again. Recovery choices, topology, stage counters and retry/decomposition usage
are persistent; a user resuming an invalid recovery attempt can choose again
without any quota reset.

The public DAG schema requires an explicit `predecessors` list on every node,
including empty lists for roots. Accepted edges are exposed in `dag.edges`
and the task log; an edgeless multi-node graph is flagged rather than having
dependencies invented by the backend. Recovery control arguments report exact
missing and unknown keys; optional stage metadata is validated against the
active stage.

The task state exposes aggregate usage, `retry_budget`, `retry_used`,
`retry_remaining`, `stage_retry_used`, and each node's cumulative retry usage.
Controller stages project `calls` from the DAG's `stage_used` ledger
(initial ordinary or decomposition attempts only) and `retry_calls` from
`stage_retry_used` (retry attempts only). They do not maintain a second mutable
budget ledger. In particular, retries of decomposition children consume only
the retry reserve, not the decomposition allowance. `stage_specs` contains
detached planning metadata and no execution counters. Checkpoint restoration
rebuilds controller counters from the verified DAG ledger and rejects per-stage
ledger totals inconsistent with node receipts. Logs and backend notices identify
the active pool and show its remaining allowance. Failed admitted calls are
charged, and checkpoint/resume preserves both pools without refilling them.
Existing checkpoints without a retry reserve retain their old shared-budget
semantics and original aggregate ceiling; start a new DAG to use the new pools.

To tune subsequent tasks, edit `DAG_NORMAL_TOOL_BUDGET`,
`DECOMPOSITION_TOOL_BUDGET`, and `DAG_RETRY_TOOL_BUDGET` in
`assistant/src/adaptive_routing/dag_plan.py`. The aggregate is derived from
these values. Sequential `GLOBAL_TOOL_BUDGET` and the priority/phase ceilings
remain in `assistant/src/adaptive_routing/task_plan.py`.

- `task_checkpoint`: record a summary, next action and optional observed evidence IDs
  (up to three explicit milestones per stage); automatic checkpoints also record stage transitions.
- `update_task`: only authorized once per applied user append or resumed new turn. Can
  change future pending stages, objective and criteria, but never reset current/previous budgets.
- `stop_task`: pause and preserve state. Planned convergence opens completion validation; mandatory DAG recovery may pause if no option remains.
- `resume_task`: explicit same-chat continuation on a new turn. Restores quotas, stage position
  and milestones, not previous tool permissions or verification claims.
- `cancel_task`: early termination requires direct user's approval via the existing
  approval broker; decline or expiry leaves the task active. Existing files are not deleted.
- `complete_task`: legacy name is rejected for an active stage plan; use stage advancement.

Optional structured command/file checks run after all stages are marked done in the original
main sandbox using the existing acceptance-check implementation. Checks are persisted as
pending until they finish; failure yields partial, and passing tests do not prove every prose
criterion. Workers retain their
assignment-specific iteration quotas and progress checks; they do not receive the main
assistant's stage metadata.

### Task observability

The main assistant has a separate, temporary **work timeline** outside the thinking
bubble. A sequential plan uses its stage titles; a DAG nests its node task labels
and attempts beneath the relevant stage. Each request and receipt appears with
its summary, tool name, outcome and elapsed time. Stage/node timers are client-side
wall-clock approximations, including model and tool waits; they are not decoding
benchmarks. Interim model prose appears below its stage, not in the final answer.
Swarm worker internals remain in the existing swarm graph and worker journals.
Stage advancement events continue to identify model versus backend on the timeline
and in the terminal. The thinking bubble retains reasoning, initialization and
swarm telemetry rather than duplicating ordinary tool history.

The static main system policy asks the model to wrap only its final response in
`<answer>...</answer>`. The streaming parser recognizes split markers, and only
allows a provisional answer when no stage/swarm gate is active. The timeline hides
during the provisional answer; a subsequent tool request or round can restore it.
The backend independently confirms the final no-tool response, then commits only
the answer text to chat memory. Untagged responses still work: they become final
at the end of a valid generation. The marker never authorizes operations or
changes the static toolkit. On cancellation the unfinished timeline remains
visible unless a final response was committed. All task-control requests, results, rejected actions, stage
budget warnings, automatic milestones, stage transitions, acceptance checks and terminal
task statuses are printed to the backend terminal as `[TASK][model|backend][name][status]`.
Model calls include their call ID for request/result correlation and bounded summaries;
raw arguments and full persistent state are not dumped. Automatic events are attributed
to the backend, not presented as tool calls emitted by the model.

## Inference policy

Run settings selects a model-specific effort, fixed for the entire turn (including
tool rounds, prompt updates, and finalization). Worker effort remains bounded by
its configured role policy and is pinned for each worker session. Reasoning-token
budgets are backend-owned; old saved budgets and old API fields are ignored.

| Phase | Base thinking tokens |
|---|---:|
| Routine | 384 |
| Explore / verify | 1024 |
| Implement | 2304 |
| Plan / diagnose | 4096 |
| Recover | 6144 |
| Finalize | 1536 |

The controller uses request complexity, actual failures, convergence flags and
measured reasoning usage (when available). Long or hard requests can receive up to
8192 tokens; repeated stagnation reduces the recovery budget. A worker also
reserves output space within its context and generation cap. Only explicit Off or
a disabled worker policy uses zero. Engine implementations may interpret or
ignore token allowances differently.

Successful short inspections can reduce routine/explore reasoning to 512
tokens; resource-status interpretation in non-planned main turns without
recovery flags is capped at 1,536. For eligible nonstalled planned work with
one to three admitted calls left, multiply the phase budget by 1.2, once,
within existing limits and the pinned effort. Completion validation, pending
recovery, repeated actions and delivery do not get the near-limit multiplier.
DAG retries use their actual independent reserve, not the ordinary stage
balance. No tool quotas are increased.

## Model-specific capability negotiation

Selecting a model calls GET /models/efforts?model=ALIAS. Resident models use the
same discovery as inference. Unloaded models use matching catalog metadata,
configured profile or sidecar, then narrow family fallbacks. The menu identifies
the source. Unknown tiers show Engine default; this omits the effort field while
keeping adaptive reasoning enabled. No model is loaded just to populate the menu.
When inference loads the model its resident metadata takes precedence; a stale
selection is floored once if possible. The resolved tier is pinned, never changed
by phase, failures, or prompt updates. Reopening Run settings refreshes metadata.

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

| Tool or detected operation | Routing points |
|---|---:|
| repo_inspect | 1 |
| sandbox_exec / swarm_exec: read-only inspection | 1 |
| sandbox_exec / swarm_exec: modification | 3 |
| sandbox_exec / swarm_exec: compilation or testing | 2 |
| sandbox_exec / swarm_exec: unclassified | 1 (no mixed bonus) |
| desktop_act / request_package / delegate_worker / delegate_workers | 0 |
| web_call / memory_call / other tools | 0 |
| Both modification and inspection in the last 12 eligible calls | +5 |
| A run of at least five consecutive inspections inside that window | +5 |

The two bonuses represent alternative complexity signals and do not stack. A
non-inspection eligible call breaks the streak; a qualifying streak remains
active until it leaves the rolling window. Meta/rejected/cancelled calls do not
enter the window. An attempted failed inspection still counts as routing evidence
but cannot justify the stronger late-initialization penalty.

Advisory threshold: **10**; mandatory threshold: **20**. Five successive inspections
reach 10 (5 base + 5 bonus), triggering the advisory. Pure inspection reaches at most 17 with
the 12-call window, so it receives a suggestion but never forces a task by
itself. Seven modifications, ten compile/test calls,
or six modifications plus one inspection cross or reach the threshold. Compilation
and uncertain commands do not qualify as modification evidence for the mixed bonus.
A compound call has one base score, with modification taking precedence over
verification and inspection. Both base and complexity bonus use the recent 12-call window;
lifetime counts remain diagnostic only. Structured mode does not revert when the
recent score falls.

Intent recognition uses non-executing shell tokenization and Python AST hints for
common commands, redirects, inline scripts and literal heredocs. It cannot determine
arbitrary script side effects; opaque commands receive a weak score without the
mixed bonus. This is a routing heuristic, not a security or filesystem-change check.


Before task initialization, the next model inference receives a compact backend
receipt for each tool result (batched in observation order): the detected intent,
base points, any expired window points or bonus change, current score and
remaining routing points. No global manual cap applies in this mode.
For instance, `sandbox_exec: modify file +3; mixed bonus +5; score: 9/20;
remaining routing budget: 11 points` after an inspection and an edit. Remaining
routing points are not a fixed number of tool calls; old calls can leave the window.
Receipts do not change tool responses, scoring, or task-stage quotas. Workers,
declared tasks and manual routing do not receive pre-task receipts. Manual mode
instead receives the remaining user-selected tool-round budget.

### Advisory and late-initialization penalty

At the first eligible inference boundary with a current score of at least 10
but below mandatory escalation, the backend advises `begin_task` if substantial
work remains. The model may answer directly if already finished. The warning is
emitted once per routing revision and explains the prospective penalty.

If the model continues and subsequently reaches 20 without declaring a task,
the next inference exposes only `begin_task` and applies the late-initialization
penalty. A single batch that jumps directly to 20 without a prior advisory
cannot be penalized, since the model never had a chance to respond.

- If at least five real inspections succeeded before escalation, the plan is
  restricted to 2–3 stages without a dedicated exploration phase. The fallback
  uses implementation, verification and delivery. Later stages retain their
  existing allowance for up to three ancillary inspections each.
- Otherwise, necessary exploration remains available but is capped at five
  ordinary tool calls. Implementation and verification quotas are unchanged.
- The initialization notice describes the restriction; backend validation and fallback enforce it.
  The model sees the reason and the actual limit; no skipped work is falsely
  marked complete. The penalty is recorded in task state and terminal routing
  diagnostics.
- An explicit user append clears routing evidence/advisory for the revised
  request, without replenishing any already-created stage quotas. A new logical
  turn receives fresh routing counters.

The penalty limits repeated reconnaissance, not the amount of actual required
implementation or testing. A successful inspection count is a heuristic; it
does not prove enough context was gathered. For unusual workloads the reduced
exploration allowance can be too restrictive, and the user can explicitly
replan or disable routing for a later turn.

The next inference uses the existing mandatory initialization gate, never an advisory-only
prompt. The terminal prints `[AGENT ROUTING]` with score, threshold, tool counts, intent counts, bonus, inspection streak bonus, penalty,
mode and task declaration status. The same breakdown is stored in the task checkpoint under
`routing`. Weights and thresholds are heuristic starting values, configurable in code.

## Signals and progress

`Thresholds` in `assistant/src/adaptive_routing/agent_control.py` defines the initial defaults:

| Signal | Default trigger |
|---|---|
| routing_advised | Advisory emitted at 10 weighted points |
| inspection_streak_bonus | At least 5 consecutive eligible inspections |
| late_task_initialization | Forced escalation after an earlier advisory |
| routing_score_threshold | 20 weighted recent routing points (main assistant only) |
| mixed_execution_inspection | modification and inspection in recent routing window |
| round_threshold | 5 model rounds |
| tool_call_threshold | 8 observed tool results |
| generated_token_threshold | 6000 generated tokens (estimated if SSE usage absent) |
| consecutive_failures | 2 consecutive tool failures |
| repeated_action / repeated_observation | same call / same call and exact result twice |
| stagnation | 4 rounds without a new successful observation |
| elapsed_threshold | 180 seconds on a tool-based turn |
| path_threshold | 6 distinct explicit path arguments (not verified modified files) |
| convergence_stop | Unplanned turns/workers: 8 rounds without new successful evidence AND repeated observations or consecutive failures |
| planned_convergence_warning | 3 consecutive failures in the current stage/node attempt |
| planned_convergence | 5 consecutive failures or the existing 8-round no-progress condition; completion validation, not turn-wide stop |
| context_pressure | estimated prompt and response reserve exceed supplied context size |
| context_capacity_stop | worker estimated input and response reserve exceed per-worker context hint |

Other flags distinguish failed sandbox execution/repository inspection, timeouts, denied approvals, cancellation, truncated outputs, repository scan limits, failed acceptance, user changes, invalid control operations and unverified completion. Historical flags remain available even if a current failure is resolved. The controller deduplicates notices and reduces repeated unchanged calls; progress reports alone do not establish actual successful execution. Thresholds are tunable in code and are not statistically calibrated. Main convergence stop is disabled in manual routing mode and does not override an active swarm's existing drain protocol.

The health score is an operational heuristic, not a calibrated probability that the answer is correct. Evidence includes command exit status, changed observations, validation results and tool errors; neither arbitrary output changes nor positive exit status imply semantic correctness.

## Context and cache

- Reuse stable histories and append board updates only when meaningful state changes.
- Worker budget and deadline reminders are appended at milestones instead of replaced every round.
- Preserve all submitted messages and tool-call/result pairs. Tool outputs retain their original per-call limits; the controller never retroactively projects or archives them.
- KV and prefix caching belong exclusively to the selected engine. Native cache hints and engine-reported usage remain intact.
- The main inference catalog and `tool_choice: "auto"` stay stable during task initialization, stage changes, pause/completion and final reporting. Stage metadata is described statically; the latest backend stage notice supplies the actual ID. The dispatcher checks the current admission set, exact stage ID and quotas independently of the advertised schemas. Final reporting admits no tools; unexpected calls are rejected without side effects, with at most two retries.
- The main catalog is frozen at the beginning of the logical turn, including registered permission-gated tools and their approval requests. Granting or revoking access changes live backend admission and appends a compact access-state notice; it never changes schemas. Extended RAG gates automatic memory retrieval only; explicit memory_call and memory approval requests are governed independently by memory access. The backend rechecks permissions after streaming before dispatching any call, and operational handlers retain their access checks.
- Reasoning templates, image retirement and model switches can still invalidate an engine prefix. `[message-audit]` reports which request settings changed, without showing private prompt text.
- The main assistant relies on engine context limits. Workers stop explicitly when the estimated input and response reserve exceed their configured context hint; the full transcript remains available for a focused follow-up. Token estimates are not exact model tokenization.

## Persistent task state

Structured and tool-based main tasks checkpoint atomically under
`${XDG_STATE_HOME:-$HOME/.local/state}/personal-assistant/tasks/`.
All state files contain local task metadata (objective, criteria, findings, signals, verification and completion). Direct answers without tools do not create task files. Chat saving rebinds draft context IDs; chat deletion removes matching main task checkpoints and their tool journals.

### Durable main tool receipts and compact outputs

Before dispatch, a bounded append-only JSONL journal in `tasks/tool_journals/`
records each requested call ID, task/stage/node/attempt, summary and action hash.
An intent is not evidence that an action was admitted or executed. Ordinary
executor receipts are flushed and fsynced as individual operations return, even
before the whole batch has returned. At the main conversation boundary the
controller observes original results and atomically checkpoints its existing
budget and convergence state after each appended receipt. Task/swarm control
receipts are recorded when their dispatcher returns. Worker-internal tool
journals keep their existing format.

Shell/repository receipt bodies are local private evidence, retained up to the
64 MiB per-journal cap. Large successful modification/verification stdout and
stderr are abbreviated at first insertion (head/tail plus success/exit metadata).
Failures, inspection output, and unknown commands stay intact. The journal keeps
the executor-returned body, not bytes truncated earlier by the executor. This
avoids rewriting previously submitted messages or invalidating KV prefixes.
`inspect_tool_log` lists recent receipts, or accepts an exact `call_id`,
`offset` and `max_chars` to inspect original output. It uses ordinary tool
admission and stage budgets; it cannot reopen a completion-only window. Web,
memory and desktop result bodies are not stored in this journal. Logs remain
on local storage until chat deletion or manual cleanup.

On an explicit same-chat `resume_task`, previous shell receipts are accessible
and missing/uncheckpointed receipts are flagged as uncertain. Identical
non-inspection actions with unresolved outcome are rejected on resume; inspect
existing artifacts first. The backend never automatically replays external side
effects, refunds budgets or declares success from an intent. This is conservative
process-crash recovery, not a transaction spanning Docker and the filesystem.
A result arriving after cancellation may be in the journal but not yet reflected
in the controller's saved outcomes; the recovery notice identifies that gap.
Journal write failure prevents new tool admission rather than compacting
unarchived evidence.

### Artifact-aware final acceptance

`begin_task.deliverables` can declare required workspace-relative output file
paths. The backend converts them to nonempty regular-file acceptance checks
alongside existing command/file checks (combined maximum eight). Existing stronger
checks are preserved. Final deterministic checks reject missing files, symlinks
and invalid paths; files up to 16 MiB receive a SHA-256 fingerprint with a
size/mtime/ctime stability check. Larger files retain existence/size/magic checks
and the existing final workspace manifest. These checks record the artifact
actually verified; they do not prove the file implements every requirement.
Semantic review remains a separate advisory signal and receives original
tool evidence, not the shortened model-facing excerpts.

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
python -m unittest discover -s tests -p test_harness_live_round2.py -v
python -m unittest discover -s tests -p test_semantic_review.py -v
python -m unittest discover -s tests
```

Regression cases should include: 5 consecutive inspections (score 8), 7 consecutive inspections (advisory at 10), interrupted
streak, overlapping mixed/streak bonuses (no double counting), bonus expiry, advisory
followed by voluntary initialization, advisory followed by escalation, a single
batch crossing both gates, failure-only inspection evidence, plan rejection and
fallback, and manual mode on a complex prompt. Test both switch states using a
manual budget of 1: adaptive mode may continue beyond one tool round, while
manual mode must stop after one. Also check the disabled input visually on the
Electron menu and confirm its saved value returns when routing is switched off.

Removing the global manual cap in adaptive mode does not guarantee termination
for every sequence of distinct successful lightweight calls; the convergence
controller detects repeated failure/stagnation, not all forms of wasted work.
The rolling score and inspection streak are deliberately bounded. Worker
timeouts, engine limits and user cancellation remain available.

Compare matched tasks before and after: elapsed time, completion quality and test outcomes; number of rounds and tool calls; measured or estimated generated tokens; cached tokens when the server exposes them; convergence stops and failed/partial rates. Reproduce on each enabled engine and model with actual streaming usage. Avoid optimizing only decode tokens/s: repeated prefills, unnecessary tool work and model-load switches can dominate end-to-end latency.

## Cost observations and near-limit inference

See [Resource monitor and execution overhead](Resource_Monitor.md). Adaptive reasoning uses a bounded near-limit modifier, not a change to execution quotas or convergence policies. Prior-task observations are read-only evidence; the planner remains responsible for verifying current files. The `resource_status` tool reports learned per-model estimates and concurrency observations but never mandates a delegation or changes the scheduler. Critical-path scheduling and formal workload benchmarking are deferred. On a follow-up task, use `inspect_previous_task_cache` for prior paths, tests and implementation decisions; stale/unverified file markers require fresh inspection. No automatic phase skipping, cache compaction or graph rewriting is performed.

### Completion argument recovery

The static done schema requires an evidence array. In an attempt with admitted
work, cite real receipt IDs or use the explicit single-element array
\`["latest_successful"]\`: the backend resolves it only when the latest
admitted current-attempt operation has a successful receipt. It still checks
all original receipt invariants, node requirements and current stage/node.
A no-tool stage may use an empty array. Invalid identifiers remain rejected;
recent eligible IDs are included in the stage notice. Correctable pre-cap
argument errors have a separate five-round allowance and pause rather than
force-advance the stage when exhausted. The original three-submission
completion-validation window remains bounded. Genuine execution convergence,
dependency enforcement and retry/decomposition budgets remain unchanged.
When the last stage is reached, configured deterministic acceptance checks
run even if prior stages were partial; passing them does not erase those
partial statuses or promote the overall task to completed.

### Final acceptance and generation health

The main runtime enters a resumable `checking` state after the last stage,
even when no explicit command/file checks were supplied. All configured
checks run before the final decision. If deterministic verification fails
or a stage is partial, the task remains partial and semantic inference is
skipped. Otherwise one bounded CPU review may start the shared LFM3 service
on demand or reuse it. A cited contradiction without passing deterministic
checks yields partial; a contradiction with passing checks produces a
completed task carrying the semantic-conflict flag. Unavailable/insufficient
review results are not proof of failure or success. See [Semantic Review](Semantic_Review.md)
for the exact result matrix. The final status and semantic verdict are stored
in the task checkpoint before final workspace manifest capture. No reviewer
calls count against task tool budgets or change the main schema.

The main streaming loop also observes reasoning and text separately for
sustained repeated sequences and mixed-script token noise. An unhealthy
generation is interrupted via existing cleanup, an active task is paused,
and incomplete calls are never dispatched. This heuristic is independent
of tool convergence and works without a secondary model. Worker, explorer
and Observer streaming policies are unaffected. No backend KV manipulation
or prompt rewrite is introduced.

Focused regression tests: `python -m unittest discover -s tests -p test_execution_journal.py -v` and `node tests/test_work_timeline.cjs`.
