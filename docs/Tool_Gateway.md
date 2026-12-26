# Unified tool gateway

The tool protocol is centralized in `assistant/src/tools/gateway.py`; execution
policy remains in the respective runtime. This is not a unified agent loop.
There is no global task state or convergence instance in the gateway.

## Catalog and dispatch

Each logical turn/assignment/finalization creates a `ToolGateway` with
registrations of (schema list, backend executor label, optional validation
override). Names cannot be registered twice in one catalog. Schemas and
validation schemas are copied, and compiled Draft 7 JSON Schema validators
are bound to the catalog. The executor label is backend metadata, not a
model-controlled argument or a field added to the OpenAI tool schema.

| Toolkit | Registration / schema provider | Domain executor |
|---|---|---|
| Main ordinary | `tools/tool_registry.py` / registered callables | `tools/execute.py` callable adapter |
| Main task controls | `adaptive_routing/agent_control.py` | `AgentControl.control` and backend approval / acceptance orchestration |
| Swarm controls | `swarm/live_swarm.py`, `agent_orchestrator.py` | `LiveSwarm.command` scheduler and WorkerPool |
| Standard / forked worker | WorkerRuntime, workspace, progress, finish, peer schemas | Assignment-local worker handlers |
| Observer extraction | `memory/observer_graph.py` | Source lookup, staging, completion handlers |
| Observer maintenance | `memory/graph_maintenance.py` | Review batch parser and `apply_decisions` |

Main prompt schemas are frozen after the existing routing-mode filtering;
the gateway preserves their order, names and descriptions. Changes to stage,
permissions, retry availability, and final reporting change backend admission,
not the prompt catalog. Worker and Observer catalogs are likewise frozen
for their respective inference loops. Existing memory_call's advertised
maximum is corrected to 10,000 to match the existing retrieval controller.

Execution flow:

1. Model generates structured tool calls.
2. Runtime checks its current permission, routing, cancellation and stage
   admission gates (schema exposure is not authorization).
3. Gateway parses JSON objects, rejects duplicate keys and nonfinite numbers,
   and validates against the static schema. In the main loop the entire
   batch is validated before charging any ordinary stage/DAG calls; at most
   eight calls are admitted per round. Unavailable or malformed calls receive
   non-execution receipts with original call IDs.
4. The runtime applies its existing domain budget/exclusivity/recovery checks.
5. Gateway dispatches prepared invocations to the registered executor.
   Invocations are scoped to the catalog that admitted them. Domain-specific
   handlers retain semantic validation and side-effect ownership.
6. The original runtime records receipts, state, checkpoints, telemetry,
   convergence observations and next inference messages.

The ordinary callable adapter retains the existing public entry points
(`execute_tool_calls`, `execute_tool_call`, `execute_tool`) for integration
compatibility. The main controller strips UI/stage metadata before invoking
registered Python functions. Its adapter uses the same gateway for structural
validation; the UI summary is no longer required once stripped internally.
No gateway executes arbitrary Python selected by the model.

Observer submissions intentionally validate their bounded outer envelope in
the gateway and each entity/assertion or maintenance decision in the domain.
This preserves independent claim rejection, legacy exact-source compatibility,
partial acceptance, source provenance and correction recovery. JSON-only
fallbacks also use the gateway. This is deliberate, not a general validation
bypass. The Observer's existing read/round/batch/error limits stay unchanged.

## Policy ownership

No changes to weighted routing defaults, 100/145 planned tool budgets,
retry/decomposition limits, completion-validation windows, worker
supervision, or convergence thresholds. No new convergence monitor is
introduced: AgentControl and the respective domain executors continue to
own those decisions. Existing approval, resource residency and workspace
isolation behavior remains in place. In particular the current main swarm
drain behavior on web/memory calls is not changed by this refactor.

Structural rejections now happen before stage charging and therefore cannot
consume execution allowance. Oversized main batches are rejected atomically
rather than silently dropping tool receipts. Domain-level failed *executions*
still consume the appropriate existing budget. Strict schema enforcement
can require a model to repair arguments it previously got away with omitting
or supplying as the wrong type. This is intended.

## Verification

```bash
python -m unittest discover -s tests -p test_tool_gateway.py -v
python -m unittest discover -s tests -p test_prompt_contracts.py -v
python -m unittest discover -s tests -p test_convergence_coordination.py -v
python -m unittest discover -s tests -p test_completion_validation.py -v
python -m unittest discover -s tests -p test_layered_memory.py -v
python -m unittest discover -s tests -p test_graph_maintenance.py -v
PYTHONPATH=tests python -m unittest \
  test_inference.StageDispatchTests.test_gateway_rejects_invalid_batch_before_stage_charge
```

The targeted main-loop test verifies unchanged schemas, rejection receipts
for both members of an invalid batch, zero budget cost for rejection, and
successful execution and checkpointing of a subsequent legitimate call.
Worker, Observer and memory tests are engine-independent; actual GPU
inference, live Docker and interactive desktop require a workstation smoke
test. Some older routing tests expect a +3 mixed/streak bonus rather than
the current +5, older StageDispatch tests expect pre-validation behavior,
and obsolete fork tests import symbols no longer present in the sequential
DAG baseline. They are not fixed by changing runtime policies in this patch.
