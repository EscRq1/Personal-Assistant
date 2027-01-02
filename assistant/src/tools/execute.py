import json
import time
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from resources.resource_monitor import resource_monitor
from typing import Any

from colorama import Fore

from .tool_registry import get_tool
from adaptive_routing.execution_journal import receipt_sink


# Maximum number of tool calls the model may request
# in a single generation phase.
MAX_TOOL_CALLS_PER_ITERATION = 8
MAX_PARALLEL_READS = 4
# repo_inspect invokes the same sandbox session lock; serialize until executor
# supports isolated read snapshots. Network reads and recall are independent.
PARALLEL_READ_TOOLS = frozenset({"web_call", "memory_call"})


def parse_arguments(
    raw_arguments: str,
) -> tuple[dict[str, Any], str | None]:
    """
    Parse the JSON arguments emitted by the model.

    Returns:
        ({...}, None) on success
        ({}, "error message") on failure
    """

    if not isinstance(raw_arguments, str):
        raw_arguments = str(raw_arguments or "")

    if not raw_arguments.strip():
        return {}, None

    try:
        arguments = json.loads(raw_arguments)

    except json.JSONDecodeError as exc:
        return {}, f"Invalid JSON tool arguments: {exc}"

    if not isinstance(arguments, dict):
        return {}, "Tool arguments must decode to a JSON object."

    return arguments, None


def execute_tool(
    name: str,
    arguments: dict[str, Any],
) -> str:
    """
    Execute one registered tool.

    The actual implementation lives in the registered function.
    This layer only dispatches to it and normalizes the result.
    """

    tool = get_tool(name)

    if tool is None:
        print(
            f"{Fore.RED}"
            f"[TOOL] unknown tool: {name}"
        )
        return json.dumps(
            {
                "error": f"Unknown tool: {name}"
            },
            ensure_ascii=False,
        )

    print(
        f"{Fore.MAGENTA}"
        f"[TOOL] executing: {name}"
    )

    if name != "desktop_act":
        print(f"{Fore.MAGENTA}[TOOL] arguments: {arguments}")

    try:
        result = tool(**arguments)

    except Exception as exc:
        print(
            f"{Fore.RED}"
            f"[TOOL] {name} failed: "
            f"{type(exc).__name__}: {exc}"
        )

        return json.dumps(
            {
                "error": (
                    f"{type(exc).__name__}: {exc}"
                )
            },
            ensure_ascii=False,
        )

    # Tools may directly return prepared text/JSON.
    if isinstance(result, str):
        return result

    # Otherwise serialize structured results.
    try:
        return json.dumps(
            result,
            ensure_ascii=False,
            default=str,
            separators=(",", ":") if name == "repo_inspect" else None,
        )

    except Exception as exc:
        print(
            f"{Fore.RED}"
            f"[TOOL] failed to serialize result "
            f"from {name}: {exc}"
        )

        return json.dumps(
            {
                "error": (
                    "Failed to serialize tool result: "
                    f"{type(exc).__name__}: {exc}"
                )
            },
            ensure_ascii=False,
        )


def _execute_tool_call(
    tool_call: dict,
) -> dict:
    """
    Execute one fully reconstructed OpenAI-compatible tool call.

    Returns a normalized result that can be converted into:

        {
            "role": "tool",
            "tool_call_id": "...",
            "name": "...",
            "content": "..."
        }
    """

    call_id = tool_call.get("id", "")

    function = tool_call.get("function") or {}

    name = function.get("name", "")

    raw_arguments = function.get(
        "arguments",
        "{}",
    )

    # --------------------------------------------------------
    # Validate function name.
    # --------------------------------------------------------

    if not name:
        return {
            "tool_call_id": call_id,
            "name": "",
            "content": json.dumps(
                {
                    "error": (
                        "Tool call has no function name."
                    )
                },
                ensure_ascii=False,
            ),
        }

    # --------------------------------------------------------
    # Parse arguments.
    # --------------------------------------------------------

    arguments, parse_error = parse_arguments(
        raw_arguments
    )

    if parse_error:
        print(
            f"{Fore.RED}"
            f"[TOOL] {name}: {parse_error}"
        )

        return {
            "tool_call_id": call_id,
            "name": name,
            "content": json.dumps(
                {
                    "error": parse_error
                },
                ensure_ascii=False,
            ),
        }

    # --------------------------------------------------------
    # Execute.
    # --------------------------------------------------------

    started = time.monotonic()
    identity = resource_monitor.identity()
    content = execute_tool(name, arguments)
    try:
        data = json.loads(content)
    except (ValueError, TypeError):
        data = {}
    outcome = "ok"
    if isinstance(data, dict):
        if data.get("cancelled") or data.get("status") == "cancelled":
            outcome = "cancelled"
        elif data.get("error") or data.get("exit_code", 0) not in (None, 0):
            outcome = "failed"
    resource_monitor.report("tool." + name + "_s", time.monotonic()-started, identity=identity, outcome=outcome)

    return {
        "tool_call_id": call_id,
        "name": name,
        "content": content,
    }



def execute_tool_call(tool_call):
    result = _execute_tool_call(tool_call)
    sink = receipt_sink.get()
    if sink is not None:
        sink(result)
    return result


def parallel_read_batch(batch):
    """Measure real executor overlap, never assume dispatch implies overlap."""
    identity = resource_monitor.identity()
    started = time.monotonic()
    outcomes = []
    def run(call):
        begin = time.monotonic()
        try:
            return execute_tool_call(call)
        finally:
            outcomes.append((begin, time.monotonic()))

    status = "ok"
    try:
        with ThreadPoolExecutor(max_workers=min(MAX_PARALLEL_READS, len(batch))) as pool:
            futures = [pool.submit(copy_context().run, run, item) for item in batch]
            return [future.result() for future in futures]
    except BaseException:
        status = "failed"
        raise
    finally:
        wall = time.monotonic()-started
        cumulative = sum(end-begin for begin, end in outcomes)
        points = sorted((t, delta) for begin, end in outcomes for t, delta in ((begin, 1), (end, -1)))
        active = peak = 0
        overlap = 0.0
        last = started
        for at, delta in points:
            if active >= 2:
                overlap += at-last
            active += delta
            peak = max(peak, active)
            last = at
        group = f"calls={len(batch)}"
        for name, value in (("wall_s", wall), ("cumulative_s", cumulative),
                            ("overlap_s", overlap), ("peak", peak),
                            ("overlap_fraction", overlap/wall if wall else 0)):
            resource_monitor.report("tool.parallel_reads."+name, value, identity=identity, outcome=status, group=group)
        print(f"[PARALLEL READS] calls={len(batch)} peak={peak} wall={wall:.3f}s "
              f"cumulative={cumulative:.3f}s overlap={overlap:.3f}s", flush=True)

def execute_tool_calls(
    tool_calls: list[dict],
) -> list[dict]:
    """Preserve order and barriers; parallelize only adjacent independent reads."""
    if not tool_calls:
        return []

    omitted = tool_calls[MAX_TOOL_CALLS_PER_ITERATION:]
    if len(tool_calls) > MAX_TOOL_CALLS_PER_ITERATION:
        print(
            f"{Fore.YELLOW}"
            f"[TOOL] limiting "
            f"{len(tool_calls)} calls to "
            f"{MAX_TOOL_CALLS_PER_ITERATION}"
        )

        tool_calls = tool_calls[
            :MAX_TOOL_CALLS_PER_ITERATION
        ]

    results = []

    index = 0
    while index < len(tool_calls):
        call = tool_calls[index]
        if (call.get("function") or {}).get("name") not in PARALLEL_READ_TOOLS:
            results.append(execute_tool_call(call))
            index += 1
            continue
        end = index + 1
        while end < len(tool_calls) and (tool_calls[end].get("function") or {}).get("name") in PARALLEL_READ_TOOLS:
            end += 1
        batch = tool_calls[index:end]
        if len(batch) == 1:
            results.append(execute_tool_call(call))
        else:
            results.extend(parallel_read_batch(batch))
        index = end
    for call in omitted:
        result = {"tool_call_id": call["id"], "name": call.get("function", {}).get("name", ""),
                  "content": '{"status":"not_executed","error":"batch_limit"}'}
        sink = receipt_sink.get()
        if sink is not None:
            sink(result)
        results.append(result)
    return results


def build_tool_message(
    result: dict,
) -> dict:
    """
    Convert an execution result into the OpenAI-compatible
    role='tool' message sent back to the model.
    """

    return {
        "role": "tool",
        "tool_call_id": result.get(
            "tool_call_id",
            "",
        ),
        "name": result.get(
            "name",
            "",
        ),
        "content": result.get(
            "content",
            "",
        ),
    }