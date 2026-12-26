"""Static, request-scoped tool catalogs and structural dispatch.

This module owns protocol parsing, schema validation and executor selection.
It never owns permissions, budget counters, task transitions or workspaces.
Those remain in the calling runtime and its bound executors.
"""
from copy import deepcopy
from dataclasses import dataclass, field
import json
from jsonschema import Draft7Validator


class ToolValidationError(ValueError):
    """No executor was invoked."""


def parse_arguments(raw):
    """Accept a JSON object (or an already decoded engine object)."""
    def invalid_constant(value):
        raise ToolValidationError("Non-finite JSON number")
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ToolValidationError("Duplicate JSON argument key")
            result[key] = value
        return result
    try:
        if isinstance(raw, dict):
            # Enforce the same finite JSON constraints for decoded objects.
            raw = json.dumps(raw, allow_nan=False)
        if raw is None or raw == "":
            raw = "{}"
        if not isinstance(raw, str):
            raise ToolValidationError("Tool arguments must be a JSON object")
        args = json.loads(raw, parse_constant=invalid_constant, object_pairs_hook=unique_keys)
        # Also reject numeric overflow such as 1e999.
        json.dumps(args, allow_nan=False)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ToolValidationError(f"Invalid JSON tool arguments: {exc}") from exc
    if not isinstance(args, dict):
        raise ToolValidationError("Tool arguments must decode to a JSON object")
    return args


@dataclass(frozen=True)
class Invocation:
    call_id: str
    name: str
    executor: str
    arguments: dict
    _owner: object = field(repr=False, compare=False)

    def as_call(self, *, omit=()):
        return {"id": self.call_id, "type": "function", "function": {
            "name": self.name, "arguments": json.dumps(
                {k: v for k, v in self.arguments.items() if k not in omit},
                ensure_ascii=False, allow_nan=False)}}


class ToolGateway:
    """One immutable catalog snapshot per logical turn/assignment.

    Executor labels are backend registrations, never model-supplied fields.
    A validation override is only for legacy contracts or independently
    validated partial submissions; it never changes the advertised schema.
    """
    def __init__(self, registrations=()):
        self._owner = object()
        self._schemas = {}
        self._executors = {}
        self._validators = {}
        for schemas, executor, override in registrations:
            for schema in schemas:
                fn = schema["function"]
                name = fn["name"]
                if name in self._schemas:
                    raise ValueError(f"Duplicate tool registration: {name}")
                self._schemas[name] = deepcopy(schema)
                self._executors[name] = executor
                parameters = deepcopy(fn.get("parameters", {"type": "object"}))
                if override is not None:
                    parameters = override(name, parameters)
                Draft7Validator.check_schema(parameters)
                self._validators[name] = Draft7Validator(parameters)

    def schemas(self):
        return deepcopy(list(self._schemas.values()))

    def executor(self, name):
        return self._executors.get(name)

    def prepare(self, call):
        if not isinstance(call, dict) or not isinstance(call.get("function"), dict):
            raise ToolValidationError("Malformed tool call")
        fn = call["function"]
        name = fn.get("name")
        if not isinstance(name, str) or name not in self._validators:
            raise ToolValidationError(f"Tool unavailable in this catalog: {name}")
        args = parse_arguments(fn.get("arguments", "{}"))
        error = next(self._validators[name].iter_errors(args), None)
        if error is not None:
            path = ".".join(str(x) for x in error.absolute_path) or "arguments"
            # JSON Schema errors can contain entire commands/private documents.
            # Include only the failed rule and location, not the input value.
            detail = ""
            if error.validator == "required" and isinstance(error.instance, dict):
                detail = "; missing " + ", ".join(k for k in error.validator_value if k not in error.instance)
            elif error.validator == "additionalProperties":
                detail = "; allowed fields: " + ", ".join(sorted(error.schema.get("properties", {})))
            elif error.validator in {"type", "enum", "minimum", "maximum", "minItems", "maxItems", "minLength", "maxLength"}:
                detail = "; expected " + str(error.validator_value)
            raise ToolValidationError(f"{name}: {path} violates {error.validator}{detail}")
        return Invocation(call.get("id", ""), name, self._executors[name], args, self._owner)

    def prepare_batch(self, calls, *, max_calls=None):
        if max_calls is not None and len(calls) > max_calls:
            raise ToolValidationError(f"Batch exceeds {max_calls} calls; split it")
        return [self.prepare(call) for call in calls]

    def invoke(self, invocation, executors):
        """Invoke only the executor registered for this catalog/name.

        Domain errors propagate unchanged, allowing the owner to preserve its
        existing convergence, checkpoint and repair semantics.
        """
        if invocation._owner is not self._owner or self.executor(invocation.name) != invocation.executor:
            raise ToolValidationError("Invocation does not belong to this catalog")
        handler = executors.get(invocation.executor)
        if handler is None:
            raise ToolValidationError("No executor bound for this tool")
        return handler(invocation)

    def invoke_batch(self, invocations, executors):
        if not invocations:
            return []
        executor = invocations[0].executor
        if any(inv._owner is not self._owner or inv.executor != executor or self.executor(inv.name) != executor for inv in invocations):
            raise ToolValidationError("Batch is not bound to one registered executor")
        handler = executors.get(executor)
        if handler is None:
            raise ToolValidationError("No batch executor bound")
        return handler(invocations)

    def dispatch(self, call, executors):
        return self.invoke(self.prepare(call), executors)


def main_catalog(schemas, task_names, swarm_names):
    """Bind the frozen main catalog to its three existing runtime domains."""
    return ToolGateway((
        ([schema], "task" if schema["function"]["name"] in task_names else
         "swarm" if schema["function"]["name"] in swarm_names else "ordinary", None)
        for schema in schemas
    ))

def tool_result(call_id, name, value, *, compact=False):
    return {"tool_call_id": call_id, "name": name,
            "content": value if isinstance(value, str) else json.dumps(
                value, ensure_ascii=False, default=str,
                separators=(",", ":") if compact else None)}
