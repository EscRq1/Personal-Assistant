"""Translate bounded repository requests into a sandbox command."""
import json
import shlex

# Module policy and limits (preserve defaults unless intentionally tuning).
MAX_REPO_PATH_BYTES = 512
MAX_EXCLUDED_CALLS = 16
MAX_EXCLUDED_CALL_CHARS = 80

OPS = ("tree", "read", "search", "outline", "definition", "references", "callers", "callees", "imports")
MAX_BATCH = 6
FIELDS = {
    "operation": {"type": "string", "enum": list(OPS)},
    "path": {"type": "string", "description": "Workspace-relative path, default ."},
    "query": {"type": "string", "description": "Literal for search, bare name for symbol queries."},
    "offset": {"type": "integer", "minimum": 0, "maximum": 10**9,
               "description": "Rows to skip (read starts at offset + 1)."},
    "limit": {"type": "integer", "minimum": 1, "maximum": 100},
    "include_source": {"type": "boolean", "description": "Definition body with read_offset to resume via read."},
    "callee_filter": {"type": "string", "enum": ["focused", "all"],
                      "description": "Callees: focused hides common names. Use all for completeness."},
    "exclude_calls": {"type": "array", "maxItems": MAX_EXCLUDED_CALLS, "items": {"type": "string", "maxLength": MAX_EXCLUDED_CALL_CHARS},
                      "description": "Callees to omit by target (json.loads) or name (append)."},
}
SINGLE = {"type": "object", "required": ["operation"], "additionalProperties": False, "properties": FIELDS}
REPO_SCHEMA = {"type": "function", "function": {
    "name": "repo_inspect",
    "description": (
        "Inspect the original workspace without executing code. read requires a file. Syntax matches (Python, "
        "JS/JSX, TS/TSX, C/C++) need source verification. For up to six lookups use "
        '{"operation":"batch","path":"main.py","operations":[{"operation":"outline"},'
        '{"operation":"read","offset":40,"limit":10}]}. '
        "Items override shared path, query, offset and limit. Default 50 rows. Continue with next_offset."
    ),
    # The registry appends a UI summary only to the outer required list.
    "parameters": {**SINGLE, "required": ["operation"], "properties": {
        **FIELDS, "operation": {"type": "string", "enum": [*OPS, "batch"]},
        "operations": {"type": "array", "minItems": 1, "maxItems": MAX_BATCH, "items": SINGLE},
    }},
}}


def validate_one(args):
    if not isinstance(args, dict) or set(args) - FIELDS.keys():
        raise ValueError("Expected one inspection object with supported fields")
    op = args.get("operation")
    if op not in OPS:
        raise ValueError("Unknown operation or nested batch")
    path, query = args.get("path", "."), args.get("query", "")
    for value in (path, query):
        if not isinstance(value, str) or len(value.encode()) > MAX_REPO_PATH_BYTES or "\x00" in value:
            raise ValueError("Expected text up to 512 bytes")
    if not path or path.startswith("/") or ".." in path.split("/"):
        raise ValueError("Use a relative workspace path without ..")
    if op == "read" and path == ".":
        raise ValueError("read requires a file path")
    if op in ("search", "definition", "references", "callers", "callees") and not query.strip():
        raise ValueError("A query is required")
    for key, minimum, maximum in (("offset", 0, 10**9), ("limit", 1, 100)):
        if key in args and (type(args[key]) is not int or not minimum <= args[key] <= maximum):
            raise ValueError(f"{key} must be an integer from {minimum} to {maximum}")
    if "include_source" in args and (op != "definition" or type(args["include_source"]) is not bool):
        raise ValueError("include_source is a boolean for definition only")
    if "callee_filter" in args and (op != "callees" or args["callee_filter"] not in ("focused", "all")):
        raise ValueError("callee_filter must be focused or all for callees")
    if "exclude_calls" in args:
        names = args["exclude_calls"]
        if (op != "callees" or not isinstance(names, list) or len(names) > MAX_EXCLUDED_CALLS
                or any(not isinstance(n, str) or not 1 <= len(n) <= MAX_EXCLUDED_CALL_CHARS for n in names)):
            raise ValueError("callees accepts up to 16 exclude_calls names of 1–80 characters")


def aliases(obj, canonical, *alternatives):
    """Collapse equivalent names without silently resolving conflicts."""
    for key in alternatives:
        if key in obj:
            if canonical in obj:
                raise ValueError(f"Use only {canonical}, not both {canonical} and {key}")
            obj[canonical] = obj.pop(key)


def normalize(args):
    if not isinstance(args, dict):
        raise ValueError("Expected an inspection object")
    args = args.copy()
    aliases(args, "operation", "action", "op")
    aliases(args, "operations", "items", "queries", "requests", "batch")
    if "operations" in args:
        args.setdefault("operation", "batch")
    if args.get("operation") != "batch":
        validate_one(args)
        return args

    items = args.pop("operations", None)
    args.pop("operation")
    unknown = set(args) - {"path", "query", "offset", "limit"}
    if unknown:
        raise ValueError(f"Move {', '.join(sorted(unknown))} inside individual operations")
    # Check shared fields even when every item overrides them.
    validate_one({"operation": "tree", **args})
    if isinstance(items, str):
        try:
            items = json.loads(items)
        except (ValueError, RecursionError) as exc:
            raise ValueError("operations must be a JSON array of inspection objects") from exc
    if isinstance(items, dict):
        items = [items]
    if not isinstance(items, list) or not 1 <= len(items) <= MAX_BATCH:
        raise ValueError('Expected 1–6 items, e.g. {"operation":"batch","operations":[{"operation":"tree"}]}')
    normalized = []
    for index, item in enumerate(items):
        try:
            if not isinstance(item, dict):
                raise ValueError('Expected an object such as {"operation":"outline","path":"main.py"}')
            item = item.copy()
            aliases(item, "operation", "action", "op")
            if "operation" not in item:
                raise ValueError("Missing operation")
            merged = {**args, **item}
            validate_one(merged)
            normalized.append(merged)
        except ValueError as exc:
            raise ValueError(f"operations[{index}] {exc}") from exc
    return {"operation": "batch", "operations": normalized}


def repo_command(args):
    payload = json.dumps(normalize(args), ensure_ascii=False, separators=(",", ":"))
    return "/usr/local/bin/python -I /opt/repo_inspect.py " + shlex.quote(payload)
