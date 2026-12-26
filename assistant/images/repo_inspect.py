"""Read-only syntax navigation. Run inside the sandbox, rooted at its working directory."""
import json
import os
import sys
from pathlib import Path
from functools import lru_cache

MAX_SCAN_BYTES = 64 * 1024**2
MAX_SCAN_FILES = 10000
MAX_SOURCE_FILE_BYTES = 2 * 1024**2
MAX_BATCH_ITEMS = 6
SYMBOL_PREVIEW_BYTES = 180
LINE_PREVIEW_CHARS = 400
PARSER_CACHE_SIZE = 6

SKIP = {".git", ".venv", "node_modules", "__pycache__", ".pytest_cache", "dist", "build", "target"}
GRAMMARS = {ext: lang for lang, exts in {
    "python": "py pyi", "javascript": "js jsx mjs cjs", "typescript": "ts mts cts",
    "tsx": "tsx", "c": "c", "cpp": "cpp cc cxx h hpp hh cu cuh"
}.items() for ext in exts.split()}
DEFS = {"class_definition", "function_definition", "class_declaration", "function_declaration",
        "method_definition", "method_signature", "interface_declaration", "type_alias_declaration",
        "class_specifier", "struct_specifier", "generator_function_declaration"}
IMPORTS = {"import_statement", "import_from_statement", "preproc_include"}
IDENTS = {"identifier", "property_identifier", "field_identifier", "type_identifier"}


@lru_cache(maxsize=PARSER_CACHE_SIZE)
def parser_for(lang):
    from tree_sitter import Language, Parser
    module = __import__("tree_sitter_" + ("typescript" if lang == "tsx" else lang))
    attr = "language_" + lang if lang in ("typescript", "tsx") else "language"
    return Parser(Language(getattr(module, attr)()))


# Syntax-only hints. Keep the list conservative and make every omission reversible.
COMMON_TARGETS = {
    "python": {"print", "len", "str", "int", "bool", "float", "list", "dict", "set",
               "tuple", "range", "enumerate", "isinstance", "json.loads", "json.dumps"},
    "javascript": {"console.log", "console.debug", "JSON.parse", "JSON.stringify"},
    "c": {"printf", "fprintf", "puts"},
}

COMMON_METHODS = {
    "python": {"append", "extend", "join", "strip", "lower", "upper", "split"},
    "javascript": {"push", "join", "trim", "toLowerCase", "toUpperCase"},
}

PAGE_BYTES = 8_000

SOURCE_BYTES = 12_000

BATCH_BYTES = 24_000


def text(node):
    return node.text[:SYMBOL_PREVIEW_BYTES].decode("utf8", "replace") if node else ""


def definition(node):
    if node.type == "variable_declarator":
        value = node.child_by_field_name("value")
        if not value or value.type not in ("arrow_function", "function_expression"):
            return ""
    elif node.type not in DEFS:
        return ""
    name = node.child_by_field_name("name") or node.child_by_field_name("declarator")
    while name and name.type not in IDENTS:
        name = name.child_by_field_name("declarator") or name.child_by_field_name("name")
    return text(name)


def common_call(lang, target, short):
    if lang in ("typescript", "tsx"):
        lang = "javascript"
    elif lang == "cpp":
        lang = "c"
    if target in COMMON_TARGETS.get(lang, ()):
        return True
    if target.startswith(("self.", "cls.", "super().", "this.", "super.")):
        return False
    return target.endswith("." + short) and short in COMMON_METHODS.get(lang, ())


def syntax(session, args, stats, lang, source_budget):
    op, query = args["operation"], args.get("query", "")
    exclude = set(args.get("exclude_calls", []))
    focused = args.get("callee_filter", "focused") == "focused"
    root = session.root
    if root.has_error:
        stats["partial_parses"] += 1
    stack = [(root, ())]
    while stack:
        node, scope = stack.pop()
        name = definition(node)
        if name:
            scope += (name,)
        if name and (op == "outline" or (op == "definition" and name == query)):
            row = [node.start_point.row+1, node.end_point.row+1, ".".join(scope)]
            if source_budget is not None:
                row.append(preview(session.data, node, source_budget - len(encode(row))))
            yield row
        if op == "imports" and node.type in IMPORTS:
            yield [node.start_point.row+1, text(node)]
        if op == "references" and node.type in IDENTS and text(node) == query:
            yield [node.start_point.row+1, node.start_point.column+1, ".".join(scope)]
        if node.type in ("call", "call_expression") and op in ("callers", "callees"):
            fn = node.child_by_field_name("function")
            target = text(fn)
            leaf = (fn.child_by_field_name("attribute") or fn.child_by_field_name("property")
                    or fn.child_by_field_name("field") or fn.child_by_field_name("name")) if fn else None
            short = text(leaf or fn)
            matches = (op == "callers" and short == query) or (
                op == "callees" and scope and scope[-1] == query)
            if matches:
                if op == "callees" and (target in exclude or short in exclude
                                        or (focused and common_call(lang, target, short))):
                    stats["filtered"] += 1
                else:
                    yield [node.start_point.row+1, ".".join(scope) or "<module>", target]
        stack.extend((child, scope) for child in reversed(node.named_children))


def files(path, stats):
    if path.is_file():
        yield path
        return
    def failed(_):
        stats["skipped"] += 1
    for base, dirs, names in os.walk(path, onerror=failed):
        dirs[:] = sorted(d for d in dirs if d not in SKIP and not (Path(base)/d).is_symlink())
        for name in sorted(names):
            p = Path(base)/name
            if not p.is_symlink() and p.is_file():
                yield p


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


class Scan:
    """One invocation. Reuse the last file and tree for adjacent queries."""
    def __init__(self):
        self.remaining = MAX_SCAN_BYTES
        self.files_left = MAX_SCAN_FILES
        self.path = self.data = self.root = None

    def load(self, path):
        if self.path != path:
            with path.open("rb") as stream:
                data = stream.read(min(self.remaining, MAX_SOURCE_FILE_BYTES) + 1)
            self.path, self.data, self.root = path, data, None
            self.remaining -= len(data)
        return self.data


def preview(data, node, budget):
    # Return full lines so read_offset can resume a clipped definition.
    start = node.start_byte - node.start_point.column
    offset = node.start_point.row
    lines = []
    while offset <= node.end_point.row:
        end = data.find(b"\n", start)
        if end == -1:
            end = len(data)
        if end - start > budget:
            break
        line = data[start:end].decode("utf8", "replace")
        budget -= len(encode(line))
        if budget < 0:
            break
        lines.append(line)
        start = end + 1
        offset += 1
    return {"source": "\n".join(lines), "read_offset": offset if offset <= node.end_point.row else None}


def scan(path, args, stats, session, budget):
    op, query = args["operation"], args.get("query", "")
    for p in files(path, stats):
        if session.files_left <= 0 or session.remaining < 0:
            stats["scan_limit"] = True
            return
        session.files_left -= 1
        stats["files"] += 1
        if op == "tree":
            yield [str(p)]
            continue
        lang = GRAMMARS.get(p.suffix.lower()[1:])
        reason = None
        if not lang and op not in ("search", "read"):
            reason = "Unsupported file type for syntax queries"
        else:
            try:
                data = session.load(p)
            except OSError:
                reason = "File could not be read"
            else:
                if session.remaining < 0:
                    stats["scan_limit"] = True
                    return
                if len(data) > MAX_SOURCE_FILE_BYTES:
                    reason = "File exceeds 2 MiB"
                elif b"\0" in data:
                    reason = "Binary file"
        if reason:
            stats["skipped"] += 1
            if p == path:
                stats["error"] = reason
            continue
        if op in ("read", "search"):
            # Match Tree-sitter line numbers even when text contains form-feed characters.
            lines = data.decode("utf8", "replace").removesuffix("\n").split("\n") if data else ()
            for i, line in enumerate(lines, 1):
                line = line.removesuffix("\r")
                pos = 0 if op == "read" else line.find(query)
                if pos >= 0:
                    start = max(0, pos-60)
                    yield [str(p), i, ("…" if start else "") + line[start:start+LINE_PREVIEW_CHARS]
                           + ("…" if len(line)>start+LINE_PREVIEW_CHARS else "")]
        else:
            if op in ("definition", "references", "callers", "callees") and query.encode() not in data:
                continue
            if session.root is None:
                session.root = parser_for(lang).parse(data).root_node
            source_budget = budget - 320 - len(encode(str(p))) if args.get("include_source") else None
            for row in syntax(session, args, stats, lang, source_budget):
                yield [str(p), *row]


def inspect_one(args, session, budget):
    path = Path(args.get("path", "."))
    op = args["operation"]
    if path.is_absolute() or ".." in path.parts or any(p.is_symlink() for p in [path, *path.parents]):
        return {"error": "Use a relative path without links"}
    try:
        if not path.exists():
            return {"error": "Path not found. Check spelling and extract archives first."}
        if op == "read" and not path.is_file():
            return {"error": "read requires a file, received a directory or special path"}
        if not (path.is_file() or path.is_dir()):
            return {"error": "Expected a regular file or directory"}
    except OSError:
        return {"error": "Cannot access path. Check name length and permissions."}
    offset = args.get("offset", 0)
    rows = []
    result = dict(operation=op, rows=rows, next_offset=None, files=0, skipped=0,
                  partial_parses=0, scan_limit=False)
    if op == "callees":
        result["callee_filter"] = args.get("callee_filter", "focused")
        result["filtered"] = 0
    if op == "read":
        result["path"] = str(path)
    for i, row in enumerate(scan(path, args, result, session, budget)):
        if i < offset:
            continue
        if len(rows) >= args.get("limit", 50):
            result["next_offset"] = i
            break
        rows.append(row[1:] if op == "read" else row)
        if len(encode(result)) > budget - 32:
            rows.pop()
            if rows:
                result["next_offset"] = i
            else:
                result["error"] = "Row too long. Retry individually or narrow the path."
            break
    if len(encode(result)) > budget:
        return {"error": "Result exceeds budget. Retry individually with a shorter path."}
    return result


def inspect(args):
    session = Scan()
    if args["operation"] != "batch":
        return inspect_one(args, session, SOURCE_BYTES if args.get("include_source") else PAGE_BYTES)
    items = args["operations"]
    if not 1 <= len(items) <= MAX_BATCH_ITEMS:
        return {"error": "Expected 1 to 6 operations"}
    results = []
    response = {"operation": "batch", "results": results}
    for i, item in enumerate(items):
        # Reserve a fair share for each remaining lookup. Pass unused space forward.
        budget = (BATCH_BYTES - len(encode(response))) // (len(items) - i) - 1
        results.append(inspect_one(item, session, budget))
    return response


if __name__ == "__main__":
    sys.stdout.buffer.write(encode(inspect(json.loads(sys.argv[1]))))
