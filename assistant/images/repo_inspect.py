"""Read-only syntax navigation. Run inside the sandbox, rooted at its working directory."""
import json
import os
import sys
from pathlib import Path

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


def parser_for(lang):
    from tree_sitter import Language, Parser
    module = __import__("tree_sitter_" + ("typescript" if lang == "tsx" else lang))
    attr = "language_" + lang if lang in ("typescript", "tsx") else "language"
    return Parser(Language(getattr(module, attr)()))


def text(node):
    return node.text[:180].decode("utf8", "replace") if node else ""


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


def syntax(parser, data, op, query, stats):
    root = parser.parse(data).root_node
    if root.has_error:
        stats["partial_parses"] += 1
    stack = [(root, ())]
    while stack:
        node, scope = stack.pop()
        name = definition(node)
        if name:
            scope += (name,)
        if name and (op == "outline" or (op == "definition" and name == query)):
            yield [node.start_point.row+1, node.end_point.row+1, ".".join(scope)]
        if op == "imports" and node.type in IMPORTS:
            yield [node.start_point.row+1, text(node)]
        if op == "references" and node.type in IDENTS and text(node) == query:
            yield [node.start_point.row+1, node.start_point.column+1, ".".join(scope)]
        if node.type in ("call", "call_expression") and op in ("callers", "callees"):
            fn = node.child_by_field_name("function")
            target = text(fn)
            leaf = (fn.child_by_field_name("attribute") or fn.child_by_field_name("property")
                    or fn.child_by_field_name("field") or fn.child_by_field_name("name")) if fn else None
            if ((op == "callers" and text(leaf or fn) == query)
                    or (op == "callees" and scope and scope[-1] == query)):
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


def scan(path, op, query, stats):
    parsers = {}
    remaining = 64 * 1024**2
    for p in files(path, stats):
        if stats["files"] >= 10000:
            stats["scan_limit"] = True
            return
        stats["files"] += 1
        if op == "tree":
            yield [str(p)]
            continue
        lang = GRAMMARS.get(p.suffix.lower()[1:])
        if not lang and op not in ("search", "read"):
            stats["skipped"] += 1
            continue
        try:
            with p.open("rb") as stream:
                data = stream.read(2 * 1024**2 + 1)
            remaining -= len(data)
            if remaining < 0:
                stats["scan_limit"] = True
                return
            if len(data) > 2 * 1024**2 or b"\0" in data:
                stats["skipped"] += 1
                continue
            if op in ("read", "search"):
                for i, line in enumerate(data.decode("utf8", "replace").splitlines(), 1):
                    pos = 0 if op == "read" else line.find(query)
                    if pos >= 0:
                        start = max(0, pos-60)
                        yield [str(p), i, ("…" if start else "") + line[start:start+400]
                               + ("…" if len(line)>start+400 else "")]
            else:
                if query and op in ("definition", "references", "callers", "callees") and query.encode() not in data:
                    continue
                if lang not in parsers:
                    parsers[lang] = parser_for(lang)
                for row in syntax(parsers[lang], data, op, query, stats):
                    yield [str(p), *row]
        except OSError:
            stats["skipped"] += 1


def inspect(args):
    path = Path(args.get("path", "."))
    op = args["operation"]
    if path.is_absolute() or ".." in path.parts or any(p.is_symlink() for p in [path, *path.parents]):
        return {"error": "Use a relative path without links"}
    if not (path.is_file() or path.is_dir()) or (op == "read" and not path.is_file()):
        return {"error": "Missing path or read requires a file"}
    offset = args.get("offset", 0)
    rows = []
    result = dict(operation=op, rows=rows, next_offset=None, files=0, skipped=0,
                  partial_parses=0, scan_limit=False)
    if op == "read":
        result["path"] = str(path)
    for i, row in enumerate(scan(path, op, args.get("query", ""), result)):
        if i < offset:
            continue
        if len(rows) >= args.get("limit", 20):
            result["next_offset"] = i
            break
        rows.append(row[1:] if op == "read" else row)
        if len(json.dumps(result).encode()) > 3200:
            rows.pop()
            if rows:
                result["next_offset"] = i
            else:
                result["error"] = "Result too long. Narrow the path."
            break
    return result


if __name__ == "__main__":
    print(json.dumps(inspect(json.loads(sys.argv[1]))))
