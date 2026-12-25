"""Cheap, non-executing shell/Python intent hints for adaptive routing only.

This is deliberately not a shell interpreter or a security boundary. Unknown
commands receive a weak score and never qualify for the mixed-intent bonus.
"""
import ast
import re
import shlex
from pathlib import PurePosixPath

WEIGHTS = {"inspection": 1, "modification": 3, "verification": 2,
           "unknown": 1, "neutral": 0}

_READ = {"rg", "grep", "egrep", "fgrep", "ls", "cat", "head", "tail", "nl", "wc",
         "stat", "file", "du", "df", "pwd", "tree", "readlink", "realpath",
         "which", "whereis", "type", "sort", "uniq", "cut", "tr", "strings",
         "diff", "cmp", "od", "xxd", "hexdump", "less", "more", "basename", "dirname",
         "sha256sum", "md5sum", "git"}
_WRITE = {"apply_patch", "patch", "touch", "mkdir", "rmdir", "rm", "mv", "cp",
          "install", "ln", "chmod", "chown", "truncate", "tee", "dd", "rsync"}
_VERIFY = {"make", "gmake", "cmake", "ninja", "gcc", "g++", "cc", "c++", "clang",
           "clang++", "javac", "rustc", "tsc", "pytest", "tox", "nox", "meson"}
_NEUTRAL = {"cd", "pushd", "popd", "set", "export", "unset", "true", "false", ":"}
_GIT_READ = {"status", "log", "show", "diff", "ls-files", "ls-tree", "rev-parse",
             "rev-list", "grep", "blame", "describe", "cat-file", "shortlog"}
_GIT_WRITE = {"add", "rm", "mv", "apply", "commit", "checkout", "switch", "reset",
              "restore", "merge", "rebase", "init", "clone", "clean", "stash",
              "cherry-pick", "revert", "fetch", "pull", "push"}
_PY_WRITE = {"write_text", "write_bytes", "writelines", "unlink", "rename", "replace",
             "mkdir", "rmdir", "touch", "chmod", "symlink_to", "hardlink_to", "remove",
             "makedirs", "rmtree", "copyfile", "copytree", "move"}
_PY_READ = {"read_text", "read_bytes", "read", "readlines", "iterdir", "glob", "rglob",
            "listdir", "scandir", "stat", "exists", "is_file", "is_dir", "walk",
            "getsource", "getfile"}


def _combine(kinds):
    # A call contributes only one base weight. A compound edit is not disguised
    # as inspection just because it begins with a read.
    for kind in ("modification", "verification", "inspection", "unknown"):
        if kind in kinds:
            return kind
    return "unknown"


def _python_intent(source):
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return "unknown"
    read = False
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        name = fn.attr if isinstance(fn, ast.Attribute) else fn.id if isinstance(fn, ast.Name) else ""
        if name == "open":
            # builtins.open(path, mode) vs Path.open(mode)
            mode_index = 0 if isinstance(fn, ast.Attribute) and not (
                isinstance(fn.value, ast.Name) and fn.value.id in {"io", "os", "builtins"}) else 1
            mode = next((kw.value for kw in node.keywords if kw.arg == "mode"), None)
            if mode is None and len(node.args) > mode_index:
                mode = node.args[mode_index]
            if isinstance(mode, ast.Constant) and isinstance(mode.value, str):
                if any(c in mode.value for c in "wax+"):
                    return "modification"
                read = True
            elif mode is None:
                read = True
        elif name in _PY_WRITE:
            # str.replace is a common read-only inspection operation; only
            # recognize Path.replace when it is clearly a filesystem call.
            if name != "replace" or (isinstance(fn, ast.Attribute) and (
                    (isinstance(fn.value, ast.Name) and fn.value.id == "os") or
                    (isinstance(fn.value, ast.Call) and isinstance(fn.value.func, ast.Name)
                     and fn.value.func.id == "Path"))):
                return "modification"
        elif name in _PY_READ:
            read = True
        elif name == "write" and not (isinstance(fn, ast.Attribute)
                and isinstance(fn.value, ast.Attribute) and fn.value.attr in {"stdout", "stderr"}):
            return "modification"
    return "inspection" if read else "unknown"


def _segment_intent(words):
    if not words:
        return "neutral"
    # File-producing redirections, except common descriptor duplication or /dev/null.
    writes_redirect = False
    for i, word in enumerate(words):
        if word in {">", ">>", ">|", "&>", "&>>", ">&"}:
            target = words[i + 1] if i + 1 < len(words) else ""
            if target != "/dev/null" and not (word == ">&" and target.isdecimal()):
                writes_redirect = True
    # Strip common leading assignments and wrappers without interpreting substitutions.
    while words and (re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", words[0]) or words[0] in {"env", "time", "command"}):
        words = words[1:]
    if not words:
        return "neutral"
    name = PurePosixPath(words[0]).name
    args = words[1:]
    if name in _VERIFY or (name in {"go", "cargo", "npm", "pnpm", "yarn", "bun", "dotnet", "gradle", "mvn"}
                          and any(a in {"build", "test", "check", "compile", "lint", "run", "verify", "typecheck"} for a in args)):
        return "verification"
    if name.startswith("python") and "-m" in args:
        pos = args.index("-m")
        if pos + 1 < len(args) and args[pos + 1] in {"pytest", "unittest", "compileall", "py_compile", "ruff", "mypy"}:
            return "verification"
    if writes_redirect:
        return "modification"
    if name in _NEUTRAL:
        return "neutral"
    if name in _WRITE:
        return "modification"
    if name in {"npm", "pnpm", "yarn", "bun", "pip", "pip3"} and any(a in {"install", "add", "remove", "uninstall", "update"} for a in args):
        return "modification"
    if name == "git":
        while args and args[0].startswith("-"):
            option = args.pop(0)
            if option in {"-C", "-c", "--git-dir", "--work-tree"} and args:
                args.pop(0)
        if args and args[0] == "apply" and "--check" in args:
            return "verification"
        if args and (args[0] in _GIT_WRITE or any(a.startswith("--output") for a in args)):
            return "modification"
        if args and (args[0] in _GIT_READ or args == ["branch"]):
            return "inspection"
        return "unknown"
    if name == "sed":
        return "modification" if any(a == "--in-place" or a.startswith("--in-place=") or
                    re.match(r"^-[A-Za-z]*i", a) for a in args) else "inspection"
    if name == "find":
        return "modification" if "-delete" in args else "unknown" if any(a in {"-exec", "-execdir", "-ok", "-okdir", "-fprint", "-fprintf", "-fls"} for a in args) else "inspection"
    if name == "sort" and any(a in {"-o", "--output"} or a.startswith(("--output=", "-o")) for a in args):
        return "modification"
    if name in _READ:
        return "inspection"
    if name.startswith("python"):
        if "-c" in args:
            pos = args.index("-c")
            return _python_intent(args[pos + 1]) if pos + 1 < len(args) else "unknown"
        if "-m" in args:
            pos = args.index("-m")
            if pos + 1 < len(args):
                module = args[pos + 1]
                if module == "pip" and any(a in {"install", "uninstall"} for a in args[pos + 2:]):
                    return "modification"
        return "unknown"
    return "unknown"


def shell_intent(command):
    if not isinstance(command, str) or not command.strip():
        return "unknown"
    # Common Python heredoc: parse only its literal source, not shell text.
    heredoc = re.fullmatch(
        r"\s*(?:[\w./-]+/)?python(?:[\d.]*)\s+-\s+<<-?\s*['\"]?([A-Za-z_][A-Za-z0-9_]*)['\"]?\s*\n(.*?)\n\s*\1\s*",
        command, re.S)
    if heredoc:
        return _python_intent(heredoc.group(2))
    try:
        lexer = shlex.shlex(command.replace("\\\n", ""), posix=True, punctuation_chars=";&|<>\n")
        lexer.whitespace_split = True
        # Treat newline as a separator rather than silently joining commands.
        lexer.whitespace = " \t\r"
        tokens = list(lexer)
    except (ValueError, RecursionError):
        return "unknown"
    kinds, segment = [], []
    for token in tokens:
        if token and all(c in ";&|\n" for c in token):
            kinds.append(_segment_intent(segment))
            segment = []
        else:
            segment.append(token)
    kinds.append(_segment_intent(segment))
    return _combine(kinds)


def routing_intent(name, args):
    if name == "repo_inspect":
        return "inspection"
    if name in {"sandbox_exec", "swarm_exec"}:
        return shell_intent(args.get("command"))
    return "neutral"
