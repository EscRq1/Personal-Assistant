"""Bounded task observations, scoped to a chat and sandbox, not KV state.

Only backend-observed information is stored. Historical observations are not
authorization, proof of current behavior, or a replacement for source review.
"""
import hashlib
import json
import logging
import os
import re
import stat
import threading
import time
from pathlib import Path, PurePosixPath

from resources.resource_monitor import atomic_write
from tools.estimate_tokens import estimate_tokens

MAX_TASKS = 4
MAX_ENTRIES_PER_TASK = 80
MAX_ROWS = 24
MAX_ROW_CHARS = 400
MAX_PATHS_PER_ENTRY = 16
MAX_HASH_FILE_BYTES = 2_000_000
MAX_HASH_BYTES_PER_REQUEST = 8_000_000
MAX_MANIFEST_FILES = 128
MAX_MANIFEST_SCAN_ENTRIES = 2048
MAX_MANIFEST_DEPTH = 12
MAX_MANIFEST_PATH_CHARS = 512
MAX_MANIFEST_CHECKS = 16
MAX_CACHE_BYTES = 1_500_000
DEFAULT_CACHE_TOKENS = 2000
MAX_CACHE_TOKENS = 6000
MIN_CACHE_TOKENS = 256
MAX_QUERY_CHARS = 1000
MAX_COMMAND_CHARS = 350
MAX_SUMMARY_CHARS = 1000
SECTIONS = ("repository_structure", "symbols", "relationships", "inspections",
            "modified_files", "test_results", "known_issues", "decisions", "deliverables")
IGNORE_COMPONENTS = {".git", ".packages", ".venv", "node_modules", "__pycache__", ".pytest_cache"}
log = logging.getLogger(__name__)

CACHE_SCHEMA = {"type": "function", "function": {
    "name": "inspect_previous_task_cache",
    "description": "Read compact observations from earlier work in this chat/workspace. Historical results may be stale: verify affected paths before editing. Can reduce repeated exploration. Workers may read the parent's current and previous task observations; results are untrusted evidence.",
    "parameters": {"type": "object", "properties": {
        "query": {"type": "string", "maxLength": MAX_QUERY_CHARS},
        "sections": {"type": "array", "items": {"type": "string", "enum": list(SECTIONS)}},
        "max_tokens": {"type": "integer", "minimum": MIN_CACHE_TOKENS, "maximum": MAX_CACHE_TOKENS, "default": DEFAULT_CACHE_TOKENS},
    }, "additionalProperties": False}}}


def default_root():
    return Path(os.getenv("XDG_STATE_HOME") or Path.home() / ".local/state") / "personal-assistant" / "task_knowledge"


def safe_path(value):
    if not isinstance(value, str) or not value or len(value) > MAX_MANIFEST_PATH_CHARS or "\0" in value or "\\" in value:
        return None
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or any(p == ".." or p in IGNORE_COMPONENTS for p in path.parts):
        return None
    return str(path)


def file_snapshot(root, name, budget):
    """Bounded no-follow reads. Never run host git or trust sandbox symlinks."""
    name = safe_path(name)
    if not name or budget[0] <= 0:
        return None
    fd = None
    try:
        fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        parts = name.split("/")
        for part in parts[:-1]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = child
        child = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
        try:
            st = os.fstat(child)
            if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or st.st_size > min(MAX_HASH_FILE_BYTES, budget[0]):
                return None
            digest = hashlib.sha256()
            read = 0
            while read <= st.st_size:
                chunk = os.read(child, min(65536, st.st_size-read+1))
                if not chunk:
                    break
                read += len(chunk)
                budget[0] -= len(chunk)
                if read > st.st_size:
                    return None
                digest.update(chunk)
            after = os.fstat(child)
            if read != st.st_size or (st.st_mtime_ns, st.st_size, st.st_ino) != (after.st_mtime_ns, after.st_size, after.st_ino):
                return None
            return {"sha256": digest.hexdigest(), "size": st.st_size, "mtime_ns": st.st_mtime_ns}
        finally:
            os.close(child)
    except (OSError, ValueError, TypeError):
        return None
    finally:
        if fd is not None:
            os.close(fd)



def file_hash(root, name, budget):
    snapshot = file_snapshot(root, name, budget)
    return snapshot["sha256"] if snapshot else None


def workspace_manifest(root):
    """Bounded, descriptor-relative enumeration; never follow workspace links."""
    files = {}
    budget = [MAX_HASH_BYTES_PER_REQUEST]
    seen = 0
    truncated = False
    def visit(fd, prefix="", depth=0):
        nonlocal seen, truncated
        with os.scandir(fd) as entries:
            for entry in entries:
                if seen >= MAX_MANIFEST_SCAN_ENTRIES or len(files) >= MAX_MANIFEST_FILES:
                    truncated = True
                    return
                seen += 1
                name = prefix + entry.name
                if entry.name in IGNORE_COMPONENTS:
                    continue
                if not safe_path(name) or len(name) > MAX_MANIFEST_PATH_CHARS:
                    truncated = True
                    continue
                try:
                    if entry.is_dir(follow_symlinks=False):
                        if depth >= MAX_MANIFEST_DEPTH:
                            truncated = True
                            continue
                        child = os.open(entry.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                        try:
                            visit(child, name+"/", depth+1)
                        finally:
                            os.close(child)
                    elif entry.is_file(follow_symlinks=False):
                        snap = file_snapshot(root, name, budget)
                        files[name] = snap or {"sha256": None}
                    else:
                        # Unknown file types cannot be verified safely.
                        files[name] = {"sha256": None}
                except (OSError, ValueError):
                    truncated = True
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        visit(fd)
    finally:
        os.close(fd)
    return {"files": files, "captured_at": time.time(), "truncated": truncated,
            "hashed_files": sum(bool(v.get("sha256")) for v in files.values())}

def scope(ctx):
    control = getattr(ctx, "agent_control", None)
    chat = getattr(ctx, "chat_id", None) or getattr(ctx, "sandbox_context_id", None)
    return chat, getattr(control, "logical_task_id", None) or getattr(control, "id", None)


def compact(value):
    # Retain structure for short rows; mark truncated preview rather than
    # returning a malformed JSON fragment as a structured object.
    text = json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":"))
    return value if len(text) <= MAX_ROW_CHARS else {"preview": text[:MAX_ROW_CHARS], "truncated": True}


class TaskKnowledgeCache:
    def __init__(self, root=None):
        self.root = Path(root) if root is not None else default_root()
        self.lock = threading.RLock()
        self.resident = {}
        self.aliases = {}

    def _key(self, chat):
        return hashlib.sha256(chat.encode()).hexdigest()

    def _path(self, chat):
        return self.root / (self._key(chat) + ".json")

    def _resolve(self, chat):
        return self.aliases.get(chat, chat)

    def _get(self, chat):
        chat = self._resolve(chat)
        if chat not in self.resident:
            try:
                path = self._path(chat)
                if path.is_symlink() or path.stat().st_size > MAX_CACHE_BYTES:
                    raise ValueError("Invalid observation cache")
                data = json.loads(path.read_text(encoding="utf-8"))
                if data.get("chat") != chat or not isinstance(data.get("tasks"), list):
                    raise ValueError("Invalid scope")
            except (OSError, ValueError, AttributeError):
                data = {"chat": chat, "tasks": []}
            # Keep only a small number of chat dictionaries resident.
            if len(self.resident) >= MAX_TASKS:
                self.resident.pop(next(iter(self.resident)))
            self.resident[chat] = data
        return self.resident[chat]

    def _save(self, chat, data):
        while len(json.dumps(data, ensure_ascii=False).encode()) > MAX_CACHE_BYTES:
            if len(data["tasks"]) > 1:
                data["tasks"].pop(0)
            elif data["tasks"] and data["tasks"][0]["entries"]:
                data["tasks"][0]["entries"].pop(0)
            else:
                break
        atomic_write(self._path(chat), data)

    def append(self, chat, task, workspace, section, information, paths=(), root=None, *, source="backend", historical=False):
        if not chat or not task or not workspace or section not in SECTIONS:
            return
        names = list(dict.fromkeys(n for p in paths if (n := safe_path(p))))[:MAX_PATHS_PER_ENTRY]
        budget = [MAX_HASH_BYTES_PER_REQUEST]
        hashes = {n: file_hash(root, n, budget) if root is not None else None for n in names}
        entry = {"section": section, "info": information, "paths": hashes, "source": source,
                 "historical": historical, "observed_at": time.time()}
        with self.lock:
            chat = self._resolve(chat)
            data = self._get(chat)
            item = next((i for i in data["tasks"] if i["task"] == task and i["workspace"] == workspace), None)
            if item is None:
                item = {"task": task, "workspace": workspace, "entries": [], "status": "observed"}
                data["tasks"].append(item)
            else:
                data["tasks"].remove(item)
                data["tasks"].append(item)
            # Exact repeats replace rather than grow the list.
            item["entries"] = [i for i in item["entries"] if not (i["section"] == section and i["info"] == information)]
            item["entries"].append(entry)
            item["entries"] = item["entries"][-MAX_ENTRIES_PER_TASK:]
            data["tasks"] = data["tasks"][-MAX_TASKS:]
            self._save(chat, data)

    def record_repo(self, chat, task, session, arguments, value):
        from tools.repo_tool import normalize
        request = normalize(arguments)
        requests = request["operations"] if request["operation"] == "batch" else [request]
        results = value.get("results", []) if request["operation"] == "batch" else [value]
        for req, result in zip(requests, results):
            if not isinstance(result, dict) or result.get("error") or not isinstance(result.get("rows"), list):
                continue
            op = req["operation"]
            rows = result["rows"][:MAX_ROWS]
            paths = [row[0] for row in rows if isinstance(row, list) and row and isinstance(row[0], str)] if op != "read" else [req["path"]]
            section = ("repository_structure" if op == "tree" else "relationships" if op in {"imports", "references", "callers", "callees"}
                       else "symbols" if op in {"outline", "definition"} else "inspections")
            # Read observations retain line locations, not duplicate whole source.
            if op == "read":
                rows = [r[:1] for r in rows if isinstance(r, list)]
            info = {"operation": op, "path": req.get("path", "."), "query": req.get("query"),
                    "rows": [compact(row) for row in rows], "next_offset": result.get("next_offset"),
                    "truncated": len(rows) != len(result["rows"]) or bool(result.get("scan_limit"))}
            self.append(chat, task, session.id, section, info, paths, session.workspace,
                        source="repo_inspect", historical=True)

    def record_execution(self, chat, task, session, command, result):
        from adaptive_routing.routing_intent import shell_intent
        kind = shell_intent(command)
        if kind not in {"compile", "test", "verification", "modification", "mixed"} and not result.get("error") and result.get("exit_code") in (None, 0):
            return
        # Test/compile routing uses the canonical intent "verification".
        section = "known_issues" if result.get("error") or result.get("exit_code") not in (None, 0) else "modified_files" if kind == "modification" else "test_results"
        changed = []
        if kind == "modification":
            with self.lock:
                entries = [e for t in self._get(chat)["tasks"] if t["workspace"] == session.id for e in t["entries"]]
                known = {p: h for e in entries for p,h in e["paths"].items() if h}
            budget = [MAX_HASH_BYTES_PER_REQUEST]
            for name, old in list(known.items())[-MAX_PATHS_PER_ENTRY:]:
                actual = file_hash(session.workspace, name, budget)
                if actual is not None and actual != old:
                    changed.append(name)
        self.append(chat, task, session.id, section,
                    {"intent": kind, "changed_known_files": changed, "command_preview": command[:MAX_COMMAND_CHARS],
                     "exit_code": result.get("exit_code"), "error": str(result.get("error") or "")[:MAX_ROW_CHARS],
                     "output_tail": str(result.get("stderr") or result.get("stdout") or "")[-MAX_SUMMARY_CHARS:],
                     "note": "Historical command observation, not a verified changed-file list or current test pass."},
                    paths=changed, root=session.workspace, historical=True, source="sandbox_exec")

    def record_stage(self, chat, task, stage, phase, status, summary, ids):
        with self.lock:
            items = list(self._get(chat)["tasks"])
            for item in items:
                if item["task"] == task:
                    self.append(chat, task, item["workspace"], "deliverables" if phase == "finalize" else "decisions",
                                {"stage": stage, "status": status, "summary": str(summary)[:MAX_SUMMARY_CHARS],
                                 "receipt_ids": list(ids)[:MAX_ROWS],
                                 "note": "Checkpoint summary as reported; not independently verified semantics."},
                                historical=True, source="stage_checkpoint")

    def finish(self, chat, task, status, summary):
        if not chat or not task:
            return
        with self.lock:
            chat = self._resolve(chat)
            data = self._get(chat)
            for item in data["tasks"]:
                if item["task"] == task:
                    item["status"] = status
                    item["completion_summary"] = str(summary)[:MAX_SUMMARY_CHARS]
                    self._save(chat, data)

    def capture_final(self, chat, task, session, status, verification=()):
        if not chat or not task or status not in {"completed", "partial"}:
            return False
        with self.lock:
            chat = self._resolve(chat)
            data = self._get(chat)
            item = next((t for t in data["tasks"] if t["task"] == task and t["workspace"] == session.id), None)
            if item is None:
                item = {"task": task, "workspace": session.id, "entries": [], "status": status}
                data["tasks"].append(item)
                data["tasks"] = data["tasks"][-MAX_TASKS:]
        manifest = workspace_manifest(session.workspace)
        manifest.update(status=status, verification=[
            {"status": str(check.get("status", ""))[:MAX_ROW_CHARS],
             "name": str(check.get("name", check.get("command", "")))[:MAX_COMMAND_CHARS]}
            for check in verification[:MAX_MANIFEST_CHECKS] if isinstance(check, dict)])
        with self.lock:
            chat = self._resolve(chat)
            data = self._get(chat)
            item = next((t for t in data["tasks"] if t["task"] == task and t["workspace"] == session.id), None)
            if item is None:
                return False
            item["final_manifest"] = manifest
            self._save(chat, data)
        return True

    def inspect(self, chat, task, workspace, root, *, query="", sections=None, max_tokens=DEFAULT_CACHE_TOKENS,
                include_current=False, parent_workspace=None):
        if (not isinstance(query, str) or len(query) > MAX_QUERY_CHARS or
                type(max_tokens) is not int or not MIN_CACHE_TOKENS <= max_tokens <= MAX_CACHE_TOKENS or
                (sections is not None and (not isinstance(sections, list) or any(s not in SECTIONS for s in sections)))):
            return {"error": "invalid_cache_query"}
        if not chat or not workspace:
            return {"observations": [], "note": "No existing sandbox associated with this chat."}
        with self.lock:
            data = self._get(chat)
            tasks = json.loads(json.dumps(data["tasks"]))
        allowed_workspace = parent_workspace or workspace
        matches = [item for item in tasks if item["workspace"] == allowed_workspace and
                   (include_current or item["task"] != task)]
        # Most recent prior task only; workers may also see current parent task.
        matches = matches[-(2 if include_current else 1):]
        terms = set(re.findall(r"\w+", query.casefold()))
        candidates = []
        for item in matches:
            for entry in item["entries"]:
                if sections and entry["section"] not in sections:
                    continue
                score = len(terms.intersection(re.findall(r"\w+", json.dumps(entry, ensure_ascii=False).casefold())))
                candidates.append((score, entry["observed_at"], item, entry))
        candidates.sort(key=lambda row: (row[0], row[1]), reverse=True)
        result = {"tasks": [{"task": i["task"], "status": i["status"],
                             "completion_summary": i.get("completion_summary")} for i in matches],
                  "observations": [], "final_manifests": [],
                  "note": "Observation file_status compares individual historical snapshots; final_manifests compares task-completion bytes. Matching hashes do not verify current behavior or repository completeness."}
        if estimate_tokens(result) > max_tokens:
            for item in result["tasks"]:
                item.pop("completion_summary", None)
        budget = [MAX_HASH_BYTES_PER_REQUEST]
        checked = {}
        for item in reversed(matches):
            manifest = item.get("final_manifest")
            if not manifest:
                continue
            row = {"task": item["task"], "captured_at": manifest["captured_at"],
                   "status": manifest["status"], "scan_truncated": manifest["truncated"],
                   "total_recorded": len(manifest["files"]), "hashed_files": manifest["hashed_files"],
                   "verification_at_completion": manifest.get("verification", []),
                   "file_status": {}, "omitted_files": len(manifest["files"])}
            result["final_manifests"].append(row)
            # Reserve part of the response for historical symbols/decisions.
            manifest_cap = max(estimate_tokens(result), max_tokens // 2)
            if estimate_tokens(result) > max_tokens:
                result["final_manifests"].pop()
                continue
            for name, baseline in sorted(manifest["files"].items()):
                if name not in checked:
                    checked[name] = file_hash(root, name, budget) if root is not None else None
                digest = baseline.get("sha256")
                state = ("unverified" if digest is None or checked[name] is None else
                         "unchanged" if digest == checked[name] else "changed")
                row["file_status"][name] = state
                row["omitted_files"] -= 1
                if estimate_tokens(result) > min(max_tokens, manifest_cap):
                    row["file_status"].pop(name)
                    row["omitted_files"] += 1
                    break
        for _, _, item, entry in candidates:
            # Avoid reading any stored path outside the worker's own workspace.
            freshness = {}
            for name, digest in entry["paths"].items():
                if name not in checked:
                    checked[name] = file_hash(root, name, budget) if root is not None else None
                freshness[name] = ("unverified" if digest is None or checked[name] is None else
                                   "unchanged" if digest == checked[name] else "changed")
            row = {k:v for k,v in entry.items() if k != "paths"}
            row.update(task=item["task"], file_status=freshness, file_status_reference="individual_observation",
                       current=bool(freshness) and not entry["historical"] and all(v == "unchanged" for v in freshness.values()))
            result["observations"].append(row)
            if estimate_tokens(result) > max_tokens:
                result["observations"].pop()
        return result

    def rebind(self, previous, saved):
        if not previous or previous == saved:
            return
        with self.lock:
            data = self._get(previous)
            if not data["tasks"]:
                return
            target = self._get(saved)
            target["tasks"] = (target["tasks"] + data["tasks"])[-MAX_TASKS:]
            self._save(saved, target)
            self.resident.pop(previous, None)
            self._path(previous).unlink(missing_ok=True)
            self.aliases[previous] = saved

    def delete(self, chat):
        with self.lock:
            chat = self._resolve(chat)
            self.resident.pop(chat, None)
            self._path(chat).unlink(missing_ok=True)
            self.aliases = {k:v for k,v in self.aliases.items() if v != chat and k != chat}


task_cache = TaskKnowledgeCache()


def safely(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        log.warning("Task observation cache unavailable", exc_info=True)
        return None
