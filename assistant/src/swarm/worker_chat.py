"""One local, task-addressed mailbox per swarm. No inference or workspace access."""
import threading
from swarm.agent_workspace import checkpoint

# Module policy and limits (preserve defaults unless intentionally tuning).
MAX_SHARED_CONTEXT_CHARS = 6000
MAX_PEER_MESSAGE_CHARS = 640
MAX_MESSAGES_PER_SENDER = 8
MAX_PENDING_MESSAGES = 4
MESSAGE_PAGE_SIZE = 6

BRIEF = {"type": "string", "maxLength": MAX_SHARED_CONTEXT_CHARS,
         "description": "Briefing for workers in this dispatch only."}
TEXT = {"type": "string", "minLength": 1, "maxLength": MAX_PEER_MESSAGE_CHARS}
TASK = {"type": "string", "pattern": "^agent[1-9][0-9]*$"}


def tool(name, description, props, required=()):
    return {"type": "function", "function": {"name": name, "description": description,
        "parameters": {"type": "object", "properties": props, "required": list(required),
                       "additionalProperties": False}}}


PEER_TOOLS = [
    tool("ask_worker", "Ask an active peer by task ID, e.g. agent2. A reply may arrive later.", {"task_id": TASK, "question": TEXT},
         ("task_id", "question")),
    tool("reply_worker", "Answer a received question once by numeric ID.",
         {"question_id": {"type": "integer", "minimum": 1}, "answer": TEXT},
         ("question_id", "answer")),
    tool("peer_assignment", "Read the full assignment behind an active peer preview.",
         {"task_id": TASK}, ("task_id",)),
]
CHAT_TOOL = tool(
    "worker_messages",
    "Orchestrator only. Read peer exchanges for one task or all. Pass next_after as after to continue. "
    "Workers use ask_worker and reply_worker, never worker_messages. They request your attention via "
    "report_progress(needs_attention=true).",
    {"task_id": TASK, "after": {"type": "integer", "minimum": 0}})


class WorkerChat:
    def __init__(self, on_change=None):
        self.lock = threading.Lock()
        self.on_change = on_change
        self.journal = None
        self.active = {}
        self.inbox = {}
        self.rosters = {}
        self.log = []
        self.sent = {}

    def register(self, assignments, brief):
        with self.lock:
            for name, task in assignments.items():
                self.active[name] = (task, brief)
                self.inbox[name] = []
                self.sent[name] = 0

    def _save(self):
        if self.journal is not None:
            checkpoint(self.journal / "peer_messages.json", self.log)

    def _changed(self, message):
        if self.on_change is not None:
            try:
                self.on_change(message.copy())
            except Exception:
                # A UI telemetry failure must not affect peer messaging.
                pass

    def close(self, name):
        with self.lock:
            self.active.pop(name, None)
            self.rosters.pop(name, None)
            pending = self.inbox.pop(name, [])
            if pending:
                for msg in pending:
                    msg["delivery"] = "undelivered"
                    self._changed(msg)
                self._save()

    def receive(self, name):
        """Append updates once, keeping previously sent prompt prefixes stable."""
        with self.lock:
            if name not in self.active:
                raise InterruptedError("Worker chat closed")
            data = {}
            if name not in self.rosters:
                data["your_task_id"] = name
                if self.active[name][1]:
                    data["shared_context"] = self.active[name][1]
            peers = tuple(peer for peer in self.active if peer != name)
            if self.rosters.get(name) != peers:
                data["active_peers"] = {peer: self.active[peer][0][:320] for peer in peers}
                self.rosters[name] = peers
            if self.inbox[name]:
                data["messages"] = self.inbox[name]
                self.inbox[name] = []
                for msg in data["messages"]:
                    msg["delivery"] = "presented"
                    self._changed(msg)
                self._save()
            return data

    def call(self, sender, action, args):
        if not isinstance(args, dict):
            raise ValueError("Expected an object")
        with self.lock:
            if sender not in self.active:
                raise ValueError("Inactive sender")
            parent = None
            if action == "reply_worker":
                q = args.get("question_id")
                if (set(args) != {"question_id", "answer"} or type(q) is not int
                        or not 1 <= q <= len(self.log)):
                    raise ValueError("Invalid question ID")
                parent = self.log[q-1]
                if (parent["to"] != sender or parent["delivery"] != "presented"
                        or "reply_to" in parent or any(m.get("reply_to") == q for m in self.log)):
                    raise ValueError("Expected an unanswered question addressed to you")
                target, text = parent["from"], args["answer"]
            elif action in ("peer_assignment", "ask_worker"):
                target = args.get("task_id")
                expected = {"task_id"} if action == "peer_assignment" else {"task_id", "question"}
                if set(args) != expected:
                    raise ValueError("Invalid peer tool arguments")
                text = args.get("question")
            else:
                raise ValueError("Unknown peer action")
            if not isinstance(target, str) or target == sender or target not in self.active:
                raise ValueError("Choose another active task ID from active_peers")
            if action == "peer_assignment":
                return {"task_id": target, "task": self.active[target][0]}
            if not isinstance(text, str) or not text.strip() or len(text) > MAX_PEER_MESSAGE_CHARS:
                raise ValueError("Use 1–640 characters")
            if self.sent[sender] >= MAX_MESSAGES_PER_SENDER or len(self.inbox[target]) >= MAX_PENDING_MESSAGES:
                raise ValueError("Peer message limit reached. Continue independently.")
            msg = {"id": len(self.log)+1, "from": sender, "to": target,
                   "text": text.strip(), "delivery": "queued"}
            if parent:
                msg["reply_to"] = parent["id"]
            self.log.append(msg)
            self.inbox[target].append(msg)
            self.sent[sender] += 1
            self._save()
            self._changed(msg)
            return {"queued": True, "id": msg["id"], "to": target}

    def summary(self):
        with self.lock:
            return {"count": len(self.log), "undelivered": sum(
                m["delivery"] == "undelivered" for m in self.log),
                "recent": [{k: m[k] for k in ("id", "from", "to", "delivery")}
                           for m in self.log[-3:]]}

    def read(self, args):
        after, name = args.get("after", 0), args.get("task_id")
        if set(args) - {"task_id", "after"} or type(after) is not int or after < 0:
            raise ValueError("Expected optional task_id and nonnegative after")
        with self.lock:
            if name is not None and (not isinstance(name, str) or name not in self.sent):
                raise ValueError("Unknown task ID")
            rows = [m.copy() for m in self.log[after:] if name is None or name in (m["from"], m["to"])]
            return {"messages": rows[:MESSAGE_PAGE_SIZE], "next_after": rows[MESSAGE_PAGE_SIZE - 1]["id"] if len(rows) > MESSAGE_PAGE_SIZE else None,
                    "latest_id": len(self.log)}
