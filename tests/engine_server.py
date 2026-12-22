#!/usr/bin/env python3
"""Stateful local HTTP fixture. Fail on a wrong API, alias or a premature load."""
import json
import os
import signal
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def arg(key):
    return sys.argv[sys.argv.index(key) + 1]


kind = os.environ["ASSISTANT_ENGINE"]
names = ["assistant", "observer"]
resident = None
if kind == "strata":
    assert arg("--engine") == "strata" and "--lazy" in sys.argv
    names = [json.loads(Path(arg("--config")).read_text())["model_name"]]
elif kind == "basalt":
    assert sys.argv[1] == "serve" and arg("--max-loaded-models") == "1" and "--lazy" in sys.argv
else:
    assert arg("--models-max") == "1" and Path(arg("--models-preset")).is_file()

efforts = ["low", "medium", "xhigh"] if kind == "llama" else ["low", "high", "max"]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, data, code=200):
        self.send_response(code)
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/health":
            return self.reply({"service": kind, "model": names[0], "loaded": bool(resident)})
        if path == ("/models" if kind == "llama" else "/v1/models"):
            return self.reply({"data": [{"id": n, "status": {"value": "loaded" if n == resident
                                                            else "unloaded"},
                                         "reasoning": {"supported_efforts": efforts}} for n in names]})
        if path == "/props":
            return self.reply({"total_slots": 9, "chat_template_caps": {"reasoning_effort_levels": efforts}})
        if path == "/slots":
            return self.reply([{"id": i, "is_processing": False} for i in range(9)])
        self.reply({}, 404)

    def do_POST(self):
        global resident
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        model = data["model"]
        prefix = "/models" if kind == "llama" else "/v1"
        if model not in names:
            return self.reply({}, 404)
        if self.path == prefix + "/load" and resident is None:
            if os.getenv("STALL_MARKER"):
                Path(os.environ["STALL_MARKER"]).touch()
                time.sleep(20)
            resident = model
            return self.reply({"status": "loaded"})
        if self.path == prefix + "/unload" and resident == model:
            resident = None
            return self.reply({"status": "unloaded"})
        if self.path != "/v1/chat/completions" or resident != model:
            return self.reply({}, 400)
        if kind != "llama" and any(k in data for k in ("id_slot", "parse_tool_calls", "cache_prompt")):
            return self.reply({}, 400)
        if os.getenv("EXPECT_EFFORT"):
            if (data.get("reasoning_effort") != os.environ["EXPECT_EFFORT"]
                    or data.get("chat_template_kwargs", {}).get("reasoning_effort") != os.environ["EXPECT_EFFORT"]
                    or data.get("thinking_budget_tokens") != int(os.getenv("EXPECT_THINKING_BUDGET", "8192"))):
                return self.reply({"error": "Incorrect negotiated reasoning fields", "payload": data}, 400)
        if not data["stream"]:
            return self.reply({"choices": [{"message": {"content": "OK"}}]})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        if data.get("stall") == "prefill":
            time.sleep(15)
            return
        self.wfile.write(b'data:{"choices":[{"delta":{"content":"OK"},"finish_reason":"stop"}]}\n\n')
        if data.get("stall") == "decode":
            time.sleep(15)
            return
        self.wfile.write(b'data: {"choices":[],"usage":{}}\n\ndata: [DONE]\n\n')


with ThreadingHTTPServer((arg("--host"), int(arg("--port"))), Handler) as server:
    if os.getenv("CHILD_FILE"):
        # A worker in the same session but outside the server's process group.
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], process_group=0)
        Path(os.environ["CHILD_FILE"]).write_text(str(child.pid))
    if os.getenv("STARTUP_FAIL"):
        sys.exit(19)
    server.serve_forever()
