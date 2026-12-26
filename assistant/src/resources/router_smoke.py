"""Opt-in real engine test. No Electron, sandbox, chat history or Ettin needed."""
import json
import sys
from pathlib import Path

# Module policy and limits (preserve defaults unless intentionally tuning).
PROPS_TIMEOUT_SECONDS = 10

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from resources.inference_router import create_router
from resources.resource_manager import ResourceManager


def probe(router, resource, alias, stream):
    resource.acquire("assistant" if stream else "observer")
    resource.reconcile()
    if not resource._is_loaded(alias):
        raise RuntimeError(f"Failed to load {alias}")
    payload = router.payload({
        "model": alias, "stream": stream, "temperature": 0, "max_tokens": 64,
        "messages": [{"role": "user", "content": "Reply with OK."}],
        "chat_template_kwargs": {"enable_thinking": False},
    })
    with router.http.post(router.url + "/v1/chat/completions", json=payload,
                          stream=stream, timeout=resource.request_timeout) as response:
        response.raise_for_status()
        if stream:
            finished = False
            for line in response.iter_lines():
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                event = json.loads(data)
                if event.get("error"):
                    raise RuntimeError(event["error"])
                for choice in event.get("choices", []):
                    finished |= choice.get("finish_reason") is not None
            if not finished:
                raise RuntimeError("Incomplete stream")
        else:
            response.json()["choices"][0]["message"]
    print(f"Chat OK for {alias}, PID {router.process.pid}")
    if stream:
        params = {"model": payload["model"]}
        result = router.http.get(router.url + "/props", params=params, timeout=PROPS_TIMEOUT_SECONDS)
        result.raise_for_status()
        slots = router.sessions.slots(model=payload["model"])
        print(f"Advertised slots {result.json().get('total_slots')}, observed {len(slots)}")
    resource.acquire("none")
    if any(resource._is_loaded(name) for name in router.aliases):
        raise RuntimeError(f"Weights still loaded after releasing {alias}")


def main():
    router = create_router()
    alias = next((a for a in router.aliases if a != "observer"), "observer")
    resource = ResourceManager(router.url, alias)
    resource.router = router
    try:
        router.start()
        resource.reconcile()
        probe(router, resource, alias, True)
        probe(router, resource, "observer", False)
        router.restart()
        probe(router, resource, alias, True)
    finally:
        router.terminate()
    print("Engine smoke test passed")


if __name__ == "__main__":
    main()
