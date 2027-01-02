# Electron frontend

[README](../README.md) · [Runtime](Application_Runtime.md) · [Configuration](Configuration.md)

Electron hosts the local application window. The Python backend owns execution, settings persistence, memory and approvals. The renderer presents those states; it does not compute the authoritative budget or execute worker jobs.

## Files

| File | Role |
| --- | --- |
| `electron-gui/src/javascript/main.js` | BrowserWindow, trusted local IPC/network forwarding, normal shutdown sequence |
| `preload.js` | Context bridge, markdown/math rendering and restricted renderer-facing IPC methods |
| `index.js` | Composer, chat list/history, model/settings controls, attachment UI, streamed output, Stop/append state and approvals |
| `swarm-graph.js` | Request-scoped worker graph, status, progress, edges and inspection/report details from backend telemetry |
| `memory-graph.js` | Read-only entity search/browse, pagination, related facts, evidence and provenance navigation |
| `src/html/index.html`, CSS/assets | Document structure, layout, fonts and styles |

`setup.sh` installs npm dependencies; `start.sh` launches Electron after the API is ready. For local development use the normal launcher to ensure the backend and router lifecycle are included. If starting the renderer separately, ensure the backend is already running on its expected loopback endpoint.

## User controls

- Model and thinking effort select the engine model; supported efforts are obtained from the backend. The adaptive inference controller still constrains effective policy.
- Adaptive routing toggles main structured task admission. When on, the manual tool budget field is dimmed/disabled; when off it uses the saved manual value.
- Web, explicit memory and desktop are permission toggles. Extended RAG is a separate prompt-time recall switch. Deferred Observer controls chat finalization timing.
- Run settings are persisted by the backend, not only local UI memory; a transient approval is not a persistent grant.
- Approvals shown in the composer have a bounded lifetime and are forwarded through trusted IPC. Renderer/browser-origin requests cannot manufacture a backend approval.

## Stream and graph behavior

The renderer reads response events for text, reasoning, tool summaries, task initialization/stage advancement, and backend swarm status. Keep the stream record/request ID together with the current UI state: late events from an old request must not enable Stop or append on the new request. Save/close uses backend checkpoint/finalization requests. Do not equate an intermediate worker completion or a final stage marked done with successful task completion. The backend may still be in `checking` while deterministic acceptance or on-demand CPU semantic review runs. The terminal prints semantic-review and task-status events; the existing thinking bubble continues to present initialization/stage advancement, not every telemetry event. No new semantic-review UI toggle is required.

The swarm graph draws the main/worker relationships from telemetry. Status/edge interactions expose worker activity and tool/collection information when reported. The memory browser fetches graph entity list/detail pages, displays active/historical assertions and source evidence; users can browse without knowing entity identifiers. It is read-only; graph mutation is owned by Observer/backend.

## Tuning and testing

Frontend upload limits (20 files, 32 MiB each, 128 MiB total; vision 16 MiB each/32 MiB total) are declared at the top of index.js, with analogous backend limits in sandbox/uploads.py. Change both only intentionally. API port is configured in main.js/index.js and the launcher; changing one only will disconnect the renderer. UI timing limits and graph pagination are local display policy; backend caps are authoritative.

Run `node --check electron-gui/src/javascript/index.js` (and other JS files) and `node tests/test_swarm_graph_ui.cjs`. Also manually test large prompts, attachment limits, approvals, Stop during prefill/decode, append after streaming begins, chat switch, memory browse, live-worker graph and normal close. Test with an actual Electron window for layout and interaction.
