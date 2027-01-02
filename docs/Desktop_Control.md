# Desktop control

[README](../README.md) · [Tools](Tools.md) · [Frontend](Frontend.md)

Desktop tools are optional, separate from the Docker execution sandbox. They observe and interact with an approved local X11 display using a separate Python worker and private socket protocol. They do not require an additional LLM. The selected assistant model needs usable vision support for screenshot-based interaction.

## Setup

For current-display mode, launch the app in your normal X11 session with working DISPLAY/Xauthority. Wayland behavior is not guaranteed by the current X11-oriented code. Install optional Linux accessibility and OCR dependencies as available for your distribution (AT-SPI/pyatspi for system Python, Tesseract and suitable language data). For virtual mode install `xvfb`, `xauth` and `openbox`. Electron/Python dependencies are installed by the regular setup.

The DesktopManager reads optional `assistant/src/desktop_config.json`. An example for a virtual display:

```json
{
  "enabled": true,
  "mode": "virtual",
  "width": 1440,
  "height": 900,
  "navigation": {
    "annotated": true,
    "applications": [],
    "grounding": "auto",
    "ocr_lang": "eng",
    "max_edge": 1440,
    "max_targets": 32,
    "frame_ttl": 90.0
  }
}
```

Default is `current` mode. Virtual mode creates an authenticated Xvfb display with a window manager; it is not equivalent to a hardened separate OS or a sandbox for untrusted applications. Desktop permission controls are still required. The virtual display has no automatic copy of all windows from the real desktop.

## Pipeline

1. `ask_desktop_access` requests approval when access is not already granted. The Run setting/turn approval must allow observation/action. Do not request the same permission on every step.
2. `desktop_observe` returns a frame ID, screenshot, optional numbered target annotations and grounded window/context data. Crops require the latest frame and a valid region.
3. `desktop_act` sends a validated action tied to that frame. The manager verifies current references and permissions again, then the worker checks staleness and executes the native action. Observation and act calls are serial within the worker. The main ordinary-tool parallel-read optimization never batches desktop actions with web/memory calls; desktop operations retain standalone admission and their existing frame/permission checks.
4. The worker waits briefly for visual stabilization and reports results. Reobserve when state changes; stale targets are not reusable. Typed text has conservative printable-character limits. Sequences are bounded; later pointer actions must use tracked refs, not arbitrary stale coordinate guesses.
5. Repeated no-op/oscillating actions and scene changes are handled by the desktop state/workflow policies. Cancel/revoke stops or invalidates ongoing access; the worker process is closed on shutdown.

## Source map and tuning

- `desktop/manager.py`: lifecycle, IPC, permission checks, configuration defaults, display and request timeouts.
- `desktop/runtime.py`: display creation/cleanup and authentication.
- `desktop/desktop.py`: captures frames, executes native actions, stale-frame/visual stability thresholds.
- `desktop/grounding.py`, `atspi_probe.py`: accessibility/OCR candidates, confidence and overlap filtering.
- `desktop/windows.py`: window and application operations.
- `desktop/models.py`: validated request/action/settings types and field constraints.
- `desktop/state.py`, `workflows.py`: target tracking, repetition checks and composite navigation.
- `desktop/protocol.py`: bounded private IPC framing.
- `tools/desktop_tools.py`: model-facing schemas, result adaptation and retirement of obsolete frame images in the model context.

Adjust navigation settings first. The top-level source thresholds are fallback/validation policy, not arbitrary values to increase until a click succeeds. Use the latest frame, choose a visible target, and inspect post-action state. Make sure the desktop worker inherits the proper DISPLAY, Xauthority and system accessibility tools rather than granting unbounded control.

## Verification

Start with observation only; verify screenshot, targets, frame ID and permission grant/revoke. Test a safe application (e.g. a text editor) with a single action, reobserve, then test a stale-frame rejection and Stop. In virtual mode check cleanup when the app closes. These require a real graphical session: CPU unit tests alone cannot certify desktop behavior.
