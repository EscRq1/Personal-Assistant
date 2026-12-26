"""EWMH operations address only windows from the last enumeration."""

import subprocess
from pathlib import Path

# Module policy and limits (preserve defaults unless intentionally tuning).
WINDOW_QUERY_TIMEOUT_SECONDS = 5


def inventory(display):
    from Xlib import X, error

    root = display.screen().root
    atom = display.intern_atom

    def read(obj, name):
        data = obj.get_full_property(atom(name), X.AnyPropertyType)
        return data.value if data else []

    rows = []
    for raw in list(read(root, "_NET_CLIENT_LIST_STACKING"))[-64:][::-1]:
        try:
            obj = display.create_resource_object("window", int(raw))
            geom = obj.get_geometry()
            at = root.translate_coords(obj, 0, 0)
            pid = read(obj, "_NET_WM_PID")
            name = bytes(read(obj, "_NET_WM_NAME")).decode("utf8", "replace")
            rows.append(
                dict(
                    id=int(raw),
                    pid=int(pid[0]) if len(pid) else 0,
                    title=" ".join((name or str(obj.get_wm_name() or "")).split())[:100],
                    app=str((obj.get_wm_class() or [""])[-1])[:60],
                    bounds=[at.x, at.y, geom.width, geom.height],
                    visible=obj.get_attributes().map_state == X.IsViewable,
                )
            )
        except (error.XError, TypeError, ValueError):
            continue
    return rows


def operate(display, op):
    from Xlib import X, protocol

    root = display.screen().root
    obj = display.create_resource_object("window", op.window_id)
    atom = display.intern_atom

    def send(name, values):
        event = protocol.event.ClientMessage(
            window=obj, client_type=atom(name), data=(32, values + [0] * (5 - len(values)))
        )
        root.send_event(event, event_mask=X.SubstructureRedirectMask | X.SubstructureNotifyMask)

    if op.operation in ("maximize", "restore"):
        send(
            "_NET_WM_STATE",
            [
                int(op.operation == "maximize"),
                atom("_NET_WM_STATE_MAXIMIZED_VERT"),
                atom("_NET_WM_STATE_MAXIMIZED_HORZ"),
                2,
            ],
        )
    if op.operation in ("focus", "restore"):
        send("_NET_ACTIVE_WINDOW", [2, X.CurrentTime])
    elif op.operation == "minimize":
        send("WM_CHANGE_STATE", [3])
    elif op.operation in ("move", "resize"):
        mask = 3 if op.operation == "move" else 12
        send(
            "_NET_MOVERESIZE_WINDOW",
            [(2 << 12) | (mask << 8), op.x or 0, op.y or 0, op.width or 0, op.height or 0],
        )
    display.flush()


def launch(app, allowed):
    if app not in allowed:
        raise ValueError("Application outside configured list")
    folder = Path("/usr/share/applications")
    path = (folder / app).resolve(strict=True)
    if path.parent != folder or path.stat().st_uid != 0 or path.stat().st_mode & 0o022:
        raise ValueError("Untrusted desktop entry")
    subprocess.run(
        ["/usr/bin/gio", "launch", str(path)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=WINDOW_QUERY_TIMEOUT_SECONDS,
        check=True,
    )
