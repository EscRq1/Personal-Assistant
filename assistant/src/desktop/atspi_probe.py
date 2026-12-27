"""Short-lived system Python helper. Query only the matching active window."""
import json
import sys
from collections import deque

# Module policy and limits (preserve defaults unless intentionally tuning).
MAX_ACCESSIBILITY_ROWS = 150
MAX_DESKTOP_APPS = 128
MAX_APP_WINDOWS = 32
MAX_ACCESSIBILITY_NODES = 450
MAX_NODE_CHILDREN = 80
MAX_CONTROL_NAME_CHARS = 80
ATSPI_CALL_TIMEOUT_MS = 100
ATSPI_STARTUP_TIMEOUT_MS = 200


def scan(api, pid, title):
    state = api.StateType
    desktop = api.get_desktop(0)
    for i in range(min(MAX_DESKTOP_APPS, desktop.get_child_count())):
        app = desktop.get_child_at_index(i)
        if not app or app.get_process_id() != pid:
            continue
        for j in range(min(MAX_APP_WINDOWS, app.get_child_count())):
            window = app.get_child_at_index(j)
            if (window and window.get_state_set().contains(state.ACTIVE)
                    and window.get_name() == title):
                return controls(api, window)
    return []


def controls(api, window):
    roles = {"push button", "button", "toggle button", "radio button", "check box",
             "menu", "menu item", "check menu item", "radio menu item", "entry",
             "combo box", "page tab", "link", "list item", "tree item", "slider",
             "spin button", "text", "search box", "table cell"}
    state = api.StateType
    queue = deque([window])
    rows = []
    budget = MAX_ACCESSIBILITY_NODES
    while queue and budget > 0 and len(rows) < MAX_ACCESSIBILITY_ROWS:
        node = queue.popleft()
        budget -= 1
        if not node:
            continue
        role = node.get_role_name()
        if role == "password text":
            continue
        flags = node.get_state_set()
        if (role in roles and flags.contains(state.SHOWING) and flags.contains(state.VISIBLE)
                and flags.contains(state.ENABLED)):
            component = node.get_component_iface()
            if component:
                rect = component.get_extents(api.CoordType.SCREEN)
                editable = flags.contains(state.EDITABLE)
                # Never read the text interface or the value of an editable control.
                name = "" if editable else (node.get_name() or "")[:MAX_CONTROL_NAME_CHARS]
                if name or editable or flags.contains(state.FOCUSABLE):
                    attrs = [key.lower() for key in ("FOCUSED", "CHECKED", "SELECTED", "EDITABLE")
                             if flags.contains(getattr(state, key))]
                    rows.append([rect.x, rect.y, rect.width, rect.height, role, name, attrs])
        for i in range(min(MAX_NODE_CHILDREN, node.get_child_count(), budget - len(queue))):
            queue.append(node.get_child_at_index(i))
    return rows


if __name__ == "__main__":
    import gi
    gi.require_version("Atspi", "2.0")
    from gi.repository import Atspi
    Atspi.init()
    Atspi.set_timeout(ATSPI_CALL_TIMEOUT_MS, ATSPI_STARTUP_TIMEOUT_MS)
    print(json.dumps(scan(Atspi, *json.load(sys.stdin))))
