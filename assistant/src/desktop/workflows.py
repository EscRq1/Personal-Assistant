"""Bounded operations. Every input step uses the same preflight as a single action."""

import time

from .models import Click, Keypress, Scroll, TypeText


def matches(d, query, role=None):
    query = query.casefold()
    rows = d.frame.targets
    return [
        row["ref"]
        for row in rows
        if (not role or row["role"] == role) and query in row["label"].casefold()
    ]


def result(d, **details):
    return {"status": "ok", "feedback": details, "observation": d.frame}


def stop(d, reason, steps):
    return {
        "status": "stopped",
        "feedback": {
            "reason": reason,
            "steps_completed": steps,
            "hint": "Inspect the result before continuing. Earlier input may have executed.",
        },
        "observation": d.frame,
    }


def search(d, action):
    start = time.monotonic()
    count = 0
    original = d.window.identity
    while True:
        found = matches(d, action.query, action.role)
        if not found and len(d.candidates[0]) > len(d.frame.targets):
            d._publish(d.box, d.frame.view == "region", action)
            found = matches(d, action.query, action.role)
        if found or action.kind == "find":
            return result(d, matches=found, steps=count)
        if action.kind == "wait_for":
            if time.monotonic() - start >= action.timeout:
                return stop(d, "Wait timed out", count)
            d._wait(0.25)
            d._fresh()
        else:
            if count >= action.max_scrolls:
                return stop(d, "Scroll limit reached", count)
            move = Scroll(kind="scroll", ref=action.ref, steps=3 if action.direction == "up" else -3)
            report = d._single(move)["feedback"]
            if not report["settled"] or not report["visual_change"]:
                return stop(d, "Scrolling stalled or still moving", count + 1)
        count += 1
        if original != d.window.identity:
            return stop(d, "Window or focus changed", count)


def run(d, action):
    before = d.tracker.fingerprint
    kind = action.kind
    if kind == "list_windows":
        return result(d, window_count=len(d.window_list))
    if kind in ("find", "wait_for", "scroll_until"):
        return search(d, action)
    if d.tracker.stalled(action):
        return stop(d, "Repeated action blocked. Inspect the view and change strategy.", 0)
    steps = [action]
    conditions = None
    if kind == "sequence":
        steps = action.steps
        conditions = action.expect
    elif kind in ("fill", "select"):
        target = next((r for r in d.frame.targets if r["ref"] == action.ref), None)
        if not target:
            return stop(d, "Unknown ref", 0)
        steps = [Click(kind="click", ref=action.ref)]
        if kind == "fill":
            if "editable" not in target.get("state", []):
                return stop(d, "Fill requires an AT-SPI editable target", 0)
            if action.clear:
                steps.append(Keypress(kind="keypress", keys=["ctrl", "a"]))
            steps.append(TypeText(kind="type", text=action.text))
        elif target["role"] not in ("combo box", "menu", "menu item"):
            return stop(d, "Select requires a combo box or menu", 0)
    if kind == "sequence":
        for step in steps:
            if getattr(step, "ref", None) is not None:
                d._ref(step.ref)
            d._resolve(step)
    for index, step in enumerate(steps):
        if kind == "fill" and index:
            d._verify_control(action.ref)
        if kind == "sequence" and index and step.kind == "type" and steps[index - 1].kind == "click":
            clicked = steps[index - 1].ref
            if clicked is None or not any(
                row["ref"] == clicked and {"focused", "editable"}.issubset(row.get("state", []))
                for row in d.frame.targets
            ):
                return stop(d, "Cannot confirm typing target after click. Use fill.", index)
        response = d._single(step)
        report = response["feedback"]
        if conditions and conditions[index] and not matches(d, conditions[index]):
            return stop(d, "Expected label missing", index + 1)
        if index + 1 < len(steps) or kind == "select" and index == 0:
            if not report["settled"] or report["focus_changed"]:
                return stop(d, "Unstable UI or changed focus", index + 1)
            if kind == "fill":
                focused = [row["ref"] for row in d.frame.targets if "focused" in row.get("state", [])]
                if focused != [action.ref]:
                    return stop(d, "Could not confirm field focus", index + 1)
            if kind == "select":
                candidates = [
                    r
                    for r in d.frame.targets
                    if r["role"] in ("menu item", "list item", "radio menu item", "check menu item")
                    and r["label"].casefold() == action.option.casefold()
                ]
                if len(candidates) != 1:
                    return stop(d, "Option missing or ambiguous", 1)
                steps.append(Click(kind="click", ref=candidates[0]["ref"]))
    report["steps_completed"] = len(steps)
    if kind not in ("wait", "move"):
        reason = d.tracker.record(action, before, d.tracker.fingerprint)
        if reason:
            response["status"] = "stalled"
            report.update(
                reason=reason, hint="Change strategy. Inspect a crop or use a different control."
            )
    return response
