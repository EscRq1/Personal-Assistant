"""Only the parent process requests approvals. Model summaries never authorize input."""

import json

from user_approvals import approvals


def interrupted(ctx):
    return ctx.cancel_event.is_set() or bool(getattr(ctx, "pending_updates", None))


def review(ctx, kind, details, image=None):
    if (
        kind in getattr(ctx, "blocked_review_kinds", set())
        or interrupted(ctx)
        or not hasattr(ctx, "stream_queue")
    ):
        return False
    # Escape control characters, direction overrides and lookalikes in untrusted fields.
    preview = json.dumps(details, ensure_ascii=True, indent=2, allow_nan=False)
    if len(preview) > 18000:
        return False
    card = {"preview": preview}
    if image:
        card["image"] = image
    status = approvals.request(ctx, kind, card)
    if status != "approved":
        ctx.blocked_review_kinds = getattr(ctx, "blocked_review_kinds", set()) | {kind}
        return False
    return not interrupted(ctx)


def input_plan(action, view):
    steps = action.steps if action.kind == "sequence" else [action]
    refs = {getattr(step, "ref", None) for step in steps}
    targets = [t for t in view["targets"] if t["ref"] in refs]
    if refs - {None} - {t["ref"] for t in targets}:
        raise ValueError("Unknown ref")
    plan = {
        "active_window": view["active_window"],
        "image_size": [view["width"], view["height"]],
        "view": view["view"],
        "native_origin": [view["origin_x"], view["origin_y"]],
        "operation": action.model_dump(exclude_none=True),
        "targets": targets,
    }
    if action.kind == "window":
        plan["window"] = next(w for w in view["windows"] if w["id"] == action.window_id)
    return plan


def target_preview(action, view):
    """Show the reviewed view, with a red crosshair at the first pointer target."""
    import base64
    import io

    from PIL import Image, ImageDraw

    step = action.steps[0] if action.kind == "sequence" else action
    raw = view.get("image_data_url")
    if not raw:
        return None
    point = None
    if getattr(step, "ref", None):
        point = next(t["at"] for t in view["targets"] if t["ref"] == step.ref)
    elif step.kind in ("click", "move", "scroll") and step.x is not None:
        point = (step.x, step.y)
    elif step.kind == "drag":
        point = (step.path[0].x, step.path[0].y)
    image = Image.open(io.BytesIO(base64.b64decode(raw.split(",", 1)[1])))
    w, h = image.size
    image.thumbnail((800, 450))
    if point:
        x = round(point[0] * image.width / w)
        y = round(point[1] * image.height / h)
        pen = ImageDraw.Draw(image)
        for radius, color in ((10, "white"), (8, "red")):
            pen.ellipse((x - radius, y - radius, x + radius, y + radius), outline=color, width=2)
    data = io.BytesIO()
    image.save(data, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(data.getvalue()).decode("ascii")
