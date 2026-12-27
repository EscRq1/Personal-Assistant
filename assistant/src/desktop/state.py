"""Short-lived element identity, change reports, and visual labels."""

from collections import deque
from hashlib import blake2s

from PIL import ImageChops, ImageDraw, ImageFont

# Module policy and limits (preserve defaults unless intentionally tuning).
VISUAL_MASK_THRESHOLD = 12
TARGET_MATCH_THRESHOLD = 0.45
TARGET_MATCH_MARGIN = 0.12
VISUAL_HISTORY_SIZE = 8


def overlap(a, b):
    x, y, r, s = a
    u, v, w, z = b
    inter = max(0, min(r, w) - max(x, u)) * max(0, min(s, z) - max(y, v))
    return inter / max(1, (r - x) * (s - y) + (w - u) * (z - v) - inter)


def fingerprint(image, window):
    small = image.convert("L").resize((32, 18))
    return window, blake2s(bytes(v // 24 for v in small.tobytes()), digest_size=8).hexdigest()


def changed_box(old, new):
    if old is None or old.size != new.size:
        return None
    diff = ImageChops.difference(old, new)
    mask = diff.convert("L").point(lambda v: 255 if v >= VISUAL_MASK_THRESHOLD else 0)
    if not mask.getbbox():
        return None
    x, y, r, b = mask.getbbox()
    sx, sy = old.size
    return (x / sx, y / sy, r / sx, b / sy)


class Tracker:
    def __init__(self):
        self.counter = 0
        self.previous = {}
        self.window = None
        self.history = deque(maxlen=VISUAL_HISTORY_SIZE)
        self.preview = None
        self.change = None
        self.current = {}
        self.crops = {}
        self.fingerprint = None
        self.blocked = None

    def track(self, rows, window, crop):
        # Only a full sample advances the change baseline. Resolve ambiguity by
        # allocating a new number instead of reusing a nearby duplicate's ID.
        pool = {**self.previous, **self.crops} if self.window == window else {}
        current = {}
        for x, y, role, name, states, box in rows:
            item = (role, name, box, tuple(states))
            matches = sorted(
                (
                    (overlap(box, old[2]), key)
                    for key, old in pool.items()
                    if old[:2] == item[:2] and key not in current
                ),
                reverse=True,
            )
            if (
                matches
                and matches[0][0] >= TARGET_MATCH_THRESHOLD
                and (len(matches) == 1 or matches[0][0] - matches[1][0] > TARGET_MATCH_MARGIN)
            ):
                key = matches[0][1]
            else:
                self.counter += 1
                key = self.counter
            current[key] = item
        self.current = current
        if crop:
            self.crops = current
            return {}
        diff = {
            "appeared": sorted(current.keys() - self.previous.keys()),
            "disappeared": sorted(self.previous.keys() - current.keys()),
            "modified": [
                {"ref": k, "state": list(v[3]), "moved": v[2] != self.previous[k][2]}
                for k, v in current.items()
                if k in self.previous and self.previous[k] != v
            ],
            "window_changed": self.window is not None and self.window != window,
        }
        self.previous = current
        self.crops = {}
        self.window = window
        return diff

    def stalled(self, action):
        signature = blake2s(action.model_dump_json().encode(), digest_size=12).digest()
        return self.blocked == (signature, self.fingerprint)

    def record(self, action, before, after):
        signature = blake2s(action.model_dump_json().encode(), digest_size=12).digest()
        self.history.append((signature, before, after))
        recent = list(self.history)
        self.blocked = None
        if len(recent) >= 3 and all(s == signature and a == b == after for s, a, b in recent[-3:]):
            self.blocked = (signature, after)
            return "repeated action without visible progress"
        if len(recent) >= 4 and all(recent[i] == recent[i - 2] for i in (-1, -2)) and before != after:
            self.blocked = (recent[-2][0], after)
            return "repeating two-state cycle"
        return None


def annotate(image, labels):
    output = image.copy()
    pen = ImageDraw.Draw(output)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 13)
    except OSError:
        font = ImageFont.load_default()
    occupied = []
    for target in labels:
        x, y, r, b = target["bounds"]
        color = "#7635b8" if target["role"] == "word" else "#00618c"
        if "editable" in target.get("state", []):
            color = "#006743"
        pen.rectangle((x, y, r - 1, b - 1), outline=color, width=2)
        label = str(target["ref"])
        width = round(pen.textlength(label, font=font)) + 8
        height = 19
        for left, top in [
            (x, y - height),
            (r - width, b),
            (x - width, y),
            (r, y),
            (x, y),
            (r - width, y - height),
        ]:
            left = max(0, min(left, image.width - width))
            top = max(0, min(top, image.height - height))
            box = (left, top, left + width, top + height)
            if (
                width > image.width
                or height > image.height
                or any(overlap(box, q) > 0 for q in occupied)
            ):
                continue
            occupied.append(box)
            pen.rectangle(box, fill=color)
            pen.text((left + 4, top + 1), label, font=font, fill="white")
            target["marked"] = True
            break
    return output
