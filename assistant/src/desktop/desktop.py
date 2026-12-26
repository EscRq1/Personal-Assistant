"""X11 backend. Imports requiring DISPLAY are delayed until startup."""

import base64
import io
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from secrets import token_hex
from threading import Event, Lock

from PIL import Image, ImageChops

from . import grounding, windows, workflows
from .models import (
    ActRequest,
    Difference,
    Observation,
    ObserveRequest,
    Point,
    Ref,
    Settings,
    Tile,
    WindowView,
)
from .state import Tracker, annotate, changed_box, fingerprint

# Module policy and limits (preserve defaults unless intentionally tuning).
PIXEL_DIFF_THRESHOLD = 24
STALE_FRAME_PIXEL_THRESHOLD = 12
STALE_FRAME_CHANGE_RATIO = 0.08
STALE_TARGET_CHANGE_RATIO = 0.035
STABILITY_PIXEL_THRESHOLD = 10
STABILITY_CHANGE_RATIO = 0.001
STABILITY_QUIET_FRAMES = 2
ACTION_VISUAL_CHANGE_RATIO = 0.0005
STABILITY_MIN_SECONDS = 0.45
STABILITY_MAX_SECONDS = 1.25


class DesktopError(Exception):
    def __init__(self, status: int, message: str):
        self.status = status
        super().__init__(message)


@dataclass
class Window:
    active: int = 0
    focus: int = 0
    pid: int = 0
    title: str = ""
    pointer: tuple | None = None
    controls: list = field(default_factory=list)
    source: str = "atspi unavailable"

    @property
    def identity(self):
        return self.active, self.focus, self.pid


class X11Backend:
    def __init__(self):
        import mss
        import pyautogui
        from Xlib.display import Display

        self.mss = mss
        self.input = pyautogui
        self.input.PAUSE = 0
        self.input.FAILSAFE = True
        # One X screen is used for both capture and input.
        self.display = Display()
        self.width, self.height = self.screen_size()

    def screen_size(self):
        # Query current root geometry: PyAutoGUI's X11 screen dimensions can
        # be cached, and coordinate mappings must match the captured screen.
        geometry = self.display.screen().root.get_geometry()
        return geometry.width, geometry.height

    def capture(self):
        width, height = self.screen_size()
        with self.mss.mss() as capture:
            shot = capture.grab({"left": 0, "top": 0, "width": width, "height": height})
            return Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")

    def window(self):
        from Xlib import X, error

        root = self.display.screen().root
        pointer = root.query_pointer()
        focus = self.display.get_input_focus().focus
        info = Window(focus=getattr(focus, "id", focus) or 0, pointer=(pointer.root_x, pointer.root_y))

        def prop(obj, name):
            result = obj.get_full_property(self.display.intern_atom(name), X.AnyPropertyType)
            return result.value if result is not None else []

        try:
            active = prop(root, "_NET_ACTIVE_WINDOW")
            if len(active) and active[0]:
                info.active = int(active[0])
                window = self.display.create_resource_object("window", info.active)
                pid = prop(window, "_NET_WM_PID")
                info.pid = int(pid[0]) if len(pid) else 0
                title = prop(window, "_NET_WM_NAME")
                info.title = (
                    bytes(title).decode("utf8", "replace")
                    if len(title)
                    else str(window.get_wm_name() or "")
                )[:512]
        except (error.XError, ValueError, TypeError, UnicodeError):
            pass  # Window disappeared or its metadata is unavailable.
        return info

    def valid_keys(self, keys):
        mapping = self.input.platformModule.keyboardMapping
        return all(key in self.input.KEYBOARD_KEYS and mapping.get(key) for key in keys)

    def move(self, point):
        self.input.moveTo(point.x, point.y)

    def down(self, button):
        self.input.mouseDown(button=button)

    def up(self, button):
        # A corner fail-safe must never prevent releasing a held input.
        self.input.FAILSAFE = False
        try:
            self.input.mouseUp(button=button)
        finally:
            self.input.FAILSAFE = True

    def key_down(self, key):
        self.input.keyDown(key)

    def key_up(self, key):
        self.input.FAILSAFE = False
        try:
            self.input.keyUp(key)
        finally:
            self.input.FAILSAFE = True

    def scroll(self, steps):
        self.input.scroll(steps)

    def type_character(self, character):
        key = {"\n": "enter", "\t": "tab"}.get(character, character)
        self.input.press(key)


def changed(first, second, threshold=PIXEL_DIFF_THRESHOLD):
    """Fraction of pixels with a significant change in any RGB channel."""
    if first.size != second.size:
        return 1.0
    r, g, b = ImageChops.difference(first, second).split()
    histogram = ImageChops.lighter(ImageChops.lighter(r, g), b).histogram()
    return sum(histogram[threshold:]) / (first.width * first.height)


def preview(image):
    return image.resize((256, 144), Image.Resampling.BILINEAR)


class Desktop:
    def __init__(self, backend, frame_ttl=None, *, settings=None, virtual=False):
        self.backend = backend
        self.settings = settings or Settings()
        self.virtual = virtual
        self.frame_ttl = self.settings.frame_ttl if frame_ttl is None else frame_ttl
        self.lock = Lock()
        self.stopped = Event()
        self.frame_time = 0.0
        self.reset_frames()

    def reset_frames(self):
        self.tracker = Tracker()
        self.window_list = []
        self.marked = self.settings.annotated
        self._clear_view()

    def _clear_view(self):
        self.candidates = None
        self.frame = self.screen = self.box = None
        self.window = Window()
        self.refs = {}

    def _window(self):
        return self.backend.window() if hasattr(self.backend, "window") else Window()

    def _require_frame(self, frame_id):
        if self.frame is None or frame_id != self.frame.frame_id:
            raise DesktopError(409, "Frame consumed or replaced. Observe again.")
        if time.monotonic() - self.frame_time > self.frame_ttl:
            self.reset_frames()
            raise DesktopError(409, "Frame expired. Observe again.")
        return self.frame

    def _ref(self, ref):
        if ref not in self.refs:
            raise DesktopError(422, "Unknown ref. Use a target from the latest view.")
        return self.refs[ref]

    def _point(self, point):
        if getattr(point, "ref", None) is not None:
            return self._ref(point.ref)
        w, h = self.frame.width, self.frame.height
        if point.x >= w or point.y >= h:
            raise DesktopError(422, "Point outside image. Zoom using a tile.")
        l, t, r, b = self.box
        return Point(
            x=l + (2 * point.x + 1) * (r - l) // (2 * w), y=t + (2 * point.y + 1) * (b - t) // (2 * h)
        )

    def _region(self, region):
        l, t, r, b = self.box
        if isinstance(region, (WindowView, Difference)):
            if self.frame.view != "full":
                raise DesktopError(422, "Use an overview for window and change crops")
            if isinstance(region, WindowView):
                row = self.get_window(region.window_id)
                x, y, w, h = row["bounds"]
                if not row["visible"] or x >= r or y >= b or x + w <= 0 or y + h <= 0:
                    raise DesktopError(409, "Window is outside the visible screen")
                return max(0, x), max(0, y), min(r, x + w), min(b, y + h)
            if not self.tracker.change:
                raise DesktopError(422, "No changed area available")
            return tuple(self.tracker.change)
        if isinstance(region, Ref):
            p = self._ref(region.ref)
            return max(l, p.x - 320), max(t, p.y - 180), min(r, p.x + 320), min(b, p.y + 180)
        if isinstance(region, Tile):
            row, col = divmod(region.tile - 1, 3)

            # Overlap adjacent tiles so targets at boundaries remain visible.
            def span(start, end, index):
                length = end - start
                return (
                    start + max(0, (index * 6 - 1) * length // 18),
                    start + min(length, ((index * 6 + 7) * length + 17) // 18),
                )

            x1, x2 = span(l, r, col)
            y1, y2 = span(t, b, row)
            return x1, y1, x2, y2
        x2, y2 = region.x + region.width, region.y + region.height
        w, h = self.frame.width, self.frame.height
        if x2 > w or y2 > h:
            raise DesktopError(422, "Region must lie inside the referenced image.")
        return (
            l + region.x * (r - l) // w,
            t + region.y * (b - t) // h,
            l + (x2 * (r - l) + w - 1) // w,
            t + (y2 * (b - t) + h - 1) // h,
        )

    def _publish(self, box, crop, search=None):
        l, t, r, b = box
        image = self.screen.crop(box) if crop else self.screen
        if search is None:
            self.candidates = grounding.discover(self.settings, image, box, self.window, crop)
        targets, source = grounding.shortlist(
            *self.candidates,
            self.settings.max_targets,
            getattr(search, "query", None),
            getattr(search, "role", None),
        )
        self._check_stop()
        edge = self.settings.max_edge
        if edge and max(image.size) > edge:
            scale = edge / max(image.size)
            image = image.resize(
                (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
                Image.Resampling.LANCZOS,
            )

        def local(x, y):
            return Point(x=(x - l) * image.width // (r - l), y=(y - t) * image.height // (b - t))

        refs, labels = {}, []
        changes = self.tracker.track(targets, self.window.active, crop)
        if not crop and search is None:
            small = preview(self.screen)
            ratio = changed_box(self.tracker.preview, small)
            self.tracker.preview = small
            self.tracker.change = None
            if ratio:
                x1, y1, x2, y2 = ratio
                self.tracker.change = [
                    max(0, int(x1 * r) - 32),
                    max(0, int(y1 * b) - 32),
                    min(r, int(x2 * r) + 32),
                    min(b, int(y2 * b) + 32),
                ]
                changes["change_crop_available"] = True
            self.tracker.fingerprint = fingerprint(small, self.window.identity)
        for i, (x, y, role, name, states, bounds) in zip(self.tracker.current, targets):
            x1, y1, x2, y2 = bounds
            a = local(max(l, x1), max(t, y1))
            z = local(min(r - 1, x2 - 1), min(b - 1, y2 - 1))
            refs[i] = Point(x=x, y=y)
            point = local(x, y)
            row = {
                "ref": i,
                "bounds": [a.x, a.y, z.x + 1, z.y + 1],
                "role": role,
                "label": name,
                "at": [point.x, point.y],
            }
            if states:
                row["state"] = states
            labels.append(row)
        pointer = self.window.pointer
        cursor = None
        if pointer and l <= pointer[0] < r and t <= pointer[1] < b:
            cursor = local(*pointer)
        data = io.BytesIO()
        if self.marked:
            image = annotate(image, labels)
        image.save(data, format="PNG", compress_level=2)
        obs = Observation(
            frame_id=token_hex(5),
            captured_at=self.captured_at,
            width=image.width,
            height=image.height,
            origin_x=l,
            origin_y=t,
            screen_width=self.screen.width,
            screen_height=self.screen.height,
            view="region" if crop else "full",
            pointer=cursor,
            annotated=self.marked,
            changes=changes,
            windows=self.window_list,
            applications=self.settings.applications,
            active_window=grounding.clean(self.window.title),
            grounding=source,
            targets=labels,
            image_data_url="data:image/png;base64," + base64.b64encode(data.getvalue()).decode("ascii"),
        )
        self.frame, self.box, self.refs = obs, box, refs
        return obs

    def get_window(self, window_id):
        for item in self.window_list:
            if item["id"] == window_id:
                return item
        raise DesktopError(422, "Unknown window. Observe again.")

    def _fresh(self, image=None):
        self._clear_view()
        self.screen = image if image is not None else self.backend.capture()
        self.frame_time = time.monotonic()
        self.captured_at = datetime.now(timezone.utc).isoformat()
        self.window = self._window()
        self.window_list = (
            windows.inventory(self.backend.display) if hasattr(self.backend, "display") else []
        )
        for item in self.window_list:
            item["focused"] = item["id"] == self.window.active
        if (
            not self.virtual
            and self.settings.grounding in ("auto", "atspi")
            and self.window.pid
            and self.window.title
        ):
            try:
                self.window.controls = grounding.atspi(self.window)
                self.window.source = "atspi" if self.window.controls else "atspi empty"
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
        self._check_stop()
        return self._publish((0, 0, *self.screen.size), False)

    def observe(self, request=None):
        request = ObserveRequest.model_validate(request if request is not None else {})
        with self.lock:
            self._check_stop()
            self.marked = request.annotated if request.annotated is not None else self.settings.annotated
            if request.region is None:
                return self._fresh()
            self._require_frame(request.frame_id)
            return self._publish(self._region(request.region), True)

    def stop(self):
        self.stopped.set()
        return {"status": "stopping"}

    def resume(self):
        with self.lock:
            self.stopped.clear()
            self.reset_frames()
        return {"status": "ready"}

    def _check_stop(self):
        if self.stopped.is_set():
            raise DesktopError(409, "Desktop stopped. Resume and observe before acting.")

    def _wait(self, seconds):
        if self.stopped.wait(seconds):
            self._check_stop()

    def _resolve(self, action):
        if action.kind == "keypress" and not self.backend.valid_keys(action.keys):
            raise DesktopError(422, "Unknown key. Use names such as ctrl, enter, left.")
        if action.kind == "drag":
            return action.model_copy(update={"path": [self._point(p) for p in action.path]})
        if action.kind in ("click", "move", "scroll") and (action.ref or action.x is not None):
            point = self._point(action)
            return action.model_copy(update={"x": point.x, "y": point.y, "ref": None})
        return action

    def _verify_control(self, ref):
        # Native widgets can move between the screenshot and the accessibility query.
        if ref is None or self.tracker.current[ref][0] == "word":
            return
        target = next(row for row in self.frame.targets if row["ref"] == ref)
        point = self.refs[ref]
        expected = (
            point.x,
            point.y,
            target["role"],
            target["label"],
            target.get("state", []),
            self.tracker.current[ref][2],
        )
        try:
            current = grounding.visible(grounding.atspi(self.window), self.box)
        except (OSError, ValueError, subprocess.SubprocessError):
            current = []
        if expected not in current:
            self.reset_frames()
            raise DesktopError(409, "Control moved or disappeared. No input sent. Observe again.")

    def _preflight(self, action):
        live = self.backend.capture()
        now = self._window()
        if live.size != self.screen.size or now.identity != self.window.identity:
            raise DesktopError(409, "Focus or geometry changed. No input sent. Observe again.")
        if changed(preview(self.screen), preview(live), STALE_FRAME_PIXEL_THRESHOLD) > STALE_FRAME_CHANGE_RATIO:
            raise DesktopError(409, "Screen changed. No input sent. Observe again.")
        points = []
        if action.kind in ("click", "move", "scroll"):
            if action.x is not None:
                points = [(action.x, action.y)]
            elif now.pointer != self.window.pointer:
                raise DesktopError(409, "Pointer moved. Observe and specify a scroll target.")
            elif now.pointer:
                points = [now.pointer]
        elif action.kind == "drag":
            points = [(p.x, p.y) for p in (action.path[0], action.path[-1])]
        for x, y in points:
            box = (max(0, x - 32), max(0, y - 20), min(live.width, x + 33), min(live.height, y + 21))
            if changed(self.screen.crop(box), live.crop(box)) > STALE_TARGET_CHANGE_RATIO:
                raise DesktopError(409, "Target changed. No input sent. Observe again.")
        return live

    def _settle(self, before):
        # A quiet pair of samples after a change, or a longer grace period for slow starts.
        start = time.monotonic()
        base = previous = preview(before)
        quiet = 0
        while True:
            self._wait(0.085)
            image = self.backend.capture()
            current = preview(image)
            quiet = quiet + 1 if changed(previous, current, STABILITY_PIXEL_THRESHOLD) < STABILITY_CHANGE_RATIO else 0
            delta = changed(base, current, 10)
            elapsed = time.monotonic() - start
            stable = quiet >= STABILITY_QUIET_FRAMES and (delta > ACTION_VISUAL_CHANGE_RATIO or elapsed >= STABILITY_MIN_SECONDS)
            if stable or elapsed >= STABILITY_MAX_SECONDS:
                return image, {
                    "settled": stable,
                    "visual_change": delta > ACTION_VISUAL_CHANGE_RATIO,
                    "sample_ms": round(1000 * elapsed),
                }
            previous = current

    def act(self, request: ActRequest):
        request = ActRequest.model_validate(request)
        with self.lock:
            self._check_stop()
            self._require_frame(request.frame_id)
            return workflows.run(self, request.action)

    def _single(self, primitive):
        self._check_stop()
        if time.monotonic() - self.frame_time > self.frame_ttl:
            raise DesktopError(409, "Frame expired during operation. Observe again.")
        action = self._resolve(primitive)
        self._verify_control(getattr(primitive, "ref", None))
        self.frame = None  # Never replay partial input.
        try:
            before = self.screen if action.kind == "wait" else self._preflight(action)
            previous = self.window.identity
            self._execute(action)
            image, feedback = self._settle(before)
            obs = self._fresh(image)
            feedback["focus_changed"] = self.window.identity != previous
            if not feedback["settled"]:
                feedback["hint"] = "UI still changing. Wait or observe again before acting."
            elif not feedback["visual_change"] and not feedback["focus_changed"]:
                feedback["hint"] = "No clear visible effect. Verify focus or zoom. Avoid blind retries."
            return {"status": "ok", "feedback": feedback, "observation": obs}
        except DesktopError:
            raise
        except Exception as error:
            raise DesktopError(
                503, f"Input may be partial ({type(error).__name__}). Observe again."
            ) from error

    def _execute(self, action):
        self._check_stop()
        kind = action.kind
        if kind == "window":
            original = self.get_window(action.window_id)
            current = next(
                (w for w in windows.inventory(self.backend.display) if w["id"] == action.window_id), None
            )
            if not current or any(current[k] != original[k] for k in ("pid", "title", "app", "bounds")):
                raise DesktopError(409, "Window changed. Observe again.")
            if action.operation == "move" and (
                action.x >= self.screen.width or action.y >= self.screen.height
            ):
                raise DesktopError(422, "Window origin outside screen")
            windows.operate(self.backend.display, action)
        elif kind == "open_application":
            windows.launch(action.name, self.settings.applications)
        elif kind in ("click", "move"):
            self.backend.move(action)
            if kind == "click":
                for index in range(action.clicks):
                    self._check_stop()
                    try:
                        self.backend.down(action.button)
                    finally:
                        self.backend.up(action.button)
                    if index + 1 < action.clicks:
                        self._wait(0.1)
        elif kind == "drag":
            self.backend.move(action.path[0])
            try:
                self.backend.down(action.button)
                for point in action.path[1:]:
                    self._wait(action.duration / (len(action.path) - 1))
                    self.backend.move(point)
            finally:
                self.backend.up(action.button)
        elif kind == "keypress":
            held = []
            try:
                for key in action.keys:
                    self._check_stop()
                    held.append(key)
                    self.backend.key_down(key)
                self._wait(action.hold)
            finally:
                for key in reversed(held):
                    self.backend.key_up(key)
        elif kind == "type":
            for character in action.text:
                self._check_stop()
                if self._window().identity != self.window.identity:
                    raise DesktopError(
                        409, "Focus changed. Typing interrupted, possibly partial. Observe again."
                    )
                self.backend.type_character(character)
                self._wait(action.interval)
        elif kind == "scroll":
            if action.x is not None:
                self.backend.move(action)
                self._wait(0.06)
            self.backend.scroll(action.steps)
        elif kind == "wait":
            self._wait(action.seconds)
