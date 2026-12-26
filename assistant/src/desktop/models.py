"""Wire types for the desktop worker. Only the worker knows native targets."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MAX_DRAG_POINTS = 500
MAX_SCROLL_STEPS = 100
MAX_KEY_CHORD_KEYS = 6
MAX_TYPE_CHARS = 2000
MAX_QUERY_CHARS = 100
MAX_ROLE_CHARS = 40
MAX_FILL_CHARS = 500
MAX_OPTION_CHARS = 100
MAX_WINDOW_COORD = 16384
MAX_WINDOW_DIMENSION = 7680
MAX_SEQUENCE_STEPS = 5
MAX_EXPECTATION_CHARS = 100
MAX_SEQUENCE_TEXT_CHARS = 600
MAX_CONFIGURED_APPLICATIONS = 40
DEFAULT_FRAME_EDGE = 1440
DEFAULT_MAX_TARGETS = 32
MAX_TARGETS = 80
DEFAULT_FRAME_TTL_SECONDS = 90.0
MAX_FRAME_TTL_SECONDS = 600
MIN_FRAME_EDGE = 320


class Model(BaseModel):
    model_config = ConfigDict(
        extra="forbid", allow_inf_nan=False, strict=True, hide_input_in_errors=True
    )


class Point(Model):
    x: int = Field(ge=0)
    y: int = Field(ge=0)


class Region(Point):
    width: int = Field(ge=1)
    height: int = Field(ge=1)


class Tile(Model):
    tile: int = Field(ge=1, le=9)


class Ref(Model):
    ref: int = Field(ge=1)


class WindowView(Model):
    window_id: int = Field(gt=0)


class Difference(Model):
    changed: Literal[True]


class ObserveRequest(Model):
    annotated: bool | None = None
    region: Region | Tile | Ref | WindowView | Difference | None = None
    frame_id: str | None = None

    @model_validator(mode="after")
    def region_needs_frame(self):
        if (self.region is None) != (self.frame_id is None):
            raise ValueError("Provide region and frame_id together, or omit both for a fresh view")
        return self


class Target(Model):
    x: int | None = Field(default=None, ge=0)
    y: int | None = Field(default=None, ge=0)
    ref: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def location(self):
        if (self.x is None) != (self.y is None) or (self.ref is not None and self.x is not None):
            raise ValueError("Use ref alone or both x and y")
        if self.kind != "scroll" and self.ref is None and self.x is None:
            raise ValueError("Missing ref or x and y")
        return self


Button = Literal["left", "middle", "right"]


class Click(Target):
    kind: Literal["click"]
    button: Button = "left"
    clicks: int = Field(default=1, ge=1, le=2)


class Move(Target):
    kind: Literal["move"]


class Drag(Model):
    kind: Literal["drag"]
    path: list[Point] = Field(min_length=2, max_length=MAX_DRAG_POINTS)
    duration: float = Field(default=0.5, ge=0.05, le=10)
    button: Button = "left"


class Scroll(Target):
    kind: Literal["scroll"]
    steps: int = Field(ge=-MAX_SCROLL_STEPS, le=MAX_SCROLL_STEPS)

    @field_validator("steps")
    @classmethod
    def nonzero(cls, value):
        if not value:
            raise ValueError("Scroll steps must be nonzero")
        return value


class Keypress(Model):
    kind: Literal["keypress"]
    keys: list[str] = Field(min_length=1, max_length=MAX_KEY_CHORD_KEYS)
    hold: float = Field(default=0.05, ge=0, le=10)


class TypeText(Model):
    kind: Literal["type"]
    text: str = Field(min_length=1, max_length=MAX_TYPE_CHARS)
    interval: float = Field(default=0.01, ge=0, le=0.05)

    @field_validator("text")
    @classmethod
    def supported_text(cls, value):
        if any(c not in "\n\t" and not 32 <= ord(c) <= 126 for c in value):
            raise ValueError("Typing supports printable ASCII, tabs and newlines")
        return value


class Wait(Model):
    kind: Literal["wait"]
    seconds: float = Field(default=0.25, ge=0, le=10)


class Query(Model):
    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    role: str | None = Field(default=None, min_length=1, max_length=MAX_ROLE_CHARS)

    @field_validator("query")
    @classmethod
    def usable(cls, value):
        if not value.strip():
            raise ValueError("Empty search")
        return value.strip()


class Find(Query):
    kind: Literal["find"]


class WaitFor(Query):
    kind: Literal["wait_for"]
    timeout: float = Field(default=5, gt=0, le=20)


class ScrollUntil(Query):
    kind: Literal["scroll_until"]
    direction: Literal["up", "down"] = "down"
    max_scrolls: int = Field(default=5, ge=1, le=10)
    ref: int | None = Field(default=None, gt=0)


class Fill(Ref):
    kind: Literal["fill"]
    text: str = Field(min_length=1, max_length=MAX_FILL_CHARS, pattern=r"^[ -~]+$")
    clear: bool = True


class Select(Ref):
    kind: Literal["select"]
    option: str = Field(min_length=1, max_length=MAX_OPTION_CHARS, pattern=r"^[ -~]+$")


class Launch(Model):
    kind: Literal["open_application"]
    name: str = Field(pattern=r"^[a-zA-Z0-9_-][a-zA-Z0-9._-]{0,119}\.desktop$")


class WindowOp(WindowView):
    kind: Literal["window"]
    operation: Literal["focus", "restore", "maximize", "minimize", "move", "resize"]
    x: int | None = Field(default=None, ge=0, le=MAX_WINDOW_COORD)
    y: int | None = Field(default=None, ge=0, le=MAX_WINDOW_COORD)
    width: int | None = Field(default=None, ge=64, le=MAX_WINDOW_DIMENSION)
    height: int | None = Field(default=None, ge=64, le=MAX_WINDOW_DIMENSION)

    @model_validator(mode="after")
    def shape(self):
        fields = {k for k in ("x", "y", "width", "height") if getattr(self, k) is not None}
        if fields != {"move": {"x", "y"}, "resize": {"width", "height"}}.get(self.operation, set()):
            raise ValueError("Move needs x,y. Resize needs width,height.")
        return self


class ListWindows(Model):
    kind: Literal["list_windows"]


Primitive = Annotated[
    Click | Move | Drag | Scroll | Keypress | TypeText | Wait, Field(discriminator="kind")
]


class Sequence(Model):
    kind: Literal["sequence"]
    steps: list[Primitive] = Field(min_length=1, max_length=MAX_SEQUENCE_STEPS)
    # An optional label required after each step, in order.
    expect: list[str | None] | None = Field(default=None, max_length=MAX_SEQUENCE_STEPS)

    @model_validator(mode="after")
    def check_sequence(self):
        if self.expect is not None and (
            len(self.expect) != len(self.steps)
            or any(t is not None and (not t.strip() or len(t) > MAX_EXPECTATION_CHARS) for t in self.expect)
        ):
            raise ValueError("Supply one condition per step")
        if sum(len(s.text) for s in self.steps if s.kind == "type") > MAX_SEQUENCE_TEXT_CHARS:
            raise ValueError("Too much sequence text")
        if any(s.kind == "drag" for s in self.steps):
            raise ValueError("Drag must be a standalone action")
        if any(s.kind in ("move", "click", "scroll") and not s.ref for s in self.steps[1:]):
            raise ValueError("Later pointer steps require a tracked ref")
        return self


Action = Annotated[
    Click
    | Move
    | Drag
    | Scroll
    | Keypress
    | TypeText
    | Wait
    | Find
    | WaitFor
    | ScrollUntil
    | Fill
    | Select
    | Launch
    | WindowOp
    | ListWindows
    | Sequence,
    Field(discriminator="kind"),
]


class ActRequest(Model):
    frame_id: str
    action: Action


class Settings(Model):
    annotated: bool = True
    applications: list[str] = Field(default_factory=list, max_length=MAX_CONFIGURED_APPLICATIONS)
    grounding: Literal["auto", "atspi", "ocr", "off"] = "auto"
    ocr_lang: str = Field(default="eng", pattern=r"^[a-zA-Z0-9_+]{1,64}$")
    max_edge: int = Field(default=DEFAULT_FRAME_EDGE, ge=0, le=MAX_WINDOW_DIMENSION)
    max_targets: int = Field(default=DEFAULT_MAX_TARGETS, ge=1, le=MAX_TARGETS)
    frame_ttl: float = Field(default=DEFAULT_FRAME_TTL_SECONDS, ge=1, le=MAX_FRAME_TTL_SECONDS)

    @field_validator("max_edge")
    @classmethod
    def usable_size(cls, value):
        if 0 < value < MIN_FRAME_EDGE:
            raise ValueError("Use 0 for native size or at least 320 pixels")
        return value


class Observation(Model):
    frame_id: str
    captured_at: str
    width: int
    height: int
    image_data_url: str
    origin_x: int = 0
    origin_y: int = 0
    screen_width: int
    screen_height: int
    coordinate_space: Literal["image"] = "image"
    view: Literal["full", "region"] = "full"
    active_window: str = ""
    annotated: bool = False
    changes: dict = Field(default_factory=dict)
    windows: list[dict] = Field(default_factory=list)
    applications: list[str] = Field(default_factory=list)
    pointer: Point | None = None
    targets: list[dict] = Field(default_factory=list)
    grounding: str = ""


class ActResult(Model):
    status: Literal["ok"] = "ok"
    observation: Observation
    feedback: dict = Field(default_factory=dict)
