"""Wire types for the desktop worker. Only the worker knows native targets."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True, hide_input_in_errors=True)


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


class ObserveRequest(Model):
    region: Region | Tile | Ref | None = None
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
    path: list[Point] = Field(min_length=2, max_length=500)
    duration: float = Field(default=0.5, ge=0.05, le=10)
    button: Button = "left"


class Scroll(Target):
    kind: Literal["scroll"]
    steps: int = Field(ge=-100, le=100)

    @field_validator("steps")
    @classmethod
    def nonzero(cls, value):
        if not value:
            raise ValueError("Scroll steps must be nonzero")
        return value


class Keypress(Model):
    kind: Literal["keypress"]
    keys: list[str] = Field(min_length=1, max_length=6)
    hold: float = Field(default=0.05, ge=0, le=10)


class TypeText(Model):
    kind: Literal["type"]
    text: str = Field(min_length=1, max_length=2000)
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


Action = Annotated[Click | Move | Drag | Scroll | Keypress | TypeText | Wait, Field(discriminator="kind")]


class ActRequest(Model):
    frame_id: str
    action: Action


class Settings(Model):
    grounding: Literal["auto", "atspi", "ocr", "off"] = "auto"
    ocr_lang: str = Field(default="eng", pattern=r"^[a-zA-Z0-9_+]{1,64}$")
    max_edge: int = Field(default=1440, ge=0, le=7680)
    max_targets: int = Field(default=32, ge=1, le=80)
    frame_ttl: float = Field(default=90.0, ge=1, le=600)

    @field_validator("max_edge")
    @classmethod
    def usable_size(cls, value):
        if 0 < value < 320:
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
    pointer: Point | None = None
    targets: list[dict] = Field(default_factory=list)
    grounding: str = ""


class ActResult(Model):
    status: Literal["ok"] = "ok"
    observation: Observation
    feedback: dict = Field(default_factory=dict)
