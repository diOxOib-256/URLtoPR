"""Pydantic data contracts shared across recorder, analyzer, BGM generator, and Remotion."""

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

GenreType = Literal["game", "tool", "diagnostic"]
AspectRatioType = Literal["16:9", "9:16"]
ActionType = Literal["navigate", "click", "input", "scroll", "wait", "highlight"]


class JobConfig(BaseModel):
    """Top-level configuration for a single PR video generation job."""

    job_id: str = Field(..., min_length=1, description="Unique identifier for the render job")
    target_url: str = Field(..., min_length=1, description="Public URL of the web app/game/diagnostic site")
    app_title: str = Field(..., min_length=1, description="Display title of the product")
    genre: GenreType = Field(..., description="Determines visual template and BGM prompt")
    aspect_ratio: AspectRatioType = Field(default="16:9")
    scenario_script_path: str = Field(
        ...,
        min_length=1,
        description="Path to external .py file defining async def run_scenario(page, logger)",
    )
    bgm_prompt_override: Optional[str] = Field(default=None)
    output_dir: str = Field(default="./outputs")


class ActionLogEntry(BaseModel):
    """Single timestamped user/browser action captured during Playwright recording."""

    timestamp_sec: float = Field(..., ge=0.0, description="Elapsed seconds since recording started")
    action_type: ActionType
    description: str = Field(..., description="Short human-readable note of what happened")
    screenshot_path: Optional[str] = Field(default=None)
    focus_box: Optional[dict[str, float]] = Field(
        default=None,
        description="Normalized coordinates {x, y, width, height} (0.0 to 1.0) for zoom focus",
    )

    @field_validator("focus_box")
    @classmethod
    def validate_focus_box(cls, value: Optional[dict[str, float]]) -> Optional[dict[str, float]]:
        if value is None:
            return None
        required_keys = {"x", "y", "width", "height"}
        if not required_keys.issubset(value.keys()):
            missing = required_keys - set(value.keys())
            raise ValueError(f"focus_box is missing keys: {sorted(missing)}")
        clamped: dict[str, float] = {}
        for key in ("x", "y", "width", "height"):
            clamped[key] = max(0.0, min(1.0, float(value[key])))
        return clamped


class SubtitleSegment(BaseModel):
    """Timed Japanese PR caption and optional camera zoom target for Remotion."""

    start_sec: float = Field(..., ge=0.0)
    end_sec: float = Field(..., ge=0.0)
    text: str = Field(..., min_length=1, max_length=45, description="Punchy Japanese PR caption")
    emphasis: bool = Field(default=False, description="True for climax/result reveal")
    zoom_target: Optional[dict[str, float]] = Field(default=None)

    @field_validator("zoom_target")
    @classmethod
    def validate_zoom_target(cls, value: Optional[dict[str, float]]) -> Optional[dict[str, float]]:
        if value is None:
            return None
        required_keys = {"x", "y", "width", "height"}
        if not required_keys.issubset(value.keys()):
            return None
        return {
            key: max(0.0, min(1.0, float(value[key])))
            for key in ("x", "y", "width", "height")
        }

    @model_validator(mode="after")
    def validate_time_range(self) -> "SubtitleSegment":
        if self.end_sec <= self.start_sec:
            raise ValueError(
                f"SubtitleSegment end_sec ({self.end_sec}) must be greater than start_sec ({self.start_sec})"
            )
        return self


class RemotionRenderProps(BaseModel):
    """Props JSON payload serialized for `npx remotion render --props=props.json`."""

    app_title: str
    genre: GenreType
    aspect_ratio: AspectRatioType
    video_src: str = Field(..., description="Relative path inside remotion/public/assets/")
    bgm_src: str = Field(..., description="Relative path inside remotion/public/assets/")
    duration_sec: float = Field(..., gt=0.0)
    fps: int = Field(default=30, gt=0)
    subtitles: list[SubtitleSegment]
