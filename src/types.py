"""Pydantic data contracts shared across recorder, analyzer, BGM generator, Remotion, and PR30."""

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

GenreType = Literal["game", "tool", "diagnostic"]
AspectRatioType = Literal["16:9", "9:16"]
TemplateType = Literal["remotion", "pr30"]
ActionType = Literal["navigate", "click", "input", "scroll", "wait", "highlight"]


class PR30CopyConfig(BaseModel):
    """Customizable Japanese copy & OGP settings for the PR30 (30-second design-edited) template.

    Defaults match the Daily Tower reference specification and can be overridden per site
    via CLI flags or a JSON file (`--pr30-copy`).
    """

    # Segment 1: Hook (6.0s)
    s1_label: str = Field(default="ブラウザゲーム")
    s1_title: str = Field(default="毎日、新しい階が増える塔")
    s1_badge: str = Field(default="基本プレイ無料")

    # Segment 2: Controls (6.0s)
    s2_label: str = Field(default="シンプル操作")
    s2_title: str = Field(default="操作はコマンドを選ぶだけ")
    s2_sub: str = Field(default="スキル・弱点・状態異常を使い分ける")

    # Segment 3: 4-Split Showcase (6.8s)
    s3_label: str = Field(default="毎日更新")
    s3_title: str = Field(default="新しい階が、増えていく")

    # Segment 4: Mobile Showcase (6.8s)
    s4_label: str = Field(default="スマホ対応")
    s4_title: str = Field(default="スマホでも、そのまま遊べる")
    s4_sub: str = Field(default="縦画面レイアウト最適化")

    # Segment 5: End Card (6.0s)
    s5_tagline: str = Field(default="毎日登る、終わりなき塔")
    s5_url_chip: Optional[str] = Field(
        default=None,
        description="Display domain in URL chip; auto-extracted from target_url if omitted",
    )
    s5_chips: list[str] = Field(
        default_factory=lambda: ["毎日 +1階", "ブラウザで即プレイ"],
        min_length=1,
        max_length=3,
    )
    ogp_image_url: Optional[str] = Field(
        default=None,
        description="Optional explicit og:image URL or local image path; auto-scraped from target_url if omitted",
    )


class JobConfig(BaseModel):
    """Top-level configuration for a single PR video generation job."""

    job_id: str = Field(..., min_length=1, description="Unique identifier for the render job")
    target_url: str = Field(..., min_length=1, description="Public URL of the web app/game/diagnostic site")
    app_title: str = Field(..., min_length=1, description="Display title of the product")
    genre: GenreType = Field(..., description="Determines visual template and BGM prompt")
    aspect_ratio: AspectRatioType = Field(default="16:9")
    template: TemplateType = Field(
        default="remotion",
        description="Rendering template: 'remotion' (default) or 'pr30' (30s design-edited FFmpeg+PIL)",
    )
    scenario_script_path: str = Field(
        ...,
        min_length=1,
        description="Path to external .py file defining async def run_scenario(page, logger)",
    )
    bgm_prompt_override: Optional[str] = Field(default=None)
    output_dir: str = Field(default="./outputs")
    pr30_copy: Optional[PR30CopyConfig] = Field(default=None)
    mobile_video_path: Optional[str] = Field(
        default=None,
        description="Optional pre-recorded 390x844 mobile video (.mp4 or .webm) for PR30 Segment 4",
    )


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
