"""Module 1: Playwright Browser Recorder, ScenarioLogger, and FFmpeg MP4 normalizer."""

from __future__ import annotations

import asyncio
import importlib.util
import inspect
import json
import logging
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Coroutine, Optional

from playwright.async_api import Page, async_playwright

from src.types import ActionLogEntry, ActionType, AspectRatioType, JobConfig

logger_mod = logging.getLogger(__name__)

VIEWPORT_BY_ASPECT_RATIO: dict[AspectRatioType, tuple[int, int]] = {
    "16:9": (1920, 1080),
    "9:16": (1080, 1920),
}

CHROMIUM_ARGS: list[str] = [
    "--no-sandbox",
    "--disable-dev-shm-usage",
    "--use-gl=angle",
    "--use-angle=swiftshader",
    "--enable-webgl",
    "--ignore-gpu-blocklist",
]

SCENARIO_HARD_TIMEOUT_SEC = 120.0
ScenarioCallable = Callable[[Page, "ScenarioLogger"], Coroutine[Any, Any, None]]


class ScenarioLogger:
    """Helper passed into external `run_scenario(page, logger)` scripts.

    Records elapsed timestamps, screenshots, normalized bounding boxes for zoom focus,
    and provides smooth eased scrolling for clean video output.
    """

    def __init__(
        self,
        page: Page,
        screenshots_dir: Path,
        viewport_width: int,
        viewport_height: int,
    ) -> None:
        self._page = page
        self._screenshots_dir = screenshots_dir
        self._screenshots_dir.mkdir(parents=True, exist_ok=True)
        self._viewport_width = viewport_width
        self._viewport_height = viewport_height
        self._start_time: float = time.monotonic()
        self._entries: list[ActionLogEntry] = []

    def reset_timer(self) -> None:
        """Reset elapsed-time reference to right now (called when scenario begins)."""
        self._start_time = time.monotonic()

    @property
    def elapsed_sec(self) -> float:
        return max(0.0, time.monotonic() - self._start_time)

    @property
    def entries(self) -> list[ActionLogEntry]:
        return list(self._entries)

    async def _compute_focus_box(self, selector: str) -> Optional[dict[str, float]]:
        try:
            locator = self._page.locator(selector).first
            box = await locator.bounding_box(timeout=3000)
            if not box:
                logger_mod.warning("Selector '%s' returned no bounding box.", selector)
                return None

            x = max(0.0, min(1.0, box["x"] / self._viewport_width))
            y = max(0.0, min(1.0, box["y"] / self._viewport_height))
            width = max(0.0, min(1.0 - x, box["width"] / self._viewport_width))
            height = max(0.0, min(1.0 - y, box["height"] / self._viewport_height))
            if width <= 0.0 or height <= 0.0:
                return None
            return {
                "x": round(x, 4),
                "y": round(y, 4),
                "width": round(width, 4),
                "height": round(height, 4),
            }
        except Exception as exc:  # pragma: no cover - defensive around external selectors
            logger_mod.warning("Failed to compute focus_box for selector '%s': %s", selector, exc)
            return None

    async def log(
        self,
        action_type: ActionType,
        description: str,
        selector: Optional[str] = None,
    ) -> ActionLogEntry:
        """Capture timestamp, screenshot PNG, and optional normalized focus_box."""
        timestamp_sec = round(self.elapsed_sec, 3)
        idx = len(self._entries) + 1
        screenshot_path = self._screenshots_dir / f"step_{idx:03d}_{action_type}.png"

        saved_screenshot: Optional[str] = None
        try:
            await self._page.screenshot(path=str(screenshot_path), type="png")
            saved_screenshot = str(screenshot_path)
        except Exception as exc:  # pragma: no cover
            logger_mod.warning("Failed to take screenshot at step %d: %s", idx, exc)

        focus_box = await self._compute_focus_box(selector) if selector else None

        entry = ActionLogEntry(
            timestamp_sec=timestamp_sec,
            action_type=action_type,
            description=description,
            screenshot_path=saved_screenshot,
            focus_box=focus_box,
        )
        self._entries.append(entry)
        logger_mod.info(
            "[%.2fs] (%s) %s%s",
            entry.timestamp_sec,
            entry.action_type,
            entry.description,
            f" | focus={entry.focus_box}" if entry.focus_box else "",
        )
        return entry

    async def smooth_scroll(self, y_delta: int, duration_ms: int = 800) -> None:
        """Execute a cubic-eased smooth scroll using requestAnimationFrame."""
        duration_ms = max(50, int(duration_ms))
        await self._page.evaluate(
            """
            async ({ yDelta, durationMs }) => {
                await new Promise((resolve) => {
                    const startY = window.scrollY;
                    const startTime = performance.now();
                    const easeInOutCubic = (t) =>
                        t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;

                    const step = (now) => {
                        const elapsed = now - startTime;
                        const progress = Math.min(elapsed / durationMs, 1);
                        const eased = easeInOutCubic(progress);
                        window.scrollTo(0, startY + yDelta * eased);
                        if (progress < 1) {
                            requestAnimationFrame(step);
                        } else {
                            resolve();
                        }
                    };
                    requestAnimationFrame(step);
                });
            }
            """,
            {"yDelta": int(y_delta), "durationMs": duration_ms},
        )


def load_scenario_function(scenario_script_path: str) -> ScenarioCallable:
    """Dynamically load `async def run_scenario(page, logger)` from an external .py file."""
    script_path = Path(scenario_script_path).expanduser().resolve()
    if not script_path.is_file():
        raise FileNotFoundError(f"Scenario script not found: {script_path}")

    module_name = f"user_scenario_{script_path.stem}_{abs(hash(str(script_path)))}"
    spec = importlib.util.spec_from_file_location(module_name, str(script_path))
    if spec is None or spec.loader is None:
        raise ValueError(f"Unable to create module spec for scenario script: {script_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    run_scenario = getattr(module, "run_scenario", None)
    if run_scenario is None or not inspect.iscoroutinefunction(run_scenario):
        raise ValueError(
            f"Scenario script '{script_path}' must define `async def run_scenario(page, logger)`."
        )
    return run_scenario


def probe_video_duration(video_path: Path) -> float:
    """Probe exact video duration in seconds via ffprobe, with OpenCV fallback."""
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "json",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(result.stdout)
        duration = float(payload["format"]["duration"])
        if duration > 0:
            return duration
    except Exception as exc:
        logger_mod.warning("ffprobe duration lookup failed (%s); falling back to OpenCV.", exc)

    try:
        import cv2  # type: ignore

        cap = cv2.VideoCapture(str(video_path))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
            if fps > 0 and frame_count > 0:
                return float(frame_count / fps)
        finally:
            cap.release()
    except Exception as exc:  # pragma: no cover
        logger_mod.warning("OpenCV duration probe failed: %s", exc)

    raise RuntimeError(f"Could not determine duration for video: {video_path}")


def transcode_webm_to_mp4(
    webm_path: Path,
    mp4_path: Path,
    trim_start_sec: float = 0.0,
    fps: int = 30,
) -> float:
    """Transcode Playwright .webm recording to high-bitrate 30fps yuv420p .mp4."""
    mp4_path.parent.mkdir(parents=True, exist_ok=True)

    safe_trim = 0.0
    if trim_start_sec > 0.1:
        try:
            raw_duration = probe_video_duration(webm_path)
            if trim_start_sec < raw_duration - 0.5:
                safe_trim = trim_start_sec
        except Exception:
            safe_trim = 0.0

    cmd: list[str] = ["ffmpeg", "-y"]
    if safe_trim > 0.0:
        cmd.extend(["-ss", f"{safe_trim:.3f}"])
    cmd.extend(
        [
            "-i",
            str(webm_path),
            "-r",
            str(fps),
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-an",
            "-movflags",
            "+faststart",
            str(mp4_path),
        ]
    )
    logger_mod.info("Transcoding %s -> %s (trim=%.2fs)", webm_path.name, mp4_path.name, safe_trim)
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg transcode failed:\n{result.stderr}")

    return round(probe_video_duration(mp4_path), 3)


async def record_scenario(
    config: JobConfig,
    workspace_dir: Optional[Path] = None,
    timeout_sec: float = SCENARIO_HARD_TIMEOUT_SEC,
) -> tuple[str, float, list[ActionLogEntry]]:
    """Run external Playwright scenario, record video, and transcode to MP4.

    Returns:
        (raw_mp4_path, duration_sec, action_logs)
    """
    run_scenario_fn = load_scenario_function(config.scenario_script_path)

    width, height = VIEWPORT_BY_ASPECT_RATIO[config.aspect_ratio]
    if workspace_dir is None:
        workspace_dir = Path(tempfile.mkdtemp(prefix=f"autopr_{config.job_id}_"))
    else:
        workspace_dir = Path(workspace_dir)
        workspace_dir.mkdir(parents=True, exist_ok=True)

    video_dir = workspace_dir / "raw_webm"
    screenshots_dir = workspace_dir / "screenshots"
    video_dir.mkdir(parents=True, exist_ok=True)
    screenshots_dir.mkdir(parents=True, exist_ok=True)

    webm_path: Optional[Path] = None
    trim_offset_sec = 0.0
    scenario_error: Optional[BaseException] = None
    scenario_logger: Optional[ScenarioLogger] = None

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True, args=CHROMIUM_ARGS)
        context = await browser.new_context(
            viewport={"width": width, "height": height},
            record_video_dir=str(video_dir),
            record_video_size={"width": width, "height": height},
            locale="ja-JP",
        )
        page = await context.new_page()
        video = page.video
        recording_started_at = time.monotonic()

        scenario_logger = ScenarioLogger(
            page=page,
            screenshots_dir=screenshots_dir,
            viewport_width=width,
            viewport_height=height,
        )

        try:
            logger_mod.info("Navigating to %s (%dx%d)", config.target_url, width, height)
            try:
                await page.goto(config.target_url, wait_until="networkidle", timeout=45_000)
            except Exception as nav_exc:
                logger_mod.warning(
                    "networkidle timed out or failed (%s); falling back to load state.",
                    nav_exc,
                )
                await page.wait_for_load_state("load", timeout=15_000)

            scenario_logger.reset_timer()
            trim_offset_sec = max(0.0, time.monotonic() - recording_started_at)

            await asyncio.wait_for(
                run_scenario_fn(page, scenario_logger),
                timeout=timeout_sec,
            )
            # Keep a short visual hold on the final frame before ending recording
            await page.wait_for_timeout(500)
        except asyncio.TimeoutError:
            logger_mod.error(
                "Scenario exceeded hard timeout of %.0fs; saving partial recording.",
                timeout_sec,
            )
            scenario_error = TimeoutError(f"Scenario timed out after {timeout_sec}s")
        except Exception as exc:
            logger_mod.error("Scenario raised an exception; saving partial recording: %s", exc)
            scenario_error = exc
        finally:
            await context.close()
            if video is not None:
                try:
                    webm_path = Path(await video.path())
                except Exception as exc:
                    logger_mod.warning("Could not fetch video.path(): %s", exc)
            await browser.close()

    if webm_path is None or not webm_path.is_file():
        candidates = sorted(video_dir.glob("*.webm"))
        if candidates:
            webm_path = candidates[0]

    if webm_path is None or not webm_path.is_file():
        if scenario_error is not None:
            raise RuntimeError(
                f"Recording failed before a video file could be saved: {scenario_error}"
            ) from scenario_error
        raise RuntimeError(f"No .webm video file found in {video_dir}")

    raw_mp4_path = workspace_dir / f"{config.job_id}_raw.mp4"
    duration_sec = transcode_webm_to_mp4(
        webm_path=webm_path,
        mp4_path=raw_mp4_path,
        trim_start_sec=trim_offset_sec,
        fps=30,
    )

    action_logs = scenario_logger.entries if scenario_logger is not None else []
    if not action_logs:
        action_logs.append(
            ActionLogEntry(
                timestamp_sec=0.0,
                action_type="navigate",
                description=f"{config.app_title} のトップ画面を表示",
            )
        )

    if scenario_error is not None:
        logger_mod.warning(
            "Proceeding with partial recording (%.2fs, %d logs) after scenario error: %s",
            duration_sec,
            len(action_logs),
            scenario_error,
        )

    return str(raw_mp4_path), duration_sec, action_logs


def record_scenario_sync(
    config: JobConfig,
    workspace_dir: Optional[Path] = None,
    timeout_sec: float = SCENARIO_HARD_TIMEOUT_SEC,
) -> tuple[str, float, list[ActionLogEntry]]:
    """Synchronous entrypoint safe to call from CLI scripts."""
    return asyncio.run(
        record_scenario(config=config, workspace_dir=workspace_dir, timeout_sec=timeout_sec)
    )
