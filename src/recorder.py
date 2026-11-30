"""Module 1: Playwright Browser Recorder, ScenarioLogger, and FFmpeg MP4 normalizer.

GPU acceleration strategy (`gpu_mode="auto"`):
    On Linux machines with an NVIDIA GPU (such as Google Colab L4 / T4 / A100), this module
    probes hardware-accelerated Chromium profiles in order (`angle-gl-egl` -> `egl` ->
    `angle-vulkan`), verifies the active `UNMASKED_RENDERER_WEBGL` string, logs the exact
    renderer in use, and falls back gracefully to SwiftShader only if hardware GL cannot be
    initialized on the host container.
"""

from __future__ import annotations

import asyncio
import dataclasses
import importlib.util
import inspect
import json
import logging
import os
import platform
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Coroutine, Literal, Optional

from playwright.async_api import Browser, Page, Playwright, async_playwright

from src.types import ActionLogEntry, ActionType, AspectRatioType, JobConfig

logger_mod = logging.getLogger(__name__)

GpuMode = Literal["auto", "egl", "vulkan", "hardware", "swiftshader"]

VIEWPORT_BY_ASPECT_RATIO: dict[AspectRatioType, tuple[int, int]] = {
    "16:9": (1920, 1080),
    "9:16": (1080, 1920),
}
MOBILE_VIEWPORT: tuple[int, int] = (390, 844)

CHROMIUM_BASE_ARGS: list[str] = [
    "--no-sandbox",
    "--disable-dev-shm-usage",
    "--enable-webgl",
    "--ignore-gpu-blocklist",
]

CHROMIUM_GPU_RASTER_ARGS: list[str] = [
    "--enable-gpu-rasterization",
    "--enable-zero-copy",
]

CHROMIUM_ANGLE_EGL_ARGS: list[str] = [
    "--use-gl=angle",
    "--use-angle=gl-egl",
]

CHROMIUM_RAW_EGL_ARGS: list[str] = [
    "--use-gl=egl",
]

CHROMIUM_ANGLE_VULKAN_ARGS: list[str] = [
    "--use-gl=angle",
    "--use-angle=vulkan",
    "--enable-features=Vulkan",
    "--disable-vulkan-surface",
]

CHROMIUM_SWIFTSHADER_ARGS: list[str] = [
    "--use-gl=angle",
    "--use-angle=swiftshader",
    "--enable-unsafe-swiftshader",
]

# Backward-compatible constant representing the safe software fallback profile
CHROMIUM_ARGS: list[str] = [*CHROMIUM_BASE_ARGS, *CHROMIUM_SWIFTSHADER_ARGS]

SCENARIO_HARD_TIMEOUT_SEC = 120.0
ScenarioCallable = Callable[[Page, "ScenarioLogger"], Coroutine[Any, Any, None]]

_SOFTWARE_RENDERER_KEYWORDS = ("swiftshader", "llvmpipe", "softpipe", "basic render driver", "disabled")


@dataclasses.dataclass(frozen=True)
class LaunchProfile:
    """Chromium launch profile for GPU probing."""

    name: str
    args: list[str]
    prefer_full_chromium: bool = False
    expects_hardware_gpu: bool = False


def _has_nvidia_gpu() -> bool:
    """Detect whether an NVIDIA GPU device is exposed on this Linux host."""
    if platform.system() != "Linux":
        return False
    if Path("/dev/nvidia0").exists() or Path("/dev/nvidiactl").exists():
        return True
    if shutil.which("nvidia-smi"):
        try:
            res = subprocess.run(
                ["nvidia-smi", "-L"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            return res.returncode == 0 and "GPU " in (res.stdout or "")
        except Exception:
            return False
    return False


def _is_software_renderer(renderer: str) -> bool:
    lower = renderer.lower()
    return (not lower) or any(kw in lower for kw in _SOFTWARE_RENDERER_KEYWORDS)


def _build_launch_profiles(gpu_mode: GpuMode) -> list[LaunchProfile]:
    """Build ordered Chromium launch profiles to attempt for the requested `gpu_mode`."""
    angle_egl = LaunchProfile(
        name="angle-gl-egl",
        args=[*CHROMIUM_BASE_ARGS, *CHROMIUM_GPU_RASTER_ARGS, *CHROMIUM_ANGLE_EGL_ARGS],
        prefer_full_chromium=True,
        expects_hardware_gpu=True,
    )
    raw_egl = LaunchProfile(
        name="egl",
        args=[*CHROMIUM_BASE_ARGS, *CHROMIUM_GPU_RASTER_ARGS, *CHROMIUM_RAW_EGL_ARGS],
        prefer_full_chromium=True,
        expects_hardware_gpu=True,
    )
    angle_vulkan = LaunchProfile(
        name="angle-vulkan",
        args=[*CHROMIUM_BASE_ARGS, *CHROMIUM_GPU_RASTER_ARGS, *CHROMIUM_ANGLE_VULKAN_ARGS],
        prefer_full_chromium=True,
        expects_hardware_gpu=True,
    )
    native_hw = LaunchProfile(
        name="hardware",
        args=[*CHROMIUM_BASE_ARGS, *CHROMIUM_GPU_RASTER_ARGS],
        prefer_full_chromium=False,
        expects_hardware_gpu=True,
    )
    swiftshader = LaunchProfile(
        name="swiftshader",
        args=[*CHROMIUM_BASE_ARGS, *CHROMIUM_SWIFTSHADER_ARGS],
        prefer_full_chromium=False,
        expects_hardware_gpu=False,
    )

    if gpu_mode == "swiftshader":
        return [swiftshader]
    if gpu_mode == "egl":
        return [angle_egl, raw_egl, swiftshader]
    if gpu_mode == "vulkan":
        return [angle_vulkan, swiftshader]
    if gpu_mode == "hardware":
        return [native_hw, swiftshader]

    # gpu_mode == "auto"
    if _has_nvidia_gpu():
        return [angle_egl, raw_egl, angle_vulkan, swiftshader]
    if platform.system() != "Linux":
        return [native_hw, swiftshader]
    return [swiftshader]


async def _probe_webgl_renderer(browser: Browser) -> tuple[bool, str, str]:
    """Open an isolated blank page and inspect the active WebGL renderer string."""
    probe_ctx = await browser.new_context()
    try:
        probe_page = await probe_ctx.new_page()
        info = await probe_page.evaluate(
            """
            () => {
                try {
                    const canvas = document.createElement('canvas');
                    const gl = canvas.getContext('webgl2') || canvas.getContext('webgl');
                    if (!gl) {
                        return { ok: false, renderer: 'no-webgl', vendor: '' };
                    }
                    const ext = gl.getExtension('WEBGL_debug_renderer_info');
                    const renderer = ext
                        ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL)
                        : gl.getParameter(gl.RENDERER);
                    const vendor = ext
                        ? gl.getParameter(ext.UNMASKED_VENDOR_WEBGL)
                        : gl.getParameter(gl.VENDOR);
                    return {
                        ok: true,
                        renderer: String(renderer || ''),
                        vendor: String(vendor || ''),
                    };
                } catch (err) {
                    return { ok: false, renderer: String(err), vendor: '' };
                }
            }
            """
        )
        return bool(info.get("ok")), str(info.get("renderer", "")), str(info.get("vendor", ""))
    except Exception as exc:
        return False, f"probe-error: {exc}", ""
    finally:
        await probe_ctx.close()


async def _launch_browser_with_gpu_probe(
    p: Playwright,
    gpu_mode: GpuMode,
    headless: bool,
) -> tuple[Browser, str, str]:
    """Launch Chromium trying hardware GPU profiles first, with safe fallback to SwiftShader.

    Returns:
        (browser, selected_profile_name, detected_webgl_renderer)
    """
    profiles = _build_launch_profiles(gpu_mode)
    last_working: Optional[tuple[Browser, str, str]] = None
    last_error: Optional[Exception] = None

    for profile in profiles:
        launch_variants: list[dict[str, Any]] = []
        if profile.prefer_full_chromium and headless:
            # Playwright's default headless=True uses chromium-headless-shell; full chromium
            # (`channel="chromium"`) uses --headless=new which supports hardware EGL/Vulkan.
            launch_variants.append({"channel": "chromium", "headless": headless, "args": profile.args})
        launch_variants.append({"headless": headless, "args": profile.args})

        browser: Optional[Browser] = None
        for kwargs in launch_variants:
            try:
                browser = await p.chromium.launch(**kwargs)
                break
            except Exception as exc:
                last_error = exc
                logger_mod.debug(
                    "Chromium launch failed for profile=%s (channel=%s): %s",
                    profile.name,
                    kwargs.get("channel"),
                    exc,
                )

        if browser is None:
            continue

        ok, renderer, vendor = await _probe_webgl_renderer(browser)
        logger_mod.info(
            "Probed Chromium GPU profile='%s': webgl_ok=%s, renderer='%s', vendor='%s'",
            profile.name,
            ok,
            renderer,
            vendor,
        )

        # Accept immediately if hardware GPU is genuinely active or this profile doesn't require HW GPU
        if ok and (not profile.expects_hardware_gpu or not _is_software_renderer(renderer)):
            if last_working is not None:
                await last_working[0].close()
            if profile.expects_hardware_gpu:
                logger_mod.info(
                    "Hardware GPU acceleration ACTIVE (%s): %s",
                    profile.name,
                    renderer,
                )
            else:
                logger_mod.info(
                    "Using software rendering profile (%s): %s",
                    profile.name,
                    renderer,
                )
            return browser, profile.name, renderer

        # Keep first working fallback in case no later profile hits hardware GPU
        if ok and last_working is None:
            last_working = (browser, profile.name, renderer)
        else:
            await browser.close()

    if last_working is not None:
        browser, prof_name, renderer = last_working
        logger_mod.warning(
            "Hardware GPU was unavailable in headless Chromium; proceeding with fallback (%s: %s).",
            prof_name,
            renderer,
        )
        return browser, prof_name, renderer

    raise RuntimeError(f"Failed to launch Chromium with any GPU profile ({gpu_mode}): {last_error}")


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


def _resolve_gpu_mode(gpu_mode: GpuMode, software_rendering: Optional[bool]) -> GpuMode:
    if software_rendering is True:
        return "swiftshader"
    if software_rendering is False and gpu_mode == "auto":
        return "hardware"
    return gpu_mode


async def record_scenario(
    config: JobConfig,
    workspace_dir: Optional[Path] = None,
    timeout_sec: float = SCENARIO_HARD_TIMEOUT_SEC,
    gpu_mode: GpuMode = "auto",
    software_rendering: Optional[bool] = None,
    headless: bool = True,
    viewport_override: Optional[tuple[int, int]] = None,
    video_filename: Optional[str] = None,
    is_mobile: bool = False,
    has_touch: bool = False,
) -> tuple[str, float, list[ActionLogEntry]]:
    """Run external Playwright scenario, record video, and transcode to MP4.

    Args:
        gpu_mode: GPU rendering strategy (`"auto"` tries NVIDIA ANGLE-EGL -> EGL -> Vulkan
            and verifies `UNMASKED_RENDERER_WEBGL` before falling back to SwiftShader).
        software_rendering: Optional legacy boolean override (`True` forces `"swiftshader"`,
            `False` requests `"hardware"` when `gpu_mode == "auto"`).
        headless: Run Chromium headless (set False with `--headed` on local desktop if needed).
        viewport_override: Optional explicit `(width, height)` (e.g. `(390, 844)` for mobile).
        video_filename: Optional explicit output MP4 filename inside `workspace_dir`.
        is_mobile: Enable Playwright mobile viewport emulation when True.
        has_touch: Enable touch events on the browser context when True.

    Returns:
        (raw_mp4_path, duration_sec, action_logs)
    """
    run_scenario_fn = load_scenario_function(config.scenario_script_path)
    effective_gpu_mode = _resolve_gpu_mode(gpu_mode, software_rendering)

    width, height = (
        viewport_override
        if viewport_override is not None
        else VIEWPORT_BY_ASPECT_RATIO[config.aspect_ratio]
    )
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

    # Unset DISPLAY in Linux headless mode if set to a broken X server so EGL works cleanly
    prev_display = os.environ.get("DISPLAY")
    unset_display_temporarily = headless and platform.system() == "Linux" and bool(prev_display)
    if unset_display_temporarily:
        os.environ.pop("DISPLAY", None)

    try:
        async with async_playwright() as p:
            browser, selected_profile, detected_renderer = await _launch_browser_with_gpu_probe(
                p=p,
                gpu_mode=effective_gpu_mode,
                headless=headless,
            )
            context_kwargs: dict[str, Any] = {
                "viewport": {"width": width, "height": height},
                "record_video_dir": str(video_dir),
                "record_video_size": {"width": width, "height": height},
                "locale": "ja-JP",
            }
            if is_mobile:
                context_kwargs["is_mobile"] = True
            if has_touch:
                context_kwargs["has_touch"] = True

            context = await browser.new_context(**context_kwargs)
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
                logger_mod.info(
                    "Navigating to %s (%dx%d, mobile=%s, gpu_profile=%s, renderer='%s', headless=%s)",
                    config.target_url,
                    width,
                    height,
                    is_mobile,
                    selected_profile,
                    detected_renderer,
                    headless,
                )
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
    finally:
        if unset_display_temporarily and prev_display is not None:
            os.environ["DISPLAY"] = prev_display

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

    out_name = video_filename or f"{config.job_id}_raw.mp4"
    raw_mp4_path = workspace_dir / out_name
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
    gpu_mode: GpuMode = "auto",
    software_rendering: Optional[bool] = None,
    headless: bool = True,
    viewport_override: Optional[tuple[int, int]] = None,
    video_filename: Optional[str] = None,
    is_mobile: bool = False,
    has_touch: bool = False,
) -> tuple[str, float, list[ActionLogEntry]]:
    """Synchronous entrypoint safe to call from CLI scripts."""
    return asyncio.run(
        record_scenario(
            config=config,
            workspace_dir=workspace_dir,
            timeout_sec=timeout_sec,
            gpu_mode=gpu_mode,
            software_rendering=software_rendering,
            headless=headless,
            viewport_override=viewport_override,
            video_filename=video_filename,
            is_mobile=is_mobile,
            has_touch=has_touch,
        )
    )


async def record_mobile_scenario(
    config: JobConfig,
    workspace_dir: Optional[Path] = None,
    timeout_sec: float = SCENARIO_HARD_TIMEOUT_SEC,
    gpu_mode: GpuMode = "auto",
    software_rendering: Optional[bool] = None,
    headless: bool = True,
) -> tuple[str, float, list[ActionLogEntry]]:
    """Record the same Playwright scenario at mobile viewport 390x844 for PR30 Segment 4."""
    return await record_scenario(
        config=config,
        workspace_dir=workspace_dir,
        timeout_sec=timeout_sec,
        gpu_mode=gpu_mode,
        software_rendering=software_rendering,
        headless=headless,
        viewport_override=MOBILE_VIEWPORT,
        video_filename=f"{config.job_id}_mobile_raw.mp4",
        is_mobile=True,
        has_touch=True,
    )


def record_mobile_scenario_sync(
    config: JobConfig,
    workspace_dir: Optional[Path] = None,
    timeout_sec: float = SCENARIO_HARD_TIMEOUT_SEC,
    gpu_mode: GpuMode = "auto",
    software_rendering: Optional[bool] = None,
    headless: bool = True,
) -> tuple[str, float, list[ActionLogEntry]]:
    """Synchronous entrypoint for 390x844 mobile scenario recording."""
    return asyncio.run(
        record_mobile_scenario(
            config=config,
            workspace_dir=workspace_dir,
            timeout_sec=timeout_sec,
            gpu_mode=gpu_mode,
            software_rendering=software_rendering,
            headless=headless,
        )
    )
