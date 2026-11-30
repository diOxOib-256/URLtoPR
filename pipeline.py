"""Main CLI orchestrator connecting Playwright recording, VLM analysis, MusicGen BGM, and Remotion / PR30 rendering.

Supports:
- `--template remotion` (default): Classic Remotion dark-mode composition + VLM Japanese subtitles
- `--template pr30`: 30.0-second 1920x1080 design-edited PR video (PIL cards/plates/badges/bezel/OGP + FFmpeg xfade + BGM)
- Split hybrid execution (`--record-only` / `--from-recording`) including optional 390x844 mobile recording bundles.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import logging
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Optional

from src.types import ActionLogEntry, JobConfig, PR30CopyConfig, RemotionRenderProps

logger = logging.getLogger("pipeline")

REPO_ROOT = Path(__file__).resolve().parent
REMOTION_DIR = REPO_ROOT / "remotion"
REMOTION_ASSETS_DIR = REMOTION_DIR / "public" / "assets"
RECORDING_META_FILENAME = "recording_meta.json"
RECORDING_VIDEO_FILENAME = "raw.mp4"
RECORDING_MOBILE_VIDEO_FILENAME = "mobile_raw.mp4"


@dataclasses.dataclass
class RecordingBundleData:
    raw_mp4_path: str
    duration_sec: float
    action_logs: list[ActionLogEntry]
    mobile_mp4_path: Optional[str] = None
    mobile_duration_sec: Optional[float] = None
    mobile_action_logs: list[ActionLogEntry] = dataclasses.field(default_factory=list)


def _configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def _release_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def save_recording_bundle(
    bundle_target: Path,
    raw_mp4_path: str,
    duration_sec: float,
    action_logs: list[ActionLogEntry],
    mobile_mp4_path: Optional[str] = None,
    mobile_duration_sec: Optional[float] = None,
    mobile_action_logs: Optional[list[ActionLogEntry]] = None,
) -> Path:
    """Save a portable recording bundle (directory or `.tar.gz`) with desktop + optional mobile videos."""
    bundle_target = Path(bundle_target).expanduser().resolve()
    is_archive = bundle_target.name.endswith(".tar.gz") or bundle_target.name.endswith(".tgz")

    stage_dir = (
        Path(tempfile.mkdtemp(prefix="autopr_bundle_stage_"))
        if is_archive
        else bundle_target
    )
    try:
        stage_dir.mkdir(parents=True, exist_ok=True)
        screenshots_dir = stage_dir / "screenshots"
        screenshots_dir.mkdir(parents=True, exist_ok=True)

        shutil.copy2(raw_mp4_path, stage_dir / RECORDING_VIDEO_FILENAME)

        portable_logs: list[dict[str, object]] = []
        for idx, entry in enumerate(action_logs, start=1):
            rel_shot: Optional[str] = None
            if entry.screenshot_path and Path(entry.screenshot_path).is_file():
                src_shot = Path(entry.screenshot_path)
                dst_name = f"step_{idx:03d}_{src_shot.name}"
                shutil.copy2(src_shot, screenshots_dir / dst_name)
                rel_shot = f"screenshots/{dst_name}"
            dumped = entry.model_dump()
            dumped["screenshot_path"] = rel_shot
            portable_logs.append(dumped)

        meta_payload: dict[str, object] = {
            "duration_sec": round(float(duration_sec), 3),
            "video_file": RECORDING_VIDEO_FILENAME,
            "action_logs": portable_logs,
        }

        if mobile_mp4_path and Path(mobile_mp4_path).is_file():
            shutil.copy2(mobile_mp4_path, stage_dir / RECORDING_MOBILE_VIDEO_FILENAME)
            meta_payload["mobile_video_file"] = RECORDING_MOBILE_VIDEO_FILENAME
            if mobile_duration_sec is not None:
                meta_payload["mobile_duration_sec"] = round(float(mobile_duration_sec), 3)
            if mobile_action_logs:
                portable_mob_logs: list[dict[str, object]] = []
                for entry in mobile_action_logs:
                    dumped = entry.model_dump()
                    dumped["screenshot_path"] = None
                    portable_mob_logs.append(dumped)
                meta_payload["mobile_action_logs"] = portable_mob_logs

        (stage_dir / RECORDING_META_FILENAME).write_text(
            json.dumps(meta_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        if is_archive:
            bundle_target.parent.mkdir(parents=True, exist_ok=True)
            with tarfile.open(bundle_target, "w:gz") as tar:
                tar.add(stage_dir, arcname=".")
            return bundle_target

        return stage_dir
    finally:
        if is_archive:
            shutil.rmtree(stage_dir, ignore_errors=True)


def load_recording_bundle_full(
    bundle_source: Path,
    extract_dir: Path,
) -> RecordingBundleData:
    """Load desktop + optional mobile video, durations, and action logs from a bundle dir or `.tar.gz`."""
    source = Path(bundle_source).expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(f"Recording bundle not found: {source}")

    if source.is_file():
        extract_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(source, "r:*") as tar:
            try:
                tar.extractall(path=extract_dir, filter="data")
            except TypeError:  # Python < 3.12 compatibility
                tar.extractall(path=extract_dir)
        bundle_dir = extract_dir
    else:
        bundle_dir = source

    meta_path = bundle_dir / RECORDING_META_FILENAME
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing {RECORDING_META_FILENAME} inside {bundle_dir}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    duration_sec = float(meta["duration_sec"])
    video_rel = str(meta.get("video_file", RECORDING_VIDEO_FILENAME))
    video_path = (bundle_dir / video_rel).resolve()
    if not video_path.is_file():
        raise FileNotFoundError(f"Missing recorded video '{video_rel}' inside {bundle_dir}")

    action_logs: list[ActionLogEntry] = []
    for raw_entry in meta.get("action_logs", []):
        entry_data = dict(raw_entry)
        shot_rel = entry_data.get("screenshot_path")
        if shot_rel:
            resolved_shot = (bundle_dir / str(shot_rel)).resolve()
            entry_data["screenshot_path"] = str(resolved_shot) if resolved_shot.is_file() else None
        action_logs.append(ActionLogEntry.model_validate(entry_data))

    mobile_mp4_path: Optional[str] = None
    mobile_duration_sec: Optional[float] = None
    mobile_rel = meta.get("mobile_video_file")
    if mobile_rel:
        cand = (bundle_dir / str(mobile_rel)).resolve()
        if cand.is_file():
            mobile_mp4_path = str(cand)
    elif (bundle_dir / RECORDING_MOBILE_VIDEO_FILENAME).is_file():
        mobile_mp4_path = str((bundle_dir / RECORDING_MOBILE_VIDEO_FILENAME).resolve())

    if meta.get("mobile_duration_sec") is not None:
        mobile_duration_sec = float(meta["mobile_duration_sec"])

    mobile_action_logs = [
        ActionLogEntry.model_validate(item) for item in meta.get("mobile_action_logs", [])
    ]

    return RecordingBundleData(
        raw_mp4_path=str(video_path),
        duration_sec=duration_sec,
        action_logs=action_logs,
        mobile_mp4_path=mobile_mp4_path,
        mobile_duration_sec=mobile_duration_sec,
        mobile_action_logs=mobile_action_logs,
    )


def load_recording_bundle(
    bundle_source: Path,
    extract_dir: Path,
) -> tuple[str, float, list[ActionLogEntry]]:
    """Backward-compatible wrapper returning `(raw_mp4_path, duration_sec, action_logs)`."""
    data = load_recording_bundle_full(bundle_source=bundle_source, extract_dir=extract_dir)
    return data.raw_mp4_path, data.duration_sec, data.action_logs


def _render_with_remotion(
    props: RemotionRenderProps,
    output_mp4_path: Path,
    remotion_dir: Path = REMOTION_DIR,
) -> Path:
    """Validate staged assets, write props.json, and invoke Remotion H.264 render."""
    assets_dir = remotion_dir / "public" / "assets"
    video_file = assets_dir / Path(props.video_src).name
    bgm_file = assets_dir / Path(props.bgm_src).name

    video_candidate = assets_dir / props.video_src.removeprefix("assets/")
    bgm_candidate = assets_dir / props.bgm_src.removeprefix("assets/")

    if not video_candidate.is_file() and not video_file.is_file():
        raise FileNotFoundError(
            f"Staged video asset missing in {assets_dir}: {props.video_src}"
        )
    if not bgm_candidate.is_file() and not bgm_file.is_file():
        raise FileNotFoundError(
            f"Staged BGM asset missing in {assets_dir}: {props.bgm_src}"
        )

    if not (remotion_dir / "node_modules").is_dir():
        raise RuntimeError(
            f"Remotion dependencies are not installed in {remotion_dir}. "
            "Run `npm install` inside the `remotion/` directory first."
        )

    props_json_path = remotion_dir / f"props_{output_mp4_path.stem}.json"
    props_json_path.write_text(
        props.model_dump_json(indent=2),
        encoding="utf-8",
    )

    output_mp4_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_output = output_mp4_path.resolve()

    cmd = [
        "npx",
        "remotion",
        "render",
        "src/index.ts",
        "PRVideo",
        str(resolved_output),
        f"--props={props_json_path.resolve()}",
        "--codec=h264",
        "--crf=18",
        "--gl=angle",
    ]
    logger.info("Running Remotion render: %s", " ".join(cmd))

    try:
        result = subprocess.run(
            cmd,
            cwd=str(remotion_dir),
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"Remotion render failed with exit code {result.returncode}."
            )
    finally:
        if props_json_path.exists():
            props_json_path.unlink(missing_ok=True)

    if not resolved_output.is_file():
        raise RuntimeError(f"Remotion exited 0, but output file was not found: {resolved_output}")

    return resolved_output


def run_record_only(
    config: JobConfig,
    bundle_out: Path,
    gpu_mode: str = "auto",
    software_rendering: Optional[bool] = None,
    headless: bool = True,
    include_mobile: bool = False,
) -> Path:
    """Run Stage 1 (Playwright recording) only and package a portable recording bundle."""
    from src.recorder import record_mobile_scenario_sync, record_scenario_sync

    workspace_dir = Path(tempfile.mkdtemp(prefix=f"autopr_rec_{config.job_id}_"))
    try:
        logger.info("=== Stage 1/1 (Record-Only): Playwright Desktop Recording (%s) ===", config.target_url)
        raw_mp4_path, duration_sec, action_logs = record_scenario_sync(
            config=config,
            workspace_dir=workspace_dir / "desktop",
            gpu_mode=gpu_mode,  # type: ignore[arg-type]
            software_rendering=software_rendering,
            headless=headless,
        )

        mobile_mp4_path: Optional[str] = None
        mobile_duration_sec: Optional[float] = None
        mobile_action_logs: list[ActionLogEntry] = []

        if include_mobile or config.template == "pr30":
            logger.info("=== Stage 1b (Record-Only): Playwright Mobile Recording (390x844) ===")
            mobile_mp4_path, mobile_duration_sec, mobile_action_logs = record_mobile_scenario_sync(
                config=config,
                workspace_dir=workspace_dir / "mobile",
                gpu_mode=gpu_mode,  # type: ignore[arg-type]
                software_rendering=software_rendering,
                headless=headless,
            )

        saved_bundle = save_recording_bundle(
            bundle_target=bundle_out,
            raw_mp4_path=raw_mp4_path,
            duration_sec=duration_sec,
            action_logs=action_logs,
            mobile_mp4_path=mobile_mp4_path,
            mobile_duration_sec=mobile_duration_sec,
            mobile_action_logs=mobile_action_logs,
        )
        logger.info(
            "Saved recording bundle: %s (desktop=%.2fs, mobile=%s, action_logs=%d)",
            saved_bundle,
            duration_sec,
            f"{mobile_duration_sec:.2f}s" if mobile_duration_sec is not None else "none",
            len(action_logs),
        )
        return saved_bundle
    finally:
        shutil.rmtree(workspace_dir, ignore_errors=True)


def run_pipeline(
    config: JobConfig,
    use_vlm: bool = True,
    use_musicgen: bool = True,
    keep_temp: bool = False,
    from_recording: Optional[Path] = None,
    gpu_mode: str = "auto",
    software_rendering: Optional[bool] = None,
    headless: bool = True,
) -> Path:
    """Execute the full Auto-PR Video Generator pipeline (`remotion` or `pr30` template)."""
    from src.bgm_generator import generate_bgm

    workspace_dir = Path(tempfile.mkdtemp(prefix=f"autopr_work_{config.job_id}_"))
    staged_video_path: Optional[Path] = None
    staged_bgm_path: Optional[Path] = None

    try:
        mobile_mp4_path: Optional[str] = (
            str(Path(config.mobile_video_path).expanduser().resolve())
            if config.mobile_video_path and Path(config.mobile_video_path).expanduser().is_file()
            else None
        )
        mobile_duration_sec: Optional[float] = None
        mobile_action_logs: list[ActionLogEntry] = []

        if from_recording is not None:
            logger.info("=== Stage 1: Loading Pre-Recorded Bundle (%s) ===", from_recording)
            bundle = load_recording_bundle_full(
                bundle_source=from_recording,
                extract_dir=workspace_dir / "imported_recording",
            )
            raw_mp4_path = bundle.raw_mp4_path
            duration_sec = bundle.duration_sec
            action_logs = bundle.action_logs
            if mobile_mp4_path is None and bundle.mobile_mp4_path:
                mobile_mp4_path = bundle.mobile_mp4_path
                mobile_duration_sec = bundle.mobile_duration_sec
                mobile_action_logs = bundle.mobile_action_logs
            logger.info(
                "Loaded recording bundle: raw_mp4=%s (%.2fs), mobile=%s, action_logs=%d",
                raw_mp4_path,
                duration_sec,
                mobile_mp4_path or "none",
                len(action_logs),
            )
        else:
            from src.recorder import record_mobile_scenario_sync, record_scenario_sync

            logger.info("=== Stage 1: Playwright Desktop Recording (%s) ===", config.target_url)
            raw_mp4_path, duration_sec, action_logs = record_scenario_sync(
                config=config,
                workspace_dir=workspace_dir / "recording_desktop",
                gpu_mode=gpu_mode,  # type: ignore[arg-type]
                software_rendering=software_rendering,
                headless=headless,
            )
            logger.info(
                "Stage 1 desktop complete: raw_mp4=%s, duration=%.2fs, action_logs=%d",
                raw_mp4_path,
                duration_sec,
                len(action_logs),
            )

            if config.template == "pr30" and mobile_mp4_path is None:
                logger.info("=== Stage 1b: Playwright Mobile Recording (390x844) ===")
                mobile_mp4_path, mobile_duration_sec, mobile_action_logs = record_mobile_scenario_sync(
                    config=config,
                    workspace_dir=workspace_dir / "recording_mobile",
                    gpu_mode=gpu_mode,  # type: ignore[arg-type]
                    software_rendering=software_rendering,
                    headless=headless,
                )
                logger.info(
                    "Stage 1b mobile complete: mobile_mp4=%s, duration=%.2fs, logs=%d",
                    mobile_mp4_path,
                    mobile_duration_sec,
                    len(mobile_action_logs),
                )

        output_dir = Path(config.output_dir).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        final_mp4_path = output_dir / f"{config.job_id}.mp4"

        # ------------------------------------------------------------------
        # Template branch A: PR30 (30.0s design-edited FFmpeg + PIL pipeline)
        # ------------------------------------------------------------------
        if config.template == "pr30":
            from src.pr30_composer import PR30_TOTAL_DURATION, compose_pr30_video

            logger.info("=== Stage 2/3 (PR30): Local BGM Synthesis (%s, %.1fs) ===", config.genre, PR30_TOTAL_DURATION)
            bgm_wav_path = workspace_dir / f"{config.job_id}_bgm.wav"
            generate_bgm(
                genre=config.genre,
                duration_sec=PR30_TOTAL_DURATION,
                prompt_override=config.bgm_prompt_override,
                output_wav_path=str(bgm_wav_path),
                use_musicgen=use_musicgen,
            )
            _release_memory()
            logger.info("Stage 2 complete: bgm_wav=%s", bgm_wav_path)

            logger.info("=== Stage 3/3 (PR30): Design-Edited 30s Composition (PIL + FFmpeg) ===")
            rendered_path, pr30_meta = compose_pr30_video(
                config=config,
                desktop_mp4_path=raw_mp4_path,
                desktop_duration_sec=duration_sec,
                action_logs=action_logs,
                bgm_wav_path=str(bgm_wav_path),
                output_mp4_path=final_mp4_path,
                mobile_video_path=mobile_mp4_path,
                mobile_duration_sec=mobile_duration_sec,
                mobile_action_logs=mobile_action_logs,
                work_dir=workspace_dir / "pr30_work",
            )
            metadata_path = output_dir / f"{config.job_id}_props.json"
            metadata_path.write_text(
                json.dumps(pr30_meta, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            logger.info("PR30 pipeline finished successfully! Output: %s", rendered_path)
            return rendered_path

        # ------------------------------------------------------------------
        # Template branch B: Classic Remotion + VLM subtitles pipeline
        # ------------------------------------------------------------------
        from src.analyzer import analyze_and_generate_subtitles

        logger.info("=== Stage 2/4: VLM Caption & Direction Analysis ===")
        subtitles = analyze_and_generate_subtitles(
            config=config,
            duration_sec=duration_sec,
            action_logs=action_logs,
            raw_mp4_path=raw_mp4_path,
            use_vlm=use_vlm,
        )
        _release_memory()
        logger.info("Stage 2 complete: generated %d subtitle segments.", len(subtitles))
        for seg in subtitles:
            logger.info(
                "  [%.2fs - %.2fs]%s %s",
                seg.start_sec,
                seg.end_sec,
                " [EMPHASIS]" if seg.emphasis else "",
                seg.text,
            )

        logger.info("=== Stage 3/4: Local BGM Synthesis (%s) ===", config.genre)
        bgm_wav_path = workspace_dir / f"{config.job_id}_bgm.wav"
        generate_bgm(
            genre=config.genre,
            duration_sec=duration_sec,
            prompt_override=config.bgm_prompt_override,
            output_wav_path=str(bgm_wav_path),
            use_musicgen=use_musicgen,
        )
        _release_memory()
        logger.info("Stage 3 complete: bgm_wav=%s", bgm_wav_path)

        logger.info("=== Stage 4/4: Remotion Composition & H.264 Rendering ===")
        REMOTION_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
        video_asset_name = f"{config.job_id}_video.mp4"
        bgm_asset_name = f"{config.job_id}_bgm.wav"
        staged_video_path = REMOTION_ASSETS_DIR / video_asset_name
        staged_bgm_path = REMOTION_ASSETS_DIR / bgm_asset_name

        shutil.copy2(raw_mp4_path, staged_video_path)
        shutil.copy2(bgm_wav_path, staged_bgm_path)

        props = RemotionRenderProps(
            app_title=config.app_title,
            genre=config.genre,
            aspect_ratio=config.aspect_ratio,
            video_src=video_asset_name,
            bgm_src=bgm_asset_name,
            duration_sec=duration_sec,
            fps=30,
            subtitles=subtitles,
        )

        rendered_path = _render_with_remotion(
            props=props,
            output_mp4_path=final_mp4_path,
        )

        metadata_path = output_dir / f"{config.job_id}_props.json"
        metadata_path.write_text(props.model_dump_json(indent=2), encoding="utf-8")

        logger.info("Pipeline finished successfully! Output: %s", rendered_path)
        return rendered_path
    finally:
        if not keep_temp:
            for staged in (staged_video_path, staged_bgm_path):
                if staged is not None and staged.exists():
                    staged.unlink(missing_ok=True)
            shutil.rmtree(workspace_dir, ignore_errors=True)
        else:
            logger.info("Preserving temporary workspace at %s", workspace_dir)


def _load_pr30_copy_config(
    raw_copy_arg: Optional[str],
    ogp_image_override: Optional[str],
) -> Optional[PR30CopyConfig]:
    if not raw_copy_arg and not ogp_image_override:
        return None
    data: dict[str, object] = {}
    if raw_copy_arg:
        p = Path(raw_copy_arg).expanduser()
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
        else:
            data = json.loads(raw_copy_arg)
    if ogp_image_override:
        data["ogp_image_url"] = ogp_image_override
    return PR30CopyConfig.model_validate(data)


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Auto-PR Video Generator (Colab GPU Pipeline) CLI",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to a JSON file matching JobConfig schema (overrides individual flags).",
    )
    parser.add_argument("--job-id", type=str, default=None, help="Unique job identifier")
    parser.add_argument("--url", "--target-url", dest="target_url", type=str, default=None, help="Target public URL")
    parser.add_argument("--title", "--app-title", dest="app_title", type=str, default=None, help="Product display title")
    parser.add_argument(
        "--genre",
        type=str,
        choices=["game", "tool", "diagnostic"],
        default="tool",
        help="Product genre (controls BGM prompt and visual accent theme)",
    )
    parser.add_argument(
        "--aspect-ratio",
        type=str,
        choices=["16:9", "9:16"],
        default="16:9",
        help="Output aspect ratio (Remotion template; PR30 always outputs 1920x1080)",
    )
    parser.add_argument(
        "--template",
        type=str,
        choices=["remotion", "pr30"],
        default="remotion",
        help="Video template: 'remotion' (classic VLM subtitles) or 'pr30' (30s design-edited PIL+FFmpeg)",
    )
    parser.add_argument(
        "--pr30-copy",
        type=str,
        default=None,
        help="Path to JSON file (or inline JSON) overriding PR30 plate/badge/chip copy",
    )
    parser.add_argument(
        "--ogp-image",
        type=str,
        default=None,
        help="Optional explicit og:image URL or local image path for PR30 End Card",
    )
    parser.add_argument(
        "--mobile-video",
        type=str,
        default=None,
        help="Optional pre-recorded 390x844 mobile video (.mp4 or .webm) for PR30 Segment 4",
    )
    parser.add_argument(
        "--scenario",
        "--scenario-script-path",
        dest="scenario_script_path",
        type=str,
        default="src/scenarios/sample_scenario.py",
        help="Path to external Playwright scenario .py script",
    )
    parser.add_argument(
        "--bgm-prompt",
        "--bgm-prompt-override",
        dest="bgm_prompt_override",
        type=str,
        default=None,
        help="Optional custom MusicGen prompt overriding genre default",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./outputs",
        help="Directory for rendered final MP4",
    )
    parser.add_argument(
        "--record-only",
        action="store_true",
        help="Run Stage 1 (Playwright recording) only and output a portable recording bundle",
    )
    parser.add_argument(
        "--include-mobile",
        action="store_true",
        help="With --record-only, also record a 390x844 mobile video into the bundle (auto-enabled for --template pr30)",
    )
    parser.add_argument(
        "--bundle-out",
        type=str,
        default=None,
        help="Output directory or .tar.gz path for --record-only (default: ./outputs/<job_id>_recording.tar.gz)",
    )
    parser.add_argument(
        "--from-recording",
        type=str,
        default=None,
        help="Skip Stage 1 and render from an existing recording bundle directory or .tar.gz",
    )
    parser.add_argument(
        "--gpu-mode",
        type=str,
        choices=["auto", "egl", "vulkan", "hardware", "swiftshader"],
        default="auto",
        help="Chromium WebGL GPU rendering mode (default: auto = probe NVIDIA EGL/Vulkan then fallback to SwiftShader)",
    )
    parser.add_argument(
        "--no-software-rendering",
        action="store_true",
        help="Shorthand to prefer hardware rendering without SwiftShader",
    )
    parser.add_argument(
        "--headed",
        action="store_true",
        help="Launch Chromium in headed mode for real desktop GPU compositing during local recording",
    )
    parser.add_argument(
        "--skip-vlm",
        action="store_true",
        help="Skip Qwen2.5-VL inference and use deterministic fallback subtitles",
    )
    parser.add_argument(
        "--skip-musicgen",
        action="store_true",
        help="Skip MusicGen inference and use fallback ambient synth BGM",
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="Keep intermediate recordings, screenshots, and staged assets for inspection",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")
    return parser.parse_args(argv)


def _build_job_config(args: argparse.Namespace) -> JobConfig:
    if args.config:
        raw = json.loads(Path(args.config).expanduser().read_text(encoding="utf-8"))
        return JobConfig.model_validate(raw)

    required_fields: list[tuple[str, Optional[str]]] = [
        ("--job-id", args.job_id),
        ("--title", args.app_title),
    ]
    if not args.from_recording:
        required_fields.append(("--url", args.target_url))

    missing = [name for name, val in required_fields if not val]
    if missing:
        raise SystemExit(
            f"Missing required arguments: {', '.join(missing)} (or pass --config job.json)"
        )

    pr30_copy = _load_pr30_copy_config(args.pr30_copy, args.ogp_image)

    return JobConfig(
        job_id=args.job_id,
        target_url=args.target_url or "https://pre-recorded.local",
        app_title=args.app_title,
        genre=args.genre,
        aspect_ratio=args.aspect_ratio,
        template=args.template,
        scenario_script_path=(
            "<pre-recorded>" if args.from_recording else args.scenario_script_path
        ),
        bgm_prompt_override=args.bgm_prompt_override or None,
        output_dir=args.output_dir,
        pr30_copy=pr30_copy,
        mobile_video_path=args.mobile_video or None,
    )


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)
    _configure_logging(verbose=args.verbose)
    config = _build_job_config(args)
    software_override = False if args.no_software_rendering else None

    try:
        if args.record_only:
            bundle_out = (
                Path(args.bundle_out)
                if args.bundle_out
                else Path(config.output_dir) / f"{config.job_id}_recording.tar.gz"
            )
            saved = run_record_only(
                config=config,
                bundle_out=bundle_out,
                gpu_mode=args.gpu_mode,
                software_rendering=software_override,
                headless=not args.headed,
                include_mobile=args.include_mobile or config.template == "pr30",
            )
            print(f"\nRecording bundle saved to: {saved}")
            return 0

        output_path = run_pipeline(
            config=config,
            use_vlm=not args.skip_vlm,
            use_musicgen=not args.skip_musicgen,
            keep_temp=args.keep_temp,
            from_recording=Path(args.from_recording) if args.from_recording else None,
            gpu_mode=args.gpu_mode,
            software_rendering=software_override,
            headless=not args.headed,
        )
        print(f"\nRendered PR video saved to: {output_path}")
        return 0
    except Exception as exc:
        logger.exception("Auto-PR pipeline failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
