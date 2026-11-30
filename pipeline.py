"""Main CLI orchestrator connecting Playwright recording, VLM analysis, MusicGen BGM, and Remotion rendering.

Supports both full end-to-end execution and split hybrid execution:
- Local recording (`--record-only --bundle-out ./bundle.tar.gz --no-software-rendering`)
  for smooth hardware-accelerated gameplay or `localhost` sites.
- Remote Colab GPU synthesis (`--from-recording ./bundle.tar.gz`) to run VLM + MusicGen +
  Remotion on a pre-recorded bundle.
"""

from __future__ import annotations

import argparse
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

from src.types import ActionLogEntry, JobConfig, RemotionRenderProps

logger = logging.getLogger("pipeline")

REPO_ROOT = Path(__file__).resolve().parent
REMOTION_DIR = REPO_ROOT / "remotion"
REMOTION_ASSETS_DIR = REMOTION_DIR / "public" / "assets"
RECORDING_META_FILENAME = "recording_meta.json"
RECORDING_VIDEO_FILENAME = "raw.mp4"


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
) -> Path:
    """Save a portable recording bundle (directory or `.tar.gz`) with video, logs, and screenshots."""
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

        meta_payload = {
            "duration_sec": round(float(duration_sec), 3),
            "video_file": RECORDING_VIDEO_FILENAME,
            "action_logs": portable_logs,
        }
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


def load_recording_bundle(
    bundle_source: Path,
    extract_dir: Path,
) -> tuple[str, float, list[ActionLogEntry]]:
    """Load `(raw_mp4_path, duration_sec, action_logs)` from a bundle directory or `.tar.gz`."""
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

    return str(video_path), duration_sec, action_logs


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
) -> Path:
    """Run Stage 1 (Playwright recording) only and package a portable recording bundle."""
    from src.recorder import record_scenario_sync

    workspace_dir = Path(tempfile.mkdtemp(prefix=f"autopr_rec_{config.job_id}_"))
    try:
        logger.info("=== Stage 1/1 (Record-Only): Playwright Browser Recording (%s) ===", config.target_url)
        raw_mp4_path, duration_sec, action_logs = record_scenario_sync(
            config=config,
            workspace_dir=workspace_dir,
            gpu_mode=gpu_mode,  # type: ignore[arg-type]
            software_rendering=software_rendering,
            headless=headless,
        )
        saved_bundle = save_recording_bundle(
            bundle_target=bundle_out,
            raw_mp4_path=raw_mp4_path,
            duration_sec=duration_sec,
            action_logs=action_logs,
        )
        logger.info(
            "Saved recording bundle: %s (duration=%.2fs, action_logs=%d)",
            saved_bundle,
            duration_sec,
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
    """Execute the full Auto-PR Video Generator pipeline (or Stages 2–4 from a recording bundle)."""
    from src.analyzer import analyze_and_generate_subtitles
    from src.bgm_generator import generate_bgm

    workspace_dir = Path(tempfile.mkdtemp(prefix=f"autopr_work_{config.job_id}_"))
    staged_video_path: Optional[Path] = None
    staged_bgm_path: Optional[Path] = None

    try:
        if from_recording is not None:
            logger.info("=== Stage 1/4: Loading Pre-Recorded Bundle (%s) ===", from_recording)
            raw_mp4_path, duration_sec, action_logs = load_recording_bundle(
                bundle_source=from_recording,
                extract_dir=workspace_dir / "imported_recording",
            )
            logger.info(
                "Loaded recording bundle: raw_mp4=%s, duration=%.2fs, action_logs=%d",
                raw_mp4_path,
                duration_sec,
                len(action_logs),
            )
        else:
            from src.recorder import record_scenario_sync

            logger.info("=== Stage 1/4: Playwright Browser Recording (%s) ===", config.target_url)
            raw_mp4_path, duration_sec, action_logs = record_scenario_sync(
                config=config,
                workspace_dir=workspace_dir / "recording",
                gpu_mode=gpu_mode,  # type: ignore[arg-type]
                software_rendering=software_rendering,
                headless=headless,
            )
            logger.info(
                "Stage 1 complete: raw_mp4=%s, duration=%.2fs, action_logs=%d",
                raw_mp4_path,
                duration_sec,
                len(action_logs),
            )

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

        output_dir = Path(config.output_dir).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        final_mp4_path = output_dir / f"{config.job_id}.mp4"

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
        help="Output aspect ratio",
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
        "--bundle-out",
        type=str,
        default=None,
        help="Output directory or .tar.gz path for --record-only (default: ./outputs/<job_id>_recording.tar.gz)",
    )
    parser.add_argument(
        "--from-recording",
        type=str,
        default=None,
        help="Skip Stage 1 and render Stages 2–4 from an existing recording bundle directory or .tar.gz",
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

    return JobConfig(
        job_id=args.job_id,
        target_url=args.target_url or "https://pre-recorded.local",
        app_title=args.app_title,
        genre=args.genre,
        aspect_ratio=args.aspect_ratio,
        scenario_script_path=(
            "<pre-recorded>" if args.from_recording else args.scenario_script_path
        ),
        bgm_prompt_override=args.bgm_prompt_override or None,
        output_dir=args.output_dir,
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
