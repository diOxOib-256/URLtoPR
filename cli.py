#!/usr/bin/env python3
"""Google Colab CLI (`google-colab-cli`) orchestrator for Auto-PR Video Generator.

Bridges local terminals and AI coding agents directly to a Google Colab GPU VM using
Google's official `colab` CLI — no browser, no manual scenario uploads, and no
third-party Python packages required locally.

Prerequisites:
    uv tool install google-colab-cli   # or: pip install google-colab-cli

Examples:
    # 1. One-command render (auto-provisions L4 GPU session if needed, uploads local
    #    scenario, runs pipeline.py on Colab GPU, downloads final MP4):
    python3 cli.py render \\
        --url "https://demo.playwright.dev/todomvc/" \\
        --title "TodoMVC Smart Demo" \\
        --genre tool \\
        --aspect-ratio 16:9 \\
        --scenario ./my_scenario.py \\
        --out ./outputs/demo.mp4

    # 2. Iterate on ./my_scenario.py and re-run (reuses warmed-up GPU session & HF cache):
    python3 cli.py render --url ... --title ... --scenario ./my_scenario.py

    # 3. Release the GPU VM when done (or pass --stop to `render`):
    python3 cli.py stop
"""

from __future__ import annotations

import argparse
import ast
import json
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

DEFAULT_SESSION = "autopr"
DEFAULT_GPU = "L4"
DEFAULT_REPO_URL = "https://github.com/diOxOib-256/URLtoPR.git"
REMOTE_REPO_DIR = "/content/URLtoPR"
SUPPORTED_GPUS = ("T4", "L4", "G4", "H100", "A100", "CPU")


def _ensure_colab_cli() -> str:
    colab_bin = shutil.which("colab")
    if not colab_bin:
        raise SystemExit(
            "Error: Official Google Colab CLI (`colab`) is not installed or not on PATH.\n"
            "Install it with:\n"
            "  uv tool install google-colab-cli\n"
            "or:\n"
            "  pip install google-colab-cli"
        )
    return colab_bin


def _colab_base_cmd(
    colab_bin: str,
    auth: Optional[str] = None,
    config_path: Optional[str] = None,
) -> list[str]:
    """Build `colab [global-options]` prefix (global flags MUST precede subcommand)."""
    cmd = [colab_bin]
    if auth:
        cmd.extend(["--auth", auth])
    if config_path:
        cmd.extend(["--config", config_path])
    return cmd


def _validate_local_scenario(scenario_path: Path) -> None:
    """Validate local scenario script syntax and `async def run_scenario` before touching Colab."""
    if not scenario_path.is_file():
        raise SystemExit(f"Error: Scenario script not found: {scenario_path}")

    source = scenario_path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(source, filename=str(scenario_path))
    except SyntaxError as exc:
        raise SystemExit(
            f"Error: Syntax error in {scenario_path} (line {exc.lineno}): {exc.msg}"
        ) from exc

    has_async_run = any(
        isinstance(node, ast.AsyncFunctionDef) and node.name == "run_scenario"
        for node in tree.body
    )
    if not has_async_run:
        raise SystemExit(
            f"Error: Scenario script '{scenario_path}' must define `async def run_scenario(page, logger)`."
        )


def _run_colab_cmd(
    cmd: list[str],
    *,
    input_text: Optional[str] = None,
    capture_output: bool = False,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        cmd,
        input=input_text,
        text=True,
        capture_output=capture_output,
        check=False,
    )
    if check and result.returncode != 0:
        detail = ""
        if capture_output:
            combined = ((result.stdout or "") + "\n" + (result.stderr or "")).strip()
            if combined:
                detail = f"\n{combined}"
        raise RuntimeError(
            f"Command failed (exit {result.returncode}): {' '.join(cmd)}{detail}"
        )
    return result


def _session_exists(base_cmd: list[str], session: str) -> bool:
    result = _run_colab_cmd(
        [*base_cmd, "status", "-s", session],
        capture_output=True,
        check=False,
    )
    return result.returncode == 0


def _ensure_session(
    base_cmd: list[str],
    session: str,
    gpu: str,
    high_mem: bool = False,
) -> bool:
    """Ensure Colab session `session` exists. Returns True if newly provisioned."""
    if _session_exists(base_cmd, session):
        print(f"[cli] Reusing active Colab session '{session}'.", flush=True)
        return False

    cmd = [*base_cmd, "new", "-s", session]
    if gpu.upper() != "CPU":
        cmd.extend(["--gpu", gpu.upper()])
    if high_mem:
        cmd.append("--high-mem")

    print(f"[cli] Provisioning Colab session '{session}' (accelerator={gpu.upper()})...", flush=True)
    _run_colab_cmd(cmd, check=True)
    return True


def _build_remote_setup_script(repo_url: str, update_repo: bool) -> str:
    """Return an idempotent Python script executed on the Colab VM via `colab exec --timeout 0`."""
    return f"""
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_URL = {repo_url!r}
REPO_DIR = Path({REMOTE_REPO_DIR!r})
UPDATE_REPO = {bool(update_repo)!r}
MARKER = REPO_DIR / ".colab_setup_fingerprint"

env = os.environ.copy()
env["DEBIAN_FRONTEND"] = "noninteractive"

def run(cmd, cwd=None, check=True):
    print(f"[colab-setup] $ {{' '.join(cmd)}}", flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=check)

# 1. Clone or update repository
if not (REPO_DIR / ".git").is_dir():
    run(["git", "clone", REPO_URL, str(REPO_DIR)])
elif UPDATE_REPO:
    run(["git", "-C", str(REPO_DIR), "pull", "--ff-only"], check=False)

# Compute fingerprint of requirements.txt + remotion/package.json
hasher = hashlib.sha256()
for rel in ("requirements.txt", "remotion/package.json"):
    p = REPO_DIR / rel
    if p.is_file():
        hasher.update(p.read_bytes())
fingerprint = hasher.hexdigest()

if MARKER.is_file() and MARKER.read_text(encoding="utf-8").strip() == fingerprint and (REPO_DIR / "remotion" / "node_modules").is_dir():
    print("[colab-setup] Environment already provisioned and up to date.", flush=True)
else:
    print("[colab-setup] Installing system dependencies (ffmpeg, Noto CJK fonts)...", flush=True)
    if not shutil.which("ffmpeg"):
        run(["apt-get", "update", "-qq"])
        run(["apt-get", "install", "-y", "-qq", "ffmpeg", "fonts-noto-cjk", "curl", "ca-certificates", "gnupg"])
    else:
        run(["apt-get", "update", "-qq"])
        run(["apt-get", "install", "-y", "-qq", "fonts-noto-cjk"])

    # Ensure Node.js v20+
    node_major = 0
    if shutil.which("node"):
        ver = subprocess.check_output(["node", "-v"], text=True).strip().lstrip("v")
        try:
            node_major = int(ver.split(".")[0])
        except ValueError:
            node_major = 0
    if node_major < 20:
        print("[colab-setup] Installing Node.js v20...", flush=True)
        subprocess.run(
            "curl -fsSL https://deb.nodesource.com/setup_20.x | bash - && apt-get install -y -qq nodejs",
            shell=True,
            env=env,
            check=True,
        )

    print("[colab-setup] Installing Python dependencies & Playwright Chromium...", flush=True)
    run([sys.executable, "-m", "pip", "install", "-q", "-r", str(REPO_DIR / "requirements.txt")])
    run(["playwright", "install", "chromium"])
    run(["playwright", "install-deps", "chromium"])

    print("[colab-setup] Installing Remotion Node.js dependencies...", flush=True)
    run(["npm", "install", "--no-audit", "--no-fund"], cwd=str(REPO_DIR / "remotion"))

    (REPO_DIR / "scenarios_user").mkdir(parents=True, exist_ok=True)
    (REPO_DIR / "outputs").mkdir(parents=True, exist_ok=True)
    MARKER.write_text(fingerprint + "\\n", encoding="utf-8")
    print("[colab-setup] Provisioning complete!", flush=True)
"""


def _build_remote_pipeline_script(pipeline_argv: list[str]) -> str:
    """Return a Python script that runs `pipeline.py` with exact argv and propagates exit code."""
    return f"""
import os
import subprocess
import sys

os.chdir({REMOTE_REPO_DIR!r})
argv = {json.dumps(pipeline_argv)}
print("[colab-exec] Running:", " ".join(argv), flush=True)
res = subprocess.run([sys.executable, *argv], check=False)
if res.returncode != 0:
    sys.exit(res.returncode)
"""


def _sanitize_job_id(raw_job_id: Optional[str]) -> str:
    if raw_job_id and raw_job_id.strip():
        cleaned = "".join(c if (c.isalnum() or c in "_-") else "_" for c in raw_job_id.strip()).strip("_")
        if cleaned:
            return cleaned[:64]
    return f"job_{time.strftime('%Y%m%d_%H%M%S')}_{secrets.token_hex(3)}"


def cmd_up(args: argparse.Namespace) -> int:
    colab_bin = _ensure_colab_cli()
    base_cmd = _colab_base_cmd(colab_bin, auth=args.auth, config_path=args.config)

    _ensure_session(base_cmd, session=args.session, gpu=args.gpu, high_mem=args.high_mem)

    print(f"[cli] Running idempotent environment setup on '{args.session}'...", flush=True)
    setup_code = _build_remote_setup_script(
        repo_url=args.repo_url,
        update_repo=args.update_repo,
    )
    _run_colab_cmd(
        [*base_cmd, "exec", "-s", args.session, "--timeout", "0"],
        input_text=setup_code,
        check=True,
    )
    print(f"[cli] Session '{args.session}' is ready for `python3 cli.py render ...`!", flush=True)
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    colab_bin = _ensure_colab_cli()
    base_cmd = _colab_base_cmd(colab_bin, auth=args.auth, config_path=args.config)
    if args.all_sessions:
        _run_colab_cmd([*base_cmd, "sessions"], check=True)
    else:
        _run_colab_cmd([*base_cmd, "status", "-s", args.session], check=True)
    return 0


def cmd_stop(args: argparse.Namespace) -> int:
    colab_bin = _ensure_colab_cli()
    base_cmd = _colab_base_cmd(colab_bin, auth=args.auth, config_path=args.config)
    print(f"[cli] Stopping Colab session '{args.session}'...", flush=True)
    _run_colab_cmd([*base_cmd, "stop", "-s", args.session], check=True)
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    scenario_path = Path(args.scenario).expanduser().resolve()
    _validate_local_scenario(scenario_path)

    colab_bin = _ensure_colab_cli()
    base_cmd = _colab_base_cmd(colab_bin, auth=args.auth, config_path=args.config)
    job_id = _sanitize_job_id(args.job_id)

    out_path = (
        Path(args.out).expanduser().resolve()
        if args.out
        else (Path("./outputs") / f"{job_id}.mp4").resolve()
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    remote_scenario = f"{REMOTE_REPO_DIR}/scenarios_user/{job_id}_{scenario_path.name}"
    remote_output_mp4 = f"{REMOTE_REPO_DIR}/outputs/{job_id}.mp4"
    remote_props_json = f"{REMOTE_REPO_DIR}/outputs/{job_id}_props.json"

    _ensure_session(base_cmd, session=args.session, gpu=args.gpu, high_mem=args.high_mem)

    try:
        if not args.skip_setup:
            setup_code = _build_remote_setup_script(
                repo_url=args.repo_url,
                update_repo=args.update_repo,
            )
            _run_colab_cmd(
                [*base_cmd, "exec", "-s", args.session, "--timeout", "0"],
                input_text=setup_code,
                check=True,
            )

        print(f"[cli] Uploading local scenario '{scenario_path.name}' -> {remote_scenario}", flush=True)
        _run_colab_cmd(
            [*base_cmd, "upload", "-s", args.session, str(scenario_path), remote_scenario],
            check=True,
        )

        pipeline_argv = [
            "pipeline.py",
            "--job-id", job_id,
            "--url", args.target_url,
            "--title", args.app_title,
            "--genre", args.genre,
            "--aspect-ratio", args.aspect_ratio,
            "--scenario", remote_scenario,
            "--output-dir", f"{REMOTE_REPO_DIR}/outputs",
        ]
        if args.bgm_prompt:
            pipeline_argv.extend(["--bgm-prompt", args.bgm_prompt])
        if args.skip_vlm:
            pipeline_argv.append("--skip-vlm")
        if args.skip_musicgen:
            pipeline_argv.append("--skip-musicgen")

        print(f"[cli] Executing pipeline on Colab session '{args.session}' (job_id={job_id})...", flush=True)
        run_code = _build_remote_pipeline_script(pipeline_argv)
        _run_colab_cmd(
            [*base_cmd, "exec", "-s", args.session, "--timeout", "0"],
            input_text=run_code,
            check=True,
        )

        print(f"[cli] Downloading rendered MP4 -> {out_path}", flush=True)
        _run_colab_cmd(
            [*base_cmd, "download", "-s", args.session, remote_output_mp4, str(out_path)],
            check=True,
        )
        if not out_path.is_file():
            raise RuntimeError(f"Download completed but local file not found: {out_path}")

        size_mb = out_path.stat().st_size / (1024 * 1024)
        print(f"[cli] Done! Saved PR video: {out_path} ({size_mb:.2f} MB)", flush=True)

        if args.save_props:
            props_local = out_path.with_name(f"{out_path.stem}_props.json")
            _run_colab_cmd(
                [*base_cmd, "download", "-s", args.session, remote_props_json, str(props_local)],
                check=False,
            )
            if props_local.is_file():
                print(f"[cli] Saved props JSON: {props_local}", flush=True)

        # Clean up temporary remote scenario file so scenarios_user/ stays tidy
        _run_colab_cmd(
            [*base_cmd, "rm", "-s", args.session, remote_scenario],
            capture_output=True,
            check=False,
        )
        return 0
    finally:
        if args.stop:
            print(f"[cli] --stop specified: releasing Colab session '{args.session}'...", flush=True)
            _run_colab_cmd([*base_cmd, "stop", "-s", args.session], check=False)


def _add_colab_common_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "-s",
        "--session",
        default=DEFAULT_SESSION,
        help=f"Colab CLI session name (default: {DEFAULT_SESSION})",
    )
    p.add_argument(
        "--auth",
        choices=["oauth2", "adc"],
        default=None,
        help="Colab CLI auth provider (pass 'adc' for headless/agent Application Default Credentials)",
    )
    p.add_argument(
        "--config",
        default=None,
        help="Optional isolated Colab CLI session state JSON path (forwarded to `colab --config`)",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cli.py",
        description="Run Auto-PR Video Generator on Google Colab GPU via official `colab` CLI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # up
    p_up = subparsers.add_parser(
        "up",
        help="Provision a Colab GPU session and run idempotent environment setup",
    )
    _add_colab_common_flags(p_up)
    p_up.add_argument(
        "--gpu",
        choices=SUPPORTED_GPUS,
        default=DEFAULT_GPU,
        help=f"Accelerator to request when creating session (default: {DEFAULT_GPU})",
    )
    p_up.add_argument("--high-mem", action="store_true", help="Request high-RAM machine shape")
    p_up.add_argument("--repo-url", default=DEFAULT_REPO_URL, help="Git repository URL to clone on Colab")
    p_up.add_argument("--update-repo", action="store_true", help="Run `git pull --ff-only` if repo already exists")
    p_up.set_defaults(func=cmd_up)

    # render
    p_render = subparsers.add_parser(
        "render",
        help="Upload local Python scenario to Colab GPU, run pipeline.py, and download MP4",
    )
    _add_colab_common_flags(p_render)
    p_render.add_argument(
        "--gpu",
        choices=SUPPORTED_GPUS,
        default=DEFAULT_GPU,
        help=f"Accelerator to request if session does not exist yet (default: {DEFAULT_GPU})",
    )
    p_render.add_argument("--high-mem", action="store_true", help="Request high-RAM machine shape")
    p_render.add_argument("--repo-url", default=DEFAULT_REPO_URL, help="Git repository URL to clone on Colab")
    p_render.add_argument("--update-repo", action="store_true", help="Run `git pull --ff-only` before rendering")
    p_render.add_argument("--skip-setup", action="store_true", help="Skip remote environment check (faster on already-provisioned session)")
    p_render.add_argument("--job-id", default=None, help="Optional job ID (auto-generated if omitted)")
    p_render.add_argument("--url", "--target-url", dest="target_url", required=True, help="Target public URL")
    p_render.add_argument("--title", "--app-title", dest="app_title", required=True, help="Display title of the product")
    p_render.add_argument(
        "--genre",
        choices=["game", "tool", "diagnostic"],
        default="tool",
        help="Product genre (default: tool)",
    )
    p_render.add_argument(
        "--aspect-ratio",
        choices=["16:9", "9:16"],
        default="16:9",
        help="Output aspect ratio (default: 16:9)",
    )
    p_render.add_argument(
        "--scenario",
        "--scenario-script-path",
        dest="scenario",
        required=True,
        help="Path to local Python scenario defining `async def run_scenario(page, logger)`",
    )
    p_render.add_argument("--bgm-prompt", default=None, help="Optional custom MusicGen prompt")
    p_render.add_argument("--out", default=None, help="Local output MP4 path (default: ./outputs/<job_id>.mp4)")
    p_render.add_argument("--save-props", action="store_true", help="Also download generated subtitles/zoom props JSON")
    p_render.add_argument("--skip-vlm", action="store_true", help="Skip VLM on Colab (deterministic fallback subtitles)")
    p_render.add_argument("--skip-musicgen", action="store_true", help="Skip MusicGen on Colab (ambient fallback BGM)")
    p_render.add_argument(
        "--stop",
        action="store_true",
        help="Automatically stop/release the Colab VM after this render finishes (omit to keep warm GPU cache)",
    )
    p_render.set_defaults(func=cmd_render)

    # status
    p_status = subparsers.add_parser("status", help="Inspect Colab session status")
    _add_colab_common_flags(p_status)
    p_status.add_argument("--all", dest="all_sessions", action="store_true", help="List all active Colab sessions")
    p_status.set_defaults(func=cmd_status)

    # stop
    p_stop = subparsers.add_parser("stop", help="Stop and release the Colab GPU session VM")
    _add_colab_common_flags(p_stop)
    p_stop.set_defaults(func=cmd_stop)

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    # Shorthand: allow `python3 cli.py --url ... --title ... --scenario ...` directly
    if raw_args and raw_args[0].startswith("-") and raw_args[0] not in ("-h", "--help"):
        raw_args = ["render", *raw_args]

    parser = _build_parser()
    args = parser.parse_args(raw_args)
    try:
        return int(args.func(args))
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
