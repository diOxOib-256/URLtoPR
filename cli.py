#!/usr/bin/env python3
"""Google Colab CLI (`google-colab-cli`) orchestrator for Auto-PR Video Generator.

Bridges local terminals and AI coding agents directly to a Google Colab GPU VM using
Google's official `colab` CLI — no browser, no manual scenario uploads, and no
third-party Python packages required locally (for remote mode).

Key reliability features:
    - Accurate session existence detection (guards against `colab status` returning exit 0
      with "No active sessions." / "not found").
    - Hang-proof detached execution + bounded incremental log polling (prevents long-running
      `colab exec --timeout 0` WebSocket stalls).
    - Optional `--local-record` hybrid mode: records Canvas/WebGL games (or `localhost`
      apps) smoothly on local hardware Chromium, then uploads the recording bundle to
      Colab GPU for VLM subtitles + MusicGen BGM + Remotion rendering.

Prerequisites:
    uv tool install google-colab-cli   # or: pip install google-colab-cli
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import secrets
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Optional

DEFAULT_SESSION = "autopr"
DEFAULT_GPU = "L4"
DEFAULT_REPO_URL = "https://github.com/diOxOib-256/URLtoPR.git"
REMOTE_REPO_DIR = "/content/URLtoPR"
REMOTE_RUNS_DIR = "/tmp/autopr_runs"
SUPPORTED_GPUS = ("T4", "L4", "G4", "H100", "A100", "CPU")

DEFAULT_POLL_INTERVAL_SEC = 4.0
DEFAULT_JOB_TIMEOUT_SEC = 1800.0
SHORT_EXEC_COLAB_TIMEOUT_SEC = 45
SHORT_EXEC_LOCAL_TIMEOUT_SEC = 90.0
MAX_CONSECUTIVE_POLL_ERRORS = 10

POLL_RESULT_MARKER = "__AUTOPR_POLL_JSON__:"

_SESSION_NEGATIVE_PATTERNS = (
    "no active session",
    "not found",
    "no session",
    "error:",
    "does not exist",
)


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
    local_timeout_sec: Optional[float] = 180.0,
) -> subprocess.CompletedProcess[str]:
    try:
        result = subprocess.run(
            cmd,
            input=input_text,
            text=True,
            capture_output=capture_output,
            check=False,
            timeout=local_timeout_sec,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"Local timeout ({local_timeout_sec}s) waiting for command: {' '.join(cmd)}"
        ) from exc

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


def _output_confirms_session(output: str, session: str) -> bool:
    """Return True only when `colab status` / `colab sessions` positively confirms `session` exists."""
    text = output.strip()
    if not text:
        return False

    lower = text.lower()
    if any(neg in lower for neg in _SESSION_NEGATIVE_PATTERNS):
        return False

    # Require the exact session identifier as a standalone token (avoid partial matches)
    pattern = re.compile(rf"(?<![A-Za-z0-9_-]){re.escape(session)}(?![A-Za-z0-9_-])")
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("[?]"):
            continue
        if pattern.search(stripped):
            return True
    return False


def _session_exists(base_cmd: list[str], session: str) -> bool:
    """Check whether `session` is genuinely active in local/backend Colab CLI state.

    Note: `colab status -s <name>` can exit 0 while printing `[colab] No active sessions.`
    or `[colab] Session '<name>' not found.`, so exit code alone is NOT sufficient.
    """
    result = _run_colab_cmd(
        [*base_cmd, "status", "-s", session],
        capture_output=True,
        check=False,
        local_timeout_sec=45.0,
    )
    if result.returncode != 0:
        return False
    combined = f"{result.stdout or ''}\n{result.stderr or ''}"
    return _output_confirms_session(combined, session)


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

    print(
        f"[cli] Provisioning Colab session '{session}' (accelerator={gpu.upper()})...",
        flush=True,
    )
    _run_colab_cmd(cmd, check=True, local_timeout_sec=240.0)
    return True


def _build_remote_setup_script(repo_url: str, update_repo: bool) -> str:
    """Return an idempotent Python script executed on the Colab VM."""
    return f"""
import hashlib
import json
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

def ensure_nvidia_egl_and_vulkan_icd():
    # Ensure GLVND prioritizes NVIDIA EGL over Mesa/SwiftShader when NVIDIA drivers exist
    egl_libs = [
        Path("/usr/lib/x86_64-linux-gnu/libEGL_nvidia.so.0"),
        Path("/usr/lib64-nvidia/libEGL_nvidia.so.0"),
    ]
    found_egl = next((p for p in egl_libs if p.exists()), None)
    if found_egl is not None:
        vendor_dir = Path("/usr/share/glvnd/egl_vendor.d")
        vendor_file = vendor_dir / "10_nvidia.json"
        if not vendor_file.exists():
            vendor_dir.mkdir(parents=True, exist_ok=True)
            vendor_file.write_text(
                json.dumps(
                    {{"file_format_version": "1.0.0", "ICD": {{"library_path": str(found_egl)}}}},
                    indent=2,
                ) + "\\n",
                encoding="utf-8",
            )
            print(f"[colab-setup] Configured NVIDIA EGL vendor ICD -> {{vendor_file}}", flush=True)

    glx_libs = [
        Path("/usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.0"),
        Path("/usr/lib64-nvidia/libGLX_nvidia.so.0"),
    ]
    found_glx = next((p for p in glx_libs if p.exists()), None)
    if found_glx is not None:
        vk_dir = Path("/usr/share/vulkan/icd.d")
        existing_nv = list(vk_dir.glob("*nvidia*.json")) if vk_dir.is_dir() else []
        if not existing_nv:
            vk_dir.mkdir(parents=True, exist_ok=True)
            vk_file = vk_dir / "nvidia_icd.json"
            vk_file.write_text(
                json.dumps(
                    {{
                        "file_format_version": "1.0.0",
                        "ICD": {{"library_path": str(found_glx), "api_version": "1.3.277"}},
                    }},
                    indent=2,
                ) + "\\n",
                encoding="utf-8",
            )
            print(f"[colab-setup] Configured NVIDIA Vulkan ICD -> {{vk_file}}", flush=True)

if not (REPO_DIR / ".git").is_dir():
    run(["git", "clone", REPO_URL, str(REPO_DIR)])
elif UPDATE_REPO:
    run(["git", "-C", str(REPO_DIR), "pull", "--ff-only"], check=False)

ensure_nvidia_egl_and_vulkan_icd()

hasher = hashlib.sha256()
for rel in ("requirements.txt", "remotion/package.json"):
    p = REPO_DIR / rel
    if p.is_file():
        hasher.update(p.read_bytes())
fingerprint = hasher.hexdigest()

if MARKER.is_file() and MARKER.read_text(encoding="utf-8").strip() == fingerprint and (REPO_DIR / "remotion" / "node_modules").is_dir():
    print("[colab-setup] Environment already provisioned and up to date.", flush=True)
else:
    print("[colab-setup] Installing system dependencies (ffmpeg, EGL/Vulkan libs, Noto CJK fonts)...", flush=True)
    run(["apt-get", "update", "-qq"])
    run([
        "apt-get", "install", "-y", "-qq",
        "ffmpeg", "fonts-noto-cjk", "curl", "ca-certificates", "gnupg",
        "libegl1", "libgl1", "libvulkan1",
    ])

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
sys.exit(res.returncode)
"""


def _build_detached_launch_script(run_id: str, target_script_source: str) -> str:
    """Build a short Python snippet that starts `target_script_source` detached on the Colab VM."""
    return f"""
import os
import subprocess
import sys
from pathlib import Path

run_dir = Path({REMOTE_RUNS_DIR!r})
run_dir.mkdir(parents=True, exist_ok=True)

target_py = run_dir / f"{run_id}_task.py"
wrapper_py = run_dir / f"{run_id}_wrapper.py"
log_file = run_dir / f"{run_id}.log"
pid_file = run_dir / f"{run_id}.pid"
exit_file = run_dir / f"{run_id}.exit"

for p in (log_file, pid_file, exit_file):
    if p.exists():
        p.unlink()

target_py.write_text({target_script_source!r}, encoding="utf-8")

wrapper_code = '''
import os
import subprocess
import sys
from pathlib import Path

target_py = Path(sys.argv[1])
log_path = Path(sys.argv[2])
exit_path = Path(sys.argv[3])

env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
with log_path.open("wb") as log_f:
    proc = subprocess.Popen(
        [sys.executable, "-u", str(target_py)],
        stdout=log_f,
        stderr=subprocess.STDOUT,
        env=env,
    )
    rc = proc.wait()
exit_path.write_text(str(rc), encoding="utf-8")
'''
wrapper_py.write_text(wrapper_code, encoding="utf-8")

proc = subprocess.Popen(
    [sys.executable, str(wrapper_py), str(target_py), str(log_file), str(exit_file)],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    start_new_session=True,
)
pid_file.write_text(str(proc.pid), encoding="utf-8")
print(f"[colab-launcher] Detached run_id={run_id} pid={{proc.pid}}", flush=True)
"""


def _build_detached_poll_script(run_id: str, byte_offset: int) -> str:
    """Build a fast poll script that reads incremental log bytes and checks detached job status."""
    return f"""
import json
import os
from pathlib import Path

run_dir = Path({REMOTE_RUNS_DIR!r})
log_file = run_dir / f"{run_id}.log"
pid_file = run_dir / f"{run_id}.pid"
exit_file = run_dir / f"{run_id}.exit"

offset = {int(byte_offset)}
chunk = ""
new_offset = offset
if log_file.is_file():
    with log_file.open("rb") as f:
        f.seek(offset)
        data = f.read(262144)
        new_offset = offset + len(data)
        chunk = data.decode("utf-8", errors="replace")

done = exit_file.is_file()
exit_code = int(exit_file.read_text(encoding="utf-8").strip()) if done else None

alive = False
if not done and pid_file.is_file():
    try:
        pid = int(pid_file.read_text(encoding="utf-8").strip())
        os.kill(pid, 0)
        alive = True
    except Exception:
        alive = False

payload = {{
    "offset": new_offset,
    "done": done,
    "exit_code": exit_code,
    "alive": alive,
    "chunk": chunk,
}}
print({POLL_RESULT_MARKER!r} + json.dumps(payload, ensure_ascii=False), flush=True)
"""


def _parse_poll_output(stdout: str) -> dict[str, object]:
    for line in reversed(stdout.splitlines()):
        idx = line.find(POLL_RESULT_MARKER)
        if idx != -1:
            raw_json = line[idx + len(POLL_RESULT_MARKER) :].strip()
            parsed = json.loads(raw_json)
            if isinstance(parsed, dict):
                return parsed
    raise RuntimeError(f"Could not parse detached poll status from colab exec output:\n{stdout}")


def _run_remote_detached(
    base_cmd: list[str],
    session: str,
    run_id: str,
    script_source: str,
    *,
    poll_interval_sec: float = DEFAULT_POLL_INTERVAL_SEC,
    job_timeout_sec: float = DEFAULT_JOB_TIMEOUT_SEC,
) -> None:
    """Launch a long-running Python script detached on Colab and stream logs via short polls.

    Unlike holding a single `colab exec --timeout 0` WebSocket open for 10+ minutes,
    each poll is short and bounded by both `--timeout 45` and a local subprocess timeout,
    so a dropped WebSocket never hangs the CLI or loses the running GPU job.
    """
    launch_code = _build_detached_launch_script(run_id=run_id, target_script_source=script_source)
    _run_colab_cmd(
        [*base_cmd, "exec", "-s", session, "--timeout", str(SHORT_EXEC_COLAB_TIMEOUT_SEC)],
        input_text=launch_code,
        check=True,
        local_timeout_sec=SHORT_EXEC_LOCAL_TIMEOUT_SEC,
    )

    deadline = time.monotonic() + job_timeout_sec
    byte_offset = 0
    consecutive_errors = 0

    while True:
        if time.monotonic() > deadline:
            raise RuntimeError(
                f"Remote job '{run_id}' exceeded overall timeout of {job_timeout_sec:.0f}s."
            )

        poll_code = _build_detached_poll_script(run_id=run_id, byte_offset=byte_offset)
        try:
            res = _run_colab_cmd(
                [*base_cmd, "exec", "-s", session, "--timeout", str(SHORT_EXEC_COLAB_TIMEOUT_SEC)],
                input_text=poll_code,
                capture_output=True,
                check=True,
                local_timeout_sec=SHORT_EXEC_LOCAL_TIMEOUT_SEC,
            )
            status = _parse_poll_output(res.stdout or "")
            consecutive_errors = 0
        except Exception as exc:
            consecutive_errors += 1
            if consecutive_errors >= MAX_CONSECUTIVE_POLL_ERRORS:
                raise RuntimeError(
                    f"Polling remote job '{run_id}' failed {consecutive_errors} consecutive times: {exc}"
                ) from exc
            print(
                f"[cli] Transient poll error ({consecutive_errors}/{MAX_CONSECUTIVE_POLL_ERRORS}), retrying: {exc}",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(poll_interval_sec)
            continue

        chunk = str(status.get("chunk") or "")
        if chunk:
            sys.stdout.write(chunk)
            sys.stdout.flush()
        byte_offset = int(status.get("offset", byte_offset))

        if status.get("done"):
            exit_code = int(status.get("exit_code", 1))
            if exit_code != 0:
                raise RuntimeError(
                    f"Remote job '{run_id}' exited with non-zero status {exit_code}."
                )
            return

        if not status.get("alive") and not chunk:
            # Give filesystem a brief moment to flush exit_file before declaring abrupt death
            time.sleep(1.0)
            final_check = _run_colab_cmd(
                [*base_cmd, "exec", "-s", session, "--timeout", str(SHORT_EXEC_COLAB_TIMEOUT_SEC)],
                input_text=_build_detached_poll_script(run_id=run_id, byte_offset=byte_offset),
                capture_output=True,
                check=False,
                local_timeout_sec=SHORT_EXEC_LOCAL_TIMEOUT_SEC,
            )
            if final_check.returncode == 0:
                try:
                    final_status = _parse_poll_output(final_check.stdout or "")
                    tail = str(final_status.get("chunk") or "")
                    if tail:
                        sys.stdout.write(tail)
                        sys.stdout.flush()
                    if final_status.get("done"):
                        rc = int(final_status.get("exit_code", 1))
                        if rc != 0:
                            raise RuntimeError(f"Remote job '{run_id}' failed with exit code {rc}.")
                        return
                except RuntimeError:
                    raise
                except Exception:
                    pass
            raise RuntimeError(
                f"Remote job '{run_id}' process disappeared without writing an exit code."
            )

        time.sleep(poll_interval_sec)


def _sanitize_job_id(raw_job_id: Optional[str]) -> str:
    if raw_job_id and raw_job_id.strip():
        cleaned = "".join(c if (c.isalnum() or c in "_-") else "_" for c in raw_job_id.strip()).strip("_")
        if cleaned:
            return cleaned[:64]
    return f"job_{time.strftime('%Y%m%d_%H%M%S')}_{secrets.token_hex(3)}"


def _run_local_record(
    *,
    job_id: str,
    target_url: str,
    app_title: str,
    genre: str,
    aspect_ratio: str,
    template: str,
    scenario_path: Path,
    bundle_out: Path,
    headed: bool,
    include_mobile: bool = False,
) -> Path:
    """Run Stage 1 locally using native Chromium hardware rendering and package a `.tar.gz` bundle."""
    pipeline_py = Path(__file__).resolve().parent / "pipeline.py"
    if not pipeline_py.is_file():
        raise RuntimeError(f"Cannot find local pipeline.py at {pipeline_py} for --local-record.")

    cmd = [
        sys.executable,
        str(pipeline_py),
        "--record-only",
        "--job-id", job_id,
        "--url", target_url,
        "--title", app_title,
        "--genre", genre,
        "--aspect-ratio", aspect_ratio,
        "--template", template,
        "--scenario", str(scenario_path),
        "--bundle-out", str(bundle_out),
        "--no-software-rendering",
    ]
    if include_mobile:
        cmd.append("--include-mobile")
    if headed:
        cmd.append("--headed")

    print(f"[cli] Recording locally with hardware-capable Chromium: {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Local recording failed with exit code {res.returncode}.")
    if not bundle_out.is_file():
        raise RuntimeError(f"Expected local recording bundle not found: {bundle_out}")
    return bundle_out


def cmd_up(args: argparse.Namespace) -> int:
    colab_bin = _ensure_colab_cli()
    base_cmd = _colab_base_cmd(colab_bin, auth=args.auth, config_path=args.config)

    _ensure_session(base_cmd, session=args.session, gpu=args.gpu, high_mem=args.high_mem)

    print(f"[cli] Running idempotent environment setup on '{args.session}'...", flush=True)
    setup_code = _build_remote_setup_script(
        repo_url=args.repo_url,
        update_repo=args.update_repo,
    )
    _run_remote_detached(
        base_cmd=base_cmd,
        session=args.session,
        run_id=f"setup_{secrets.token_hex(4)}",
        script_source=setup_code,
        poll_interval_sec=args.poll_interval,
        job_timeout_sec=args.job_timeout,
    )
    print(f"[cli] Session '{args.session}' is ready for `python3 cli.py render ...`!", flush=True)
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    colab_bin = _ensure_colab_cli()
    base_cmd = _colab_base_cmd(colab_bin, auth=args.auth, config_path=args.config)
    if args.all_sessions:
        _run_colab_cmd([*base_cmd, "sessions"], check=True, local_timeout_sec=45.0)
    else:
        _run_colab_cmd([*base_cmd, "status", "-s", args.session], check=True, local_timeout_sec=45.0)
    return 0


def cmd_stop(args: argparse.Namespace) -> int:
    colab_bin = _ensure_colab_cli()
    base_cmd = _colab_base_cmd(colab_bin, auth=args.auth, config_path=args.config)
    print(f"[cli] Stopping Colab session '{args.session}'...", flush=True)
    _run_colab_cmd([*base_cmd, "stop", "-s", args.session], check=True, local_timeout_sec=60.0)
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    using_existing_bundle = bool(args.from_recording)
    scenario_path: Optional[Path] = None
    existing_bundle_src: Optional[Path] = None

    if using_existing_bundle:
        existing_bundle_src = Path(args.from_recording).expanduser().resolve()
        if not existing_bundle_src.exists():
            raise SystemExit(
                f"Error: --from-recording path does not exist: {existing_bundle_src}"
            )
    else:
        if not args.scenario:
            raise SystemExit("Error: --scenario is required unless --from-recording is specified.")
        if not args.target_url:
            raise SystemExit("Error: --url is required unless --from-recording is specified.")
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

    temp_local_dir: Optional[Path] = None
    remote_cleanup_paths: list[str] = []
    local_bundle_path: Optional[Path] = None

    try:
        if existing_bundle_src is not None:
            if existing_bundle_src.is_dir():
                temp_local_dir = Path(tempfile.mkdtemp(prefix=f"autopr_pack_bundle_{job_id}_"))
                packed = temp_local_dir / f"{job_id}_recording.tar.gz"
                print(f"[cli] Packing recording bundle directory '{existing_bundle_src}' -> {packed.name}", flush=True)
                with tarfile.open(packed, "w:gz") as tar:
                    tar.add(existing_bundle_src, arcname=".")
                local_bundle_path = packed
            else:
                local_bundle_path = existing_bundle_src

        # Optional Step 0: Record locally for native hardware-GPU gameplay / localhost sites
        if args.local_record and not using_existing_bundle:
            assert scenario_path is not None
            temp_local_dir = Path(tempfile.mkdtemp(prefix=f"autopr_local_rec_{job_id}_"))
            local_bundle_path = _run_local_record(
                job_id=job_id,
                target_url=args.target_url,
                app_title=args.app_title,
                genre=args.genre,
                aspect_ratio=args.aspect_ratio,
                template=args.template,
                scenario_path=scenario_path,
                bundle_out=temp_local_dir / f"{job_id}_recording.tar.gz",
                headed=args.headed,
                include_mobile=(args.template == "pr30" and not args.mobile_video),
            )

        _ensure_session(base_cmd, session=args.session, gpu=args.gpu, high_mem=args.high_mem)

        if not args.skip_setup:
            setup_code = _build_remote_setup_script(
                repo_url=args.repo_url,
                update_repo=args.update_repo,
            )
            _run_remote_detached(
                base_cmd=base_cmd,
                session=args.session,
                run_id=f"setup_{job_id}",
                script_source=setup_code,
                poll_interval_sec=args.poll_interval,
                job_timeout_sec=args.job_timeout,
            )

        remote_output_mp4 = f"{REMOTE_REPO_DIR}/outputs/{job_id}.mp4"
        remote_props_json = f"{REMOTE_REPO_DIR}/outputs/{job_id}_props.json"

        pipeline_argv = [
            "pipeline.py",
            "--job-id", job_id,
            "--title", args.app_title,
            "--genre", args.genre,
            "--aspect-ratio", args.aspect_ratio,
            "--template", args.template,
            "--output-dir", f"{REMOTE_REPO_DIR}/outputs",
        ]

        if local_bundle_path is not None:
            remote_bundle = f"{REMOTE_REPO_DIR}/outputs/{job_id}_recording.tar.gz"
            print(
                f"[cli] Uploading local recording bundle '{local_bundle_path.name}' -> {remote_bundle}",
                flush=True,
            )
            _run_colab_cmd(
                [*base_cmd, "upload", "-s", args.session, str(local_bundle_path), remote_bundle],
                check=True,
                local_timeout_sec=300.0,
            )
            remote_cleanup_paths.append(remote_bundle)
            pipeline_argv.extend(["--from-recording", remote_bundle])
            if args.target_url:
                pipeline_argv.extend(["--url", args.target_url])
        else:
            assert scenario_path is not None
            remote_scenario = f"{REMOTE_REPO_DIR}/scenarios_user/{job_id}_{scenario_path.name}"
            print(
                f"[cli] Uploading local scenario '{scenario_path.name}' -> {remote_scenario}",
                flush=True,
            )
            _run_colab_cmd(
                [*base_cmd, "upload", "-s", args.session, str(scenario_path), remote_scenario],
                check=True,
                local_timeout_sec=120.0,
            )
            remote_cleanup_paths.append(remote_scenario)
            pipeline_argv.extend(["--url", args.target_url, "--scenario", remote_scenario])

        # Optional PR30 copy JSON file or inline JSON
        if args.pr30_copy:
            copy_cand = Path(args.pr30_copy).expanduser()
            if copy_cand.is_file():
                remote_copy = f"{REMOTE_REPO_DIR}/outputs/{job_id}_pr30_copy.json"
                _run_colab_cmd(
                    [*base_cmd, "upload", "-s", args.session, str(copy_cand.resolve()), remote_copy],
                    check=True,
                    local_timeout_sec=60.0,
                )
                remote_cleanup_paths.append(remote_copy)
                pipeline_argv.extend(["--pr30-copy", remote_copy])
            else:
                pipeline_argv.extend(["--pr30-copy", args.pr30_copy])
        elif args.template == "pr30" and "daily-tower" not in (args.target_url or "").lower():
            print(
                "[cli] WARNING: `--template pr30` invoked without `--pr30-copy` for "
                f"'{args.target_url or args.app_title}'. Daily Tower default copy will be used; "
                "pass `--pr30-copy ./pr30_copy.json` for site-specific text.",
                file=sys.stderr,
                flush=True,
            )

        # Optional explicit OGP image (URL or local file)
        if args.ogp_image:
            ogp_cand = Path(args.ogp_image).expanduser()
            if ogp_cand.is_file():
                remote_ogp = f"{REMOTE_REPO_DIR}/outputs/{job_id}_ogp{ogp_cand.suffix or '.png'}"
                _run_colab_cmd(
                    [*base_cmd, "upload", "-s", args.session, str(ogp_cand.resolve()), remote_ogp],
                    check=True,
                    local_timeout_sec=120.0,
                )
                remote_cleanup_paths.append(remote_ogp)
                pipeline_argv.extend(["--ogp-image", remote_ogp])
            else:
                pipeline_argv.extend(["--ogp-image", args.ogp_image])

        # Optional pre-recorded local mobile video (.mp4 or .webm)
        if args.mobile_video:
            mob_cand = Path(args.mobile_video).expanduser().resolve()
            if not mob_cand.is_file():
                raise SystemExit(f"Error: --mobile-video not found: {mob_cand}")
            remote_mob = f"{REMOTE_REPO_DIR}/outputs/{job_id}_mobile{mob_cand.suffix or '.mp4'}"
            print(f"[cli] Uploading local mobile video '{mob_cand.name}' -> {remote_mob}", flush=True)
            _run_colab_cmd(
                [*base_cmd, "upload", "-s", args.session, str(mob_cand), remote_mob],
                check=True,
                local_timeout_sec=300.0,
            )
            remote_cleanup_paths.append(remote_mob)
            pipeline_argv.extend(["--mobile-video", remote_mob])

        if args.gpu_mode:
            pipeline_argv.extend(["--gpu-mode", args.gpu_mode])
        if args.bgm_prompt:
            pipeline_argv.extend(["--bgm-prompt", args.bgm_prompt])
        if args.skip_vlm:
            pipeline_argv.append("--skip-vlm")
        if args.skip_musicgen:
            pipeline_argv.append("--skip-musicgen")

        print(
            f"[cli] Executing pipeline detached on Colab session '{args.session}' (job_id={job_id})...",
            flush=True,
        )
        run_code = _build_remote_pipeline_script(pipeline_argv)
        _run_remote_detached(
            base_cmd=base_cmd,
            session=args.session,
            run_id=f"render_{job_id}",
            script_source=run_code,
            poll_interval_sec=args.poll_interval,
            job_timeout_sec=args.job_timeout,
        )

        print(f"[cli] Downloading rendered MP4 -> {out_path}", flush=True)
        _run_colab_cmd(
            [*base_cmd, "download", "-s", args.session, remote_output_mp4, str(out_path)],
            check=True,
            local_timeout_sec=300.0,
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
                local_timeout_sec=120.0,
            )
            if props_local.is_file():
                print(f"[cli] Saved props JSON: {props_local}", flush=True)

        for remote_path in remote_cleanup_paths:
            _run_colab_cmd(
                [*base_cmd, "rm", "-s", args.session, remote_path],
                capture_output=True,
                check=False,
                local_timeout_sec=30.0,
            )
        return 0
    finally:
        if temp_local_dir is not None:
            shutil.rmtree(temp_local_dir, ignore_errors=True)
        if args.stop:
            print(
                f"[cli] --stop specified: releasing Colab session '{args.session}'...",
                flush=True,
            )
            _run_colab_cmd(
                [*base_cmd, "stop", "-s", args.session],
                check=False,
                local_timeout_sec=60.0,
            )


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
    p_up.add_argument("--poll-interval", type=float, default=DEFAULT_POLL_INTERVAL_SEC, help="Detached log poll interval (sec)")
    p_up.add_argument("--job-timeout", type=float, default=DEFAULT_JOB_TIMEOUT_SEC, help="Overall setup timeout (sec)")
    p_up.set_defaults(func=cmd_up)

    # render
    p_render = subparsers.add_parser(
        "render",
        help="Upload local Python scenario (or local recording bundle) to Colab GPU, render, and download MP4",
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
    p_render.add_argument("--url", "--target-url", dest="target_url", default=None, help="Target URL (required unless --from-recording)")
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
        help="Output aspect ratio (default: 16:9; PR30 always outputs 1920x1080)",
    )
    p_render.add_argument(
        "--template",
        choices=["remotion", "pr30"],
        default="remotion",
        help="Video template: 'remotion' (default classic VLM subtitles) or 'pr30' (30s design-edited PIL+FFmpeg)",
    )
    p_render.add_argument(
        "--pr30-copy",
        default=None,
        help="Path to local JSON file (or inline JSON) overriding PR30 plate/badge/chip copy",
    )
    p_render.add_argument(
        "--ogp-image",
        default=None,
        help="Optional explicit og:image URL or local image path for PR30 End Card",
    )
    p_render.add_argument(
        "--mobile-video",
        default=None,
        help="Optional local 390x844 mobile recording (.mp4 or .webm) uploaded for PR30 Segment 4",
    )
    p_render.add_argument(
        "--scenario",
        "--scenario-script-path",
        dest="scenario",
        default=None,
        help="Path to local Python scenario defining `async def run_scenario(page, logger)`",
    )
    p_render.add_argument(
        "--local-record",
        action="store_true",
        help="Record gameplay/site locally with hardware-capable Chromium (supports localhost & smooth WebGL) and send bundle to Colab GPU",
    )
    p_render.add_argument(
        "--headed",
        action="store_true",
        help="With --local-record, open visible Chromium window for real desktop GPU compositing",
    )
    p_render.add_argument(
        "--from-recording",
        default=None,
        help="Skip recording and upload an existing local recording .tar.gz bundle or bundle directory directly to Colab GPU",
    )
    p_render.add_argument(
        "--gpu-mode",
        choices=["auto", "egl", "vulkan", "hardware", "swiftshader"],
        default="auto",
        help="Chromium WebGL GPU rendering mode on Colab (default: auto = probe NVIDIA EGL/Vulkan then fallback to SwiftShader)",
    )
    p_render.add_argument("--bgm-prompt", default=None, help="Optional custom MusicGen prompt")
    p_render.add_argument("--out", default=None, help="Local output MP4 path (default: ./outputs/<job_id>.mp4)")
    p_render.add_argument("--save-props", action="store_true", help="Also download generated subtitles/zoom props JSON")
    p_render.add_argument("--skip-vlm", action="store_true", help="Skip VLM on Colab (deterministic fallback subtitles)")
    p_render.add_argument("--skip-musicgen", action="store_true", help="Skip MusicGen on Colab (ambient fallback BGM)")
    p_render.add_argument("--poll-interval", type=float, default=DEFAULT_POLL_INTERVAL_SEC, help="Detached log poll interval (sec)")
    p_render.add_argument("--job-timeout", type=float, default=DEFAULT_JOB_TIMEOUT_SEC, help="Overall job timeout (sec)")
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
