# AGENTS.md — AI Coding Agent Guide for Auto-PR Video Generator

This repository lets AI coding agents edit a local Playwright scenario script and render a 1080p PR video on Google Colab GPU directly from the terminal using Google's official **Colab CLI** (`google-colab-cli`) via `cli.py` — with **zero browser interaction and zero manual file uploads**.

## Prerequisites
- `colab` CLI installed (`uv tool install google-colab-cli` or `pip install google-colab-cli`) and authenticated (`oauth2` or `--auth adc`).
- Check auth quickly with `colab sessions`.

## Standard Agent Iteration Loop

1. **Create or edit the scenario file locally** (e.g., `./pr_scenario.py`):
   ```python
   from playwright.async_api import Page
   from src.recorder import ScenarioLogger

   async def run_scenario(page: Page, logger: ScenarioLogger) -> None:
       await page.wait_for_timeout(800)
       await logger.log("navigate", "アプリを起動してメイン画面を表示")
       await page.click("#start-btn")
       await logger.log("click", "ワンクリックで体験スタート", selector="#start-btn")
       await logger.smooth_scroll(y_delta=400, duration_ms=800)
       await logger.log("highlight", "結果画面をハイライト！", selector=".result-card")
       await page.wait_for_timeout(1200)
   ```

2. **Render directly on Colab GPU from the CLI** (auto-provisions L4 GPU session on first run, uploads the local scenario, runs `pipeline.py`, downloads the MP4, and keeps the session warm for fast re-runs):
   ```bash
   python3 cli.py render \
     --url "https://your-deployed-site.example.com" \
     --title "Your App Name" \
     --genre tool \
     --aspect-ratio 16:9 \
     --scenario ./pr_scenario.py \
     --out ./outputs/pr_video.mp4 \
     --save-props
   ```
   - Pass `--template pr30` for the design-edited 30.0-second 1920x1080 PR video mode (cards with gold border/shadow, plates, badges, staggered 4-split combat showcase, 390x844 mobile bezel segment, and `og:image` end card; optionally customize copy via `--pr30-copy copy.json` and pass `--ogp-image` / `--mobile-video`).
   - Pass `--local-record` (and optionally `--headed`) for WebGL/Canvas games or `http://localhost:...` apps so Playwright records smoothly on local hardware GPU and only BGM / VLM / composition run on Colab GPU.
   - Pass `--auth adc` if running in a headless/ADC environment.
   - Pass `--gpu T4` if L4 quota is unavailable on the account.
   - Inspect `./outputs/pr_video_props.json` (generated when `--save-props` is set) to verify subtitle timing, Japanese copy, and `zoom_target` boxes (or PR30 battle intervals and selected windows).
   - If you tweak `./pr_scenario.py`, simply re-run `python3 cli.py render ...` (add `--skip-setup` to skip the environment fingerprint check for even faster iterations).

3. **Always stop the Colab session when all iterations are complete** (or pass `--stop` to the final `render` command) so idle GPUs do not burn compute units:
   ```bash
   python3 cli.py stop
   ```

## Important Rules for Agents
- Never pass untrusted input into raw shell lines on `colab exec`; `cli.py` launches `pipeline.py` detached via structured `subprocess.run(argv)` and streams logs with short bounded `colab exec` polls (preventing WebSocket hangs on long runs).
- Subtitle timestamps are strictly anchored to measured `ActionLogEntry.timestamp_sec` slots (`slot_id`), so place `await logger.log(...)` at the exact visual beats you want each caption to appear.
- Keep `scenarios_user/*` untouched when invoking built-in scripts; `cli.py` automatically uploads to a job-scoped remote path and cleans it up after rendering.
