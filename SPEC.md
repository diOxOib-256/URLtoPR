# Auto-PR Video Generator (Colab GPU Pipeline) Implementation Specification

## 1. Overview & Scope
- **Goal:** Build a self-contained automated PR video generation pipeline designed to run on Google Colab GPU (L4/A100). Given a target public URL, app metadata, and an external Playwright action script, the pipeline records browser interactions, extracts keyframes, generates Japanese promotional captions via a local Vision-Language Model (VLM), synthesizes genre-matched BGM via a local audio generation model, and renders a polished 1080p MP4 video using Remotion.
- **Scope:**
  - Headless Chromium recording via Playwright (`1920x1080` for `16:9` or `1080x1920` for `9:16` viewport) executing externally injected action modules.
  - Action timestamp logging and keyframe extraction via Playwright screenshots / OpenCV / FFmpeg.
  - Zero-API-cost caption & scene-direction generation using a local GPU VLM (`Qwen/Qwen2.5-VL-7B-Instruct` via Hugging Face `transformers` with 4-bit quantization), unloaded after each inference to preserve VRAM.
  - Zero-API-cost BGM generation using `facebook/musicgen-small` (via `transformers`), unloaded after each inference.
  - React-based video composition using Remotion (device mockup frame, smooth zoom/pan transitions, animated Japanese subtitles, BGM audio mixing) rendered with Remotion standard H.264 encoding (`--codec=h264 --crf=18 --gl=angle`).
  - Google Colab orchestration notebook (`colab_runner.ipynb`) and CLI entrypoint (`pipeline.py`).
- **Out of Scope:**
  - TTS voiceover / narration synthesis (subtitles only).
  - Autonomous AI web browsing agents (Browser-use); navigation logic is strictly supplied via external Playwright Python scripts.
  - Cloud web hosting or multi-tenant SaaS authentication.

## 2. File Targets
- **New Files:**
  - `SPEC.md` (This specification document)
  - `README.md` (Setup and Colab execution instructions)
  - `requirements.txt` (Python dependencies for Colab)
  - `pipeline.py` (Main CLI orchestrator connecting all stages)
  - `src/types.py` (Pydantic schemas for job configs, action logs, and Remotion props)
  - `src/recorder.py` (Playwright browser launcher, video recorder, and timestamp logger)
  - `src/analyzer.py` (Keyframe extractor and local Qwen2.5-VL caption/script generator)
  - `src/bgm_generator.py` (Local MusicGen BGM generator based on app genre)
  - `src/scenarios/sample_scenario.py` (Reference template for external Playwright scripts)
  - `remotion/package.json` (Node.js dependencies for Remotion)
  - `remotion/tsconfig.json` (TypeScript strict configuration)
  - `remotion/src/index.ts` (Remotion root registration)
  - `remotion/src/Root.tsx` (Composition definitions for 16:9 and 9:16 aspect ratios)
  - `remotion/src/types.ts` (TypeScript interfaces mirroring `src/types.py`)
  - `remotion/src/PRVideoComposition.tsx` (Main video layout, device frame, zoom effects, subtitle overlay)
  - `colab_runner.ipynb` (Ready-to-run Colab notebook mounting Google Drive and executing `pipeline.py`)
- **Modified Files:**
  - None (Greenfield repository).
- **Protected / Untouched Files:**
  - User-provided external scenario scripts in `scenarios_user/*` (must be dynamically imported without modification).

## 3. Data Models & Type Definitions

### Python Schemas (`src/types.py`)
```python
from typing import Literal, Optional
from pydantic import BaseModel, Field

GenreType = Literal["game", "tool", "diagnostic"]
AspectRatioType = Literal["16:9", "9:16"]

class JobConfig(BaseModel):
    job_id: str = Field(..., description="Unique identifier for the render job")
    target_url: str = Field(..., description="Public URL of the web app/game/diagnostic site")
    app_title: str = Field(..., description="Display title of the product")
    genre: GenreType = Field(..., description="Determines visual template and BGM prompt")
    aspect_ratio: AspectRatioType = Field(default="16:9")
    scenario_script_path: str = Field(..., description="Path to external .py file defining async def run_scenario(page, logger)")
    bgm_prompt_override: Optional[str] = Field(default=None)
    output_dir: str = Field(default="./outputs")

class ActionLogEntry(BaseModel):
    timestamp_sec: float = Field(..., description="Elapsed seconds since recording started")
    action_type: Literal["navigate", "click", "input", "scroll", "wait", "highlight"]
    description: str = Field(..., description="Short human-readable note of what happened")
    screenshot_path: Optional[str] = Field(default=None)
    focus_box: Optional[dict[str, float]] = Field(
        default=None,
        description="Normalized coordinates {x, y, width, height} (0.0 to 1.0) for zoom focus"
    )

class SubtitleSegment(BaseModel):
    start_sec: float
    end_sec: float
    text: str = Field(..., max_length=45, description="Punchy Japanese PR caption")
    emphasis: bool = Field(default=False, description="True for climax/result reveal")
    zoom_target: Optional[dict[str, float]] = Field(default=None)

class RemotionRenderProps(BaseModel):
    app_title: str
    genre: GenreType
    aspect_ratio: AspectRatioType
    video_src: str = Field(..., description="Relative path inside remotion/public/assets/")
    bgm_src: str = Field(..., description="Relative path inside remotion/public/assets/")
    duration_sec: float
    fps: int = 30
    subtitles: list[SubtitleSegment]
```

### TypeScript Interfaces (`remotion/src/types.ts`)
```typescript
export type GenreType = 'game' | 'tool' | 'diagnostic';
export type AspectRatioType = '16:9' | '9:16';

export interface FocusBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface SubtitleSegment {
  start_sec: number;
  end_sec: number;
  text: string;
  emphasis: boolean;
  zoom_target?: FocusBox | null;
}

export interface PRVideoProps {
  app_title: string;
  genre: GenreType;
  aspect_ratio: AspectRatioType;
  video_src: string;
  bgm_src: string;
  duration_sec: number;
  fps: number;
  subtitles: SubtitleSegment[];
}
```

## 4. Component & Logic Specifications

### Module 1: Browser Recorder (`src/recorder.py`)
- **Input:** `JobConfig`
- **Process Steps:**
  1. Dynamically load the Python module at `config.scenario_script_path` using `importlib.util.spec_from_file_location`. Validate that `async def run_scenario(page, logger)` exists.
  2. Launch Playwright Chromium in headless mode (`--no-sandbox`, `--disable-dev-shm-usage`, `--use-gl=angle`, `--use-angle=swiftshader` for WebGL/Canvas support in Colab).
  3. Set viewport to `1920x1080` (if `16:9`) or `1080x1920` (if `9:16`) with `record_video_dir` pointing to a temp workspace.
  4. Provide a `ScenarioLogger` helper instance to `run_scenario` with methods:
     - `log(action_type: str, description: str, selector: Optional[str] = None)`: Captures elapsed time (`time.monotonic() - start_time`), takes a PNG screenshot, and if `selector` is provided, computes its normalized bounding box (`focus_box`).
     - `smooth_scroll(y_delta: int, duration_ms: int = 800)`: Executes eased scroll via `page.evaluate` using `requestAnimationFrame` instead of instant jumps.
  5. Navigate to `config.target_url`, wait for `networkidle`, start timer, and await `run_scenario(page, logger)`.
  6. Close context cleanly to finalize the `.webm` recording, then transcode `.webm` to high-bitrate `.mp4` (`30fps`, `yuv420p`) via FFmpeg and probe exact `duration_sec`.
- **Output:** `(raw_mp4_path: str, duration_sec: float, action_logs: list[ActionLogEntry])`
- **Exceptions & Errors:**
  - Raise `ValueError` if `run_scenario` is missing from the external script.
  - Wrap `run_scenario` in a `try...finally` block with a hard timeout of `120` seconds so `context.close()` always executes and saves partial video on script failure.

### Module 2: VLM Caption & Direction Analyzer (`src/analyzer.py`)
- **Input:** `config: JobConfig`, `duration_sec: float`, `action_logs: list[ActionLogEntry]`
- **Process Steps:**
  1. Load `Qwen/Qwen2.5-VL-7B-Instruct` using `BitsAndBytesConfig(load_in_4bit=True)` onto CUDA (`device_map="auto"`).
  2. Select up to 8 evenly spaced or action-triggered screenshots from `action_logs`.
  3. Construct a multimodal prompt instructing the VLM to act as a Japanese short-form video editor, passing `app_title`, `genre`, `duration_sec`, the timestamped `action_logs`, and the selected keyframe images.
  4. Enforce strict JSON output matching `list[SubtitleSegment]`:
     - Rules: Non-overlapping `start_sec` and `end_sec` within `[0.0, duration_sec]`, concise Japanese copy (under 25 chars per segment for readability), `emphasis: true` on the final reveal/result frame.
  5. Explicitly delete model/processor references and call `gc.collect()` + `torch.cuda.empty_cache()` after each inference to free VRAM for MusicGen.
- **Output:** `list[SubtitleSegment]`
- **Exceptions & Errors:**
  - If VLM JSON parsing fails after 2 retries, fall back to deterministic subtitle generation derived directly from `ActionLogEntry.description` timestamps so the pipeline never crashes.

### Module 3: Local BGM Generator (`src/bgm_generator.py`)
- **Input:** `genre: GenreType`, `duration_sec: float`, `prompt_override: Optional[str]`, `output_wav_path: str`
- **Process Steps:**
  1. Map `genre` to default MusicGen prompts if `prompt_override` is None:
     - `"game"`: `"upbeat energetic chiptune synthwave game soundtrack, catchy melody, high tempo, instrumental"`
     - `"tool"`: `"clean modern minimalist lo-fi electronic ambient background music, tech product showcase, instrumental"`
     - `"diagnostic"`: `"playful quirky pop marimba and pizzicato strings, lighthearted quiz show background music, instrumental"`
  2. Load `facebook/musicgen-small` on CUDA (`torch.float16`).
  3. Generate audio tokens for `min(duration_sec + 2.0, 30.0)` seconds. If `duration_sec > 30.0`, apply crossfade looping via `pydub` or `scipy` to match `duration_sec`.
  4. Apply a `1.5s` fade-out at the end and normalize loudness to `-18 LUFS` so BGM sits cleanly beneath visual content.
  5. Export to `.wav` and free CUDA memory (`del`, `gc.collect()`, `torch.cuda.empty_cache()`).
- **Output:** `bgm_wav_path: str`
- **Exceptions & Errors:**
  - If CUDA OOM occurs, retry on CPU or fall back to generating a soft ambient sine-chord track via `scipy` so rendering proceeds uninterrupted.

### Module 4: Remotion Video Composition (`remotion/src/PRVideoComposition.tsx`)
- **Input:** `PRVideoProps`
- **Process Steps:**
  1. Render a dynamic dark-mode gradient background (`slate-950` to `indigo-950` with subtle animated mesh/grid motion).
  2. Render a stylized browser/device bezel container (`rounded-2xl`, drop shadow, top window bar with `app_title`) housing `<OffthreadVideo src={staticFile(video_src)} />`.
  3. Apply smooth spring-interpolated camera zoom/pan (`transform: scale(...) translate(...)`) whenever the active `SubtitleSegment` includes a `zoom_target` `FocusBox`.
  4. Render bottom-third Japanese captions using bold sans-serif typography (`Noto Sans JP`), dark translucent pill backdrop, and pop-in spring animation when `emphasis === true`.
  5. Attach `<Audio src={staticFile(bgm_src)} volume={0.35} />`.
- **Output:** Rendered `.mp4` via CLI command:
  `npx remotion render src/index.ts PRVideo output.mp4 --props=props.json --codec=h264 --crf=18 --gl=angle`
- **Exceptions & Errors:**
  - Validate that both `video_src` and `bgm_src` exist in `remotion/public/assets/` prior to invoking `npx remotion render`.

## 5. Constraints & Architectural Rules
- **Colab Environment Compatibility:** All system packages (`ffmpeg`, `nodejs` v20+, Playwright Chromium system deps) must be installable via a single setup cell in `colab_runner.ipynb` without interactive prompts (`DEBIAN_FRONTEND=noninteractive`).
- **Zero External Paid APIs:** Do not use OpenAI, Anthropic, ElevenLabs, or Gemini cloud API keys. All AI inference (VLM + BGM) must run locally on the Colab GPU.
- **VRAM Management:** Colab L4 has 24GB VRAM (T4 has 16GB). Models (`Qwen2.5-VL` and `MusicGen`) must never be loaded simultaneously; explicitly delete model references and call `gc.collect()` + `torch.cuda.empty_cache()` between stages.
- **UI Aesthetic:** Remotion templates must follow a clean dark-mode (`slate-900`/`slate-950`) modern aesthetic without cluttered watermarks or debug overlays.
- **External Script Contract:** External Playwright scripts must strictly follow the signature `async def run_scenario(page: Page, logger: ScenarioLogger) -> None`.

## 6. Implementation Phases (Task Checklist)
- [x] **Phase 1: Project Scaffolding & Data Contracts**
  - Create directory structure (`src/`, `src/scenarios/`, `remotion/src/`, `outputs/`).
  - Implement `src/types.py` (Pydantic models) and `remotion/src/types.ts` (TypeScript interfaces).
  - Create `requirements.txt` and `remotion/package.json`.
- [x] **Phase 2: Playwright Recorder & Scenario Runner**
  - Implement `src/recorder.py` with dynamic scenario loading, `ScenarioLogger` (screenshot + bounding-box capture + eased `smooth_scroll`), and FFmpeg `.webm` -> `.mp4` normalization.
  - Create `src/scenarios/sample_scenario.py` demonstrating a multi-step interaction (navigate, input, click, scroll, highlight).
- [x] **Phase 3: Local GPU AI Modules (VLM & MusicGen)**
  - Implement `src/analyzer.py` using 4-bit `Qwen/Qwen2.5-VL-7B-Instruct` with deterministic JSON fallback.
  - Implement `src/bgm_generator.py` using `facebook/musicgen-small` with loudness normalization and VRAM cleanup.
- [x] **Phase 4: Remotion Video Template**
  - Implement `remotion/src/index.ts`, `remotion/src/Root.tsx` (supporting both `1920x1080` and `1080x1920`), and `remotion/src/PRVideoComposition.tsx` (device mockup, dynamic zoom on `zoom_target`, Japanese subtitle overlay, BGM audio track).
- [x] **Phase 5: Pipeline Orchestrator & Colab Notebook**
  - Implement `pipeline.py` to copy assets into `remotion/public/assets/`, serialize `props.json`, invoke `npx remotion render`, and save final output to `outputs/{job_id}.mp4`.
  - Create `colab_runner.ipynb` with cells for: (1) Environment & Node/Playwright setup, (2) Google Drive mount, (3) Parameter & Scenario input, and (4) Execution & inline video preview.
