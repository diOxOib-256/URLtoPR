"""Module 2: Keyframe selector and local Qwen2.5-VL-7B-Instruct caption generator."""

from __future__ import annotations

import gc
import json
import logging
import re
import tempfile
from pathlib import Path
from typing import Any, Optional

from PIL import Image

from src.types import ActionLogEntry, JobConfig, SubtitleSegment

logger = logging.getLogger(__name__)

VLM_MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
MAX_KEYFRAMES = 8
MAX_CAPTION_LEN = 45
RECOMMENDED_CAPTION_LEN = 25


def _clear_cuda_memory() -> None:
    """Explicitly trigger garbage collection and release CUDA cached VRAM."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        pass


def select_keyframes(
    action_logs: list[ActionLogEntry],
    raw_mp4_path: Optional[str] = None,
    duration_sec: float = 0.0,
    max_keyframes: int = MAX_KEYFRAMES,
) -> list[tuple[float, str]]:
    """Select up to `max_keyframes` (timestamp_sec, image_path) pairs.

    Prefers screenshots captured at logged actions, keeping both the first and final frames.
    Falls back to evenly spaced frames extracted from `raw_mp4_path` if screenshots are missing.
    """
    valid_logged: list[tuple[float, str]] = [
        (entry.timestamp_sec, entry.screenshot_path)
        for entry in action_logs
        if entry.screenshot_path and Path(entry.screenshot_path).is_file()
    ]

    if valid_logged:
        if len(valid_logged) <= max_keyframes:
            return valid_logged

        # Evenly sample indices while preserving index 0 and the final reveal frame
        last_idx = len(valid_logged) - 1
        indices = sorted(
            {
                round(i * last_idx / (max_keyframes - 1))
                for i in range(max_keyframes)
            }
        )
        return [valid_logged[i] for i in indices]

    if raw_mp4_path and Path(raw_mp4_path).is_file():
        return _extract_keyframes_from_video(raw_mp4_path, duration_sec, max_keyframes)

    return []


def _extract_keyframes_from_video(
    video_path: str,
    duration_sec: float,
    max_keyframes: int,
) -> list[tuple[float, str]]:
    """Extract evenly spaced PNG keyframes from an MP4 file using OpenCV."""
    try:
        import cv2  # type: ignore
    except ImportError:
        logger.warning("OpenCV is not installed; skipping video keyframe fallback.")
        return []

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    extracted: list[tuple[float, str]] = []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total_frames <= 0:
            return []

        count = min(max_keyframes, max(1, total_frames))
        out_dir = Path(tempfile.mkdtemp(prefix="autopr_keyframes_"))
        for idx in range(count):
            frame_idx = (
                int(round(idx * (total_frames - 1) / max(1, count - 1)))
                if count > 1
                else 0
            )
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok:
                continue
            ts = round(frame_idx / fps, 3) if fps > 0 else round(
                (duration_sec * idx) / max(1, count - 1), 3
            )
            out_path = out_dir / f"keyframe_{idx:02d}.png"
            cv2.imwrite(str(out_path), frame)
            extracted.append((ts, str(out_path)))
    finally:
        cap.release()

    return extracted


def _truncate_caption(text: str, max_len: int = MAX_CAPTION_LEN) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 1].rstrip() + "…"


def _extract_json_array(raw_text: str) -> list[dict[str, Any]]:
    """Extract a JSON array from VLM output (handling markdown code fences or prose)."""
    text = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", text, flags=re.DOTALL)
    if fence_match:
        text = fence_match.group(1)
    else:
        start = text.find("[")
        end = text.rfind("]")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]

    parsed = json.loads(text)
    if not isinstance(parsed, list):
        raise ValueError("VLM output JSON is not a list.")
    return parsed


def _sanitize_segments(
    raw_items: list[dict[str, Any]],
    duration_sec: float,
    action_logs: list[ActionLogEntry],
) -> list[SubtitleSegment]:
    """Validate, clamp, and de-overlap VLM-produced subtitle segments."""
    if duration_sec <= 0.0:
        raise ValueError("duration_sec must be positive.")

    normalized: list[dict[str, Any]] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        raw_text = str(item.get("text", "")).strip()
        if not raw_text:
            continue
        try:
            start = float(item.get("start_sec", 0.0))
            end = float(item.get("end_sec", 0.0))
        except (TypeError, ValueError):
            continue

        start = max(0.0, min(duration_sec, start))
        end = max(0.0, min(duration_sec, end))
        if end <= start:
            continue

        zoom_target = item.get("zoom_target")
        if not isinstance(zoom_target, dict):
            zoom_target = None

        normalized.append(
            {
                "start_sec": start,
                "end_sec": end,
                "text": _truncate_caption(raw_text, MAX_CAPTION_LEN),
                "emphasis": bool(item.get("emphasis", False)),
                "zoom_target": zoom_target,
            }
        )

    if not normalized:
        raise ValueError("No valid subtitle segments could be parsed from VLM output.")

    normalized.sort(key=lambda s: (s["start_sec"], s["end_sec"]))

    # Enforce strict non-overlapping intervals and attach nearest focus_box if omitted
    segments: list[SubtitleSegment] = []
    prev_end = 0.0
    for item in normalized:
        start = max(item["start_sec"], prev_end)
        end = min(duration_sec, item["end_sec"])
        if end - start < 0.35:
            continue

        zoom_target = item["zoom_target"]
        if zoom_target is None:
            zoom_target = _find_nearest_focus_box(start, end, action_logs)

        seg = SubtitleSegment(
            start_sec=round(start, 3),
            end_sec=round(end, 3),
            text=item["text"],
            emphasis=item["emphasis"],
            zoom_target=zoom_target,
        )
        segments.append(seg)
        prev_end = seg.end_sec

    if not segments:
        raise ValueError("All parsed subtitle segments were collapsed after de-overlapping.")

    # Ensure the final climax/reveal segment has emphasis=True
    if not any(seg.emphasis for seg in segments):
        segments[-1] = segments[-1].model_copy(update={"emphasis": True})

    return segments


def _find_nearest_focus_box(
    start_sec: float,
    end_sec: float,
    action_logs: list[ActionLogEntry],
) -> Optional[dict[str, float]]:
    """Find an action_log focus_box falling within or near [start_sec, end_sec]."""
    candidates = [
        entry
        for entry in action_logs
        if entry.focus_box is not None
        and (start_sec - 0.5) <= entry.timestamp_sec <= (end_sec + 0.5)
    ]
    if not candidates:
        return None
    midpoint = 0.5 * (start_sec + end_sec)
    best = min(candidates, key=lambda e: abs(e.timestamp_sec - midpoint))
    return best.focus_box


def generate_fallback_subtitles(
    config: JobConfig,
    duration_sec: float,
    action_logs: list[ActionLogEntry],
) -> list[SubtitleSegment]:
    """Deterministic fallback subtitle generator derived directly from ActionLogEntry timestamps."""
    safe_duration = max(1.0, float(duration_sec))

    if not action_logs:
        return [
            SubtitleSegment(
                start_sec=0.0,
                end_sec=round(safe_duration, 3),
                text=_truncate_caption(f"{config.app_title} を今すぐ体験！", MAX_CAPTION_LEN),
                emphasis=True,
                zoom_target=None,
            )
        ]

    ordered = sorted(action_logs, key=lambda e: e.timestamp_sec)
    segments: list[SubtitleSegment] = []

    for idx, entry in enumerate(ordered):
        start = max(0.0, min(safe_duration - 0.5, entry.timestamp_sec))
        if idx + 1 < len(ordered):
            next_start = max(start + 0.6, min(safe_duration, ordered[idx + 1].timestamp_sec))
            end = next_start
        else:
            end = safe_duration

        if segments and start < segments[-1].end_sec:
            start = segments[-1].end_sec
        if end - start < 0.4:
            continue

        is_last = idx == len(ordered) - 1
        segments.append(
            SubtitleSegment(
                start_sec=round(start, 3),
                end_sec=round(min(safe_duration, end), 3),
                text=_truncate_caption(entry.description, MAX_CAPTION_LEN),
                emphasis=is_last or entry.action_type == "highlight",
                zoom_target=entry.focus_box,
            )
        )

    if not segments:
        return [
            SubtitleSegment(
                start_sec=0.0,
                end_sec=round(safe_duration, 3),
                text=_truncate_caption(ordered[-1].description or config.app_title, MAX_CAPTION_LEN),
                emphasis=True,
                zoom_target=ordered[-1].focus_box,
            )
        ]

    segments[-1] = segments[-1].model_copy(update={"emphasis": True})
    return segments


def _build_vlm_prompt(
    config: JobConfig,
    duration_sec: float,
    action_logs: list[ActionLogEntry],
    strict_retry_note: bool = False,
) -> str:
    logs_payload = [
        {
            "timestamp_sec": entry.timestamp_sec,
            "action_type": entry.action_type,
            "description": entry.description,
            "focus_box": entry.focus_box,
        }
        for entry in action_logs
    ]

    retry_hint = (
        "\n重要: 前回の出力は JSON として解析できませんでした。"
        "説明文やマークダウン装飾は一切含めず、純粋な JSON 配列 `[...]` のみを出力してください。\n"
        if strict_retry_note
        else ""
    )

    return f"""あなたはSNS向けショートPR動画のプロの日本語コピーライター兼映像ディレクターです。
添付されたキーフレーム画像と操作ログをもとに、視聴者の興味を引くテンポの良い日本語字幕とズーム演出指示をJSON配列で生成してください。

## 対象プロダクト情報
- アプリ名: {config.app_title}
- ジャンル: {config.genre}
- 動画の長さ: {duration_sec:.2f} 秒

## 操作ログ (タイムスタンプ順)
{json.dumps(logs_payload, ensure_ascii=False, indent=2)}

## 出力ルール (厳守)
1. 出力は JSON 配列のみ。各要素は次のキーを持つオブジェクト:
   - "start_sec": number (0.0 以上 {duration_sec:.2f} 以下)
   - "end_sec": number (start_sec より大きく {duration_sec:.2f} 以下)
   - "text": string (自然でキャッチーな日本語PRコピー。可読性のため {RECOMMENDED_CAPTION_LEN} 文字以内を推奨、最大 {MAX_CAPTION_LEN} 文字)
   - "emphasis": boolean (最後のクライマックス・結果発表フレームは必ず true、それ以外は原則 false)
   - "zoom_target": null または {{"x": number, "y": number, "width": number, "height": number}} (0.0〜1.0 の正規化座標。操作ログの focus_box を活用)
2. 各セグメントの時間帯は重複させないこと (前の end_sec <= 次の start_sec)。
3. 動画全体（0.0秒〜{duration_sec:.2f}秒）をテンポよく3〜6セグメント程度でカバーすること。
4. 出力形式は JSON 配列のみとし、前置きや解説は絶対に書かないこと。{retry_hint}"""


def analyze_and_generate_subtitles(
    config: JobConfig,
    duration_sec: float,
    action_logs: list[ActionLogEntry],
    raw_mp4_path: Optional[str] = None,
    max_retries: int = 2,
    use_vlm: bool = True,
) -> list[SubtitleSegment]:
    """Generate Japanese promotional subtitles using local 4-bit Qwen2.5-VL-7B-Instruct.

    Always unloads the model and clears CUDA cache after inference so MusicGen has full VRAM.
    Falls back to deterministic action-log subtitles if VLM inference or JSON parsing fails.
    """
    if not use_vlm:
        logger.info("VLM disabled; using deterministic fallback subtitles.")
        return generate_fallback_subtitles(config, duration_sec, action_logs)

    try:
        import torch
        from transformers import (
            AutoProcessor,
            BitsAndBytesConfig,
            Qwen2_5_VLForConditionalGeneration,
        )
    except Exception as exc:
        logger.warning(
            "VLM dependencies unavailable (%s); falling back to deterministic subtitles.",
            exc,
        )
        return generate_fallback_subtitles(config, duration_sec, action_logs)

    if not torch.cuda.is_available():
        logger.warning(
            "CUDA GPU not available for 4-bit Qwen2.5-VL; falling back to deterministic subtitles."
        )
        return generate_fallback_subtitles(config, duration_sec, action_logs)

    keyframes = select_keyframes(
        action_logs=action_logs,
        raw_mp4_path=raw_mp4_path,
        duration_sec=duration_sec,
        max_keyframes=MAX_KEYFRAMES,
    )

    pil_images: list[Image.Image] = []
    for _, img_path in keyframes:
        try:
            with Image.open(img_path) as img:
                pil_images.append(img.convert("RGB"))
        except Exception as exc:
            logger.warning("Skipping unreadable keyframe %s: %s", img_path, exc)

    model: Any = None
    processor: Any = None
    try:
        compute_dtype = (
            torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        )
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )

        logger.info("Loading %s in 4-bit quantization on CUDA...", VLM_MODEL_ID)
        processor = AutoProcessor.from_pretrained(
            VLM_MODEL_ID,
            min_pixels=256 * 28 * 28,
            max_pixels=512 * 28 * 28,
        )
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            VLM_MODEL_ID,
            quantization_config=quant_config,
            device_map="auto",
        )
        model.eval()

        total_attempts = max_retries + 1
        last_error: Optional[Exception] = None

        for attempt in range(total_attempts):
            prompt_text = _build_vlm_prompt(
                config=config,
                duration_sec=duration_sec,
                action_logs=action_logs,
                strict_retry_note=(attempt > 0),
            )
            content: list[dict[str, Any]] = [
                {"type": "image", "image": img} for img in pil_images
            ]
            content.append({"type": "text", "text": prompt_text})

            messages = [{"role": "user", "content": content}]
            text_input = processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

            inputs = processor(
                text=[text_input],
                images=pil_images if pil_images else None,
                padding=True,
                return_tensors="pt",
            ).to(model.device)

            with torch.inference_mode():
                generated_ids = model.generate(
                    **inputs,
                    max_new_tokens=768,
                    do_sample=(attempt > 0),
                    temperature=0.3 if attempt > 0 else None,
                )

            trimmed_ids = [
                out_ids[len(in_ids) :]
                for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            decoded = processor.batch_decode(
                trimmed_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0]

            del inputs, generated_ids, trimmed_ids

            logger.info("VLM attempt %d/%d raw response: %s", attempt + 1, total_attempts, decoded)
            try:
                raw_items = _extract_json_array(decoded)
                segments = _sanitize_segments(raw_items, duration_sec, action_logs)
                logger.info("Generated %d VLM subtitle segments.", len(segments))
                return segments
            except Exception as parse_exc:
                last_error = parse_exc
                logger.warning(
                    "VLM JSON parsing failed on attempt %d/%d: %s",
                    attempt + 1,
                    total_attempts,
                    parse_exc,
                )

        logger.warning(
            "VLM failed after %d attempts (%s); falling back to deterministic subtitles.",
            total_attempts,
            last_error,
        )
        return generate_fallback_subtitles(config, duration_sec, action_logs)

    except Exception as exc:
        logger.warning(
            "VLM inference failed (%s); falling back to deterministic subtitles.",
            exc,
        )
        return generate_fallback_subtitles(config, duration_sec, action_logs)
    finally:
        for img in pil_images:
            try:
                img.close()
            except Exception:
                pass
        if model is not None:
            del model
        if processor is not None:
            del processor
        _clear_cuda_memory()
        logger.info("Unloaded VLM and cleared CUDA cache.")
