"""Module 2: Keyframe selector and local Qwen2.5-VL-7B-Instruct caption generator.

Timing design:
    VLMs are strong at writing punchy Japanese copy for each keyframe, but unreliable at
    estimating exact wall-clock timestamps across a recording. Therefore, this module
    deterministically constructs canonical `TimelineSlot` intervals anchored to measured
    `ActionLogEntry.timestamp_sec` values, pairs each slot 1-to-1 with its screenshot via
    explicit `slot_id`, and locks final `SubtitleSegment.start_sec` / `end_sec` to the
    measured timeline so captions never drift ahead of the video.
"""

from __future__ import annotations

import dataclasses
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
MIN_SLOT_DURATION_SEC = 0.5


@dataclasses.dataclass(frozen=True)
class TimelineSlot:
    """Measured, non-overlapping subtitle slot anchored to an ActionLogEntry timestamp."""

    slot_id: int
    start_sec: float
    end_sec: float
    action_type: str
    description: str
    screenshot_path: Optional[str] = None
    focus_box: Optional[dict[str, float]] = None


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
            ts = (
                round(frame_idx / fps, 3)
                if fps > 0
                else round((duration_sec * idx) / max(1, count - 1), 3)
            )
            out_path = out_dir / f"keyframe_{idx:02d}.png"
            cv2.imwrite(str(out_path), frame)
            extracted.append((ts, str(out_path)))
    finally:
        cap.release()

    return extracted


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
        for entry in sorted(action_logs, key=lambda e: e.timestamp_sec)
        if entry.screenshot_path and Path(entry.screenshot_path).is_file()
    ]

    if valid_logged:
        if len(valid_logged) <= max_keyframes:
            return valid_logged

        last_idx = len(valid_logged) - 1
        indices = sorted(
            {round(i * last_idx / (max_keyframes - 1)) for i in range(max_keyframes)}
        )
        return [valid_logged[i] for i in indices]

    if raw_mp4_path and Path(raw_mp4_path).is_file():
        return _extract_keyframes_from_video(raw_mp4_path, duration_sec, max_keyframes)

    return []


def build_timeline_slots(
    action_logs: list[ActionLogEntry],
    duration_sec: float,
    raw_mp4_path: Optional[str] = None,
    max_slots: int = MAX_KEYFRAMES,
) -> list[TimelineSlot]:
    """Construct canonical, measured timeline slots directly from `action_logs`.

    - Preserves exact `ActionLogEntry.timestamp_sec` for every slot's `start_sec`.
    - Deduplicates micro-gaps (< 0.5s) by keeping the more informative/later entry
      without shifting unrelated downstream timestamps.
    - Caps total slots to `max_slots` while always keeping the opening and final frames.
    """
    safe_duration = max(1.0, float(duration_sec))
    ordered = sorted(action_logs, key=lambda e: e.timestamp_sec)

    # Filter out micro-gaps so no subtitle flashes unreadably for < MIN_SLOT_DURATION_SEC
    deduped: list[ActionLogEntry] = []
    for entry in ordered:
        clamped_ts = max(0.0, min(safe_duration - 0.35, entry.timestamp_sec))
        normalized_entry = entry.model_copy(update={"timestamp_sec": round(clamped_ts, 3)})
        if not deduped:
            deduped.append(normalized_entry)
            continue

        prev = deduped[-1]
        if normalized_entry.timestamp_sec - prev.timestamp_sec < MIN_SLOT_DURATION_SEC:
            # Prefer highlight or entry with focus_box/screenshot when two logs fire together
            prev_score = int(prev.action_type == "highlight") * 2 + int(prev.focus_box is not None)
            curr_score = int(normalized_entry.action_type == "highlight") * 2 + int(
                normalized_entry.focus_box is not None
            )
            if curr_score >= prev_score:
                deduped[-1] = normalized_entry
            continue
        deduped.append(normalized_entry)

    # Downsample evenly if there are more logs than VLM keyframe budget, preserving first & last
    if len(deduped) > max_slots:
        last_idx = len(deduped) - 1
        indices = sorted(
            {round(i * last_idx / (max_slots - 1)) for i in range(max_slots)}
        )
        deduped = [deduped[i] for i in indices]

    if not deduped:
        # Sparse fallback: derive evenly spaced slots from extracted video frames (if available)
        extracted = (
            _extract_keyframes_from_video(raw_mp4_path, safe_duration, min(4, max_slots))
            if raw_mp4_path and Path(raw_mp4_path).is_file()
            else []
        )
        if extracted:
            slots: list[TimelineSlot] = []
            for idx, (ts, img_path) in enumerate(extracted):
                start = round(max(0.0, min(safe_duration - 0.35, ts)), 3)
                end = (
                    round(extracted[idx + 1][0], 3)
                    if idx + 1 < len(extracted)
                    else round(safe_duration, 3)
                )
                if end <= start:
                    continue
                slots.append(
                    TimelineSlot(
                        slot_id=len(slots),
                        start_sec=start,
                        end_sec=end,
                        action_type="highlight" if idx == len(extracted) - 1 else "navigate",
                        description=f"シーン {idx + 1}",
                        screenshot_path=img_path,
                        focus_box=None,
                    )
                )
            if slots:
                return slots

        return [
            TimelineSlot(
                slot_id=0,
                start_sec=0.0,
                end_sec=round(safe_duration, 3),
                action_type="highlight",
                description="メイン画面を表示",
                screenshot_path=None,
                focus_box=None,
            )
        ]

    slots = []
    for idx, entry in enumerate(deduped):
        start = round(max(0.0, min(safe_duration - 0.35, entry.timestamp_sec)), 3)
        if idx + 1 < len(deduped):
            next_start = round(max(start + 0.35, min(safe_duration, deduped[idx + 1].timestamp_sec)), 3)
            end = next_start
        else:
            end = round(safe_duration, 3)

        if slots and start < slots[-1].end_sec:
            start = slots[-1].end_sec
        if end - start < 0.35:
            continue

        valid_shot = (
            entry.screenshot_path
            if entry.screenshot_path and Path(entry.screenshot_path).is_file()
            else None
        )
        slots.append(
            TimelineSlot(
                slot_id=len(slots),
                start_sec=start,
                end_sec=round(min(safe_duration, end), 3),
                action_type=entry.action_type,
                description=entry.description,
                screenshot_path=valid_shot,
                focus_box=entry.focus_box,
            )
        )

    if not slots:
        last_entry = deduped[-1]
        return [
            TimelineSlot(
                slot_id=0,
                start_sec=0.0,
                end_sec=round(safe_duration, 3),
                action_type=last_entry.action_type,
                description=last_entry.description,
                screenshot_path=(
                    last_entry.screenshot_path
                    if last_entry.screenshot_path and Path(last_entry.screenshot_path).is_file()
                    else None
                ),
                focus_box=last_entry.focus_box,
            )
        ]

    return slots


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


def _assemble_slot_grounded_segments(
    raw_items: list[dict[str, Any]],
    slots: list[TimelineSlot],
) -> list[SubtitleSegment]:
    """Bind VLM-generated captions onto exact measured `TimelineSlot` timestamps.

    This guarantees VLM timestamp guesses NEVER override measured recording timestamps,
    and explicit `slot_id` matching prevents off-by-one drift when a VLM omits or reorders
    an entry.
    """
    if not slots:
        raise ValueError("Cannot assemble subtitles with empty timeline slots.")

    valid_items = [
        item
        for item in raw_items
        if isinstance(item, dict) and str(item.get("text", "")).strip()
    ]
    if not valid_items:
        raise ValueError("No valid subtitle items with text found in VLM output.")

    matched_by_slot: dict[int, dict[str, Any]] = {}
    unmatched_items: list[dict[str, Any]] = []

    # Pass 1: exact `slot_id` (or `id` / `index`) binding
    for item in valid_items:
        raw_sid = item.get("slot_id")
        if raw_sid is None:
            raw_sid = item.get("id")
        if raw_sid is not None:
            try:
                sid = int(raw_sid)
                if 0 <= sid < len(slots) and sid not in matched_by_slot:
                    matched_by_slot[sid] = item
                    continue
            except (TypeError, ValueError):
                pass
        unmatched_items.append(item)

    # Pass 2: if VLM omitted `slot_id`, match monotonically or by nearest timestamp to unused slots
    if unmatched_items:
        unused_slot_ids = [s.slot_id for s in slots if s.slot_id not in matched_by_slot]
        if len(unmatched_items) == len(unused_slot_ids):
            for sid, item in zip(unused_slot_ids, unmatched_items):
                matched_by_slot[sid] = item
        else:
            remaining_ids = list(unused_slot_ids)
            for item in unmatched_items:
                if not remaining_ids:
                    break
                guess_start = item.get("start_sec")
                if guess_start is not None:
                    try:
                        g_ts = float(guess_start)
                        best_sid = min(
                            remaining_ids,
                            key=lambda sid: abs(slots[sid].start_sec - g_ts),
                        )
                    except (TypeError, ValueError):
                        best_sid = remaining_ids[0]
                else:
                    best_sid = remaining_ids[0]
                matched_by_slot[best_sid] = item
                remaining_ids.remove(best_sid)

    segments: list[SubtitleSegment] = []
    for slot in slots:
        vlm_item = matched_by_slot.get(slot.slot_id)
        if vlm_item is not None:
            text = _truncate_caption(str(vlm_item["text"]), MAX_CAPTION_LEN)
            emphasis = bool(vlm_item.get("emphasis", slot.action_type == "highlight"))
            vlm_zoom = vlm_item.get("zoom_target")
            zoom_target = slot.focus_box or (vlm_zoom if isinstance(vlm_zoom, dict) else None)
        else:
            # Slot not covered by VLM: fall back directly to the measured action description
            text = _truncate_caption(slot.description, MAX_CAPTION_LEN)
            emphasis = slot.action_type == "highlight"
            zoom_target = slot.focus_box

        segments.append(
            SubtitleSegment(
                start_sec=slot.start_sec,
                end_sec=slot.end_sec,
                text=text,
                emphasis=emphasis,
                zoom_target=zoom_target,
            )
        )

    # Ensure the final climax/reveal segment has emphasis=True
    if segments and not any(seg.emphasis for seg in segments):
        segments[-1] = segments[-1].model_copy(update={"emphasis": True})

    return segments


def _sanitize_segments(
    raw_items: list[dict[str, Any]],
    duration_sec: float,
    action_logs: list[ActionLogEntry],
) -> list[SubtitleSegment]:
    """Validate and ground VLM-produced segments against measured `action_logs` timestamps."""
    if duration_sec <= 0.0:
        raise ValueError("duration_sec must be positive.")
    slots = build_timeline_slots(action_logs=action_logs, duration_sec=duration_sec)
    return _assemble_slot_grounded_segments(raw_items=raw_items, slots=slots)


def generate_fallback_subtitles(
    config: JobConfig,
    duration_sec: float,
    action_logs: list[ActionLogEntry],
) -> list[SubtitleSegment]:
    """Deterministic fallback subtitle generator derived directly from measured TimelineSlots."""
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

    slots = build_timeline_slots(action_logs=action_logs, duration_sec=safe_duration)
    segments = [
        SubtitleSegment(
            start_sec=slot.start_sec,
            end_sec=slot.end_sec,
            text=_truncate_caption(slot.description, MAX_CAPTION_LEN),
            emphasis=(idx == len(slots) - 1) or (slot.action_type == "highlight"),
            zoom_target=slot.focus_box,
        )
        for idx, slot in enumerate(slots)
    ]
    if segments:
        segments[-1] = segments[-1].model_copy(update={"emphasis": True})
    return segments


def _build_vlm_prompt(
    config: JobConfig,
    duration_sec: float,
    slots: list[TimelineSlot],
    slot_image_map: dict[int, int],
    strict_retry_note: bool = False,
) -> str:
    slots_payload = [
        {
            "slot_id": slot.slot_id,
            "image_index": slot_image_map.get(slot.slot_id),
            "start_sec": slot.start_sec,
            "end_sec": slot.end_sec,
            "action_type": slot.action_type,
            "description": slot.description,
        }
        for slot in slots
    ]

    retry_hint = (
        "\n重要: 前回の出力は JSON として解析できませんでした。"
        "説明文やマークダウン装飾は一切含めず、純粋な JSON 配列 `[...]` のみを出力してください。\n"
        if strict_retry_note
        else ""
    )

    return f"""あなたはSNS向けショートPR動画のプロの日本語コピーライター兼映像ディレクターです。
以下の各シーン（`slot_id: 0` 〜 `{len(slots) - 1}`）の操作内容と対応する添付画像（`image_index` 番目）を見て、各スロットごとにテンポの良い日本語PR字幕を生成してください。

## 対象プロダクト情報
- アプリ名: {config.app_title}
- ジャンル: {config.genre}
- 動画の長さ: {duration_sec:.2f} 秒

## シーンスロット一覧（時刻は実測値でシステム固定済み）
{json.dumps(slots_payload, ensure_ascii=False, indent=2)}

## 出力ルール (厳守)
1. 必ず全 {len(slots)} 個の `slot_id`（0〜{len(slots) - 1}）すべてに対して 1 つずつオブジェクトを出力すること（省略・統合禁止）。
2. 各要素は次のキーを持つ JSON オブジェクト:
   - "slot_id": integer (上のスロット一覧の `slot_id` と完全一致させること)
   - "text": string (その瞬間の画面と操作内容にぴったり合うキャッチーな日本語PRコピー。可読性のため {RECOMMENDED_CAPTION_LEN} 文字以内を推奨、最大 {MAX_CAPTION_LEN} 文字)
   - "emphasis": boolean (最後のクライマックス・結果発表スロットは必ず true、それ以外は原則 false)
3. `start_sec` と `end_sec` はシステム側で実測値に自動固定するため、推測して変更しないこと。
4. 出力形式は JSON 配列 `[...]` のみとし、前置き・解説・マークダウン記法は一切書かないこと。{retry_hint}"""


def analyze_and_generate_subtitles(
    config: JobConfig,
    duration_sec: float,
    action_logs: list[ActionLogEntry],
    raw_mp4_path: Optional[str] = None,
    max_retries: int = 2,
    use_vlm: bool = True,
) -> list[SubtitleSegment]:
    """Generate Japanese promotional subtitles using local 4-bit Qwen2.5-VL-7B-Instruct.

    Always locks segment timing to measured `ActionLogEntry` timestamps via `TimelineSlot`
    and unloads the VLM + clears CUDA cache after inference so MusicGen has full VRAM.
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

    slots = build_timeline_slots(
        action_logs=action_logs,
        duration_sec=duration_sec,
        raw_mp4_path=raw_mp4_path,
        max_slots=MAX_KEYFRAMES,
    )

    pil_images: list[Image.Image] = []
    slot_image_map: dict[int, int] = {}
    for slot in slots:
        if not slot.screenshot_path:
            continue
        try:
            with Image.open(slot.screenshot_path) as img:
                slot_image_map[slot.slot_id] = len(pil_images)
                pil_images.append(img.convert("RGB"))
        except Exception as exc:
            logger.warning("Skipping unreadable keyframe %s: %s", slot.screenshot_path, exc)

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
                slots=slots,
                slot_image_map=slot_image_map,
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
                segments = _assemble_slot_grounded_segments(raw_items=raw_items, slots=slots)
                logger.info("Generated %d slot-grounded VLM subtitle segments.", len(segments))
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
