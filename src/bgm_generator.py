"""Module 3: Local MusicGen BGM generator with crossfade looping, fade-out, and -18 LUFS normalization."""

from __future__ import annotations

import gc
import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np
from scipy.io import wavfile

from src.types import GenreType

logger = logging.getLogger(__name__)

MUSICGEN_MODEL_ID = "facebook/musicgen-small"
MAX_SINGLE_GEN_SEC = 30.0
FADE_OUT_SEC = 1.5
CROSSFADE_SEC = 1.5
TARGET_LUFS = -18.0
FALLBACK_SAMPLE_RATE = 32_000

GENRE_BGM_PROMPTS: dict[GenreType, str] = {
    "game": (
        "upbeat energetic chiptune synthwave game soundtrack, "
        "catchy melody, high tempo, instrumental"
    ),
    "tool": (
        "clean modern minimalist lo-fi electronic ambient background music, "
        "tech product showcase, instrumental"
    ),
    "diagnostic": (
        "playful quirky pop marimba and pizzicato strings, "
        "lighthearted quiz show background music, instrumental"
    ),
}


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


def _to_mono_float32(audio: np.ndarray) -> np.ndarray:
    """Convert arbitrary channel layout array to 1-D float32 waveform in [-1, 1]."""
    arr = np.asarray(audio, dtype=np.float32)
    arr = np.squeeze(arr)
    if arr.ndim == 2:
        # Handle either (channels, samples) or (samples, channels)
        if arr.shape[0] <= 4 and arr.shape[1] > arr.shape[0]:
            arr = arr.mean(axis=0)
        else:
            arr = arr.mean(axis=1)
    elif arr.ndim > 2:
        arr = arr.reshape(-1)
    return arr.astype(np.float32, copy=False)


def _crossfade_loop_to_duration(
    samples: np.ndarray,
    sample_rate: int,
    target_duration_sec: float,
    crossfade_sec: float = CROSSFADE_SEC,
) -> np.ndarray:
    """Loop or trim waveform smoothly with equal-power crossfade to match `target_duration_sec`."""
    target_len = max(1, int(round(target_duration_sec * sample_rate)))
    if len(samples) >= target_len:
        return samples[:target_len].copy()

    if len(samples) < 2:
        return np.zeros(target_len, dtype=np.float32)

    xfade = min(int(round(crossfade_sec * sample_rate)), len(samples) // 3)
    if xfade <= 1:
        repeats = int(np.ceil(target_len / len(samples)))
        return np.tile(samples, repeats)[:target_len].astype(np.float32)

    fade_out_curve = np.cos(np.linspace(0.0, np.pi / 2.0, xfade, dtype=np.float32))
    fade_in_curve = np.sin(np.linspace(0.0, np.pi / 2.0, xfade, dtype=np.float32))

    result = samples.copy()
    while len(result) < target_len:
        overlap = result[-xfade:] * fade_out_curve + samples[:xfade] * fade_in_curve
        result = np.concatenate([result[:-xfade], overlap, samples[xfade:]])

    return result[:target_len].astype(np.float32)


def _apply_fade_out(
    samples: np.ndarray,
    sample_rate: int,
    fade_out_sec: float = FADE_OUT_SEC,
) -> np.ndarray:
    """Apply a smooth cosine fade-out at the end of the audio track."""
    out = samples.copy()
    fade_samples = min(len(out), int(round(fade_out_sec * sample_rate)))
    if fade_samples > 1:
        curve = np.cos(np.linspace(0.0, np.pi / 2.0, fade_samples, dtype=np.float32))
        out[-fade_samples:] *= curve
    return out


def _normalize_loudness(
    samples: np.ndarray,
    sample_rate: int,
    target_lufs: float = TARGET_LUFS,
) -> np.ndarray:
    """Normalize audio integrated loudness to `target_lufs` (-18 LUFS) with peak protection."""
    arr = samples.astype(np.float64, copy=False)
    peak = float(np.max(np.abs(arr))) if len(arr) > 0 else 0.0
    if peak < 1e-7:
        return samples.astype(np.float32)

    normalized: Optional[np.ndarray] = None
    try:
        import pyloudnorm as pyln  # type: ignore

        meter = pyln.Meter(sample_rate)
        loudness = meter.integrated_loudness(arr)
        if np.isfinite(loudness):
            normalized = pyln.normalize.loudness(arr, loudness, target_lufs)
    except Exception as exc:
        logger.debug("pyloudnorm unavailable or short clip (%s); using RMS normalization.", exc)

    if normalized is None:
        rms = float(np.sqrt(np.mean(arr**2)))
        target_rms = 10.0 ** (target_lufs / 20.0)
        gain = target_rms / max(rms, 1e-7)
        normalized = arr * gain

    # Prevent digital clipping while preserving dynamics
    max_val = float(np.max(np.abs(normalized)))
    if max_val > 0.98:
        normalized = normalized * (0.98 / max_val)

    return np.clip(normalized, -1.0, 1.0).astype(np.float32)


def _synthesize_ambient_fallback(
    genre: GenreType,
    duration_sec: float,
    sample_rate: int = FALLBACK_SAMPLE_RATE,
) -> tuple[np.ndarray, int]:
    """Generate a soft ambient sine-chord track via NumPy/SciPy as a guaranteed fallback."""
    chord_map: dict[GenreType, list[tuple[float, ...]]] = {
        "game": [
            (261.63, 329.63, 392.00, 523.25),
            (293.66, 369.99, 440.00, 587.33),
            (329.63, 392.00, 493.88, 659.25),
            (220.00, 261.63, 329.63, 440.00),
        ],
        "tool": [
            (220.00, 261.63, 329.63, 392.00),
            (174.61, 220.00, 261.63, 349.23),
            (196.00, 246.94, 293.66, 392.00),
            (261.63, 329.63, 392.00, 493.88),
        ],
        "diagnostic": [
            (261.63, 329.63, 392.00, 493.88),
            (220.00, 277.18, 329.63, 440.00),
            (293.66, 349.23, 440.00, 523.25),
            (196.00, 246.94, 293.66, 392.00),
        ],
    }

    chords = chord_map[genre]
    total_samples = max(1, int(round(duration_sec * sample_rate)))
    t = np.linspace(0.0, duration_sec, total_samples, endpoint=False, dtype=np.float64)
    chord_dur = 2.0
    waveform = np.zeros(total_samples, dtype=np.float64)

    for idx, freqs in enumerate(chords):
        # Repeat progression across the duration
        bar_start = idx * chord_dur
        while bar_start < duration_sec:
            bar_end = min(duration_sec, bar_start + chord_dur)
            mask = (t >= bar_start) & (t < bar_end)
            if np.any(mask):
                local_t = t[mask] - bar_start
                env = np.sin(np.pi * np.clip(local_t / max(bar_end - bar_start, 1e-4), 0.0, 1.0)) ** 0.5
                chord_wave = sum(
                    np.sin(2.0 * np.pi * f * t[mask]) + 0.25 * np.sin(4.0 * np.pi * f * t[mask])
                    for f in freqs
                ) / (len(freqs) * 1.25)
                waveform[mask] += chord_wave * env
            bar_start += len(chords) * chord_dur

    # Subtle gentle pulse modulation
    lfo = 0.85 + 0.15 * np.sin(2.0 * np.pi * 0.5 * t)
    return (waveform * lfo * 0.35).astype(np.float32), sample_rate


def _run_musicgen_inference(
    prompt: str,
    gen_duration_sec: float,
    device: str,
) -> tuple[np.ndarray, int]:
    """Load `facebook/musicgen-small`, synthesize audio, and unconditionally unload afterwards."""
    import torch
    from transformers import AutoProcessor, MusicgenForConditionalGeneration

    model: Any = None
    processor: Any = None
    try:
        dtype = torch.float16 if device == "cuda" else torch.float32
        logger.info("Loading %s on %s (%s)...", MUSICGEN_MODEL_ID, device, dtype)
        processor = AutoProcessor.from_pretrained(MUSICGEN_MODEL_ID)
        model = MusicgenForConditionalGeneration.from_pretrained(
            MUSICGEN_MODEL_ID,
            torch_dtype=dtype,
        ).to(device)
        model.eval()

        frame_rate = float(getattr(model.config.audio_encoder, "frame_rate", 50.0))
        sampling_rate = int(getattr(model.config.audio_encoder, "sampling_rate", 32_000))
        max_new_tokens = max(50, int(round(gen_duration_sec * frame_rate)))

        inputs = processor(
            text=[prompt],
            padding=True,
            return_tensors="pt",
        ).to(device)

        with torch.inference_mode():
            audio_values = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                guidance_scale=3.0,
            )

        raw_audio = audio_values[0].detach().cpu().float().numpy()
        del inputs, audio_values
        return _to_mono_float32(raw_audio), sampling_rate
    finally:
        if model is not None:
            del model
        if processor is not None:
            del processor
        _clear_cuda_memory()
        logger.info("Unloaded MusicGen (%s) and cleared cache.", device)


def generate_bgm(
    genre: GenreType,
    duration_sec: float,
    prompt_override: Optional[str],
    output_wav_path: str,
    use_musicgen: bool = True,
) -> str:
    """Generate genre-matched BGM .wav normalized to -18 LUFS with 1.5s fade-out.

    Retries on CPU upon CUDA OOM, and falls back to an ambient SciPy chord track if needed.
    """
    safe_duration = max(1.0, float(duration_sec))
    prompt = (prompt_override or "").strip() or GENRE_BGM_PROMPTS[genre]
    gen_duration_sec = min(safe_duration + 2.0, MAX_SINGLE_GEN_SEC)

    samples: Optional[np.ndarray] = None
    sample_rate = FALLBACK_SAMPLE_RATE

    if use_musicgen:
        try:
            import torch

            if torch.cuda.is_available():
                try:
                    samples, sample_rate = _run_musicgen_inference(
                        prompt=prompt,
                        gen_duration_sec=gen_duration_sec,
                        device="cuda",
                    )
                except RuntimeError as cuda_exc:
                    if "out of memory" in str(cuda_exc).lower():
                        logger.warning(
                            "CUDA OOM during MusicGen inference; retrying on CPU..."
                        )
                        _clear_cuda_memory()
                        samples, sample_rate = _run_musicgen_inference(
                            prompt=prompt,
                            gen_duration_sec=gen_duration_sec,
                            device="cpu",
                        )
                    else:
                        raise
            else:
                logger.info("CUDA not available; running MusicGen on CPU.")
                samples, sample_rate = _run_musicgen_inference(
                    prompt=prompt,
                    gen_duration_sec=gen_duration_sec,
                    device="cpu",
                )
        except Exception as exc:
            logger.warning(
                "MusicGen generation failed (%s); falling back to ambient sine-chord track.",
                exc,
            )
            samples = None

    if samples is None:
        samples, sample_rate = _synthesize_ambient_fallback(
            genre=genre,
            duration_sec=safe_duration,
            sample_rate=FALLBACK_SAMPLE_RATE,
        )

    processed = _crossfade_loop_to_duration(
        samples=samples,
        sample_rate=sample_rate,
        target_duration_sec=safe_duration,
        crossfade_sec=CROSSFADE_SEC,
    )
    processed = _apply_fade_out(
        samples=processed,
        sample_rate=sample_rate,
        fade_out_sec=FADE_OUT_SEC,
    )
    processed = _normalize_loudness(
        samples=processed,
        sample_rate=sample_rate,
        target_lufs=TARGET_LUFS,
    )

    out_path = Path(output_wav_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = (np.clip(processed, -1.0, 1.0) * 32767.0).astype(np.int16)
    wavfile.write(str(out_path), sample_rate, pcm16)

    logger.info(
        "Saved BGM WAV to %s (%.2fs, %d Hz, %.1f LUFS target)",
        out_path,
        safe_duration,
        sample_rate,
        TARGET_LUFS,
    )
    return str(out_path)
