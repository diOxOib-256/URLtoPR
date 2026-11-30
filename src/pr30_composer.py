"""PR30 (30-second design-edited PR video) composer using PIL assets + FFmpeg filtergraphs.

Produces a 1920x1080, 30.0-second H.264+AAC promotional video with 5 segments joined by
0.4s xfade transitions (offsets 5.6 / 11.2 / 17.6 / 24.0):
  1. Hook (6.0s): Main combat card + navy/gold plate + gold free badge
  2. Controls (6.0s): Main combat card + bottom-left plate with subtext
  3. 4-Split (6.8s): 4 staggered combat mini-cards (strictly inside battle intervals) + plate
  4. Mobile (6.8s): 390x844 mobile gameplay inside 448x914 double-ring bezel + right plate
  5. End Card (6.0s): Site og:image card + tagline + URL chip + 2 feature chips
"""

from __future__ import annotations

import dataclasses
import json
import logging
import re
import subprocess
import tempfile
import urllib.parse
from pathlib import Path
from typing import Optional

from src.pr30_assets import (
    CANVAS_HEIGHT,
    CANVAS_WIDTH,
    CHIP_BORDER_RGBA,
    CHIP_TEXT_RGBA,
    DARK_TEXT_RGBA,
    GOLD_BORDER_RGBA,
    GOLD_PILL_RGBA,
    PLATE_BG_RGBA,
    URL_BORDER_RGBA,
    URL_TEXT_RGBA,
    WHITE_TEXT_RGBA,
    create_background_image,
    create_card_border,
    create_card_shadow,
    create_mobile_bezel_image,
    create_ogp_card_image,
    create_pill_image,
    create_plate_image,
    create_rounded_mask,
    create_text_banner_image,
)
from src.recorder import probe_video_duration
from src.types import ActionLogEntry, JobConfig, PR30CopyConfig

logger = logging.getLogger(__name__)

PR30_FPS = 30
PR30_SEG_DURATIONS: tuple[float, float, float, float, float] = (6.0, 6.0, 6.8, 6.8, 6.0)
PR30_XFADE_DURATION = 0.4
PR30_XFADE_OFFSETS: tuple[float, float, float, float] = (5.6, 11.2, 17.6, 24.0)
PR30_TOTAL_DURATION = 30.0

# Exact card & bezel geometry from specification
MAIN_CARD_W, MAIN_CARD_H, MAIN_CARD_R = 1600, 900, 24
MAIN_CARD_X, MAIN_CARD_Y = 160, 90

MINI_CARD_W, MINI_CARD_H, MINI_CARD_R = 768, 432, 18
MINI_CARD_POSITIONS: tuple[tuple[int, int], ...] = (
    (182, 150),
    (970, 150),
    (182, 602),
    (970, 602),
)
MINI_STAGGER_START = 0.20
MINI_STAGGER_STEP = 0.28

MOBILE_VIDEO_W, MOBILE_VIDEO_H, MOBILE_VIDEO_R = 400, 866, 26
MOBILE_BEZEL_W, MOBILE_BEZEL_H, MOBILE_BEZEL_R = 448, 914, 40
MOBILE_INNER_OX, MOBILE_INNER_OY = 24, 24
MOBILE_UNIT_X, MOBILE_UNIT_Y = 406, 83

OGP_CARD_W, OGP_CARD_H, OGP_CARD_R = 1120, 588, 22
OGP_CARD_X, OGP_CARD_Y = 400, 96

# Battle vs non-battle / reward classification patterns for strict combat-only windows
_BATTLE_SCENE_RE = re.compile(
    r"(戦闘シーン\s*\d*|戦闘開始|バトル開始|戦闘|バトル|敵出現|エンカウント|ボス|攻撃|スキル|コマンド|battle|combat|fight|enemy)",
    flags=re.IGNORECASE,
)
_NON_BATTLE_RE = re.compile(
    r"(報酬|リザルト|勝利|クリア|獲得|ドロップ|レベルアップ|次の階層|階層移動|タイトル|メニュー|ホーム|ショップ|編成|終了|reward|result|victory|clear|title|lobby|menu)",
    flags=re.IGNORECASE,
)


@dataclasses.dataclass(frozen=True)
class BattleInterval:
    start_sec: float
    end_sec: float
    label: str


@dataclasses.dataclass(frozen=True)
class PR30ClipWindows:
    s1_start: float
    s2_start: float
    s3_starts: tuple[float, float, float, float]
    s4_mobile_start: float
    battle_intervals: list[BattleInterval]


def detect_battle_intervals(
    action_logs: list[ActionLogEntry],
    duration_sec: float,
) -> list[BattleInterval]:
    """Identify strict battle intervals `(battle_start, battle_end)` from action logs.

    Excludes reward / victory / floor-transition / title-screen markers so 4-split
    and hook/controls windows stay strictly inside active combat.
    """
    ordered = sorted(action_logs, key=lambda e: e.timestamp_sec)
    safe_dur = max(1.0, float(duration_sec))
    intervals: list[BattleInterval] = []

    current_start: Optional[float] = None
    current_label = ""

    for entry in ordered:
        ts = max(0.0, min(safe_dur, entry.timestamp_sec))
        desc = (entry.description or "").strip()

        is_non_battle = bool(_NON_BATTLE_RE.search(desc))
        is_explicit_battle_scene = bool(re.search(r"戦闘シーン\s*\d*|戦闘開始|バトル開始", desc))
        is_battle = (not is_non_battle) and bool(_BATTLE_SCENE_RE.search(desc))

        if is_non_battle:
            if current_start is not None:
                # Trim 0.3s tail before the reward/transition marker
                end_ts = max(current_start + 0.5, min(safe_dur, ts - 0.3))
                if end_ts > current_start:
                    intervals.append(BattleInterval(round(current_start, 3), round(end_ts, 3), current_label))
                current_start = None
                current_label = ""
            continue

        if is_explicit_battle_scene:
            # Close previous battle interval if a new numbered battle scene starts directly
            if current_start is not None and ts - current_start >= 1.0:
                intervals.append(
                    BattleInterval(round(current_start, 3), round(max(current_start + 0.5, ts - 0.2), 3), current_label)
                )
            current_start = ts
            current_label = desc
        elif is_battle and current_start is None:
            current_start = ts
            current_label = desc

    if current_start is not None:
        end_ts = safe_dur
        if end_ts > current_start + 0.5:
            intervals.append(BattleInterval(round(current_start, 3), round(end_ts, 3), current_label))

    return intervals


def _pick_window_inside_interval(
    interval: BattleInterval,
    clip_dur: float,
    fraction: float = 0.0,
) -> float:
    """Pick a window start strictly `>= interval.start_sec` and avoiding post-battle spillover."""
    usable_span = max(0.0, (interval.end_sec - interval.start_sec) - clip_dur)
    if usable_span <= 0.0:
        # Battle is shorter than clip_dur: anchor right at battle_start (never before!)
        return round(interval.start_sec, 3)
    return round(interval.start_sec + usable_span * max(0.0, min(1.0, fraction)), 3)


def select_pr30_windows(
    action_logs: list[ActionLogEntry],
    desktop_duration_sec: float,
    mobile_duration_sec: float,
    mobile_action_logs: Optional[list[ActionLogEntry]] = None,
) -> PR30ClipWindows:
    """Select optimal, combat-grounded start timestamps for S1, S2, S3 (x4), and S4."""
    safe_dur = max(1.0, float(desktop_duration_sec))
    battle_intervals = detect_battle_intervals(action_logs, safe_dur)
    s1_dur, s2_dur, s3_dur, s4_dur, _ = PR30_SEG_DURATIONS

    if battle_intervals:
        # S1 (Hook): start right at the first confirmed battle interval
        s1_start = _pick_window_inside_interval(battle_intervals[0], s1_dur, fraction=0.0)

        # S2 (Controls): prefer a click/input action strictly inside a battle interval
        control_candidates: list[float] = []
        for entry in sorted(action_logs, key=lambda e: e.timestamp_sec):
            if entry.action_type in ("click", "input") and not _NON_BATTLE_RE.search(entry.description):
                for iv in battle_intervals:
                    if iv.start_sec <= entry.timestamp_sec <= max(iv.start_sec, iv.end_sec - 2.0):
                        control_candidates.append(entry.timestamp_sec)
                        break

        if control_candidates:
            # Prefer a control moment distinct from S1
            distinct = [t for t in control_candidates if abs(t - s1_start) >= 2.0]
            chosen = distinct[0] if distinct else control_candidates[0]
            # Clamp inside its enclosing battle interval so it doesn't spill into reward
            enclosing = next(
                (iv for iv in battle_intervals if iv.start_sec <= chosen <= iv.end_sec),
                battle_intervals[0],
            )
            max_start = max(enclosing.start_sec, enclosing.end_sec - s2_dur)
            s2_start = round(max(enclosing.start_sec, min(chosen, max_start)), 3)
        elif len(battle_intervals) >= 2:
            s2_start = _pick_window_inside_interval(battle_intervals[1], s2_dur, fraction=0.0)
        else:
            s2_start = _pick_window_inside_interval(battle_intervals[0], s2_dur, fraction=0.45)

        # S3 (4-Split): strictly inside confirmed battle intervals (never reward screens!)
        s3_list: list[float] = []
        if len(battle_intervals) >= 4:
            # Pick 4 distinct battle intervals evenly (keeping first and last battle)
            last_idx = len(battle_intervals) - 1
            chosen_ivs = [
                battle_intervals[round(i * last_idx / 3)] for i in range(4)
            ]
            for iv in chosen_ivs:
                s3_list.append(_pick_window_inside_interval(iv, s3_dur, fraction=0.0))
        else:
            # Distribute 4 windows proportionally across available battle intervals
            num_ivs = len(battle_intervals)
            counts = [4 // num_ivs + (1 if i < (4 % num_ivs) else 0) for i in range(num_ivs)]
            for iv, count in zip(battle_intervals, counts):
                for k in range(count):
                    frac = 0.0 if count == 1 else k / max(1, count - 1)
                    s3_list.append(_pick_window_inside_interval(iv, s3_dur, fraction=frac))
        s3_starts = (s3_list[0], s3_list[1], s3_list[2], s3_list[3])
    else:
        # Generic non-game fallback: distribute across logged actions / video duration
        max_s1 = max(0.0, safe_dur - s1_dur)
        max_s2 = max(0.0, safe_dur - s2_dur)
        max_s3 = max(0.0, safe_dur - s3_dur)
        s1_start = round(min(max_s1, safe_dur * 0.05), 3)
        s2_start = round(min(max_s2, safe_dur * 0.35), 3)
        s3_starts = tuple(round(max_s3 * (i / 3.0), 3) for i in range(4))  # type: ignore[assignment]

    # S4 (Mobile): select battle start inside mobile recording if logs exist
    safe_mob_dur = max(1.0, float(mobile_duration_sec))
    max_mob_start = max(0.0, safe_mob_dur - s4_dur)
    if mobile_action_logs:
        mob_battles = detect_battle_intervals(mobile_action_logs, safe_mob_dur)
        if mob_battles:
            s4_mobile_start = _pick_window_inside_interval(mob_battles[0], s4_dur, fraction=0.0)
        else:
            s4_mobile_start = round(min(max_mob_start, safe_mob_dur * 0.2), 3)
    else:
        s4_mobile_start = round(min(max_mob_start, safe_mob_dur * 0.2), 3)

    logger.info(
        "PR30 windows: battle_intervals=%d | S1=%.2fs S2=%.2fs S3=%s S4_mobile=%.2fs",
        len(battle_intervals),
        s1_start,
        s2_start,
        [round(x, 2) for x in s3_starts],
        s4_mobile_start,
    )
    return PR30ClipWindows(
        s1_start=s1_start,
        s2_start=s2_start,
        s3_starts=s3_starts,
        s4_mobile_start=s4_mobile_start,
        battle_intervals=battle_intervals,
    )


def _ease_out_expr(target: float, delta: float, start_t: float, dur: float) -> str:
    """FFmpeg overlay coordinate expression with cubic ease-out slide (commas escaped as `\\,`)."""
    if abs(delta) < 1e-6 or dur <= 0:
        return f"{target:.2f}"
    sign = "+" if delta >= 0 else "-"
    mag = abs(delta)
    return (
        f"{target:.2f}{sign}{mag:.2f}*pow(1-min(1\\,max(0\\,(t-{start_t:.3f})/{dur:.3f}))\\,3)"
    )


def _static_img_input_args(png_path: Path, seg_dur: float) -> list[str]:
    """Always loop static PNGs so `fade=t=in:st>0` works properly (prevents t=0 alpha lock)."""
    return ["-loop", "1", "-t", f"{seg_dur:.3f}", "-r", str(PR30_FPS), "-i", str(png_path)]


def _video_clip_input_args(
    video_path: Path,
    start_sec: float,
    clip_dur: float,
    total_dur: float,
) -> list[str]:
    """Build FFmpeg input flags extracting `clip_dur` seconds starting at `start_sec` safely."""
    safe_total = max(0.5, float(total_dur))
    if safe_total >= start_sec + clip_dur + 0.05:
        return ["-ss", f"{start_sec:.3f}", "-t", f"{clip_dur:.3f}", "-i", str(video_path)]
    if safe_total >= clip_dur + 0.05:
        clamped_start = max(0.0, safe_total - clip_dur - 0.05)
        return ["-ss", f"{clamped_start:.3f}", "-t", f"{clip_dur:.3f}", "-i", str(video_path)]
    # Video is shorter than clip_dur: loop seamlessly
    safe_start = min(start_sec, max(0.0, safe_total - 0.5))
    return [
        "-stream_loop",
        "-1",
        "-ss",
        f"{safe_start:.3f}",
        "-t",
        f"{clip_dur:.3f}",
        "-i",
        str(video_path),
    ]


def _run_ffmpeg(cmd: list[str], label: str) -> None:
    logger.info("Rendering %s...", label)
    logger.debug("FFmpeg command (%s): %s", label, " ".join(cmd))
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg failed during {label}:\n{res.stderr}")


def _render_main_card_segment(
    *,
    output_mp4: Path,
    seg_dur: float,
    bg_png: Path,
    desktop_mp4: Path,
    desktop_total_dur: float,
    clip_start: float,
    mask_png: Path,
    shadow_png: Path,
    shadow_pad: int,
    border_png: Path,
    plate_png: Path,
    plate_x: int,
    plate_y: int,
    plate_start_t: float,
    plate_fade_dur: float,
    plate_slide_y: float,
    badge_png: Optional[Path] = None,
    badge_x: int = 0,
    badge_y: int = 0,
    badge_start_t: float = 0.72,
    badge_fade_dur: float = 0.32,
    badge_slide_y: float = 20.0,
    label: str = "segment",
) -> Path:
    """Render Segment 1 (Hook) or Segment 2 (Controls) with main card, plate, and optional badge."""
    card_t0 = 0.05
    card_dur = 0.45
    card_slide = 34.0

    inputs: list[str] = [
        *_static_img_input_args(bg_png, seg_dur),                                  # 0: bg
        *_video_clip_input_args(desktop_mp4, clip_start, seg_dur, desktop_total_dur),  # 1: video
        *_static_img_input_args(mask_png, seg_dur),                                # 2: mask
        *_static_img_input_args(shadow_png, seg_dur),                              # 3: shadow
        *_static_img_input_args(border_png, seg_dur),                              # 4: border
        *_static_img_input_args(plate_png, seg_dur),                               # 5: plate
    ]
    if badge_png is not None:
        inputs.extend(_static_img_input_args(badge_png, seg_dur))                  # 6: badge

    sh_y = _ease_out_expr(MAIN_CARD_Y - shadow_pad, card_slide, card_t0, card_dur)
    card_y = _ease_out_expr(MAIN_CARD_Y, card_slide, card_t0, card_dur)
    pl_y = _ease_out_expr(plate_y, plate_slide_y, plate_start_t, plate_fade_dur)

    filters = [
        f"[0:v]fps={PR30_FPS},setpts=PTS-STARTPTS,format=rgba[bg]",
        (
            f"[1:v]fps={PR30_FPS},scale={MAIN_CARD_W}:{MAIN_CARD_H}:force_original_aspect_ratio=increase,"
            f"crop={MAIN_CARD_W}:{MAIN_CARD_H},setpts=PTS-STARTPTS,format=rgba[v_raw]"
        ),
        f"[2:v]fps={PR30_FPS},setpts=PTS-STARTPTS,format=gray[m_gray]",
        f"[v_raw][m_gray]alphamerge,fade=t=in:st={card_t0:.3f}:d={card_dur:.3f}:alpha=1[vcard]",
        f"[3:v]fps={PR30_FPS},setpts=PTS-STARTPTS,format=rgba,fade=t=in:st={card_t0:.3f}:d={card_dur:.3f}:alpha=1[sh]",
        f"[4:v]fps={PR30_FPS},setpts=PTS-STARTPTS,format=rgba,fade=t=in:st={card_t0:.3f}:d={card_dur:.3f}:alpha=1[bdr]",
        f"[5:v]fps={PR30_FPS},setpts=PTS-STARTPTS,format=rgba,fade=t=in:st={plate_start_t:.3f}:d={plate_fade_dur:.3f}:alpha=1[pl]",
        f"[bg][sh]overlay=x={MAIN_CARD_X - shadow_pad}:y='{sh_y}':shortest=1[c1]",
        f"[c1][vcard]overlay=x={MAIN_CARD_X}:y='{card_y}':shortest=1[c2]",
        f"[c2][bdr]overlay=x={MAIN_CARD_X}:y='{card_y}':shortest=1[c3]",
        f"[c3][pl]overlay=x={plate_x}:y='{pl_y}':shortest=1[c4]",
    ]

    last_label = "c4"
    if badge_png is not None:
        bd_y = _ease_out_expr(badge_y, badge_slide_y, badge_start_t, badge_fade_dur)
        filters.append(
            f"[6:v]fps={PR30_FPS},setpts=PTS-STARTPTS,format=rgba,"
            f"fade=t=in:st={badge_start_t:.3f}:d={badge_fade_dur:.3f}:alpha=1[bdg]"
        )
        filters.append(f"[c4][bdg]overlay=x={badge_x}:y='{bd_y}':shortest=1[c5]")
        last_label = "c5"

    filters.append(f"[{last_label}]format=yuv420p[vout]")

    cmd = [
        "ffmpeg", "-y",
        *inputs,
        "-filter_complex", ";".join(filters),
        "-map", "[vout]",
        "-t", f"{seg_dur:.3f}",
        "-r", str(PR30_FPS),
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "16",
        "-pix_fmt", "yuv420p",
        "-an",
        str(output_mp4),
    ]
    _run_ffmpeg(cmd, label)
    return output_mp4


def _render_four_split_segment(
    *,
    output_mp4: Path,
    seg_dur: float,
    bg_png: Path,
    desktop_mp4: Path,
    desktop_total_dur: float,
    clip_starts: tuple[float, float, float, float],
    mini_mask_png: Path,
    mini_shadow_png: Path,
    mini_shadow_pad: int,
    mini_border_png: Path,
    plate_png: Path,
    plate_x: int,
    plate_y: int,
) -> Path:
    """Render Segment 3 (6.8s): 4 staggered combat mini-cards + top heading plate."""
    inputs: list[str] = [
        *_static_img_input_args(bg_png, seg_dur),                                         # 0: bg
        *_video_clip_input_args(desktop_mp4, clip_starts[0], seg_dur, desktop_total_dur), # 1: v0
        *_video_clip_input_args(desktop_mp4, clip_starts[1], seg_dur, desktop_total_dur), # 2: v1
        *_video_clip_input_args(desktop_mp4, clip_starts[2], seg_dur, desktop_total_dur), # 3: v2
        *_video_clip_input_args(desktop_mp4, clip_starts[3], seg_dur, desktop_total_dur), # 4: v3
        *_static_img_input_args(mini_mask_png, seg_dur),                                  # 5: mask (split=4)
        *_static_img_input_args(mini_shadow_png, seg_dur),                                # 6: shadow (split=4)
        *_static_img_input_args(mini_border_png, seg_dur),                                # 7: border (split=4)
        *_static_img_input_args(plate_png, seg_dur),                                      # 8: plate
    ]

    filters = [
        f"[0:v]fps={PR30_FPS},setpts=PTS-STARTPTS,format=rgba[bg]",
        f"[5:v]fps={PR30_FPS},setpts=PTS-STARTPTS,format=gray,split=4[m0][m1][m2][m3]",
        f"[6:v]fps={PR30_FPS},setpts=PTS-STARTPTS,format=rgba,split=4[sh0][sh1][sh2][sh3]",
        f"[7:v]fps={PR30_FPS},setpts=PTS-STARTPTS,format=rgba,split=4[bd0][bd1][bd2][bd3]",
        f"[8:v]fps={PR30_FPS},setpts=PTS-STARTPTS,format=rgba,fade=t=in:st=0.100:d=0.320:alpha=1[pl]",
    ]

    prev = "bg"
    for idx, (cx, cy) in enumerate(MINI_CARD_POSITIONS):
        t0 = MINI_STAGGER_START + idx * MINI_STAGGER_STEP
        fade_dur = 0.35
        slide = 24.0
        sh_y = _ease_out_expr(cy - mini_shadow_pad, slide, t0, fade_dur)
        card_y = _ease_out_expr(cy, slide, t0, fade_dur)

        filters.extend(
            [
                (
                    f"[{idx + 1}:v]fps={PR30_FPS},scale={MINI_CARD_W}:{MINI_CARD_H}:force_original_aspect_ratio=increase,"
                    f"crop={MINI_CARD_W}:{MINI_CARD_H},setpts=PTS-STARTPTS,format=rgba[vr{idx}]"
                ),
                f"[vr{idx}][m{idx}]alphamerge,fade=t=in:st={t0:.3f}:d={fade_dur:.3f}:alpha=1[vc{idx}]",
                f"[sh{idx}]fade=t=in:st={t0:.3f}:d={fade_dur:.3f}:alpha=1[shf{idx}]",
                f"[bd{idx}]fade=t=in:st={t0:.3f}:d={fade_dur:.3f}:alpha=1[bdf{idx}]",
                f"[{prev}][shf{idx}]overlay=x={cx - mini_shadow_pad}:y='{sh_y}':shortest=1[s{idx}a]",
                f"[s{idx}a][vc{idx}]overlay=x={cx}:y='{card_y}':shortest=1[s{idx}b]",
                f"[s{idx}b][bdf{idx}]overlay=x={cx}:y='{card_y}':shortest=1[s{idx}c]",
            ]
        )
        prev = f"s{idx}c"

    pl_y = _ease_out_expr(plate_y, 18.0, 0.10, 0.32)
    filters.append(f"[{prev}][pl]overlay=x={plate_x}:y='{pl_y}':shortest=1,format=yuv420p[vout]")

    cmd = [
        "ffmpeg", "-y",
        *inputs,
        "-filter_complex", ";".join(filters),
        "-map", "[vout]",
        "-t", f"{seg_dur:.3f}",
        "-r", str(PR30_FPS),
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "16",
        "-pix_fmt", "yuv420p",
        "-an",
        str(output_mp4),
    ]
    _run_ffmpeg(cmd, "Segment 3 (4-Split)")
    return output_mp4


def _render_mobile_segment(
    *,
    output_mp4: Path,
    seg_dur: float,
    bg_png: Path,
    mobile_video_path: Path,
    mobile_total_dur: float,
    mobile_start: float,
    mobile_mask_png: Path,
    bezel_png: Path,
    bezel_shadow_png: Path,
    bezel_shadow_pad: int,
    plate_png: Path,
    plate_x: int,
    plate_y: int,
) -> Path:
    """Render Segment 4 (6.8s): 400x866 masked mobile video inside 448x914 bezel as 1 unit + right plate."""
    unit_t0 = 0.12
    unit_fade = 0.45
    unit_slide_y = 30.0

    plate_t0 = 0.45
    plate_fade = 0.35
    plate_slide_x = 30.0

    inputs: list[str] = [
        *_static_img_input_args(bg_png, seg_dur),                                         # 0: bg
        *_video_clip_input_args(mobile_video_path, mobile_start, seg_dur, mobile_total_dur), # 1: mobile video
        *_static_img_input_args(mobile_mask_png, seg_dur),                                # 2: 400x866 rounded mask
        *_static_img_input_args(bezel_png, seg_dur),                                      # 3: 448x914 bezel
        *_static_img_input_args(bezel_shadow_png, seg_dur),                               # 4: padded shadow canvas
        *_static_img_input_args(plate_png, seg_dur),                                      # 5: right plate
    ]

    unit_y_expr = _ease_out_expr(MOBILE_UNIT_Y - bezel_shadow_pad, unit_slide_y, unit_t0, unit_fade)
    plate_x_expr = _ease_out_expr(plate_x, plate_slide_x, plate_t0, plate_fade)

    # Compose shadow + masked mobile video + bezel into ONE synchronized RGBA unit first
    filters = [
        f"[0:v]fps={PR30_FPS},setpts=PTS-STARTPTS,format=rgba[bg]",
        (
            f"[1:v]fps={PR30_FPS},scale={MOBILE_VIDEO_W}:{MOBILE_VIDEO_H}:force_original_aspect_ratio=increase,"
            f"crop={MOBILE_VIDEO_W}:{MOBILE_VIDEO_H},setpts=PTS-STARTPTS,format=rgba[mv_raw]"
        ),
        f"[2:v]fps={PR30_FPS},setpts=PTS-STARTPTS,format=gray[mmask]",
        "[mv_raw][mmask]alphamerge[mv_masked]",
        f"[3:v]fps={PR30_FPS},setpts=PTS-STARTPTS,format=rgba[bezel]",
        f"[4:v]fps={PR30_FPS},setpts=PTS-STARTPTS,format=rgba[sh]",
        f"[sh][mv_masked]overlay=x={bezel_shadow_pad + MOBILE_INNER_OX}:y={bezel_shadow_pad + MOBILE_INNER_OY}:shortest=1[u1]",
        f"[u1][bezel]overlay=x={bezel_shadow_pad}:y={bezel_shadow_pad}:shortest=1,"
        f"fade=t=in:st={unit_t0:.3f}:d={unit_fade:.3f}:alpha=1[phone_unit]",
        f"[5:v]fps={PR30_FPS},setpts=PTS-STARTPTS,format=rgba,fade=t=in:st={plate_t0:.3f}:d={plate_fade:.3f}:alpha=1[pl]",
        f"[bg][phone_unit]overlay=x={MOBILE_UNIT_X - bezel_shadow_pad}:y='{unit_y_expr}':shortest=1[c1]",
        f"[c1][pl]overlay=x='{plate_x_expr}':y={plate_y}:shortest=1,format=yuv420p[vout]",
    ]

    cmd = [
        "ffmpeg", "-y",
        *inputs,
        "-filter_complex", ";".join(filters),
        "-map", "[vout]",
        "-t", f"{seg_dur:.3f}",
        "-r", str(PR30_FPS),
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "16",
        "-pix_fmt", "yuv420p",
        "-an",
        str(output_mp4),
    ]
    _run_ffmpeg(cmd, "Segment 4 (Mobile)")
    return output_mp4


def _render_end_card_segment(
    *,
    output_mp4: Path,
    seg_dur: float,
    bg_png: Path,
    ogp_png: Path,
    ogp_pad: int,
    tagline_png: Path,
    tagline_w: int,
    url_chip_png: Path,
    url_chip_w: int,
    url_chip_pad: int,
    chip_items: list[tuple[Path, int, int, int]],
) -> Path:
    """Render Segment 5 (6.0s): OGP card (400, 96) + tagline + URL chip + feature chips."""
    inputs: list[str] = [
        *_static_img_input_args(bg_png, seg_dur),       # 0: bg
        *_static_img_input_args(ogp_png, seg_dur),      # 1: ogp card
        *_static_img_input_args(tagline_png, seg_dur),  # 2: tagline
        *_static_img_input_args(url_chip_png, seg_dur), # 3: url chip
    ]
    for chip_path, _, _, _ in chip_items:
        inputs.extend(_static_img_input_args(chip_path, seg_dur))

    ogp_x = OGP_CARD_X - ogp_pad
    ogp_y = _ease_out_expr(OGP_CARD_Y - ogp_pad, 30.0, 0.12, 0.45)

    tag_x = (CANVAS_WIDTH - tagline_w) // 2
    tag_y = _ease_out_expr(714, 22.0, 0.50, 0.34)

    url_x = (CANVAS_WIDTH - url_chip_w) // 2 - url_chip_pad
    url_y = _ease_out_expr(796 - url_chip_pad, 20.0, 0.80, 0.34)

    filters = [
        f"[0:v]fps={PR30_FPS},setpts=PTS-STARTPTS,format=rgba[bg]",
        f"[1:v]fps={PR30_FPS},setpts=PTS-STARTPTS,format=rgba,fade=t=in:st=0.120:d=0.450:alpha=1[ogp]",
        f"[2:v]fps={PR30_FPS},setpts=PTS-STARTPTS,format=rgba,fade=t=in:st=0.500:d=0.340:alpha=1[tag]",
        f"[3:v]fps={PR30_FPS},setpts=PTS-STARTPTS,format=rgba,fade=t=in:st=0.800:d=0.340:alpha=1[urlc]",
        f"[bg][ogp]overlay=x={ogp_x}:y='{ogp_y}':shortest=1[e1]",
        f"[e1][tag]overlay=x={tag_x}:y='{tag_y}':shortest=1[e2]",
        f"[e2][urlc]overlay=x={url_x}:y='{url_y}':shortest=1[e3]",
    ]

    # Horizontally center the 2 feature chips below the URL chip
    chip_gap = 28
    total_chips_w = sum(w for _, w, _, _ in chip_items) + chip_gap * max(0, len(chip_items) - 1)
    cursor_x = (CANVAS_WIDTH - total_chips_w) // 2
    prev = "e3"

    for idx, (_path, chip_w, _chip_h, chip_pad) in enumerate(chip_items):
        input_idx = 4 + idx
        t0 = 1.06 + idx * 0.18
        cy = _ease_out_expr(908 - chip_pad, 18.0, t0, 0.32)
        cx = cursor_x - chip_pad
        cursor_x += chip_w + chip_gap

        filters.append(
            f"[{input_idx}:v]fps={PR30_FPS},setpts=PTS-STARTPTS,format=rgba,"
            f"fade=t=in:st={t0:.3f}:d=0.320:alpha=1[ch{idx}]"
        )
        filters.append(f"[{prev}][ch{idx}]overlay=x={cx}:y='{cy}':shortest=1[ec{idx}]")
        prev = f"ec{idx}"

    filters.append(f"[{prev}]format=yuv420p[vout]")

    cmd = [
        "ffmpeg", "-y",
        *inputs,
        "-filter_complex", ";".join(filters),
        "-map", "[vout]",
        "-t", f"{seg_dur:.3f}",
        "-r", str(PR30_FPS),
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "16",
        "-pix_fmt", "yuv420p",
        "-an",
        str(output_mp4),
    ]
    _run_ffmpeg(cmd, "Segment 5 (End Card)")
    return output_mp4


def _concat_segments_with_bgm(
    segments: list[Path],
    bgm_wav_path: Path,
    output_mp4: Path,
) -> Path:
    """Join all 5 segments with 0.4s xfade (offsets 5.6 / 11.2 / 17.6 / 24.0) + BGM fade-in/out."""
    if len(segments) != 5:
        raise ValueError(f"Expected exactly 5 PR30 segments, got {len(segments)}")

    o1, o2, o3, o4 = PR30_XFADE_OFFSETS
    xd = PR30_XFADE_DURATION

    filter_complex = ";".join(
        [
            f"[0:v]fps={PR30_FPS},settb=AVTB,format=yuv420p[v0]",
            f"[1:v]fps={PR30_FPS},settb=AVTB,format=yuv420p[v1]",
            f"[2:v]fps={PR30_FPS},settb=AVTB,format=yuv420p[v2]",
            f"[3:v]fps={PR30_FPS},settb=AVTB,format=yuv420p[v3]",
            f"[4:v]fps={PR30_FPS},settb=AVTB,format=yuv420p[v4]",
            f"[v0][v1]xfade=transition=fade:duration={xd:.1f}:offset={o1:.1f}[x01]",
            f"[x01][v2]xfade=transition=fade:duration={xd:.1f}:offset={o2:.1f}[x02]",
            f"[x02][v3]xfade=transition=fade:duration={xd:.1f}:offset={o3:.1f}[x03]",
            f"[x03][v4]xfade=transition=fade:duration={xd:.1f}:offset={o4:.1f},format=yuv420p[vout]",
            (
                f"[5:a]aformat=sample_rates=48000:channel_layouts=stereo,"
                f"atrim=0:{PR30_TOTAL_DURATION:.1f},asetpts=PTS-STARTPTS,"
                f"afade=t=in:st=0:d=0.5,afade=t=out:st={PR30_TOTAL_DURATION - 2.0:.1f}:d=2.0,"
                f"volume=0.85[aout]"
            ),
        ]
    )

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-i", str(segments[0]),
        "-i", str(segments[1]),
        "-i", str(segments[2]),
        "-i", str(segments[3]),
        "-i", str(segments[4]),
        "-stream_loop", "-1",
        "-i", str(bgm_wav_path),
        "-filter_complex", filter_complex,
        "-map", "[vout]",
        "-map", "[aout]",
        "-t", f"{PR30_TOTAL_DURATION:.1f}",
        "-r", str(PR30_FPS),
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-movflags", "+faststart",
        str(output_mp4),
    ]
    _run_ffmpeg(cmd, "PR30 final xfade concat + BGM mix")
    return output_mp4


def _resolve_url_chip_text(config: JobConfig, copy_cfg: PR30CopyConfig) -> str:
    if copy_cfg.s5_url_chip and copy_cfg.s5_url_chip.strip():
        return copy_cfg.s5_url_chip.strip()
    parsed = urllib.parse.urlparse(config.target_url)
    host = parsed.netloc.strip()
    if host and host != "pre-recorded.local":
        return host
    return "daily-tower.kuma6box.com"


def compose_pr30_video(
    *,
    config: JobConfig,
    desktop_mp4_path: str,
    desktop_duration_sec: float,
    action_logs: list[ActionLogEntry],
    bgm_wav_path: str,
    output_mp4_path: Path,
    mobile_video_path: Optional[str] = None,
    mobile_duration_sec: Optional[float] = None,
    mobile_action_logs: Optional[list[ActionLogEntry]] = None,
    work_dir: Optional[Path] = None,
) -> tuple[Path, dict[str, object]]:
    """Build all PIL design assets and compose the 30.0s 1920x1080 PR30 MP4 video.

    Returns:
        `(rendered_mp4_path, metadata_dict)`
    """
    if config.pr30_copy is None and "daily-tower" not in config.target_url.lower():
        logger.warning(
            "PR30 copy (`--pr30-copy`) was not provided for '%s'; "
            "Daily Tower reference defaults will be used. Pass `--pr30-copy copy.json` "
            "to supply site-specific plates, badge, tagline, and chips.",
            config.target_url,
        )
    copy_cfg = config.pr30_copy or PR30CopyConfig()
    owns_work_dir = work_dir is None
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"autopr_pr30_{config.job_id}_")) if work_dir is None else Path(work_dir)
    assets_dir = tmp_dir / "assets"
    segs_dir = tmp_dir / "segments"
    assets_dir.mkdir(parents=True, exist_ok=True)
    segs_dir.mkdir(parents=True, exist_ok=True)

    try:
        desktop_path = Path(desktop_mp4_path).resolve()
        bgm_path = Path(bgm_wav_path).resolve()

        # Resolve mobile video source (fallback to desktop crop if mobile recording was absent)
        if mobile_video_path and Path(mobile_video_path).is_file():
            mob_path = Path(mobile_video_path).resolve()
            mob_dur = (
                float(mobile_duration_sec)
                if mobile_duration_sec and mobile_duration_sec > 0
                else probe_video_duration(mob_path)
            )
            used_mobile_fallback = False
        else:
            logger.warning(
                "No 390x844 mobile video provided for PR30 Segment 4; falling back to center-cropped desktop video."
            )
            mob_path = desktop_path
            mob_dur = desktop_duration_sec
            used_mobile_fallback = True

        windows = select_pr30_windows(
            action_logs=action_logs,
            desktop_duration_sec=desktop_duration_sec,
            mobile_duration_sec=mob_dur,
            mobile_action_logs=mobile_action_logs,
        )

        # 1. Generate PIL design assets
        logger.info("Generating PR30 PIL visual assets...")
        bg_png = create_background_image(assets_dir / "bg.png")

        main_mask = create_rounded_mask(assets_dir / "main_mask.png", MAIN_CARD_W, MAIN_CARD_H, MAIN_CARD_R)
        main_shadow, main_sh_pad = create_card_shadow(
            assets_dir / "main_shadow.png",
            MAIN_CARD_W,
            MAIN_CARD_H,
            MAIN_CARD_R,
            shadow_alpha=170,
            blur_radius=28,
            pad=64,
        )
        main_border = create_card_border(
            assets_dir / "main_border.png",
            MAIN_CARD_W,
            MAIN_CARD_H,
            MAIN_CARD_R,
            border_width=3,
            border_color=GOLD_BORDER_RGBA,
        )

        mini_mask = create_rounded_mask(assets_dir / "mini_mask.png", MINI_CARD_W, MINI_CARD_H, MINI_CARD_R)
        mini_shadow, mini_sh_pad = create_card_shadow(
            assets_dir / "mini_shadow.png",
            MINI_CARD_W,
            MINI_CARD_H,
            MINI_CARD_R,
            shadow_alpha=155,
            blur_radius=20,
            pad=44,
        )
        mini_border = create_card_border(
            assets_dir / "mini_border.png",
            MINI_CARD_W,
            MINI_CARD_H,
            MINI_CARD_R,
            border_width=2,
            border_color=GOLD_BORDER_RGBA,
        )

        mobile_mask = create_rounded_mask(
            assets_dir / "mobile_mask.png",
            MOBILE_VIDEO_W,
            MOBILE_VIDEO_H,
            MOBILE_VIDEO_R,
        )
        bezel_png = create_mobile_bezel_image(assets_dir / "mobile_bezel.png")
        bezel_shadow, bezel_sh_pad = create_card_shadow(
            assets_dir / "mobile_shadow.png",
            MOBILE_BEZEL_W,
            MOBILE_BEZEL_H,
            MOBILE_BEZEL_R,
            shadow_alpha=175,
            blur_radius=28,
            pad=56,
        )

        # Plates & badges
        s1_plate, _s1_pw, s1_ph, s1_ppad = create_plate_image(
            assets_dir / "s1_plate.png",
            label=copy_cfg.s1_label,
            title=copy_cfg.s1_title,
        )
        s1_badge, s1_bw, _s1_bh, s1_bpad = create_pill_image(
            assets_dir / "s1_badge.png",
            copy_cfg.s1_badge,
            font_size=40,
            fill_rgba=GOLD_PILL_RGBA,
            text_rgba=DARK_TEXT_RGBA,
            pad_x=38,
            pad_y=14,
            min_height=68,
        )

        s2_plate, _s2_pw, s2_ph, s2_ppad = create_plate_image(
            assets_dir / "s2_plate.png",
            label=copy_cfg.s2_label,
            title=copy_cfg.s2_title,
            sub=copy_cfg.s2_sub,
        )

        s3_plate, _s3_pw, s3_ph, s3_ppad = create_plate_image(
            assets_dir / "s3_plate.png",
            label=copy_cfg.s3_label,
            title=copy_cfg.s3_title,
            max_width=860,
            min_width=420,
            shadow_pad=14,
            compact=True,
        )

        s4_plate, _s4_pw, _s4_ph, s4_ppad = create_plate_image(
            assets_dir / "s4_plate.png",
            label=copy_cfg.s4_label,
            title=copy_cfg.s4_title,
            sub=copy_cfg.s4_sub,
            max_width=780,
            min_width=520,
        )

        # End Card assets
        first_shot = next(
            (e.screenshot_path for e in action_logs if e.screenshot_path and Path(e.screenshot_path).is_file()),
            None,
        )
        ogp_png, ogp_pad = create_ogp_card_image(
            assets_dir / "ogp_card.png",
            target_url=config.target_url,
            app_title=config.app_title,
            explicit_ogp_url=copy_cfg.ogp_image_url,
            fallback_screenshot_path=first_shot,
            card_width=OGP_CARD_W,
            card_height=OGP_CARD_H,
            radius=OGP_CARD_R,
        )
        tagline_png, tagline_w, _tagline_h = create_text_banner_image(
            assets_dir / "s5_tagline.png",
            copy_cfg.s5_tagline,
            font_size=46,
            text_rgba=WHITE_TEXT_RGBA,
        )
        url_chip_text = _resolve_url_chip_text(config, copy_cfg)
        url_chip_png, url_chip_w, _url_chip_h, url_chip_pad = create_pill_image(
            assets_dir / "s5_url_chip.png",
            url_chip_text,
            font_size=44,
            fill_rgba=PLATE_BG_RGBA,
            text_rgba=URL_TEXT_RGBA,
            border_rgba=URL_BORDER_RGBA,
            border_width=3,
            pad_x=44,
            pad_y=14,
            min_height=74,
        )
        chip_items: list[tuple[Path, int, int, int]] = []
        for idx, chip_text in enumerate(copy_cfg.s5_chips):
            c_path, c_w, c_h, c_pad = create_pill_image(
                assets_dir / f"s5_chip_{idx}.png",
                chip_text,
                font_size=32,
                fill_rgba=PLATE_BG_RGBA,
                text_rgba=CHIP_TEXT_RGBA,
                border_rgba=CHIP_BORDER_RGBA,
                border_width=2,
                pad_x=32,
                pad_y=12,
                min_height=58,
            )
            chip_items.append((c_path, c_w, c_h, c_pad))

        # 2. Render each segment individually
        d1, d2, d3, d4, d5 = PR30_SEG_DURATIONS

        seg1 = _render_main_card_segment(
            output_mp4=segs_dir / "seg1_hook.mp4",
            seg_dur=d1,
            bg_png=bg_png,
            desktop_mp4=desktop_path,
            desktop_total_dur=desktop_duration_sec,
            clip_start=windows.s1_start,
            mask_png=main_mask,
            shadow_png=main_shadow,
            shadow_pad=main_sh_pad,
            border_png=main_border,
            plate_png=s1_plate,
            plate_x=196 - s1_ppad,
            plate_y=(MAIN_CARD_Y + MAIN_CARD_H - s1_ph - 28) - s1_ppad,
            plate_start_t=0.40,
            plate_fade_dur=0.35,
            plate_slide_y=26.0,
            badge_png=s1_badge,
            badge_x=(MAIN_CARD_X + MAIN_CARD_W - s1_bw - 32) - s1_bpad,
            badge_y=(MAIN_CARD_Y + 28) - s1_bpad,
            badge_start_t=0.72,
            badge_fade_dur=0.32,
            badge_slide_y=20.0,
            label="Segment 1 (Hook)",
        )

        seg2 = _render_main_card_segment(
            output_mp4=segs_dir / "seg2_controls.mp4",
            seg_dur=d2,
            bg_png=bg_png,
            desktop_mp4=desktop_path,
            desktop_total_dur=desktop_duration_sec,
            clip_start=windows.s2_start,
            mask_png=main_mask,
            shadow_png=main_shadow,
            shadow_pad=main_sh_pad,
            border_png=main_border,
            plate_png=s2_plate,
            plate_x=196 - s2_ppad,
            plate_y=(MAIN_CARD_Y + MAIN_CARD_H - s2_ph - 28) - s2_ppad,
            plate_start_t=0.38,
            plate_fade_dur=0.35,
            plate_slide_y=28.0,
            label="Segment 2 (Controls)",
        )

        # Keep S3 plate cleanly above y=150 mini cards
        s3_plate_top = max(8, (150 - s3_ph) // 2)
        seg3 = _render_four_split_segment(
            output_mp4=segs_dir / "seg3_foursplit.mp4",
            seg_dur=d3,
            bg_png=bg_png,
            desktop_mp4=desktop_path,
            desktop_total_dur=desktop_duration_sec,
            clip_starts=windows.s3_starts,
            mini_mask_png=mini_mask,
            mini_shadow_png=mini_shadow,
            mini_shadow_pad=mini_sh_pad,
            mini_border_png=mini_border,
            plate_png=s3_plate,
            plate_x=182 - s3_ppad,
            plate_y=s3_plate_top - s3_ppad,
        )

        seg4 = _render_mobile_segment(
            output_mp4=segs_dir / "seg4_mobile.mp4",
            seg_dur=d4,
            bg_png=bg_png,
            mobile_video_path=mob_path,
            mobile_total_dur=mob_dur,
            mobile_start=windows.s4_mobile_start,
            mobile_mask_png=mobile_mask,
            bezel_png=bezel_png,
            bezel_shadow_png=bezel_shadow,
            bezel_shadow_pad=bezel_sh_pad,
            plate_png=s4_plate,
            plate_x=1000 - s4_ppad,
            plate_y=430 - s4_ppad,
        )

        seg5 = _render_end_card_segment(
            output_mp4=segs_dir / "seg5_endcard.mp4",
            seg_dur=d5,
            bg_png=bg_png,
            ogp_png=ogp_png,
            ogp_pad=ogp_pad,
            tagline_png=tagline_png,
            tagline_w=tagline_w,
            url_chip_png=url_chip_png,
            url_chip_w=url_chip_w,
            url_chip_pad=url_chip_pad,
            chip_items=chip_items,
        )

        # 3. Concatenate with xfade + BGM mix
        final_mp4 = _concat_segments_with_bgm(
            segments=[seg1, seg2, seg3, seg4, seg5],
            bgm_wav_path=bgm_path,
            output_mp4=output_mp4_path,
        )

        meta: dict[str, object] = {
            "template": "pr30",
            "app_title": config.app_title,
            "target_url": config.target_url,
            "genre": config.genre,
            "resolution": f"{CANVAS_WIDTH}x{CANVAS_HEIGHT}",
            "fps": PR30_FPS,
            "duration_sec": PR30_TOTAL_DURATION,
            "segment_durations": list(PR30_SEG_DURATIONS),
            "xfade_duration": PR30_XFADE_DURATION,
            "xfade_offsets": list(PR30_XFADE_OFFSETS),
            "windows": {
                "s1_start": windows.s1_start,
                "s2_start": windows.s2_start,
                "s3_starts": list(windows.s3_starts),
                "s4_mobile_start": windows.s4_mobile_start,
            },
            "battle_intervals": [
                {"start_sec": iv.start_sec, "end_sec": iv.end_sec, "label": iv.label}
                for iv in windows.battle_intervals
            ],
            "used_mobile_fallback": used_mobile_fallback,
            "copy": copy_cfg.model_dump(),
            "url_chip_text": url_chip_text,
        }
        return final_mp4, meta
    finally:
        if owns_work_dir:
            import shutil

            shutil.rmtree(tmp_dir, ignore_errors=True)
