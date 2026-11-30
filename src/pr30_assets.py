"""PIL asset generator for the PR30 (30-second design-edited PR video) template.

Generates all visual elements at 1920x1080 precision:
- Dark navy gradient background with 120px fine grid, top-left gold glow, and vignette
- Rounded masks, gold-bordered frames, and soft drop shadows for main/mini/OGP cards
- Dark navy plates with gold label pills, headings, and optional subheadings
- Gold feature badges, blue-bordered URL chips, and subtle feature chips
- Mobile smartphone double-ring bezel (448x914 around 400x866 rounded screen)
- OGP image fetcher (from `<meta property="og:image">` with graceful offline fallback)

All text is strictly centered vertically and horizontally using `ImageDraw.textbbox`
offset compensation (`-bbox[0]`, `-bbox[1]`) to prevent baseline downward drift.
"""

from __future__ import annotations

import io
import logging
import math
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Optional

from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

logger = logging.getLogger(__name__)

CANVAS_WIDTH = 1920
CANVAS_HEIGHT = 1080

# Exact palette from PR30 specification
BG_TOP_RGB = (13, 18, 36)       # #0D1224
BG_BOTTOM_RGB = (6, 8, 18)      # #060812
GRID_RGBA = (255, 255, 255, 7)
GRID_SPACING = 120

GOLD_BORDER_RGBA = (214, 164, 52, 255)   # #D6A434
GOLD_PILL_RGBA = (255, 201, 60, 255)     # #FFC93C
DARK_TEXT_RGBA = (12, 16, 28, 255)
WHITE_TEXT_RGBA = (255, 255, 255, 255)
SUB_TEXT_RGBA = (178, 190, 214, 255)     # #B2BED6
CHIP_TEXT_RGBA = (224, 232, 245, 255)
URL_TEXT_RGBA = (232, 244, 255, 255)

PLATE_BG_RGBA = (10, 14, 26, 238)
CHIP_BORDER_RGBA = (150, 168, 205, 255)
URL_BORDER_RGBA = (160, 200, 255, 255)

BEZEL_OUTER_RGBA = (70, 78, 96, 255)     # #464E60
BEZEL_INNER_RGBA = (14, 17, 26, 255)     # #0E111A
BEZEL_BODY_RGBA = (22, 26, 38, 255)

FONT_SEARCH_CANDIDATES: list[tuple[str, int]] = [
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 0),
    ("/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc", 0),
    ("/usr/share/fonts/opentype/noto/NotoSansCJKjp-Bold.otf", 0),
    ("/usr/share/fonts/truetype/noto/NotoSansJP-Bold.ttf", 0),
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 0),
    ("/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc", 0),
    ("/System/Library/Fonts/Hiragino Sans GB.ttc", 0),
    ("/usr/share/fonts/opentype/ipafont-gothic/ipagp.ttf", 0),
    ("/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf", 0),
]

_CACHED_FONT_PATH: Optional[tuple[str, int]] = None


def resolve_japanese_bold_font() -> tuple[str, int]:
    """Locate Noto Sans CJK Bold (preferring JP face) on Linux/Colab/macOS."""
    global _CACHED_FONT_PATH
    if _CACHED_FONT_PATH is not None:
        return _CACHED_FONT_PATH

    for path_str, default_idx in FONT_SEARCH_CANDIDATES:
        path = Path(path_str)
        if not path.is_file():
            continue
        # For .ttc collections, prefer the face whose family name includes "JP"
        chosen_idx = default_idx
        if path.suffix.lower() == ".ttc":
            for idx in range(6):
                try:
                    f = ImageFont.truetype(str(path), 32, index=idx)
                    family, _style = f.getname()
                    if "JP" in family and "Mono" not in family:
                        chosen_idx = idx
                        break
                except Exception:
                    break
        _CACHED_FONT_PATH = (str(path), chosen_idx)
        logger.info("Using Japanese font: %s (index=%d)", path, chosen_idx)
        return _CACHED_FONT_PATH

    raise FileNotFoundError(
        "Noto Sans CJK Bold font not found. Install `fonts-noto-cjk` "
        "(e.g., `apt-get install -y fonts-noto-cjk`)."
    )


def load_font(size: int) -> ImageFont.FreeTypeFont:
    font_path, font_index = resolve_japanese_bold_font()
    return ImageFont.truetype(font_path, size=size, index=font_index)


def measure_text(text: str, font: ImageFont.FreeTypeFont) -> tuple[int, int, int, int]:
    """Return `(width, height, left_offset, top_offset)` from `textbbox((0, 0), ...)`."""
    dummy = Image.new("RGBA", (1, 1), (0, 0, 0, 0))
    draw = ImageDraw.Draw(dummy)
    l, t, r, b = draw.textbbox((0, 0), text, font=font)
    return int(r - l), int(b - t), int(l), int(t)


def draw_centered_text(
    draw: ImageDraw.ImageDraw,
    box: tuple[float, float, float, float],
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int, int],
) -> None:
    """Draw text centered horizontally and vertically inside `(x0, y0, x1, y1)` using textbbox offsets."""
    x0, y0, x1, y1 = box
    l, t, r, b = draw.textbbox((0, 0), text, font=font)
    tw = r - l
    th = b - t
    tx = x0 + ((x1 - x0) - tw) / 2.0 - l
    ty = y0 + ((y1 - y0) - th) / 2.0 - t
    draw.text((tx, ty), text, font=font, fill=fill)


def draw_left_vcentered_text(
    draw: ImageDraw.ImageDraw,
    x: float,
    y0: float,
    y1: float,
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int, int],
) -> None:
    """Draw left-aligned text vertically centered inside `[y0, y1]` using textbbox offsets."""
    l, t, _r, b = draw.textbbox((0, 0), text, font=font)
    th = b - t
    tx = x - l
    ty = y0 + ((y1 - y0) - th) / 2.0 - t
    draw.text((tx, ty), text, font=font, fill=fill)


def create_background_image(
    output_path: Path,
    width: int = CANVAS_WIDTH,
    height: int = CANVAS_HEIGHT,
) -> Path:
    """Generate 1920x1080 dark navy gradient background + 120px grid + top-left gold glow + vignette."""
    # Vertical gradient (#0D1224 -> #060812) via 1px vertical strip resized smoothly
    strip = Image.new("RGB", (1, height))
    strip_px = strip.load()
    assert strip_px is not None
    for y in range(height):
        t = y / max(1, height - 1)
        r = int(round(BG_TOP_RGB[0] + (BG_BOTTOM_RGB[0] - BG_TOP_RGB[0]) * t))
        g = int(round(BG_TOP_RGB[1] + (BG_BOTTOM_RGB[1] - BG_TOP_RGB[1]) * t))
        b = int(round(BG_TOP_RGB[2] + (BG_BOTTOM_RGB[2] - BG_TOP_RGB[2]) * t))
        strip_px[0, y] = (r, g, b)
    bg = strip.resize((width, height), Image.Resampling.BILINEAR).convert("RGBA")

    # Fine 120px grid (white alpha=7)
    grid_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(grid_layer)
    for x in range(0, width, GRID_SPACING):
        gdraw.line([(x, 0), (x, height)], fill=GRID_RGBA, width=1)
    for y in range(0, height, GRID_SPACING):
        gdraw.line([(0, y), (width, y)], fill=GRID_RGBA, width=1)
    bg = Image.alpha_composite(bg, grid_layer)

    # Top-left warm gold ambient glow (rendered at 1/4 res and upscaled smoothly)
    gw, gh = width // 4, height // 4
    glow_small = Image.new("RGBA", (gw, gh), (0, 0, 0, 0))
    glow_px = glow_small.load()
    assert glow_px is not None
    cx, cy = gw * 0.14, gh * 0.12
    max_r = math.hypot(gw * 0.62, gh * 0.68)
    for y in range(gh):
        dy = y - cy
        for x in range(gw):
            dist = math.hypot(x - cx, dy)
            norm = min(1.0, dist / max_r)
            falloff = (1.0 - norm) ** 2.4
            alpha = int(round(42 * falloff))
            if alpha > 0:
                glow_px[x, y] = (232, 184, 68, alpha)
    glow = glow_small.resize((width, height), Image.Resampling.BICUBIC)
    bg = Image.alpha_composite(bg, glow)

    # Subtle radial vignette around outer edges
    vig_small = Image.new("RGBA", (gw, gh), (0, 0, 0, 0))
    vig_px = vig_small.load()
    assert vig_px is not None
    vcx, vcy = gw * 0.5, gh * 0.5
    vmax = math.hypot(vcx, vcy)
    for y in range(gh):
        dy = (y - vcy) / max(1.0, vcy)
        for x in range(gw):
            dx = (x - vcx) / max(1.0, vcx)
            r_norm = min(1.0, math.hypot(dx, dy) / 1.25)
            edge = max(0.0, (r_norm - 0.42) / 0.58)
            alpha = int(round(115 * (edge**2.0)))
            if alpha > 0:
                vig_px[x, y] = (2, 4, 10, alpha)
    vignette = vig_small.resize((width, height), Image.Resampling.BICUBIC)
    bg = Image.alpha_composite(bg, vignette)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    bg.convert("RGB").save(str(output_path), format="PNG")
    return output_path


def create_rounded_mask(
    output_path: Path,
    width: int,
    height: int,
    radius: int,
) -> Path:
    """Create a smooth anti-aliased grayscale rounded-rectangle mask for FFmpeg `alphamerge`."""
    scale = 2
    img = Image.new("L", (width * scale, height * scale), 0)
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle(
        [0, 0, width * scale - 1, height * scale - 1],
        radius=radius * scale,
        fill=255,
    )
    mask = img.resize((width, height), Image.Resampling.LANCZOS)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mask.save(str(output_path), format="PNG")
    return output_path


def create_card_shadow(
    output_path: Path,
    card_width: int,
    card_height: int,
    radius: int,
    shadow_alpha: int = 170,
    blur_radius: int = 28,
    offset_y: int = 10,
    pad: int = 64,
) -> tuple[Path, int]:
    """Create a padded RGBA drop-shadow PNG to place behind a video card.

    Returns:
        `(path, pad)` where placing the shadow at `(card_x - pad, card_y - pad)` aligns
        it cleanly underneath the card.
    """
    cw = card_width + pad * 2
    ch = card_height + pad * 2
    img = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle(
        [pad, pad + offset_y, pad + card_width - 1, pad + offset_y + card_height - 1],
        radius=radius,
        fill=(0, 0, 0, shadow_alpha),
    )
    img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(output_path), format="PNG")
    return output_path, pad


def create_card_border(
    output_path: Path,
    card_width: int,
    card_height: int,
    radius: int,
    border_width: int = 3,
    border_color: tuple[int, int, int, int] = GOLD_BORDER_RGBA,
) -> Path:
    """Create a crisp anti-aliased RGBA rounded gold border overlay for a video card."""
    scale = 2
    img = Image.new("RGBA", (card_width * scale, card_height * scale), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle(
        [0, 0, card_width * scale - 1, card_height * scale - 1],
        radius=radius * scale,
        outline=border_color,
        width=border_width * scale,
    )
    out = img.resize((card_width, card_height), Image.Resampling.LANCZOS)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.save(str(output_path), format="PNG")
    return output_path


def create_plate_image(
    output_path: Path,
    label: str,
    title: str,
    sub: Optional[str] = None,
    max_width: int = 920,
    min_width: int = 460,
    shadow_pad: int = 24,
    compact: bool = False,
) -> tuple[Path, int, int, int]:
    """Generate a PR30 navy plate with gold label pill, 52px heading, and optional 30px subheading.

    Returns:
        `(path, content_w, content_h, shadow_pad)` so the caller can position the plate cleanly.
    """
    label_font = load_font(26)
    title_size = 46 if compact else 52
    title_font = load_font(title_size)
    sub_font = load_font(30)

    label_tw, _label_th, _, _ = measure_text(label, label_font)
    label_pill_h = 34
    label_pill_w = label_tw + 32

    # Shrink heading slightly only if an unusually long custom title exceeds max_width
    title_tw, title_th, _, _ = measure_text(title, title_font)
    pad_x = 28 if compact else 30
    while title_tw + pad_x * 2 > max_width and title_size > 34:
        title_size -= 2
        title_font = load_font(title_size)
        title_tw, title_th, _, _ = measure_text(title, title_font)

    sub_text = (sub or "").strip()
    sub_tw, sub_th = 0, 0
    if sub_text:
        sub_size = 30
        sub_tw, sub_th, _, _ = measure_text(sub_text, sub_font)
        while sub_tw + pad_x * 2 > max_width and sub_size > 22:
            sub_size -= 2
            sub_font = load_font(sub_size)
            sub_tw, sub_th, _, _ = measure_text(sub_text, sub_font)

    content_w = max(min_width, min(max_width, max(label_pill_w, title_tw, sub_tw) + pad_x * 2))
    pad_top = 13 if compact else 20
    pad_bottom = 14 if compact else 22
    gap_label_title = 8 if compact else 12
    gap_title_sub = 10
    title_line_h = max(title_th + 6, 50 if compact else 58)
    sub_line_h = max(sub_th + 4, 36) if sub_text else 0

    content_h = pad_top + label_pill_h + gap_label_title + title_line_h + pad_bottom
    if sub_text:
        content_h += gap_title_sub + sub_line_h

    canvas_w = content_w + shadow_pad * 2
    canvas_h = content_h + shadow_pad * 2

    # Soft drop shadow underneath plate
    shadow = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow)
    sdraw.rounded_rectangle(
        [shadow_pad, shadow_pad + 6, shadow_pad + content_w - 1, shadow_pad + content_h + 5],
        radius=18,
        fill=(0, 0, 0, 145),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=12))

    # Main plate body + gold 2px border
    plate = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    pdraw = ImageDraw.Draw(plate)
    px0, py0 = shadow_pad, shadow_pad
    px1, py1 = shadow_pad + content_w - 1, shadow_pad + content_h - 1
    pdraw.rounded_rectangle(
        [px0, py0, px1, py1],
        radius=18,
        fill=PLATE_BG_RGBA,
        outline=GOLD_BORDER_RGBA,
        width=2,
    )

    # Gold label pill (height 34, radius 17)
    lx0 = px0 + pad_x
    ly0 = py0 + pad_top
    lx1 = lx0 + label_pill_w
    ly1 = ly0 + label_pill_h
    pdraw.rounded_rectangle(
        [lx0, ly0, lx1, ly1],
        radius=label_pill_h // 2,
        fill=GOLD_PILL_RGBA,
    )
    draw_centered_text(pdraw, (lx0, ly0, lx1, ly1), label, label_font, DARK_TEXT_RGBA)

    # Heading (52px white, vertically centered in its line box via textbbox)
    ty0 = ly1 + gap_label_title
    ty1 = ty0 + title_line_h
    draw_left_vcentered_text(pdraw, px0 + pad_x, ty0, ty1, title, title_font, WHITE_TEXT_RGBA)

    # Optional subheading (30px #B2BED6)
    if sub_text:
        sy0 = ty1 + gap_title_sub
        sy1 = sy0 + sub_line_h
        draw_left_vcentered_text(pdraw, px0 + pad_x, sy0, sy1, sub_text, sub_font, SUB_TEXT_RGBA)

    composed = Image.alpha_composite(shadow, plate)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    composed.save(str(output_path), format="PNG")
    return output_path, content_w, content_h, shadow_pad


def create_pill_image(
    output_path: Path,
    text: str,
    *,
    font_size: int,
    fill_rgba: tuple[int, int, int, int],
    text_rgba: tuple[int, int, int, int],
    border_rgba: Optional[tuple[int, int, int, int]] = None,
    border_width: int = 2,
    pad_x: int = 34,
    pad_y: int = 14,
    min_height: int = 0,
    shadow_pad: int = 18,
) -> tuple[Path, int, int, int]:
    """Generate a centered-text pill (used for Gold Badge, URL Chip, and Feature Chips).

    Returns:
        `(path, pill_w, pill_h, shadow_pad)`
    """
    font = load_font(font_size)
    tw, th, _, _ = measure_text(text, font)
    pill_w = tw + pad_x * 2
    pill_h = max(min_height, th + pad_y * 2)
    radius = pill_h // 2

    cw = pill_w + shadow_pad * 2
    ch = pill_h + shadow_pad * 2

    shadow = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow)
    sdraw.rounded_rectangle(
        [shadow_pad, shadow_pad + 5, shadow_pad + pill_w - 1, shadow_pad + pill_h + 4],
        radius=radius,
        fill=(0, 0, 0, 140),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=10))

    layer = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    x0, y0 = shadow_pad, shadow_pad
    x1, y1 = shadow_pad + pill_w - 1, shadow_pad + pill_h - 1
    draw.rounded_rectangle(
        [x0, y0, x1, y1],
        radius=radius,
        fill=fill_rgba,
        outline=border_rgba,
        width=border_width if border_rgba is not None else 0,
    )
    draw_centered_text(draw, (x0, y0, x1, y1), text, font, text_rgba)

    composed = Image.alpha_composite(shadow, layer)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    composed.save(str(output_path), format="PNG")
    return output_path, pill_w, pill_h, shadow_pad


def create_text_banner_image(
    output_path: Path,
    text: str,
    font_size: int = 46,
    text_rgba: tuple[int, int, int, int] = WHITE_TEXT_RGBA,
    pad_x: int = 24,
    pad_y: int = 12,
) -> tuple[Path, int, int]:
    """Generate a crisp transparent RGBA text PNG with subtle drop shadow (used for S5 tagline)."""
    font = load_font(font_size)
    tw, th, _, _ = measure_text(text, font)
    w = tw + pad_x * 2
    h = th + pad_y * 2

    shadow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow)
    draw_centered_text(sdraw, (0, 3, w, h + 3), text, font, (0, 0, 0, 165))
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=4))

    fg = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    fdraw = ImageDraw.Draw(fg)
    draw_centered_text(fdraw, (0, 0, w, h), text, font, text_rgba)

    composed = Image.alpha_composite(shadow, fg)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    composed.save(str(output_path), format="PNG")
    return output_path, w, h


def create_mobile_bezel_image(
    output_path: Path,
    bezel_width: int = 448,
    bezel_height: int = 914,
    outer_radius: int = 40,
    screen_offset_x: int = 24,
    screen_offset_y: int = 24,
    screen_width: int = 400,
    screen_height: int = 866,
    screen_radius: int = 26,
) -> Path:
    """Create the 448x914 smartphone bezel PNG with double ring (#464E60 9px / #0E111A 3px) and transparent screen cutout."""
    scale = 2
    bw, bh = bezel_width * scale, bezel_height * scale
    img = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Outer chassis fill
    draw.rounded_rectangle(
        [0, 0, bw - 1, bh - 1],
        radius=outer_radius * scale,
        fill=BEZEL_BODY_RGBA,
    )

    # Outer ring (#464E60, 9px)
    draw.rounded_rectangle(
        [0, 0, bw - 1, bh - 1],
        radius=outer_radius * scale,
        outline=BEZEL_OUTER_RGBA,
        width=9 * scale,
    )

    # Inner dark bezel ring (#0E111A, 3px) right around the screen perimeter
    sx0 = screen_offset_x * scale
    sy0 = screen_offset_y * scale
    sx1 = (screen_offset_x + screen_width) * scale - 1
    sy1 = (screen_offset_y + screen_height) * scale - 1
    inset = 9 * scale
    draw.rounded_rectangle(
        [inset, inset, bw - 1 - inset, bh - 1 - inset],
        radius=max(4, (outer_radius - 9) * scale),
        outline=BEZEL_INNER_RGBA,
        width=3 * scale,
    )

    # Punch transparent screen hole matching the masked 400x866 mobile video
    hole_mask = Image.new("L", (bw, bh), 255)
    hdraw = ImageDraw.Draw(hole_mask)
    hdraw.rounded_rectangle(
        [sx0, sy0, sx1, sy1],
        radius=screen_radius * scale,
        fill=0,
    )
    r_ch, g_ch, b_ch, a_ch = img.split()
    new_a = Image.composite(a_ch, Image.new("L", (bw, bh), 0), hole_mask)
    img = Image.merge("RGBA", (r_ch, g_ch, b_ch, new_a))

    # Crisp inner screen lip (3px #0E111A) along the screen cutout
    lip_draw = ImageDraw.Draw(img)
    lip_draw.rounded_rectangle(
        [sx0, sy0, sx1, sy1],
        radius=screen_radius * scale,
        outline=BEZEL_INNER_RGBA,
        width=3 * scale,
    )

    out = img.resize((bezel_width, bezel_height), Image.Resampling.LANCZOS)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.save(str(output_path), format="PNG")
    return output_path


def fetch_ogp_image(
    target_url: str,
    explicit_ogp_url: Optional[str] = None,
    timeout_sec: float = 12.0,
) -> Optional[Image.Image]:
    """Fetch `og:image` from `explicit_ogp_url` or by parsing HTML meta tags of `target_url`."""
    headers = {
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/130.0 Safari/537.36"
    }

    def _download_image(url: str) -> Optional[Image.Image]:
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                data = resp.read()
            img = Image.open(io.BytesIO(data)).convert("RGBA")
            logger.info("Fetched OGP image from %s (%dx%d)", url, img.width, img.height)
            return img
        except Exception as exc:
            logger.warning("Could not download OGP image from %s: %s", url, exc)
            return None

    if explicit_ogp_url and explicit_ogp_url.strip():
        candidate = explicit_ogp_url.strip()
        if Path(candidate).is_file():
            return Image.open(candidate).convert("RGBA")
        img = _download_image(candidate)
        if img is not None:
            return img

    if not target_url or not target_url.startswith(("http://", "https://")):
        return None

    # Parse `<meta property="og:image" content="...">` from target_url HTML
    og_candidates: list[str] = []
    try:
        req = urllib.request.Request(target_url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            html = resp.read(512 * 1024).decode("utf-8", errors="ignore")

        meta_tags = re.findall(r"<meta\b[^>]*>", html, flags=re.IGNORECASE)
        for tag in meta_tags:
            if re.search(r'(?:property|name)\s*=\s*["\'](?:og:image|twitter:image)["\']', tag, flags=re.IGNORECASE):
                m_content = re.search(r'content\s*=\s*["\']([^"\']+)["\']', tag, flags=re.IGNORECASE)
                if m_content:
                    og_candidates.append(urllib.parse.urljoin(target_url, m_content.group(1).strip()))
    except Exception as exc:
        logger.warning("Could not fetch HTML for og:image discovery from %s: %s", target_url, exc)

    # Common fallback paths if HTML did not expose meta tags (e.g. SPA)
    parsed = urllib.parse.urlparse(target_url)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    for fallback_rel in ("/ogp.png", "/og-image.png", "/og.png"):
        url = f"{origin}{fallback_rel}"
        if url not in og_candidates:
            og_candidates.append(url)

    for url in og_candidates:
        img = _download_image(url)
        if img is not None:
            return img

    return None


def create_ogp_card_image(
    output_path: Path,
    *,
    target_url: str,
    app_title: str,
    explicit_ogp_url: Optional[str] = None,
    fallback_screenshot_path: Optional[str] = None,
    card_width: int = 1120,
    card_height: int = 588,
    radius: int = 22,
    border_width: int = 3,
    shadow_pad: int = 56,
) -> tuple[Path, int]:
    """Build the 1120x588 rounded OGP card with gold border and drop shadow.

    Returns:
        `(path, shadow_pad)` so placing it at `(400 - shadow_pad, 96 - shadow_pad)` puts
        the card itself at exact `(400, 96)`.
    """
    src_img = fetch_ogp_image(target_url=target_url, explicit_ogp_url=explicit_ogp_url)

    if src_img is None and fallback_screenshot_path and Path(fallback_screenshot_path).is_file():
        logger.info("Using opening screenshot as OGP card fallback: %s", fallback_screenshot_path)
        src_img = Image.open(fallback_screenshot_path).convert("RGBA")

    if src_img is None:
        logger.warning("No OGP image or screenshot available; generating fallback title card.")
        src_img = Image.new("RGBA", (card_width, card_height), (16, 22, 44, 255))
        draw = ImageDraw.Draw(src_img)
        draw_centered_text(
            draw,
            (40, 40, card_width - 40, card_height - 40),
            app_title,
            load_font(72),
            WHITE_TEXT_RGBA,
        )

    fitted = ImageOps.fit(
        src_img.convert("RGBA"),
        (card_width, card_height),
        method=Image.Resampling.LANCZOS,
    )

    # Rounded alpha mask
    mask_2x = Image.new("L", (card_width * 2, card_height * 2), 0)
    ImageDraw.Draw(mask_2x).rounded_rectangle(
        [0, 0, card_width * 2 - 1, card_height * 2 - 1],
        radius=radius * 2,
        fill=255,
    )
    mask = mask_2x.resize((card_width, card_height), Image.Resampling.LANCZOS)
    fitted.putalpha(mask)

    cw = card_width + shadow_pad * 2
    ch = card_height + shadow_pad * 2

    # Drop shadow
    shadow = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    ImageDraw.Draw(shadow).rounded_rectangle(
        [shadow_pad, shadow_pad + 10, shadow_pad + card_width - 1, shadow_pad + 10 + card_height - 1],
        radius=radius,
        fill=(0, 0, 0, 175),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=24))

    # Paste rounded OGP image
    shadow.alpha_composite(fitted, dest=(shadow_pad, shadow_pad))

    # Gold border on top
    border_2x = Image.new("RGBA", (card_width * 2, card_height * 2), (0, 0, 0, 0))
    ImageDraw.Draw(border_2x).rounded_rectangle(
        [0, 0, card_width * 2 - 1, card_height * 2 - 1],
        radius=radius * 2,
        outline=GOLD_BORDER_RGBA,
        width=border_width * 2,
    )
    border = border_2x.resize((card_width, card_height), Image.Resampling.LANCZOS)
    shadow.alpha_composite(border, dest=(shadow_pad, shadow_pad))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    shadow.save(str(output_path), format="PNG")
    return output_path, shadow_pad
