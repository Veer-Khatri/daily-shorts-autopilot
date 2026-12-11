"""2D vector animation renderer (Iconify SVGs + resvg_py + Pillow/NumPy -> FFmpeg pipe)."""

from __future__ import annotations

import io
import logging
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import requests
import resvg_py
from PIL import Image, ImageDraw, ImageFont

from src.script_gen import Scene
from src.tts import SceneTiming

logger = logging.getLogger(__name__)

ICONIFY_SEARCH_URL = "https://api.iconify.design/search"
ICONIFY_SVG_URL = "https://api.iconify.design/{prefix}/{name}.svg"
HTTP_HEADERS = {"User-Agent": "DailyShortsAutopilot/1.0 (https://github.com/Veer-Khatri/daily-shorts-autopilot)"}

PREFERRED_PREFIXES = "noto,twemoji,fluent-emoji-flat,openmoji"
SKIP_ICON_KEYWORDS = ("flag-", "regional-indicator", "keycap", "mahjong", "playing-card")
QUERY_SYNONYMS = {
    "grass": "sheaf-of-rice",
    "cellulose": "seedling",
    "fiber": "seedling",
    "stomach": "anatomical-heart",
    "digestion": "microbe",
    "nutrients": "sparkles",
}

# Rich Kurzgesagt-inspired & Sumi-e Ink Wash palettes: (bg_top, bg_bottom, accent, secondary, glow)
THEME_PALETTES: dict[str, tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]] = {
    "space": ((8, 10, 34), (30, 20, 72), (56, 189, 248), (168, 85, 247), (99, 102, 241)),
    "ocean": ((4, 24, 48), (10, 78, 108), (34, 211, 238), (16, 185, 129), (14, 165, 233)),
    "nature": ((10, 38, 32), (20, 83, 65), (52, 211, 153), (251, 191, 36), (16, 185, 129)),
    "science": ((11, 18, 38), (28, 42, 78), (56, 189, 248), (250, 204, 21), (59, 130, 246)),
    "history": ((28, 18, 12), (68, 42, 20), (245, 158, 11), (251, 191, 36), (217, 119, 6)),
    "body": ((34, 10, 28), (78, 18, 54), (251, 113, 133), (244, 63, 94), (236, 72, 153)),
    "tech": ((9, 14, 28), (22, 34, 58), (34, 211, 238), (129, 140, 248), (6, 182, 212)),
    "mystery": ((18, 8, 40), (48, 16, 98), (192, 132, 252), (244, 114, 182), (147, 51, 234)),
    # Traditional Sumi-e Ink Wash palettes
    "ink_parchment": ((240, 231, 212), (216, 200, 174), (185, 28, 28), (44, 42, 39), (255, 250, 240)),
    "ink_mist": ((228, 235, 239), (192, 206, 216), (45, 90, 96), (31, 41, 55), (245, 250, 255)),
    "ink_bamboo": ((231, 238, 224), (196, 210, 186), (63, 98, 18), (32, 40, 32), (244, 250, 238)),
    "ink_midnight": ((24, 28, 36), (44, 52, 66), (220, 38, 38), (241, 235, 220), (148, 163, 184)),
    "ink_sunset": ((242, 226, 202), (214, 182, 144), (180, 83, 9), (48, 32, 22), (255, 240, 214)),
}
LIGHT_INK_THEMES = {"ink_parchment", "ink_mist", "ink_bamboo", "ink_sunset"}

FALLBACK_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128">'
    '<circle cx="64" cy="64" r="52" fill="#38BDF8" opacity="0.25"/>'
    '<circle cx="64" cy="64" r="36" fill="#FBBF24"/>'
    '<circle cx="52" cy="52" r="10" fill="#FEF3C7" opacity="0.8"/>'
    "</svg>"
)


def _load_bold_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _fetch_iconify_svg(query: str, cache: dict[str, str]) -> str:
    """Fetch a clean 2D vector SVG from Iconify for the given query, ranking exact word matches first."""
    clean_q = (query or "sparkles").strip().lower()
    clean_q = QUERY_SYNONYMS.get(clean_q, clean_q)
    if clean_q in cache:
        return cache[clean_q]

    words = clean_q.split()
    probes = [clean_q]
    if len(words) > 1:
        probes.extend([words[-1], words[0]])
    probes.append("sparkles")

    for q in probes:
        q_slug = q.replace(" ", "-")
        try:
            resp = requests.get(
                ICONIFY_SEARCH_URL,
                headers=HTTP_HEADERS,
                params={"query": q, "prefixes": PREFERRED_PREFIXES, "limit": 12},
                timeout=8,
            )
            if not resp.ok:
                continue
            icons = resp.json().get("icons", [])
            pack_rank = {"noto": 0, "fluent-emoji-flat": 1, "twemoji": 2, "openmoji": 3}

            def score_icon(icon_id: str) -> tuple[int, int, int]:
                prefix, name = icon_id.split(":", 1)
                tokens = set(name.split("-"))
                exact = 0 if name == q_slug else (1 if all(w in tokens for w in q.split()) else 2)
                return (exact, pack_rank.get(prefix, 9), len(name))

            valid = [
                ic
                for ic in icons
                if ":" in ic and not any(bad in ic.lower() for bad in SKIP_ICON_KEYWORDS)
            ]
            valid.sort(key=score_icon)
            for icon_id in valid[:3]:
                prefix, name = icon_id.split(":", 1)
                svg_resp = requests.get(
                    ICONIFY_SVG_URL.format(prefix=prefix, name=name),
                    headers=HTTP_HEADERS,
                    timeout=8,
                )
                if svg_resp.ok and "<svg" in svg_resp.text:
                    cache[clean_q] = svg_resp.text
                    return svg_resp.text
        except Exception as exc:
            logger.debug("Iconify lookup failed for '%s': %s", q, exc)

    cache[clean_q] = FALLBACK_SVG
    return FALLBACK_SVG


def _rasterize_svg(svg_text: str, size: int) -> Image.Image:
    try:
        png_bytes = resvg_py.svg_to_bytes(svg_text, width=size, height=size)
        return Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    except Exception:
        png_bytes = resvg_py.svg_to_bytes(FALLBACK_SVG, width=size, height=size)
        return Image.open(io.BytesIO(png_bytes)).convert("RGBA")


def _make_gradient_backdrop(
    width: int,
    height: int,
    top_rgb: tuple[int, int, int],
    bot_rgb: tuple[int, int, int],
    glow_rgb: tuple[int, int, int],
    stage_y: int = 720,
    ink_paper: bool = False,
) -> Image.Image:
    """Create a smooth vertical gradient (or textured rice-paper scroll for ink wash) using NumPy."""
    y_ratio = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    top = np.array(top_rgb, dtype=np.float32)[None, None, :]
    bot = np.array(bot_rgb, dtype=np.float32)[None, None, :]
    bg = top * (1.0 - y_ratio) + bot * y_ratio

    yy, xx = np.ogrid[:height, :width]
    dist_sq = ((xx - width * 0.5) / (width * 0.55)) ** 2 + ((yy - stage_y) / (height * 0.28)) ** 2
    glow_mask = np.clip(1.0 - dist_sq, 0.0, 1.0) ** 2.2
    glow = np.array(glow_rgb, dtype=np.float32)[None, None, :]

    if ink_paper:
        # Subtle warm rice-paper fiber texture + soft tea-stained edge vignette
        rng = np.random.default_rng(7)
        grain = rng.normal(0.0, 4.5, size=(height // 2, width // 2, 1)).astype(np.float32)
        grain_full = np.repeat(np.repeat(grain, 2, axis=0), 2, axis=1)
        edge_dist = ((xx - width * 0.5) / (width * 0.62)) ** 2 + ((yy - height * 0.5) / (height * 0.58)) ** 2
        vignette = np.clip(edge_dist, 0.0, 1.4)[:, :, None] * 26.0
        bg = np.clip(bg + glow_mask[:, :, None] * glow * 0.16 + grain_full - vignette, 0, 255).astype(np.uint8)
    else:
        bg = np.clip(bg + glow_mask[:, :, None] * glow * 0.35, 0, 255).astype(np.uint8)
    return Image.fromarray(bg, mode="RGB")


def _spring_scale(t: float, duration: float = 0.45) -> float:
    """Smooth overshoot spring curve from 0.25 -> 1.08 -> 1.0."""
    if t <= 0:
        return 0.01
    if t >= duration:
        return 1.0
    p = t / duration
    return 1.0 - math.exp(-6.5 * p) * math.cos(7.5 * p) * 0.85


@dataclass
class _PreparedScene:
    scene: Scene
    timing: SceneTiming
    backdrop: Image.Image
    hero_sprite: Image.Image
    prop_sprites: List[Image.Image]
    accent: tuple[int, int, int]
    secondary: tuple[int, int, int]
    stars: List[Tuple[int, int, int, float]]


def _draw_theme_scenery(
    canvas: Image.Image,
    prep: _PreparedScene,
    local_t: float,
    width: int,
    height: int,
) -> None:
    """Draw animated vector background scenery (waves, stars, hills, orbital rings, particles)."""
    draw = ImageDraw.Draw(canvas, "RGBA")
    theme = prep.scene.visual_theme if prep.scene.visual_theme in THEME_PALETTES else "science"
    acc = prep.accent
    sec = prep.secondary

    if theme.startswith("ink_"):
        is_light = theme in LIGHT_INK_THEMES
        ink_col = (28, 27, 25) if is_light else (226, 232, 240)
        # Soft layered Sumi-e misty mountain silhouettes along lower horizon
        for layer, base_y, amp, alpha in (
            (0, 1520, 68, 22),
            (1, 1620, 52, 34),
            (2, 1730, 38, 52),
        ):
            pts = [(0, height)]
            for x in range(0, width + 50, 50):
                y = (
                    base_y
                    + math.sin(x * 0.0045 + layer * 1.9 + local_t * 0.12) * amp
                    + math.cos(x * 0.011 - layer) * (amp * 0.35)
                )
                pts.append((x, int(y)))
            pts.append((width, height))
            draw.polygon(pts, fill=(*ink_col, alpha))

        # Drifting translucent mist bands across background
        for i in range(3):
            mx = ((i * 460 + local_t * (22 + i * 7)) % (width + 420)) - 210
            my = 360 + i * 190
            draw.rounded_rectangle((mx, my, mx + 340, my + 48), radius=24, fill=(*ink_col, 14))

        # Floating ink motes / embers
        for bx, by, br, phase in prep.stars[:16]:
            cur_y = (by - local_t * (38 + br * 6)) % height
            cur_x = bx + math.sin(local_t * 1.4 + phase) * 16
            alpha = int(38 + 45 * (0.5 + 0.5 * math.sin(local_t * 1.8 + phase)))
            mote_col = acc if (phase > 4.2) else ink_col
            draw.ellipse((cur_x - br, cur_y - br, cur_x + br, cur_y + br), fill=(*mote_col, alpha))

        # Soft charcoal wash strip behind caption zone on light paper so white+gold captions stay high-contrast
        if is_light:
            draw.rounded_rectangle((44, 1385, width - 44, 1585), radius=36, fill=(24, 22, 20, 155))
        return

    if theme == "space" or theme == "mystery":
        # Twinkling starfield
        for sx, sy, sr, phase in prep.stars:
            alpha = int(110 + 130 * (0.5 + 0.5 * math.sin(local_t * 2.5 + phase)))
            draw.ellipse((sx - sr, sy - sr, sx + sr, sy + sr), fill=(255, 255, 255, alpha))
        # Animated pulsing orbital rings behind hero
        for idx, rad in enumerate((290, 370)):
            pulse = math.sin(local_t * 1.4 + idx) * 8
            r = rad + pulse
            bbox = (540 - r, 730 - r, 540 + r, 730 + r)
            draw.ellipse(bbox, outline=(*acc, 55 - idx * 15), width=3)
            # Orbiting dot on ring
            ang = local_t * (0.9 if idx == 0 else -0.6) + idx * 2.0
            dx = 540 + r * math.cos(ang)
            dy = 730 + r * math.sin(ang)
            draw.ellipse((dx - 8, dy - 8, dx + 8, dy + 8), fill=(*sec, 200))

    elif theme == "ocean":
        # 3 layered smooth sine-wave ocean currents at bottom
        for layer, base_y, amp, speed, alpha in (
            (0, 1520, 26, 1.5, 55),
            (1, 1610, 32, -1.1, 75),
            (2, 1710, 22, 1.9, 95),
        ):
            pts = [(0, height)]
            for x in range(0, width + 40, 40):
                y = base_y + math.sin(x * 0.008 + local_t * speed + layer) * amp
                pts.append((x, int(y)))
            pts.append((width, height))
            draw.polygon(pts, fill=(*acc, alpha))
        # Rising bubbles
        for bx, by, br, phase in prep.stars[:14]:
            cur_y = (by - local_t * (90 + br * 12)) % height
            cur_x = bx + math.sin(local_t * 2.0 + phase) * 14
            draw.ellipse((cur_x - br, cur_y - br, cur_x + br, cur_y + br), outline=(255, 255, 255, 90), width=2)

    elif theme == "nature":
        # Soft glowing sun in top-right sky
        sun_r = 120 + math.sin(local_t * 1.5) * 8
        draw.ellipse((920 - sun_r, 280 - sun_r, 920 + sun_r, 280 + sun_r), fill=(*sec, 35))
        draw.ellipse((920 - 62, 280 - 62, 920 + 62, 280 + 62), fill=(*sec, 95))
        # Subtle dark-emerald rolling hills at bottom (high contrast behind captions)
        for layer, base_y, amp, col in (
            (0, 1600, 48, (*acc, 35)),
            (1, 1710, 40, (*acc, 55)),
        ):
            pts = [(0, height)]
            for x in range(0, width + 60, 60):
                y = base_y + math.sin(x * 0.004 + layer * 1.6 + local_t * 0.25) * amp
                pts.append((x, int(y)))
            pts.append((width, height))
            draw.polygon(pts, fill=col)
        # Soft translucent drifting vector clouds
        for i in range(3):
            cx = ((i * 420 + local_t * (28 + i * 10)) % (width + 260)) - 130
            cy = 340 + i * 110
            draw.rounded_rectangle((cx, cy, cx + 180, cy + 52), radius=26, fill=(255, 255, 255, 24))

    else:
        # Science / Tech / Body / History: rotating halo rings + rising geometric particles
        for idx, rad in enumerate((260, 340, 420)):
            r = rad + math.sin(local_t * 1.8 + idx) * 6
            draw.ellipse((540 - r, 730 - r, 540 + r, 730 + r), outline=(*acc, 48 - idx * 10), width=2)
        for bx, by, br, phase in prep.stars[:16]:
            cur_y = (by - local_t * (55 + br * 8)) % height
            alpha = int(60 + 70 * (0.5 + 0.5 * math.sin(local_t * 2 + phase)))
            draw.ellipse((bx - br, cur_y - br, bx + br, cur_y + br), fill=(*sec, alpha))


def _paste_centered_scaled(
    canvas: Image.Image,
    sprite: Image.Image,
    cx: float,
    cy: float,
    scale: float,
    angle_deg: float = 0.0,
) -> None:
    if scale <= 0.02:
        return
    w = max(4, int(round(sprite.width * scale)))
    h = max(4, int(round(sprite.height * scale)))
    img = sprite.resize((w, h), Image.Resampling.BILINEAR)
    if abs(angle_deg) > 0.3:
        img = img.rotate(angle_deg, resample=Image.Resampling.BILINEAR, expand=True)
    x = int(round(cx - img.width / 2))
    y = int(round(cy - img.height / 2))
    canvas.paste(img, (x, y), img)


def render_2d_animation_track(
    scenes: list[Scene],
    scene_timings: list[SceneTiming],
    output_visual_mp4: Path,
    ffmpeg_exe: str,
    width: int = 1080,
    height: int = 1920,
    fps: int = 30,
) -> Path:
    """Render all scenes as smooth 2D animated vector graphics piped directly into FFmpeg."""
    if len(scenes) != len(scene_timings):
        raise ValueError("scenes and scene_timings lengths must match.")

    svg_cache: dict[str, str] = {}
    prepared: list[_PreparedScene] = []
    rng = np.random.default_rng(42)

    badge_font = _load_bold_font(40)

    for scene, timing in zip(scenes, scene_timings):
        theme = scene.visual_theme if scene.visual_theme in THEME_PALETTES else "science"
        top_rgb, bot_rgb, accent, secondary, glow = THEME_PALETTES[theme]

        backdrop = _make_gradient_backdrop(width, height, top_rgb, bot_rgb, glow, ink_paper=theme.startswith("ink_"))
        if (scene.foreground_svg or "").strip():
            hero_sprite = _rasterize_svg(scene.foreground_svg, 840)
            prop_sprites: list[Image.Image] = []
        else:
            hero_svg = _fetch_iconify_svg(scene.primary_icon or scene.pexels_query, svg_cache)
            hero_sprite = _rasterize_svg(hero_svg, 460)
            prop_sprites = []
            for prop_q in (scene.secondary_icons or ["sparkles", "star"])[:3]:
                prop_svg = _fetch_iconify_svg(prop_q, svg_cache)
                prop_sprites.append(_rasterize_svg(prop_svg, 150))

        stars = [
            (
                int(rng.integers(40, width - 40)),
                int(rng.integers(100, height - 200)),
                int(rng.integers(2, 7)),
                float(rng.uniform(0, 6.28)),
            )
            for _ in range(28)
        ]

        prepared.append(
            _PreparedScene(
                scene=scene,
                timing=timing,
                backdrop=backdrop,
                hero_sprite=hero_sprite,
                prop_sprites=prop_sprites,
                accent=accent,
                secondary=secondary,
                stars=stars,
            )
        )

    total_duration = scene_timings[-1].end
    total_frames = max(1, int(round(total_duration * fps)))

    output_visual_mp4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_log = output_visual_mp4.with_suffix(".ffmpeg.log")
    cmd = [
        ffmpeg_exe,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        str(output_visual_mp4),
    ]
    log_fh = ffmpeg_log.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=log_fh)
    assert proc.stdin is not None

    prop_offsets = [
        (-280, -210),
        (285, -180),
        (270, 200),
    ]

    scene_idx = 0
    try:
        for frame_idx in range(total_frames):
            t = frame_idx / fps
            while scene_idx + 1 < len(prepared) and t >= prepared[scene_idx].timing.end:
                scene_idx += 1
            prep = prepared[scene_idx]
            local_t = max(0.0, t - prep.timing.start)

            canvas = prep.backdrop.copy()
            _draw_theme_scenery(canvas, prep, local_t, width, height)

            # Soft shadow under hero (sized cleanly for custom 840px scene vs fallback icon)
            draw = ImageDraw.Draw(canvas, "RGBA")
            if prep.hero_sprite.width >= 700:
                draw.ellipse((280, 1130, 800, 1175), fill=(0, 0, 0, 75))
            else:
                draw.ellipse((380, 965, 700, 1015), fill=(0, 0, 0, 75))

            # Hero sprite with spring pop-in + continuous motion
            pop = _spring_scale(local_t, 0.45)
            motion = prep.scene.motion_style
            hx, hy, hscale, hrot = 540.0, 730.0, pop, 0.0
            if motion == "pulse":
                hscale *= 1.0 + 0.06 * math.sin(local_t * 4.5)
            elif motion == "bounce":
                hy -= abs(math.sin(local_t * 3.8)) * 45
                hrot = math.sin(local_t * 3.8) * 4.0
            elif motion == "glide":
                hx += math.sin(local_t * 1.8) * 55
                hy += math.sin(local_t * 2.6) * 14
            elif motion == "orbit":
                hx += math.cos(local_t * 1.8) * 32
                hy += math.sin(local_t * 1.8) * 24
            else:  # float
                hy += math.sin(local_t * 2.4) * 20
                hrot = math.sin(local_t * 1.6) * 3.5

            _paste_centered_scaled(canvas, prep.hero_sprite, hx, hy, hscale, hrot)

            # Staggered animated supporting 2D props
            for p_idx, prop_sprite in enumerate(prep.prop_sprites):
                delay = 0.2 + p_idx * 0.22
                if local_t <= delay:
                    continue
                p_scale = _spring_scale(local_t - delay, 0.35)
                ox, oy = prop_offsets[p_idx % len(prop_offsets)]
                px = 540.0 + ox + math.cos(local_t * 1.4 + p_idx) * 14
                py = 730.0 + oy + math.sin(local_t * 2.2 + p_idx * 1.5) * 18
                prot = math.sin(local_t * 1.8 + p_idx) * 8.0
                _paste_centered_scaled(canvas, prop_sprite, px, py, p_scale, prot)

            # Callout badge pill near top (traditional vermilion seal style for ink wash)
            badge = (prep.scene.callout_badge or "").strip()
            if badge:
                badge_alpha = int(255 * min(1.0, local_t / 0.25))
                tw = int(draw.textlength(badge, font=badge_font))
                pw = max(220, tw + 70)
                px0 = (width - pw) // 2
                py0 = 185 - int(18 * (1.0 - min(1.0, local_t / 0.25)))
                is_light_ink = prep.scene.visual_theme in LIGHT_INK_THEMES
                badge_fill = (28, 25, 23, int(badge_alpha * 0.88)) if is_light_ink else (10, 15, 30, int(badge_alpha * 0.78))
                badge_radius = 12 if prep.scene.visual_theme.startswith("ink_") else 37
                draw.rounded_rectangle(
                    (px0, py0, px0 + pw, py0 + 74),
                    radius=badge_radius,
                    fill=badge_fill,
                    outline=(*prep.accent, badge_alpha),
                    width=4,
                )
                draw.text(
                    (width // 2, py0 + 37),
                    badge,
                    font=badge_font,
                    fill=(255, 255, 255, badge_alpha),
                    anchor="mm",
                )

            # Top retention progress bar
            prog = min(1.0, max(0.0, t / max(0.1, total_duration)))
            track_col = (28, 27, 25, 55) if prep.scene.visual_theme in LIGHT_INK_THEMES else (255, 255, 255, 45)
            draw.rounded_rectangle((48, 42, width - 48, 54), radius=6, fill=track_col)
            fill_x = 48 + int((width - 96) * prog)
            if fill_x > 54:
                draw.rounded_rectangle((48, 42, fill_x, 54), radius=6, fill=(*prep.accent, 235))

            proc.stdin.write(canvas.tobytes())

        proc.stdin.close()
        ret = proc.wait(timeout=180)
        log_fh.close()
        if ret != 0:
            err_txt = ffmpeg_log.read_text(encoding="utf-8", errors="ignore")[-1500:]
            raise RuntimeError(f"FFmpeg 2D animation pipe failed (code {ret}): {err_txt}")
    except Exception as exc:
        err_tail = ""
        try:
            proc.kill()
            log_fh.close()
            if ffmpeg_log.exists():
                err_tail = ffmpeg_log.read_text(encoding="utf-8", errors="ignore")[-1200:]
        except Exception:
            pass
        raise RuntimeError(f"2D animation render failed: {exc}\n{err_tail}") from exc

    return output_visual_mp4
