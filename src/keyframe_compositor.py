"""Keyframe Compositor: animates reusable character & background keyframes into 1080x1920 MP4."""

from __future__ import annotations

import io
import logging
import math
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import resvg_py
from PIL import Image, ImageDraw, ImageFont

from src.script_gen import Scene
from src.tts import SceneTiming

logger = logging.getLogger(__name__)
VALID_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".svg")


def _load_bold_font(project_root: Path, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        project_root / "assets" / "fonts" / "Montserrat-ExtraBold.ttf",
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        Path("C:/Windows/Fonts/arialbd.ttf"),
    ]
    for path in candidates:
        if path.exists():
            try:
                return ImageFont.truetype(str(path), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _find_keyframe_file(folder: Path, key: str) -> Optional[Path]:
    for ext in VALID_EXTS:
        p = folder / f"{key}{ext}"
        if p.exists():
            return p
    # Fallback to first available asset in folder
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() in VALID_EXTS:
            return p
    return None


def _load_background_plate(path: Path, width: int, height: int, pad: int = 90) -> Image.Image:
    """Load background keyframe (.svg or image) scaled to cover (width+pad) x (height+pad) for smooth camera pan/zoom."""
    target_w = width + pad
    target_h = height + pad
    if path.suffix.lower() == ".svg":
        svg_text = path.read_text(encoding="utf-8")
        png_bytes = resvg_py.svg_to_bytes(svg_text, width=target_w, height=target_h)
        return Image.open(io.BytesIO(png_bytes)).convert("RGB")

    img = Image.open(path).convert("RGB")
    scale = max(target_w / img.width, target_h / img.height)
    nw = int(round(img.width * scale))
    nh = int(round(img.height * scale))
    resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
    x0 = max(0, (nw - target_w) // 2)
    y0 = max(0, (nh - target_h) // 2)
    return resized.crop((x0, y0, x0 + target_w, y0 + target_h))


def _load_character_sprite(path: Path, max_w: int = 620, max_h: int = 740) -> Image.Image:
    """Load character keyframe (.svg or transparent PNG) scaled cleanly."""
    if path.suffix.lower() == ".svg":
        svg_text = path.read_text(encoding="utf-8")
        png_bytes = resvg_py.svg_to_bytes(svg_text, width=max_w, height=max_h)
        return Image.open(io.BytesIO(png_bytes)).convert("RGBA")

    img = Image.open(path).convert("RGBA")
    scale = min(max_w / img.width, max_h / img.height)
    return img.resize((max(4, int(round(img.width * scale))), max(4, int(round(img.height * scale)))), Image.Resampling.LANCZOS)


def _spring_scale(t: float, duration: float = 0.35) -> float:
    if t <= 0:
        return 0.72
    if t >= duration:
        return 1.0
    p = t / duration
    return 1.0 - math.exp(-7.0 * p) * math.cos(6.5 * p) * 0.25


def crop_camera_motion(
    bg_plate: Image.Image,
    motion: str,
    progress: float,
    width: int,
    height: int,
    pad: int,
) -> Image.Image:
    """Return a width x height camera-moved RGB crop from an oversized background plate."""
    p = min(1.0, max(0.0, progress))
    m = (motion or "push_in").lower()
    if m == "pan_left":
        cx0 = int(round((1.0 - p) * pad))
        cy0 = pad // 2
        return bg_plate.crop((cx0, cy0, cx0 + width, cy0 + height))
    if m == "pan_right":
        cx0 = int(round(p * pad))
        cy0 = pad // 2
        return bg_plate.crop((cx0, cy0, cx0 + width, cy0 + height))
    if m == "pull_out":
        inset = int(round((1.0 - p) * (pad // 2)))
        return bg_plate.crop((inset, inset, bg_plate.width - inset, bg_plate.height - inset)).resize(
            (width, height), Image.Resampling.BILINEAR
        )
    inset = int(round(p * (pad // 2)))
    return bg_plate.crop((inset, inset, bg_plate.width - inset, bg_plate.height - inset)).resize(
        (width, height), Image.Resampling.BILINEAR
    )


def draw_shorts_chrome(
    draw: ImageDraw.ImageDraw,
    width: int,
    t: float,
    total_duration: float,
    badge: str = "",
    badge_font: ImageFont.FreeTypeFont | ImageFont.ImageFont | None = None,
    badge_alpha_p: float = 1.0,
) -> None:
    """Draw the caption backdrop band, optional callout badge pill, and top progress bar."""
    draw.rounded_rectangle((48, 1385, width - 48, 1585), radius=34, fill=(8, 10, 18, 150))

    if badge and badge_font is not None:
        b_alpha = int(255 * min(1.0, max(0.0, badge_alpha_p)))
        tw = int(draw.textlength(badge, font=badge_font))
        pw = max(220, tw + 70)
        px0 = (width - pw) // 2
        py0 = 185 - int(14 * (1.0 - min(1.0, max(0.0, badge_alpha_p))))
        draw.rounded_rectangle(
            (px0, py0, px0 + pw, py0 + 74),
            radius=37,
            fill=(15, 23, 42, int(b_alpha * 0.85)),
            outline=(250, 204, 21, b_alpha),
            width=4,
        )
        draw.text((width // 2, py0 + 37), badge, font=badge_font, fill=(255, 255, 255, b_alpha), anchor="mm")

    prog = min(1.0, max(0.0, t / max(0.1, total_duration)))
    draw.rounded_rectangle((48, 42, width - 48, 54), radius=6, fill=(255, 255, 255, 50))
    fill_x = 48 + int((width - 96) * prog)
    if fill_x > 54:
        draw.rounded_rectangle((48, 42, fill_x, 54), radius=6, fill=(250, 204, 21, 240))


def render_keyframe_video(
    scenes: list[Scene],
    scene_timings: list[SceneTiming],
    output_visual_mp4: Path,
    ffmpeg_exe: str,
    project_root: Path,
    width: int = 1080,
    height: int = 1920,
    fps: int = 30,
) -> Path:
    """Render scenes by animating reusable background & character keyframes piped straight to FFmpeg."""
    if len(scenes) != len(scene_timings):
        raise ValueError("scenes and scene_timings lengths must match.")

    keyframes_dir = project_root / "assets" / "keyframes"
    char_dir = keyframes_dir / "characters"
    bg_dir = keyframes_dir / "backgrounds"

    bg_cache: Dict[str, Image.Image] = {}
    char_cache: Dict[str, Image.Image] = {}
    pad = 96

    for s in scenes:
        b_key = s.background_keyframe or "midnight_study"
        if b_key not in bg_cache:
            b_path = _find_keyframe_file(bg_dir, b_key)
            if not b_path:
                raise RuntimeError(f"No background keyframes found in {bg_dir}")
            bg_cache[b_key] = _load_background_plate(b_path, width, height, pad=pad)

        c_key = s.character_keyframe or "host_curious"
        if c_key not in char_cache:
            c_path = _find_keyframe_file(char_dir, c_key)
            if not c_path:
                raise RuntimeError(f"No character keyframes found in {char_dir}")
            char_cache[c_key] = _load_character_sprite(c_path, max_w=640, max_h=760)

    badge_font = _load_bold_font(project_root, 38)
    rng = np.random.default_rng(19)
    motes: List[Tuple[int, int, int, float]] = [
        (int(rng.integers(30, width - 30)), int(rng.integers(80, height - 200)), int(rng.integers(2, 6)), float(rng.uniform(0, 6.28)))
        for _ in range(26)
    ]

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

    scene_idx = 0
    try:
        for frame_idx in range(total_frames):
            t = frame_idx / fps
            while scene_idx + 1 < len(scenes) and t >= scene_timings[scene_idx].end:
                scene_idx += 1

            scene = scenes[scene_idx]
            timing = scene_timings[scene_idx]
            local_t = max(0.0, t - timing.start)
            scene_p = min(1.0, local_t / max(0.5, timing.duration))

            bg_plate = bg_cache[scene.background_keyframe or "midnight_study"]
            canvas = crop_camera_motion(bg_plate, scene.motion_style or "push_in", scene_p, width, height, pad)

            draw = ImageDraw.Draw(canvas, "RGBA")

            # Subtle floating ambient dust motes
            for mx, my, mr, phase in motes:
                cy_m = (my - t * (32 + mr * 7)) % height
                cx_m = mx + math.sin(t * 1.5 + phase) * 14
                alpha = int(55 + 65 * (0.5 + 0.5 * math.sin(t * 2.2 + phase)))
                draw.ellipse((cx_m - mr, cy_m - mr, cx_m + mr, cy_m + mr), fill=(253, 224, 71, alpha))

            # Character Keyframe with spring entrance on pose change + natural breathing bob
            pose_changed = scene_idx == 0 or (scene.character_keyframe != scenes[scene_idx - 1].character_keyframe)
            pop = _spring_scale(local_t, 0.35) if pose_changed else 1.0
            bob_y = math.sin(t * 2.8) * 10.0
            breathe = 1.0 + 0.015 * math.sin(t * 3.2)
            char_sprite = char_cache[scene.character_keyframe or "host_curious"]

            # Soft shadow under character on desk/floor
            draw.ellipse((310, 1145, 770, 1195), fill=(0, 0, 0, 110))

            cw = max(4, int(round(char_sprite.width * pop * breathe)))
            ch = max(4, int(round(char_sprite.height * pop * breathe)))
            c_resized = char_sprite.resize((cw, ch), Image.Resampling.BILINEAR)
            cx = (width - cw) // 2
            cy = int(round(810 - ch / 2 + bob_y))
            canvas.paste(c_resized, (cx, cy), c_resized)

            draw_shorts_chrome(
                draw,
                width=width,
                t=t,
                total_duration=total_duration,
                badge=(scene.callout_badge or "").strip(),
                badge_font=badge_font,
                badge_alpha_p=local_t / 0.22,
            )

            proc.stdin.write(canvas.tobytes())

        proc.stdin.close()
        ret = proc.wait(timeout=180)
        log_fh.close()
        if ret != 0:
            err_txt = ffmpeg_log.read_text(encoding="utf-8", errors="ignore")[-1500:]
            raise RuntimeError(f"FFmpeg keyframe pipe failed (code {ret}): {err_txt}")
    except Exception as exc:
        err_tail = ""
        try:
            proc.kill()
            log_fh.close()
            if ffmpeg_log.exists():
                err_tail = ffmpeg_log.read_text(encoding="utf-8", errors="ignore")[-1200:]
        except Exception:
            pass
        raise RuntimeError(f"Keyframe render failed: {exc}\n{err_tail}") from exc

    return output_visual_mp4
