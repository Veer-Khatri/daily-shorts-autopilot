"""2D Word Roll Generator: turns every main spoken word into a 2D image and stitches them cleanly."""

from __future__ import annotations

import io
import logging
import math
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import requests
import resvg_py
from PIL import Image, ImageDraw, ImageOps
from pydantic import BaseModel, Field

from src.keyframe_compositor import (
    _find_keyframe_file,
    _load_background_plate,
    _load_bold_font,
    _load_character_sprite,
    _spring_scale,
    crop_camera_motion,
    draw_shorts_chrome,
)
from src.plugins.keyframe_director import ALLOWED_MOTIONS, discover_keyframes
from src.plugins.llm import call_gemini_structured
from src.script_gen import Scene
from src.tts import SceneTiming, WordTiming

logger = logging.getLogger(__name__)

ICONIFY_SEARCH_URL = "https://api.iconify.design/search"
ICONIFY_SVG_URL = "https://api.iconify.design/{prefix}/{name}.svg"
PIXABAY_IMAGE_API_URL = "https://pixabay.com/api/"
HTTP_HEADERS = {"User-Agent": "DailyShortsAutopilot/1.0 (https://github.com/Veer-Khatri/daily-shorts-autopilot)"}
PREFERRED_PREFIXES = "noto,fluent-emoji-flat,twemoji,openmoji"
SKIP_ICON_KEYWORDS = ("flag-", "regional-indicator", "keycap", "mahjong", "playing-card", "button", "squared-")

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by", "can", "could",
    "did", "do", "does", "done", "each", "even", "every", "for", "from", "get", "got", "had",
    "has", "have", "he", "her", "here", "him", "his", "how", "i", "if", "in", "into", "is",
    "it", "its", "just", "like", "may", "me", "more", "most", "my", "no", "not", "now", "of",
    "on", "one", "only", "or", "our", "out", "over", "she", "so", "some", "still", "than",
    "that", "the", "their", "them", "then", "there", "these", "they", "this", "those", "to",
    "too", "up", "us", "very", "was", "we", "were", "what", "when", "where", "which", "while",
    "who", "why", "will", "with", "would", "you", "your",
}

SYNONYM_QUERIES = {
    "stomachs": ["cow", "anatomy", "apple"],
    "stomach": ["apple", "anatomy"],
    "grass": ["sheaf-of-rice", "seedling", "herb"],
    "riddle": ["question-mark", "magnifying-glass", "key"],
    "secret": ["locked", "key", "sparkles"],
    "mystery": ["magnifying-glass", "crescent-moon", "candle"],
    "clue": ["magnifying-glass", "key", "footprint"],
    "answer": ["light-bulb", "sparkles", "check-mark"],
    "swim": ["ocean-wave", "fish", "whale"],
    "midnight": ["crescent-moon", "clock", "stars"],
}

FALLBACK_CARD_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">'
    '<circle cx="128" cy="128" r="96" fill="#1E293B" stroke="#FACC15" stroke-width="8"/>'
    '<circle cx="114" cy="114" r="46" fill="#0EA5E9" fill-opacity="0.28" stroke="#FACC15" stroke-width="10"/>'
    '<line x1="148" y1="148" x2="188" y2="188" stroke="#FACC15" stroke-width="14" stroke-linecap="round"/>'
    '<circle cx="96" cy="96" r="12" fill="#FEF08A" opacity="0.85"/>'
    "</svg>"
)


@dataclass(frozen=True)
class WordBeat:
    """Visual beat synced to a main spoken word in the voiceover."""

    word_index: int
    main_word: str
    start: float
    end: float
    visual_type: str  # "character" | "illustration"
    character_keyframe: str
    background_keyframe: str
    visual_queries: Tuple[str, ...]
    motion_style: str


class WordBeatSpec(BaseModel):
    word_index: int = Field(description="Exact 0-based index into the provided word list.")
    main_word: str = Field(description="1-2 uppercase words to display as the visual beat badge.")
    visual_type: str = Field(description="'character' for host emotion/hook/reveal, or 'illustration' for a visual object/concept.")
    character_keyframe: str = Field(description="Exact character keyframe ID.")
    background_keyframe: str = Field(description="Exact background keyframe ID.")
    visual_queries: List[str] = Field(description="2-3 concrete 1-2 word English visual nouns for 2D artwork lookup.")
    motion_style: str = Field(description="One of: push_in, pull_out, pan_left, pan_right.")


class WordBeatPlan(BaseModel):
    beats: List[WordBeatSpec]


def _clean_token(text: str) -> str:
    return re.sub(r"[^a-z0-9\- ]+", "", (text or "").lower()).strip()


def _scene_for_time(t: float, scenes: list[Scene], scene_timings: list[SceneTiming]) -> Scene:
    for idx, st in enumerate(scene_timings):
        if t < st.end or idx == len(scene_timings) - 1:
            return scenes[min(idx, len(scenes) - 1)]
    return scenes[-1]


def _finalize_beat_specs(
    specs: list[WordBeatSpec],
    words: list[WordTiming],
    scenes: list[Scene],
    scene_timings: list[SceneTiming],
    chars: dict[str, str],
    bgs: dict[str, str],
    min_beat_gap: float = 0.65,
) -> list[WordBeat]:
    if not words:
        return []

    total_duration = scene_timings[-1].end if scene_timings else max(1.0, words[-1].end)
    default_char = next(iter(chars), "host_curious")
    default_bg = next(iter(bgs), "midnight_study")

    ordered = sorted(specs, key=lambda b: b.word_index)
    selected: list[WordBeatSpec] = []
    last_t = -999.0

    for item in ordered:
        w_idx = max(0, min(len(words) - 1, item.word_index))
        w_start = 0.0 if not selected else max(0.0, words[w_idx].start)
        if selected and w_start - last_t < min_beat_gap:
            continue
        selected.append(item.model_copy(update={"word_index": w_idx}))
        last_t = w_start

    if not selected:
        return _fallback_word_beats(words, scenes, scene_timings, chars, bgs)

    if selected[0].word_index != 0:
        first_scene = scenes[0]
        selected.insert(
            0,
            WordBeatSpec(
                word_index=0,
                main_word=_clean_token(words[0].text).upper() or "LOOK",
                visual_type="character",
                character_keyframe=first_scene.character_keyframe or default_char,
                background_keyframe=first_scene.background_keyframe or default_bg,
                visual_queries=[_clean_token(words[0].text) or "sparkles"],
                motion_style="push_in",
            ),
        )

    beats: list[WordBeat] = []
    for i, item in enumerate(selected):
        start = 0.0 if i == 0 else max(0.0, words[item.word_index].start)
        end = total_duration if i == len(selected) - 1 else max(start + 0.4, words[selected[i + 1].word_index].start)
        if i == len(selected) - 1:
            end = max(start + 0.4, total_duration)

        scene = _scene_for_time(start, scenes, scene_timings)
        c_key = item.character_keyframe if item.character_keyframe in chars else (scene.character_keyframe if scene.character_keyframe in chars else default_char)
        b_key = item.background_keyframe if item.background_keyframe in bgs else (scene.background_keyframe if scene.background_keyframe in bgs else default_bg)
        v_type = "character" if item.visual_type.strip().lower() == "character" else "illustration"
        motion = item.motion_style.strip().lower()
        if motion not in ALLOWED_MOTIONS:
            motion = ("push_in", "pull_out", "pan_left", "pan_right")[i % 4]

        queries = tuple(q.strip().lower() for q in item.visual_queries if q and q.strip())
        if not queries:
            tok = _clean_token(words[item.word_index].text) or "sparkles"
            queries = (tok,)

        label = (item.main_word or words[item.word_index].text).strip().upper()[:22]
        beats.append(
            WordBeat(
                word_index=item.word_index,
                main_word=label,
                start=start,
                end=end,
                visual_type=v_type,
                character_keyframe=c_key,
                background_keyframe=b_key,
                visual_queries=queries,
                motion_style=motion,
            )
        )

    # Guarantee strictly contiguous coverage up to total_duration
    fixed: list[WordBeat] = []
    for i, b in enumerate(beats):
        nxt_start = total_duration if i == len(beats) - 1 else beats[i + 1].start
        fixed.append(
            WordBeat(
                word_index=b.word_index,
                main_word=b.main_word,
                start=b.start,
                end=max(b.start + 0.35, nxt_start),
                visual_type=b.visual_type,
                character_keyframe=b.character_keyframe,
                background_keyframe=b.background_keyframe,
                visual_queries=b.visual_queries,
                motion_style=b.motion_style,
            )
        )
    return fixed


def _fallback_word_beats(
    words: list[WordTiming],
    scenes: list[Scene],
    scene_timings: list[SceneTiming],
    chars: dict[str, str],
    bgs: dict[str, str],
) -> list[WordBeat]:
    if not words:
        return []

    default_char = next(iter(chars), "host_curious")
    default_bg = next(iter(bgs), "midnight_study")
    specs: list[WordBeatSpec] = []
    last_t = -999.0

    for idx, wt in enumerate(words):
        tok = _clean_token(wt.text)
        if idx > 0 and (wt.start - last_t < 0.85 or tok in STOP_WORDS or len(tok) < 3):
            continue
        sc = _scene_for_time(wt.start, scenes, scene_timings)
        is_char = idx == 0 or (len(specs) % 4 == 0)
        q_list = SYNONYM_QUERIES.get(tok, [tok or "sparkles"])
        specs.append(
            WordBeatSpec(
                word_index=idx,
                main_word=(tok or "LOOK").upper(),
                visual_type="character" if is_char else "illustration",
                character_keyframe=sc.character_keyframe if sc.character_keyframe in chars else default_char,
                background_keyframe=sc.background_keyframe if sc.background_keyframe in bgs else default_bg,
                visual_queries=q_list,
                motion_style=("push_in", "pan_left", "pull_out", "pan_right")[len(specs) % 4],
            )
        )
        last_t = wt.start

    return _finalize_beat_specs(specs, words, scenes, scene_timings, chars, bgs, min_beat_gap=0.75)


def plan_word_beats(
    scenes: list[Scene],
    scene_timings: list[SceneTiming],
    words: list[WordTiming],
    project_root: Path,
    api_key: str = "",
    preferred_model: str = "gemini-3.5-flash-lite",
) -> list[WordBeat]:
    """Break voiceover narration into main-word visual beats aligned to exact WordTiming timestamps."""
    keyframes_dir = project_root / "assets" / "keyframes"
    chars, bgs = discover_keyframes(keyframes_dir)
    if not words:
        return []

    if not api_key:
        return _fallback_word_beats(words, scenes, scene_timings, chars, bgs)

    indexed_words = " ".join(f"[{i}:{w.text}@{w.start:.2f}s]" for i, w in enumerate(words))
    char_lines = "\n".join(f"- {k}: {v}" for k, v in chars.items())
    bg_lines = "\n".join(f"- {k}: {v}" for k, v in bgs.items())
    total_dur = scene_timings[-1].end if scene_timings else words[-1].end
    target_min = max(6, min(14, int(round(total_dur / 2.2))))
    target_max = max(target_min + 2, min(24, int(round(total_dur / 1.1))))

    prompt = f"""Turn this spoken short-video transcript into a fast-paced 2D Word Roll storyboard.
For EVERY main content word or visual concept, emit a beat synced to its exact spoken [index:word@time] so a dedicated 2D image appears as each main word is spoken!

INDEXED SPOKEN WORDS:
{indexed_words}

AVAILABLE CHARACTER KEYFRAMES (for hook, emotion, question, twist, reveal beats):
{char_lines}

AVAILABLE BACKGROUND KEYFRAMES (keep setting cohesive):
{bg_lines}

RULES:
- Emit {target_min} to {target_max} beats ordered by `word_index` (always start at `word_index: 0`).
- Space beats at least ~0.75 seconds apart (skip filler words like 'the', 'a', 'is', 'and', 'to', 'of').
- Use `visual_type: "character"` for ~25-35% of beats (opening hook, curiosity, surprise/twist, final reveal) and `visual_type: "illustration"` for concrete objects, animals, numbers, actions, and clues.
- For `visual_queries`, provide 2-3 simple, literal 1-word English nouns for flat-vector/illustration search (e.g., ["octopus", "ocean"], ["locked", "padlock"], ["candle", "flame"], ["brain", "lightbulb"]). NEVER use abstract adjectives.
- For `main_word`, write 1-2 bold UPPERCASE words matching that moment (never spoil a riddle's final answer early!).
"""

    try:
        plan = call_gemini_structured(
            api_key=api_key,
            prompt=prompt,
            schema_cls=WordBeatPlan,
            preferred_model=preferred_model or "gemini-3.5-flash-lite",
            fallback_model="gemini-3.5-flash-lite",
        )
        if plan.beats:
            return _finalize_beat_specs(plan.beats, words, scenes, scene_timings, chars, bgs)
    except Exception as exc:
        logger.warning("Gemini WordBeat planning failed (%s); using deterministic keyword fallback.", exc)

    return _fallback_word_beats(words, scenes, scene_timings, chars, bgs)


def _search_iconify_image(queries: Tuple[str, ...], cache: Dict[str, Image.Image], size: int = 540) -> Optional[Image.Image]:
    probes: list[str] = []
    for raw in queries:
        tok = _clean_token(raw)
        if not tok:
            continue
        for syn in SYNONYM_QUERIES.get(tok, [tok]):
            if syn not in probes:
                probes.append(syn)
        if tok not in probes:
            probes.append(tok)

    for q in probes:
        if q in cache:
            return cache[q]
        q_slug = q.replace(" ", "-")
        q_tokens = set(q.split())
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

            candidates: list[tuple[tuple[int, int, int], str]] = []
            for ic in icons:
                if ":" not in ic or any(bad in ic.lower() for bad in SKIP_ICON_KEYWORDS):
                    continue
                prefix, name = ic.split(":", 1)
                tokens = set(name.split("-"))
                if name == q_slug:
                    match_tier = 0
                elif q_tokens.issubset(tokens):
                    match_tier = 1
                elif tokens & q_tokens:
                    match_tier = 2
                else:
                    continue
                candidates.append(((match_tier, pack_rank.get(prefix, 9), len(name)), ic))

            candidates.sort(key=lambda item: item[0])
            for _, icon_id in candidates[:2]:
                prefix, name = icon_id.split(":", 1)
                svg_resp = requests.get(
                    f"https://api.iconify.design/{prefix}/{name}.svg",
                    headers=HTTP_HEADERS,
                    timeout=8,
                )
                if not svg_resp.ok or "<svg" not in svg_resp.text:
                    continue
                png_bytes = resvg_py.svg_to_bytes(svg_resp.text, width=size, height=size)
                img = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
                cache[q] = img
                return img
        except Exception as exc:
            logger.debug("Iconify lookup failed for '%s': %s", q, exc)
    return None


def _search_pixabay_illustration(
    queries: Tuple[str, ...],
    pixabay_api_key: str,
    cache: Dict[str, Image.Image],
) -> Optional[Image.Image]:
    if not pixabay_api_key:
        return None
    for q in queries:
        key = f"px:{q}"
        if key in cache:
            return cache[key]
        for img_type in ("illustration", "vector"):
            try:
                resp = requests.get(
                    PIXABAY_IMAGE_API_URL,
                    headers=HTTP_HEADERS,
                    params={
                        "key": pixabay_api_key,
                        "q": q,
                        "image_type": img_type,
                        "safesearch": "true",
                        "per_page": 6,
                    },
                    timeout=8,
                )
                if not resp.ok:
                    continue
                hits = resp.json().get("hits", [])
                for h in hits:
                    url = h.get("webformatURL") or h.get("largeImageURL")
                    if not url:
                        continue
                    img_resp = requests.get(url, headers=HTTP_HEADERS, timeout=10)
                    if not img_resp.ok:
                        continue
                    img = Image.open(io.BytesIO(img_resp.content)).convert("RGBA")
                    cache[key] = img
                    return img
            except Exception as exc:
                logger.debug("Pixabay illustration lookup failed for '%s': %s", q, exc)
    return None


def _fetch_beat_artwork(
    beat: WordBeat,
    pixabay_api_key: str,
    icon_cache: Dict[str, Image.Image],
    px_cache: Dict[str, Image.Image],
) -> Tuple[Image.Image, bool]:
    """Return (RGBA artwork, is_photo_card) using Pixabay 2D illustrations or Iconify crisp vector SVGs."""
    px = _search_pixabay_illustration(beat.visual_queries, pixabay_api_key, px_cache)
    if px is not None:
        return px, True

    ic = _search_iconify_image(beat.visual_queries, icon_cache, size=560)
    if ic is not None:
        return ic, False

    fallback_bytes = resvg_py.svg_to_bytes(FALLBACK_CARD_SVG, width=520, height=520)
    return Image.open(io.BytesIO(fallback_bytes)).convert("RGBA"), False


def _render_beat_plate(
    beat: WordBeat,
    bg_plate: Image.Image,
    char_sprite: Image.Image,
    artwork: Optional[Tuple[Image.Image, bool]],
    badge_font,
    width: int,
    height: int,
    pad: int,
    show_mini_host: bool,
) -> Image.Image:
    """Compose one oversized (width+pad x height+pad) RGB story plate for a single main word."""
    plate = bg_plate.copy()
    tw, th = plate.size
    ox = pad // 2
    oy = pad // 2
    draw = ImageDraw.Draw(plate, "RGBA")

    # Dark atmospheric gradient tint so illustration cards pop consistently
    draw.rectangle((0, 0, tw, th), fill=(6, 10, 22, 55))

    if beat.visual_type == "character" or artwork is None:
        # Hero character keyframe presentation
        draw.ellipse((ox + 290, oy + 1140, ox + 790, oy + 1200), fill=(0, 0, 0, 120))
        cx = ox + (width - char_sprite.width) // 2
        cy = oy + int(round(810 - char_sprite.height / 2))
        plate.paste(char_sprite, (cx, cy), char_sprite)
    else:
        art_img, is_full_card = artwork
        # Editorial 2D Story Card centered in hero frame
        card_x0, card_y0 = ox + 120, oy + 325
        card_x1, card_y1 = ox + width - 120, oy + 1125
        card_w = card_x1 - card_x0
        card_h = card_y1 - card_y0

        # Card drop shadow
        draw.rounded_rectangle((card_x0 + 14, card_y0 + 18, card_x1 + 14, card_y1 + 18), radius=48, fill=(0, 0, 0, 135))
        # Dark slate showcase container
        draw.rounded_rectangle(
            (card_x0, card_y0, card_x1, card_y1),
            radius=48,
            fill=(15, 23, 42, 232),
            outline=(250, 204, 21, 240),
            width=5,
        )

        if is_full_card:
            fitted = ImageOps.fit(art_img.convert("RGB"), (card_w - 36, card_h - 36), method=Image.Resampling.LANCZOS)
            mask = Image.new("L", fitted.size, 0)
            ImageDraw.Draw(mask).rounded_rectangle((0, 0, fitted.width, fitted.height), radius=34, fill=255)
            plate.paste(fitted, (card_x0 + 18, card_y0 + 18), mask)
        else:
            # Radial glow behind crisp flat-vector artwork
            cx_c = (card_x0 + card_x1) // 2
            cy_c = (card_y0 + card_y1) // 2
            for r, a in ((270, 24), (210, 36), (145, 52)):
                draw.ellipse((cx_c - r, cy_c - r, cx_c + r, cy_c + r), fill=(250, 204, 21, a))
            max_art = 540
            scale = min(max_art / max(1, art_img.width), max_art / max(1, art_img.height))
            aw = max(8, int(round(art_img.width * scale)))
            ah = max(8, int(round(art_img.height * scale)))
            resized_art = art_img.resize((aw, ah), Image.Resampling.LANCZOS)
            plate.paste(resized_art, (cx_c - aw // 2, cy_c - ah // 2), resized_art)

        # Mini host reaction medallion in corner to keep channel identity continuous
        if show_mini_host:
            m_size = 156
            mx = card_x1 - m_size // 2 - 20
            my = card_y1 - m_size // 2 - 12
            draw.ellipse((mx - m_size // 2 - 6, my - m_size // 2 - 6, mx + m_size // 2 + 6, my + m_size // 2 + 6), fill=(15, 23, 42, 245), outline=(250, 204, 21, 255), width=5)
            x0 = min(char_sprite.width // 6, max(0, char_sprite.width // 7))
            x1 = max(x0 + 16, char_sprite.width - x0)
            y0 = min(char_sprite.height // 12, max(0, char_sprite.height // 18))
            y1 = max(y0 + 16, int(char_sprite.height * 0.72))
            head_crop = char_sprite.crop((x0, y0, x1, y1))
            mini = ImageOps.fit(head_crop, (m_size - 8, m_size - 8), method=Image.Resampling.LANCZOS)
            cmask = Image.new("L", mini.size, 0)
            ImageDraw.Draw(cmask).ellipse((0, 0, mini.width, mini.height), fill=255)
            plate.paste(mini, (mx - mini.width // 2, my - mini.height // 2), cmask)

    # Top Main-Word Stamp Pill
    badge = (beat.main_word or "").strip()
    if badge:
        tw_txt = int(draw.textlength(badge, font=badge_font))
        pw = max(240, tw_txt + 84)
        px0 = ox + (width - pw) // 2
        py0 = oy + 175
        draw.rounded_rectangle(
            (px0, py0, px0 + pw, py0 + 82),
            radius=41,
            fill=(15, 23, 42, 230),
            outline=(250, 204, 21, 255),
            width=4,
        )
        draw.text((ox + width // 2, py0 + 41), badge, font=badge_font, fill=(255, 255, 255, 255), anchor="mm")

    return plate


def render_word_roll_video(
    scenes: list[Scene],
    scene_timings: list[SceneTiming],
    words: list[WordTiming],
    output_visual_mp4: Path,
    ffmpeg_exe: str,
    project_root: Path,
    temp_dir: Path,
    api_key: str = "",
    preferred_model: str = "gemini-3.5-flash-lite",
    pixabay_api_key: str = "",
    width: int = 1080,
    height: int = 1920,
    fps: int = 30,
) -> Tuple[Path, list[WordBeat]]:
    """Generate a 2D image per main spoken word and stitch them into a kinetic 9:16 2D shorts roll."""
    beats = plan_word_beats(
        scenes=scenes,
        scene_timings=scene_timings,
        words=words,
        project_root=project_root,
        api_key=api_key,
        preferred_model=preferred_model,
    )
    if not beats:
        raise RuntimeError("No word beats could be extracted for 2D word roll.")

    logger.info("Word Roll planned %d main-word visual beats: %s", len(beats), ", ".join(b.main_word for b in beats))

    keyframes_dir = project_root / "assets" / "keyframes"
    char_dir = keyframes_dir / "characters"
    bg_dir = keyframes_dir / "backgrounds"
    pad = 96

    bg_cache: Dict[str, Image.Image] = {}
    char_cache: Dict[str, Image.Image] = {}
    for b in beats:
        if b.background_keyframe not in bg_cache:
            bp = _find_keyframe_file(bg_dir, b.background_keyframe)
            if not bp:
                raise RuntimeError(f"No background keyframes found in {bg_dir}")
            bg_cache[b.background_keyframe] = _load_background_plate(bp, width, height, pad=pad)
        if b.character_keyframe not in char_cache:
            cp = _find_keyframe_file(char_dir, b.character_keyframe)
            if not cp:
                raise RuntimeError(f"No character keyframes found in {char_dir}")
            char_cache[b.character_keyframe] = _load_character_sprite(cp, max_w=640, max_h=760)

    # Fetch 2D artwork for illustration beats concurrently
    icon_cache: Dict[str, Image.Image] = {}
    px_cache: Dict[str, Image.Image] = {}
    artworks: dict[int, Optional[Tuple[Image.Image, bool]]] = {}

    def _fetch_idx(idx_beat: Tuple[int, WordBeat]) -> Tuple[int, Optional[Tuple[Image.Image, bool]]]:
        i, bt = idx_beat
        if bt.visual_type == "character":
            return i, None
        return i, _fetch_beat_artwork(bt, pixabay_api_key, icon_cache, px_cache)

    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, art in pool.map(_fetch_idx, enumerate(beats)):
            artworks[i] = art

    badge_font = _load_bold_font(project_root, 40)
    frames_dir = temp_dir / "word_roll_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    beat_plates: list[Image.Image] = []
    for i, bt in enumerate(beats):
        plate = _render_beat_plate(
            beat=bt,
            bg_plate=bg_cache[bt.background_keyframe],
            char_sprite=char_cache[bt.character_keyframe],
            artwork=artworks.get(i),
            badge_font=badge_font,
            width=width,
            height=height,
            pad=pad,
            show_mini_host=(i % 2 == 1),
        )
        beat_plates.append(plate)
        # Save clean 1080x1920 image for each main word before stitching
        ox = pad // 2
        oy = pad // 2
        plate.crop((ox, oy, ox + width, oy + height)).save(frames_dir / f"beat_{i:02d}.png")

    rng = np.random.default_rng(29)
    motes: List[Tuple[int, int, int, float]] = [
        (int(rng.integers(30, width - 30)), int(rng.integers(80, height - 200)), int(rng.integers(2, 5)), float(rng.uniform(0, 6.28)))
        for _ in range(20)
    ]

    total_duration = beats[-1].end
    total_frames = max(1, int(round(total_duration * fps)))
    trans_dur = 0.14  # Crisp 4-frame whip/crossfade stitch between consecutive word images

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

    def _animated_crop(plate: Image.Image, motion: str, beat_p: float, local_t: float) -> Image.Image:
        pop = _spring_scale(local_t, 0.24)
        extra_zoom = max(0.0, (1.0 - pop) * 0.18)
        eff_p = min(1.0, max(0.0, beat_p + extra_zoom))
        return crop_camera_motion(plate, motion, eff_p, width, height, pad)

    beat_idx = 0
    try:
        for frame_idx in range(total_frames):
            t = frame_idx / fps
            while beat_idx + 1 < len(beats) and t >= beats[beat_idx].end:
                beat_idx += 1

            beat = beats[beat_idx]
            local_t = max(0.0, t - beat.start)
            dur = max(0.35, beat.end - beat.start)
            beat_p = min(1.0, local_t / dur)

            canvas = _animated_crop(beat_plates[beat_idx], beat.motion_style, beat_p, local_t)

            # Stitch smoothly with crisp cross-blend over the first 0.14s of every new main word
            if beat_idx > 0 and local_t < trans_dur:
                prev_b = beats[beat_idx - 1]
                prev_frame = _animated_crop(beat_plates[beat_idx - 1], prev_b.motion_style, 1.0, prev_b.end - prev_b.start)
                alpha = min(1.0, max(0.0, local_t / trans_dur))
                canvas = Image.blend(prev_frame, canvas, alpha)

            draw = ImageDraw.Draw(canvas, "RGBA")
            for mx, my, mr, phase in motes:
                cy_m = (my - t * (32 + mr * 7)) % height
                cx_m = mx + math.sin(t * 1.5 + phase) * 14
                alpha_m = int(45 + 55 * (0.5 + 0.5 * math.sin(t * 2.2 + phase)))
                draw.ellipse((cx_m - mr, cy_m - mr, cx_m + mr, cy_m + mr), fill=(253, 224, 71, alpha_m))

            draw_shorts_chrome(draw, width=width, t=t, total_duration=total_duration)
            proc.stdin.write(canvas.tobytes())

        proc.stdin.close()
        ret = proc.wait(timeout=180)
        log_fh.close()
        if ret != 0:
            err_txt = ffmpeg_log.read_text(encoding="utf-8", errors="ignore")[-1500:]
            raise RuntimeError(f"FFmpeg word_roll pipe failed (code {ret}): {err_txt}")
    except Exception as exc:
        err_tail = ""
        try:
            proc.kill()
            log_fh.close()
            if ffmpeg_log.exists():
                err_tail = ffmpeg_log.read_text(encoding="utf-8", errors="ignore")[-1200:]
        except Exception:
            pass
        raise RuntimeError(f"Word roll render failed: {exc}\n{err_tail}") from exc

    return output_visual_mp4, beats
