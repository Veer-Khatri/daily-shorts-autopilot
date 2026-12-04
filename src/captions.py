"""Hormozi-style animated word-highlight ASS subtitle generator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.tts import WordTiming


def _format_ass_time(seconds: float) -> str:
    """Format seconds into ASS timestamp H:MM:SS.cc."""
    seconds = max(0.0, seconds)
    total_cs = int(round(seconds * 100))
    cs = total_cs % 100
    total_s = total_cs // 100
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _escape_ass(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")


def _chunk_words(words: list[WordTiming], max_words: int = 3) -> list[list[WordTiming]]:
    """Group words into short high-impact caption chunks, breaking at sentence ends or pauses."""
    chunks: list[list[WordTiming]] = []
    current: list[WordTiming] = []

    for word in words:
        if current:
            prev = current[-1]
            gap = word.start - prev.end
            ends_sentence = prev.text.rstrip().endswith((".", "!", "?", ","))
            if len(current) >= max_words or ends_sentence or gap > 0.35:
                chunks.append(current)
                current = []
        current.append(word)

    if current:
        chunks.append(current)
    return chunks


def generate_ass_subtitles(
    words: list[WordTiming],
    output_ass: Path,
    video_width: int = 1080,
    video_height: int = 1920,
    caption_cfg: dict[str, Any] | None = None,
) -> Path:
    """Create an ASS subtitle file with active-word gold highlighting."""
    cfg = caption_cfg or {}
    words_per_chunk = int(cfg.get("words_per_chunk", 3))
    font_name = str(cfg.get("font_name", "DejaVu Sans"))
    font_size = int(cfg.get("font_size", 74))
    primary_color = str(cfg.get("primary_color", "&H00FFFFFF"))
    highlight_color = str(cfg.get("highlight_color", "&H0000D7FF"))
    outline_color = str(cfg.get("outline_color", "&H00000000"))
    outline_width = int(cfg.get("outline_width", 5))
    shadow_depth = int(cfg.get("shadow_depth", 3))
    margin_bottom = int(cfg.get("margin_bottom", 430))

    header = f"""[Script Info]
Title: Daily Shorts Captions
ScriptType: v4.00+
PlayResX: {video_width}
PlayResY: {video_height}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font_name},{font_size},{primary_color},{highlight_color},{outline_color},&H80000000,-1,0,0,0,100,100,0,0,1,{outline_width},{shadow_depth},2,60,60,{margin_bottom},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    chunks = _chunk_words(words, max_words=words_per_chunk)
    lines: list[str] = [header.rstrip()]

    for chunk in chunks:
        for active_idx, active_word in enumerate(chunk):
            start = active_word.start
            # Extend seamlessly up to next word in chunk (or next chunk start if tiny gap)
            if active_idx + 1 < len(chunk):
                end = max(start + 0.05, chunk[active_idx + 1].start)
            else:
                end = max(start + 0.08, active_word.end)

            rendered_tokens: list[str] = []
            for j, w in enumerate(chunk):
                clean = _escape_ass(w.text.upper())
                if j == active_idx:
                    rendered_tokens.append(
                        f"{{\\c{highlight_color}\\fscx108\\fscy108}}{clean}{{\\c{primary_color}\\fscx100\\fscy100}}"
                    )
                else:
                    rendered_tokens.append(clean)

            pop_prefix = "{\\fscx95\\fscy95\\t(0,60,\\fscx100\\fscy100)}" if active_idx == 0 else ""
            text_line = pop_prefix + " ".join(rendered_tokens)
            lines.append(
                f"Dialogue: 0,{_format_ass_time(start)},{_format_ass_time(end)},Default,,0,0,0,,{text_line}"
            )

    output_ass.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_ass
