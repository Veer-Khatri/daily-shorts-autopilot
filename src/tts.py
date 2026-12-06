"""Free high-quality neural TTS + word-level timing extraction via edge-tts."""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List

import edge_tts

from src.script_gen import Scene

logger = logging.getLogger(__name__)

# edge-tts emits WordBoundary offset and duration in 100-nanosecond units.
TICKS_PER_SECOND = 10_000_000.0


@dataclass(frozen=True)
class WordTiming:
    """Single spoken word with start/end timestamps in seconds."""

    text: str
    start: float
    end: float


@dataclass(frozen=True)
class SceneTiming:
    """Start/end timestamps in seconds for a script scene."""

    scene_index: int
    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.5, self.end - self.start)


@dataclass(frozen=True)
class TTSResult:
    """Synthesized audio path, word timestamps, and aligned scene timings."""

    audio_path: Path
    words: List[WordTiming]
    scene_timings: List[SceneTiming]
    total_duration: float


def _normalize_word(token: str) -> str:
    return re.sub(r"[^\w']", "", token.lower())


def _align_scenes(scenes: list[Scene], words: list[WordTiming], total_duration: float) -> list[SceneTiming]:
    """Map spoken word timings back to each scene so video cuts sync with narration."""
    if not scenes:
        return []
    if not words:
        # Uniform fallback if boundary metadata wasn't emitted
        chunk = total_duration / len(scenes)
        return [SceneTiming(i, i * chunk, (i + 1) * chunk) for i in range(len(scenes))]

    scene_word_counts = [max(1, len(s.narration.split())) for s in scenes]
    total_script_words = sum(scene_word_counts)

    timings: list[SceneTiming] = []
    word_cursor = 0
    num_words = len(words)

    for idx, count in enumerate(scene_word_counts):
        start_time = 0.0 if idx == 0 else timings[-1].end
        if idx == len(scenes) - 1:
            end_time = total_duration
        else:
            proportional = round((count / total_script_words) * num_words)
            target_idx = min(num_words - 1, max(word_cursor, word_cursor + proportional - 1))
            # Prefer snapping to sentence punctuation if nearby
            best_idx = target_idx
            for probe in range(max(word_cursor, target_idx - 3), min(num_words, target_idx + 4)):
                if words[probe].text.rstrip().endswith((".", "!", "?")):
                    best_idx = probe
                    break
            end_time = words[best_idx].end
            if idx + 1 < len(scenes) and best_idx + 1 < num_words:
                # Split midpoint gap between end of scene and start of next word
                end_time = (words[best_idx].end + words[best_idx + 1].start) / 2.0
            word_cursor = min(num_words - 1, best_idx + 1)

        end_time = max(start_time + 0.6, min(total_duration, end_time))
        timings.append(SceneTiming(scene_index=idx, start=start_time, end=end_time))

    # Ensure final scene ends cleanly at total_duration
    last = timings[-1]
    timings[-1] = SceneTiming(scene_index=last.scene_index, start=last.start, end=max(last.start + 0.5, total_duration))
    return timings


FALLBACK_VOICES = [
    "en-US-AndrewNeural",
    "en-US-GuyNeural",
    "en-US-AriaNeural",
    "en-US-ChristopherNeural",
]


def _sanitize_tts_text(text: str) -> str:
    cleaned = text.replace("&", " and ").replace("<", " ").replace(">", " ")
    return re.sub(r"\s+", " ", cleaned).strip()


async def _synthesize_once(
    full_text: str,
    output_audio: Path,
    voice: str,
    rate: str,
) -> tuple[list[WordTiming], float]:
    communicate = edge_tts.Communicate(full_text, voice=voice, rate=rate, boundary="WordBoundary")

    words: list[WordTiming] = []
    audio_bytes = bytearray()
    async for chunk in communicate.stream():
        ctype = chunk.get("type")
        if ctype == "audio":
            audio_bytes.extend(chunk["data"])
        elif ctype == "WordBoundary":
            offset_s = float(chunk["offset"]) / TICKS_PER_SECOND
            dur_s = float(chunk["duration"]) / TICKS_PER_SECOND
            text = str(chunk.get("text", "")).strip()
            if text:
                words.append(
                    WordTiming(
                        text=text,
                        start=offset_s,
                        end=offset_s + max(0.08, dur_s),
                    )
                )

    if not audio_bytes:
        raise RuntimeError(f"edge-tts returned empty audio for voice {voice}")

    output_audio.write_bytes(bytes(audio_bytes))

    if not words:
        logger.warning("No WordBoundary events returned by edge-tts; falling back to proportional word timings.")
        raw_tokens = full_text.split()
        est_dur = max(5.0, len(raw_tokens) / 2.6)
        step = est_dur / max(1, len(raw_tokens))
        words = [WordTiming(tok, i * step, (i + 1) * step) for i, tok in enumerate(raw_tokens)]
        total_duration = est_dur
    else:
        total_duration = words[-1].end + 0.35

    return words, total_duration


async def _synthesize_async(
    scenes: list[Scene],
    output_audio: Path,
    voice: str,
    rate: str,
) -> TTSResult:
    full_text = _sanitize_tts_text(" ".join(s.narration.strip() for s in scenes))

    candidate_voices = [voice] + [v for v in FALLBACK_VOICES if v != voice]
    last_err: Exception | None = None

    for candidate in candidate_voices:
        for attempt in range(1, 3):
            try:
                words, total_duration = await asyncio.wait_for(
                    _synthesize_once(full_text, output_audio, candidate, rate),
                    timeout=45.0,
                )
                scene_timings = _align_scenes(scenes, words, total_duration)
                return TTSResult(
                    audio_path=output_audio,
                    words=words,
                    scene_timings=scene_timings,
                    total_duration=total_duration,
                )
            except Exception as exc:
                last_err = exc
                logger.warning("TTS failed (voice=%s, attempt=%d): %s", candidate, attempt, exc)
                await asyncio.sleep(1.5 * attempt)

    raise RuntimeError(f"All edge-tts voices failed: {last_err}")


def synthesize_voiceover(
    scenes: list[Scene],
    output_audio: Path,
    voice: str = "en-US-AndrewMultilingualNeural",
    rate: str = "+5%",
) -> TTSResult:
    """Synchronous wrapper to synthesize voiceover MP3 and word timings."""
    return asyncio.run(_synthesize_async(scenes, output_audio, voice, rate))
