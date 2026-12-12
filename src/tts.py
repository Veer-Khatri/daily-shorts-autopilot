"""Expressive human TTS (Gemini 3.8 Flash TTS + 3.5 Transcribe word sync, with edge-tts fallback)."""

from __future__ import annotations

import asyncio
import base64
import logging
import re
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import List

import edge_tts
from google import genai

from src.script_gen import Scene

logger = logging.getLogger(__name__)

# edge-tts emits WordBoundary offset and duration in 100-nanosecond units.
TICKS_PER_SECOND = 10_000_000.0
FALLBACK_EDGE_VOICES = [
    "en-US-AndrewNeural",
    "en-US-GuyNeural",
    "en-US-AriaNeural",
    "en-US-ChristopherNeural",
]
GEMINI_TTS_MODELS = ["gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts"]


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


def _sanitize_tts_text(text: str) -> str:
    cleaned = text.replace("&", " and ").replace("<", " ").replace(">", " ")
    return re.sub(r"\s+", " ", cleaned).strip()


def _parse_offset_seconds(offset_str: str) -> float:
    s = str(offset_str or "0").strip().lower()
    if s.endswith("s"):
        s = s[:-1]
    try:
        return max(0.0, float(s))
    except ValueError:
        return 0.0


def _wav_duration_seconds(wav_path: Path) -> float:
    with wave.open(str(wav_path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate() or 24000
        return max(1.0, frames / float(rate))


def _proportional_words(full_text: str, total_duration: float) -> list[WordTiming]:
    raw_tokens = full_text.split()
    if not raw_tokens:
        return []
    step = max(0.08, total_duration / len(raw_tokens))
    return [WordTiming(tok, i * step, min(total_duration, (i + 1) * step)) for i, tok in enumerate(raw_tokens)]


def _align_scenes(scenes: list[Scene], words: list[WordTiming], total_duration: float) -> list[SceneTiming]:
    """Map spoken word timings back to each scene so video cuts sync with narration."""
    if not scenes:
        return []
    if not words:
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
            best_idx = target_idx
            for probe in range(max(word_cursor, target_idx - 3), min(num_words, target_idx + 4)):
                if words[probe].text.rstrip().endswith((".", "!", "?")):
                    best_idx = probe
                    break
            end_time = words[best_idx].end
            if idx + 1 < len(scenes) and best_idx + 1 < num_words:
                end_time = (words[best_idx].end + words[best_idx + 1].start) / 2.0
            word_cursor = min(num_words - 1, best_idx + 1)

        end_time = max(start_time + 0.6, min(total_duration, end_time))
        timings.append(SceneTiming(scene_index=idx, start=start_time, end=end_time))

    last = timings[-1]
    timings[-1] = SceneTiming(scene_index=last.scene_index, start=last.start, end=max(last.start + 0.5, total_duration))
    return timings


# ---------------------------------------------------------------------------
# Primary: Gemini 3.8 Flash TTS + Gemini 3.5 Transcribe word-level timestamps
# ---------------------------------------------------------------------------
def _extract_word_timings_from_transcribe(
    client: genai.Client,
    wav_bytes: bytes,
    fallback_text: str,
    total_duration: float,
) -> list[WordTiming]:
    try:
        b64 = base64.b64encode(wav_bytes).decode("ascii")
        tr = client.interactions.create(
            model="gemini-3.5-transcribe",
            input=[{"type": "audio", "data": b64, "mime_type": "audio/wav"}],
            generation_config={
                "transcription_config": {
                    "mode": {"type": "verbatim", "timestamp_granularities": ["word"]}
                }
            },
        )
        words: list[WordTiming] = []
        dumped = tr.model_dump()
        for step in dumped.get("steps") or []:
            for block in step.get("content") or []:
                for ann in block.get("annotations") or []:
                    if ann.get("type") == "word_info" and ann.get("text"):
                        st = _parse_offset_seconds(ann.get("start_offset", "0s"))
                        en = _parse_offset_seconds(ann.get("end_offset", "0s"))
                        words.append(
                            WordTiming(
                                text=str(ann["text"]).strip(),
                                start=st,
                                end=max(st + 0.08, en),
                            )
                        )
        if words:
            logger.info("Gemini 3.5 Transcribe extracted %d exact word timestamps.", len(words))
            return words
    except Exception as exc:
        logger.warning("Gemini 3.5 Transcribe failed (%s); falling back to proportional timing.", exc)

    return _proportional_words(fallback_text, total_duration)


def _synthesize_gemini_tts(
    scenes: list[Scene],
    output_audio: Path,
    api_key: str,
    voice: str = "Charon",
    style: str = "engaging viral storyteller, natural expressive human cadence, crisp articulation, dramatic pauses",
) -> TTSResult:
    full_text = _sanitize_tts_text(" ".join(s.narration.strip() for s in scenes))
    client = genai.Client(
        api_key=api_key,
        http_options={
            "api_version": "v1beta",
            "timeout": 45_000,
            "retry_options": {"attempts": 2, "initial_delay": 1.0, "max_delay": 4.0},
        },
    )

    wav_path = output_audio.with_suffix(".wav")
    last_err: Exception | None = None

    for model_name in GEMINI_TTS_MODELS:
        try:
            logger.info("Synthesizing expressive narration via %s (voice=%s)...", model_name, voice)
            interaction = client.interactions.create(
                model=model_name,
                input=[
                    {
                        "type": "user_input",
                        "content": [
                            {
                                "type": "text",
                                "text": full_text,
                                "annotations": [{"type": "speech_metadata", "style": style}],
                            }
                        ],
                    }
                ],
                response_format={"type": "audio"},
                generation_config={"speech_config": [{"voice": voice}]},
            )
            audio_obj = getattr(interaction, "output_audio", None)
            if not (audio_obj and audio_obj.data):
                raise RuntimeError(f"{model_name} returned empty audio.")
            wav_bytes = base64.b64decode(audio_obj.data)
            if len(wav_bytes) < 2000:
                raise RuntimeError(f"{model_name} returned too few bytes ({len(wav_bytes)}).")
            wav_path.write_bytes(wav_bytes)
            total_duration = _wav_duration_seconds(wav_path)
            words = _extract_word_timings_from_transcribe(client, wav_bytes, full_text, total_duration)
            scene_timings = _align_scenes(scenes, words, total_duration)
            return TTSResult(
                audio_path=wav_path,
                words=words,
                scene_timings=scene_timings,
                total_duration=total_duration,
            )
        except Exception as exc:
            logger.warning("Gemini TTS model %s failed: %s", model_name, exc)
            last_err = exc

    raise RuntimeError(f"All Gemini TTS models failed: {last_err}")


# ---------------------------------------------------------------------------
# Fallback: edge-tts
# ---------------------------------------------------------------------------
async def _synthesize_edge_once(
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
        est_dur = max(5.0, len(full_text.split()) / 2.6)
        words = _proportional_words(full_text, est_dur)
        total_duration = est_dur
    else:
        total_duration = words[-1].end + 0.35

    return words, total_duration


async def _synthesize_edge_async(
    scenes: list[Scene],
    output_audio: Path,
    voice: str,
    rate: str,
) -> TTSResult:
    full_text = _sanitize_tts_text(" ".join(s.narration.strip() for s in scenes))
    candidate_voices = [voice] + [v for v in FALLBACK_EDGE_VOICES if v != voice]
    last_err: Exception | None = None

    for candidate in candidate_voices:
        for attempt in range(1, 3):
            try:
                words, total_duration = await asyncio.wait_for(
                    _synthesize_edge_once(full_text, output_audio, candidate, rate),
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
                logger.warning("edge-tts failed (voice=%s, attempt=%d): %s", candidate, attempt, exc)
                await asyncio.sleep(1.5 * attempt)

    raise RuntimeError(f"All edge-tts voices failed: {last_err}")


def synthesize_voiceover(
    scenes: list[Scene],
    output_audio: Path,
    voice: str = "Charon",
    rate: str = "+5%",
    gemini_api_key: str = "",
    edge_fallback_voice: str = "en-US-AndrewNeural",
    speech_style: str = "engaging viral storyteller, natural expressive human cadence, crisp articulation, dramatic pauses",
) -> TTSResult:
    """Synthesize expressive narration with Gemini 3.8 TTS (+ word sync), falling back to edge-tts."""
    if gemini_api_key:
        try:
            return _synthesize_gemini_tts(
                scenes=scenes,
                output_audio=output_audio,
                api_key=gemini_api_key,
                voice=voice or "Charon",
                style=speech_style,
            )
        except Exception as exc:
            logger.warning("Gemini TTS unavailable (%s); falling back to edge-tts.", exc)

    return asyncio.run(_synthesize_edge_async(scenes, output_audio, edge_fallback_voice, rate))
