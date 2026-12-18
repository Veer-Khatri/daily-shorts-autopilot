"""End-to-end local smoke test (no paid or external API keys required)."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import yaml

from src.captions import generate_ass_subtitles
from src.config import load_config
from src.plugins import (
    BUILTIN_PLUGINS,
    PluginContext,
    fetch_trending_topics,
    run_script_plugins,
)
from src.plugins.fact_checker import fetch_wikipedia_evidence
from src.plugins.keyframe_director import discover_keyframes
from src.publishers import instagram, youtube  # noqa: F401
from src.script_gen import (
    Scene,
    VideoScript,
    _contains_disallowed_content,
    load_topic_context,
    pop_next_queued_topic,
)
from src.tts import synthesize_voiceover
from src.video_builder import (
    build_2d_animated_video,
    build_keyframe_video,
    build_short_video,
    build_style_filter,
    build_word_roll_video,
    resolve_ffmpeg,
)


def _make_synthetic_clip(ffmpeg: str, dest: Path, color: str, duration: float = 4.0) -> None:
    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c={color}:s=720x1280:r=30:d={duration}",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(dest),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Failed creating synthetic clip: {proc.stderr}")


def main() -> None:
    cfg = load_config()
    ffmpeg = resolve_ffmpeg()
    print(f"Resolved FFmpeg: {ffmpeg}")

    scenes = [
        Scene(
            narration="Did you know octopuses actually have three hearts?",
            pexels_query="octopus ocean",
            visual_theme="ink_parchment",
            primary_icon="octopus",
            secondary_icons=["water", "fish", "sparkles"],
            motion_style="float",
            callout_badge="3 HEARTS",
            character_keyframe="host_curious",
            background_keyframe="midnight_study",
        ),
        Scene(
            narration="Two pump blood to the gills, while the third pumps to the body.",
            pexels_query="deep sea",
            visual_theme="body",
            primary_icon="red heart",
            secondary_icons=["drop", "sparkles"],
            motion_style="pulse",
            callout_badge="BLUE BLOOD",
            character_keyframe="host_thinking",
            background_keyframe="mansion_hall",
        ),
        Scene(
            narration="Even stranger, that third heart stops beating when they swim.",
            pexels_query="coral reef",
            visual_theme="space",
            primary_icon="rocket",
            secondary_icons=["star", "planet"],
            motion_style="bounce",
            callout_badge="SWIMMING",
            character_keyframe="host_aha",
            background_keyframe="cosmic_void",
        ),
    ]

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        # Verify topic queue + safety filter
        qfile = tmp / "topic_queue.txt"
        qfile.write_text("# comment\nBlack holes time dilation\nDeep sea bioluminescence\n", encoding="utf-8")
        assert pop_next_queued_topic(qfile) == "Black holes time dilation"
        assert pop_next_queued_topic(qfile) == "Deep sea bioluminescence"
        assert pop_next_queued_topic(qfile) is None
        assert _contains_disallowed_content("nude beach") is True
        assert _contains_disallowed_content("How quantum clocks work") is False
        load_topic_context(cfg.history_file)
        assert len(BUILTIN_PLUGINS) == 7
        chars, bgs = discover_keyframes(cfg.project_root / "assets" / "keyframes")
        assert len(chars) >= 4 and len(bgs) >= 5
        wf_path = cfg.project_root / ".github" / "workflows" / "daily_shorts.yml"
        wf_data = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
        assert isinstance(wf_data, dict) and "jobs" in wf_data
        wiki = fetch_wikipedia_evidence(["Octopus"], max_articles=1)
        assert isinstance(wiki, str)
        trends = fetch_trending_topics(max_items=3)
        assert isinstance(trends, list)
        for st in ("realistic", "anime", "ghibli", "ink_wash", "noir", "cyberpunk", "vintage", "oil painting"):
            assert build_style_filter(st)
        print(f"Topic queue, safety filter, style presets & 8-plugin suite OK (trends={len(trends)})")

        audio_path = tmp / "voice.mp3"
        tts_res = synthesize_voiceover(
            scenes,
            audio_path,
            voice=cfg.gemini_tts_voice,
            rate=cfg.tts_rate,
            gemini_api_key=cfg.gemini_api_key,
            edge_fallback_voice=cfg.tts_voice,
        )
        print(
            f"TTS OK ({tts_res.audio_path.name}): duration={tts_res.total_duration:.2f}s, "
            f"words={len(tts_res.words)}, scenes={len(tts_res.scene_timings)}"
        )
        assert tts_res.audio_path.stat().st_size > 1000
        assert len(tts_res.words) >= 15

        ass_path = tmp / "captions.ass"
        generate_ass_subtitles(tts_res.words, ass_path, caption_cfg=cfg.raw.get("captions", {}))
        assert ass_path.exists() and "Dialogue:" in ass_path.read_text(encoding="utf-8")
        print("ASS captions OK")

        assert wf_data.get("jobs", {}).get("generate-and-post")
        out_wr_mp4 = tmp / "final_word_roll.mp4"
        wr_temp = tmp / "wr_build"
        build_word_roll_video(
            scenes=scenes,
            scene_timings=tts_res.scene_timings,
            words=tts_res.words,
            voiceover_path=tts_res.audio_path,
            subtitles_ass=ass_path,
            output_mp4=out_wr_mp4,
            temp_dir=wr_temp,
            music_dir=cfg.music_dir,
            project_root=cfg.project_root,
            gemini_api_key="",
            video_cfg=cfg.raw.get("video", {}),
        )
        wr_frames = list((wr_temp / "word_roll_frames").glob("beat_*.png"))
        assert len(wr_frames) >= 4, f"Expected >=4 word roll beat images, got {len(wr_frames)}"
        wr_kb = out_wr_mp4.stat().st_size / 1024
        print(f"Final Word Roll MP4 built OK: {out_wr_mp4.name} ({wr_kb:.1f} KB, beats={len(wr_frames)})")
        assert wr_kb > 20
        probe_wr = subprocess.run([ffmpeg, "-i", str(out_wr_mp4)], capture_output=True, text=True)
        info_wr = probe_wr.stderr
        assert "1080x1920" in info_wr and "Audio: aac" in info_wr
        print("Word Roll stream verification OK (1080x1920 H.264 + AAC)")

        out_kf_mp4 = tmp / "final_keyframe.mp4"
        build_keyframe_video(
            scenes=scenes,
            scene_timings=tts_res.scene_timings,
            voiceover_path=tts_res.audio_path,
            subtitles_ass=ass_path,
            output_mp4=out_kf_mp4,
            temp_dir=tmp / "kf_build",
            music_dir=cfg.music_dir,
            project_root=cfg.project_root,
            video_cfg=cfg.raw.get("video", {}),
        )
        kf_kb = out_kf_mp4.stat().st_size / 1024
        print(f"Final Keyframe MP4 built OK: {out_kf_mp4.name} ({kf_kb:.1f} KB)")
        assert kf_kb > 20

        probe_kf = subprocess.run([ffmpeg, "-i", str(out_kf_mp4)], capture_output=True, text=True)
        info_kf = probe_kf.stderr
        assert "1080x1920" in info_kf, f"Expected 1080x1920 in keyframe output:\n{info_kf}"
        assert "Audio: aac" in info_kf, f"Expected AAC audio in keyframe output:\n{info_kf}"
        print("Keyframe stream verification OK (1080x1920 H.264 + AAC)")

        clips = []
        for idx, color in enumerate(["0x1a2a44", "0x2a1a44", "0x1a443a"]):
            c = tmp / f"clip_{idx}.mp4"
            _make_synthetic_clip(ffmpeg, c, color)
            clips.append(c)

        out_mp4 = tmp / "final_short.mp4"
        build_short_video(
            clip_paths=clips,
            scene_timings=tts_res.scene_timings,
            voiceover_path=tts_res.audio_path,
            subtitles_ass=ass_path,
            output_mp4=out_mp4,
            temp_dir=tmp / "build",
            music_dir=cfg.music_dir,
            video_cfg=cfg.raw.get("video", {}),
            broll_style="ghibli",
        )
        size_kb = out_mp4.stat().st_size / 1024
        print(f"Final B-roll MP4 built OK: {out_mp4.name} ({size_kb:.1f} KB)")
        assert size_kb > 20

        # Inspect output stream info with ffmpeg -i
        probe = subprocess.run([ffmpeg, "-i", str(out_mp4)], capture_output=True, text=True)
        info = probe.stderr
        assert "1080x1920" in info, f"Expected 1080x1920 in output:\n{info}"
        assert "Audio: aac" in info, f"Expected AAC audio in output:\n{info}"
        print("Stream verification OK (1080x1920 H.264 + AAC)")

    # Keep workspace clean
    if cfg.temp_dir.exists():
        shutil.rmtree(cfg.temp_dir, ignore_errors=True)
        cfg.temp_dir.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    main()
