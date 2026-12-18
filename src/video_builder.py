"""FFmpeg-based vertical short video assembly pipeline."""

from __future__ import annotations

import logging
import random
import shutil
import subprocess
from pathlib import Path
from typing import Any

from src.animator_2d import render_2d_animation_track
from src.keyframe_compositor import render_keyframe_video
from src.plugins.sound_designer import ensure_background_music
from src.script_gen import Scene
from src.tts import SceneTiming, WordTiming
from src.word_roll import render_word_roll_video

logger = logging.getLogger(__name__)


def resolve_ffmpeg() -> str:
    """Locate system ffmpeg or fall back to imageio-ffmpeg's bundled binary."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError(
            "FFmpeg not found on PATH and imageio-ffmpeg fallback failed. "
            "Install ffmpeg or run `pip install imageio-ffmpeg`."
        ) from exc


def _run_ffmpeg(cmd: list[str], timeout_s: int = 120) -> None:
    if len(cmd) > 1 and "-nostdin" not in cmd:
        cmd = [cmd[0], "-nostdin", *cmd[1:]]
    logger.debug("Running FFmpeg: %s", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg failed (code {proc.returncode}):\n{proc.stderr[-2000:]}")


def _escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape path for FFmpeg's ass= filter on both Windows and Linux."""
    s = path.resolve().as_posix()
    # Escape colons (Windows drive letter) and single quotes
    s = s.replace(":", "\\:").replace("'", "\\'")
    return s


def _pick_music_track(music_dir: Path) -> Path | None:
    if not music_dir.exists():
        return None
    tracks = [p for p in music_dir.iterdir() if p.suffix.lower() in {".mp3", ".wav", ".m4a"}]
    return random.choice(tracks) if tracks else None


def _finalize_video(
    visual_track: Path,
    scene_timings: list[SceneTiming],
    voiceover_path: Path,
    subtitles_ass: Path,
    output_mp4: Path,
    temp_dir: Path,
    music_dir: Path,
    video_cfg: dict[str, Any] | None = None,
    enable_sound_designer: bool = True,
) -> Path:
    """Mix studio voiceover + background music, burn ASS captions, and encode final 9:16 MP4."""
    cfg = video_cfg or {}
    music_vol_db = float(cfg.get("music_volume_db", -22))
    ffmpeg = resolve_ffmpeg()

    total_duration = scene_timings[-1].end
    music_track = ensure_background_music(music_dir, temp_dir) if enable_sound_designer else _pick_music_track(music_dir)
    ass_escaped = _escape_ffmpeg_filter_path(subtitles_ass)
    fonts_dir = music_dir.parent / "fonts"
    if fonts_dir.exists():
        fonts_escaped = _escape_ffmpeg_filter_path(fonts_dir)
        ass_filter = f"ass='{ass_escaped}':fontsdir='{fonts_escaped}'"
    else:
        ass_filter = f"ass='{ass_escaped}'"
    voice_fx = "highpass=f=80,acompressor=threshold=-18dB:ratio=3:attack=5:release=50,dynaudnorm=f=150:g=15"

    cmd_final = [ffmpeg, "-y", "-i", str(visual_track), "-i", str(voiceover_path)]
    if music_track:
        logger.info("Mixing background music: %s", music_track.name)
        cmd_final.extend(["-stream_loop", "-1", "-i", str(music_track)])
        fade_start = max(0.0, total_duration - 1.5)
        filter_complex = (
            f"[0:v]{ass_filter}[vout];"
            f"[1:a]{voice_fx}[voice];"
            f"[2:a]volume={music_vol_db}dB,afade=t=out:st={fade_start:.2f}:d=1.5[bgm];"
            "[voice][bgm]amix=inputs=2:duration=first:dropout_transition=2[aout]"
        )
        map_audio = "[aout]"
    else:
        filter_complex = (
            f"[0:v]{ass_filter}[vout];"
            f"[1:a]{voice_fx}[aout]"
        )
        map_audio = "[aout]"

    cmd_final.extend(
        [
            "-filter_complex",
            filter_complex,
            "-map",
            "[vout]",
            "-map",
            map_audio,
            "-t",
            f"{total_duration:.3f}",
            "-c:v",
            "libx264",
            "-profile:v",
            "high",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "medium",
            "-crf",
            "20",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "44100",
            "-movflags",
            "+faststart",
            str(output_mp4),
        ]
    )
    _run_ffmpeg(cmd_final)
    return output_mp4


def build_2d_animated_video(
    scenes: list[Scene],
    scene_timings: list[SceneTiming],
    voiceover_path: Path,
    subtitles_ass: Path,
    output_mp4: Path,
    temp_dir: Path,
    music_dir: Path,
    video_cfg: dict[str, Any] | None = None,
    enable_sound_designer: bool = True,
) -> Path:
    """Render 2D animated scenes, mix audio/BGM, burn ASS captions, and output 9:16 MP4."""
    cfg = video_cfg or {}
    width = int(cfg.get("width", 1080))
    height = int(cfg.get("height", 1920))
    fps = int(cfg.get("fps", 30))

    ffmpeg = resolve_ffmpeg()
    visual_track = temp_dir / "visual_2d.mp4"
    render_2d_animation_track(
        scenes=scenes,
        scene_timings=scene_timings,
        output_visual_mp4=visual_track,
        ffmpeg_exe=ffmpeg,
        width=width,
        height=height,
        fps=fps,
    )
    return _finalize_video(
        visual_track=visual_track,
        scene_timings=scene_timings,
        voiceover_path=voiceover_path,
        subtitles_ass=subtitles_ass,
        output_mp4=output_mp4,
        temp_dir=temp_dir,
        music_dir=music_dir,
        video_cfg=video_cfg,
        enable_sound_designer=enable_sound_designer,
    )


def build_style_filter(broll_style: str = "realistic") -> str:
    """Return FFmpeg video filter chain matching the requested B-roll aesthetic."""
    s = (broll_style or "realistic").strip().lower()
    if any(k in s for k in ("ghibli", "watercolor", "painterly", "pastel")):
        return (
            "hqdn3d=6:6:8:8,gblur=sigma=0.5,"
            "colorbalance=rs=0.06:gs=0.05:bs=-0.04:rm=0.04:gm=0.05:bm=0.02,"
            "eq=saturation=1.28:contrast=1.06:brightness=0.02"
        )
    if any(k in s for k in ("anime", "cartoon", "cel", "manga")):
        return (
            "hqdn3d=5:5:6:6,unsharp=5:5:1.1:5:5:0.0,"
            "eq=saturation=1.42:contrast=1.18:brightness=-0.02"
        )
    if any(k in s for k in ("ink", "sumi", "sketch", "charcoal")):
        return (
            "hqdn3d=5:5:6:6,hue=s=0.14,"
            "colorbalance=rs=0.05:gs=0.03:bs=-0.05,"
            "eq=contrast=1.35:brightness=0.02,vignette=PI/4"
        )
    if any(k in s for k in ("noir", "black and white", "monochrome", "bw")):
        return "hue=s=0.0,eq=contrast=1.36:brightness=-0.04,vignette=PI/4"
    if any(k in s for k in ("cyber", "neon", "synthwave", "sci-fi")):
        return (
            "eq=saturation=1.48:contrast=1.22:brightness=-0.04,"
            "colorbalance=bs=0.16:rs=0.08:gm=-0.06"
        )
    if any(k in s for k in ("vintage", "retro", "film", "16mm", "sepia")):
        return (
            "colorbalance=rs=0.11:gs=0.04:bs=-0.11,"
            "noise=alls=8:allf=t,eq=contrast=1.10:saturation=0.92,vignette=PI/4"
        )
    return "eq=brightness=-0.04:contrast=1.08:saturation=1.08"


def build_short_video(
    clip_paths: list[Path],
    scene_timings: list[SceneTiming],
    voiceover_path: Path,
    subtitles_ass: Path,
    output_mp4: Path,
    temp_dir: Path,
    music_dir: Path,
    video_cfg: dict[str, Any] | None = None,
    enable_sound_designer: bool = True,
    broll_style: str = "realistic",
) -> Path:
    """Assemble normalized clips, audio, music, and burned-in captions into 9:16 MP4."""
    if len(clip_paths) != len(scene_timings):
        raise ValueError("clip_paths and scene_timings lengths must match.")

    cfg = video_cfg or {}
    width = int(cfg.get("width", 1080))
    height = int(cfg.get("height", 1920))
    fps = int(cfg.get("fps", 30))

    ffmpeg = resolve_ffmpeg()
    seg_dir = temp_dir / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)

    # 1. Normalize each clip (video or still image with varied Ken Burns motion) + apply visual style filter
    style_fx = build_style_filter(broll_style)
    logger.info("Applying B-roll style filter '%s': %s", broll_style, style_fx)
    image_exts = {".jpg", ".jpeg", ".png", ".webp"}
    segment_paths: list[Path] = []
    vf_video = (
        f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop={width}:{height},setsar=1,fps={fps},"
        f"{style_fx},format=yuv420p"
    )
    for idx, (clip, timing) in enumerate(zip(clip_paths, scene_timings)):
        seg_out = seg_dir / f"seg_{idx:02d}.mp4"
        if clip.suffix.lower() in image_exts:
            frames = max(15, int(round(timing.duration * fps)) + fps)
            motion_mode = idx % 4
            if motion_mode == 0:
                zp = f"z='min(zoom+0.0010,1.18)':d={frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
            elif motion_mode == 1:
                zp = f"z='if(lte(zoom,1.0),1.16,max(1.0,zoom-0.0009))':d={frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
            elif motion_mode == 2:
                zp = f"z='1.12':d={frames}:x='(iw-iw/zoom)*(on/{frames})':y='ih/2-(ih/zoom/2)'"
            else:
                zp = f"z='1.12':d={frames}:x='(iw-iw/zoom)*(1-on/{frames})':y='ih/2-(ih/zoom/2)'"

            vf_img = (
                f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},"
                f"zoompan={zp}:s={width}x{height}:fps={fps},"
                f"{style_fx},format=yuv420p"
            )
            cmd = [
                ffmpeg,
                "-y",
                "-i",
                str(clip),
                "-t",
                f"{timing.duration:.3f}",
                "-an",
                "-vf",
                vf_img,
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "18",
                str(seg_out),
            ]
        else:
            cmd = [
                ffmpeg,
                "-y",
                "-stream_loop",
                "-1",
                "-i",
                str(clip),
                "-t",
                f"{timing.duration:.3f}",
                "-an",
                "-vf",
                vf_video,
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "18",
                str(seg_out),
            ]
        _run_ffmpeg(cmd)
        segment_paths.append(seg_out)

    # 2. Concatenate video segments losslessly into silent visual track
    concat_list = seg_dir / "concat.txt"
    concat_list.write_text(
        "\n".join(f"file '{p.resolve().as_posix()}'" for p in segment_paths) + "\n",
        encoding="utf-8",
    )
    visual_track = temp_dir / "visual_concat.mp4"
    _run_ffmpeg(
        [
            ffmpeg,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c",
            "copy",
            str(visual_track),
        ]
    )

    return _finalize_video(
        visual_track=visual_track,
        scene_timings=scene_timings,
        voiceover_path=voiceover_path,
        subtitles_ass=subtitles_ass,
        output_mp4=output_mp4,
        temp_dir=temp_dir,
        music_dir=music_dir,
        video_cfg=video_cfg,
        enable_sound_designer=enable_sound_designer,
    )


def build_keyframe_video(
    scenes: list[Scene],
    scene_timings: list[SceneTiming],
    voiceover_path: Path,
    subtitles_ass: Path,
    output_mp4: Path,
    temp_dir: Path,
    music_dir: Path,
    project_root: Path,
    video_cfg: dict[str, Any] | None = None,
    enable_sound_designer: bool = True,
) -> Path:
    """Composite reusable character & background keyframes, mix audio/BGM, burn captions, output MP4."""
    cfg = video_cfg or {}
    width = int(cfg.get("width", 1080))
    height = int(cfg.get("height", 1920))
    fps = int(cfg.get("fps", 30))

    ffmpeg = resolve_ffmpeg()
    visual_track = temp_dir / "visual_keyframes.mp4"
    render_keyframe_video(
        scenes=scenes,
        scene_timings=scene_timings,
        output_visual_mp4=visual_track,
        ffmpeg_exe=ffmpeg,
        project_root=project_root,
        width=width,
        height=height,
        fps=fps,
    )
    return _finalize_video(
        visual_track=visual_track,
        scene_timings=scene_timings,
        voiceover_path=voiceover_path,
        subtitles_ass=subtitles_ass,
        output_mp4=output_mp4,
        temp_dir=temp_dir,
        music_dir=music_dir,
        video_cfg=video_cfg,
        enable_sound_designer=enable_sound_designer,
    )


def build_word_roll_video(
    scenes: list[Scene],
    scene_timings: list[SceneTiming],
    words: list[WordTiming],
    voiceover_path: Path,
    subtitles_ass: Path,
    output_mp4: Path,
    temp_dir: Path,
    music_dir: Path,
    project_root: Path,
    gemini_api_key: str = "",
    gemini_model: str = "gemini-3.5-flash-lite",
    pixabay_api_key: str = "",
    video_cfg: dict[str, Any] | None = None,
    enable_sound_designer: bool = True,
) -> Path:
    """Create a 2D visual image per main spoken word, stitch into a kinetic 9:16 roll, and finalize MP4."""
    cfg = video_cfg or {}
    width = int(cfg.get("width", 1080))
    height = int(cfg.get("height", 1920))
    fps = int(cfg.get("fps", 30))

    ffmpeg = resolve_ffmpeg()
    visual_track = temp_dir / "visual_word_roll.mp4"
    render_word_roll_video(
        scenes=scenes,
        scene_timings=scene_timings,
        words=words,
        output_visual_mp4=visual_track,
        ffmpeg_exe=ffmpeg,
        project_root=project_root,
        temp_dir=temp_dir,
        api_key=gemini_api_key,
        preferred_model=gemini_model,
        pixabay_api_key=pixabay_api_key,
        width=width,
        height=height,
        fps=fps,
    )
    return _finalize_video(
        visual_track=visual_track,
        scene_timings=scene_timings,
        voiceover_path=voiceover_path,
        subtitles_ass=subtitles_ass,
        output_mp4=output_mp4,
        temp_dir=temp_dir,
        music_dir=music_dir,
        video_cfg=video_cfg,
        enable_sound_designer=enable_sound_designer,
    )
