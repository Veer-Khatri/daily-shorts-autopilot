"""Main daily automation entrypoint for generating and publishing short videos."""

from __future__ import annotations

import argparse
import logging
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

from src.captions import generate_ass_subtitles
from src.config import load_config
from src.media import fetch_scene_clips
from src.plugins import (
    BUILTIN_PLUGINS,
    PluginContext,
    fetch_trending_topics,
    run_script_plugins,
)
from src.publishers.instagram import publish_instagram_reel
from src.publishers.youtube import upload_youtube_short
from src.script_gen import (
    generate_script,
    has_posted_today,
    load_topic_context,
    pop_next_queued_topic,
    record_topic,
)
from src.tts import synthesize_voiceover
from src.video_builder import build_2d_animated_video, build_keyframe_video, build_short_video, build_word_roll_video

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("daily_shorts")


def _write_step_summary(markdown: str) -> None:
    summary_path = os.getenv("GITHUB_STEP_SUMMARY", "").strip()
    if summary_path:
        try:
            with Path(summary_path).open("a", encoding="utf-8") as f:
                f.write(markdown.rstrip() + "\n")
        except OSError:
            pass


def run_pipeline(
    skip_publish: bool = False,
    keep_temp: bool = False,
    cli_topic: str | None = None,
) -> Path | None:
    """Run the full end-to-end daily short video generation and publishing pipeline."""
    cfg = load_config()
    video_cfg = cfg.raw.get("video", {})
    caption_cfg = cfg.raw.get("captions", {})

    if os.getenv("GITHUB_EVENT_NAME") == "schedule" and not skip_publish and has_posted_today(cfg.history_file):
        logger.info("Already posted a scheduled short today (UTC); skipping backup cron trigger.")
        _write_step_summary("### Daily Shorts Autopilot\nSkipped backup schedule trigger because today's video was already posted.")
        return None

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_temp = cfg.temp_dir / run_id
    run_temp.mkdir(parents=True, exist_ok=True)

    try:
        # 1. Resolve topic (CLI/workflow input -> topic_queue.txt -> audience/most-watched autopilot)
        chosen_topic = (cli_topic or cfg.custom_topic or "").strip() or pop_next_queued_topic(cfg.topic_queue_file)
        if chosen_topic:
            logger.info("Using custom/queued topic: %s", chosen_topic)
        else:
            logger.info("No custom topic queued; using audience & performance autopilot.")

        recent_topics, most_watched, latest_topics = load_topic_context(cfg.history_file)
        plugins_cfg = cfg.raw.get("plugins", {})
        trending_topics: list[str] = []
        if not chosen_topic and plugins_cfg.get("trend_scout", {}).get("enabled", True):
            logger.info("Running plugin: trend_scout")
            trending_topics = fetch_trending_topics()
            if trending_topics:
                logger.info("Trend Scout found %d live trending topics.", len(trending_topics))

        script = generate_script(
            api_key=cfg.gemini_api_key,
            niche=cfg.niche,
            recent_topics=recent_topics,
            model=cfg.gemini_model,
            min_scenes=int(video_cfg.get("min_scenes", 5)),
            max_scenes=int(video_cfg.get("max_scenes", 7)),
            custom_topic=chosen_topic,
            most_watched=most_watched,
            latest_topics=latest_topics,
            trending_topics=trending_topics,
        )
        logger.info("Generated topic: %s | Title: %s", script.topic_key, script.title)

        # 1b. Run enabled plugins (fact_checker, hook_optimizer, broll_enhancer, seo_optimizer)
        plugin_ctx = PluginContext(cfg=cfg)
        script = run_script_plugins(script, plugin_ctx, BUILTIN_PLUGINS)
        if plugin_ctx.notes:
            logger.info("Plugin notes: %s", "; ".join(plugin_ctx.notes))

        # 2. Synthesize expressive neural voiceover + exact word timings
        voiceover_path = run_temp / "voiceover.mp3"
        tts_result = synthesize_voiceover(
            scenes=script.scenes,
            output_audio=voiceover_path,
            voice=cfg.gemini_tts_voice,
            rate=cfg.tts_rate,
            gemini_api_key=cfg.gemini_api_key,
            edge_fallback_voice=cfg.tts_voice,
        )
        logger.info(
            "Voiceover ready: %.2fs (%d words, %d scenes)",
            tts_result.total_duration,
            len(tts_result.words),
            len(tts_result.scene_timings),
        )

        # 3. Generate animated Hormozi-style ASS captions
        ass_path = run_temp / "captions.ass"
        generate_ass_subtitles(
            words=tts_result.words,
            output_ass=ass_path,
            video_width=int(video_cfg.get("width", 1080)),
            video_height=int(video_cfg.get("height", 1920)),
            caption_cfg=caption_cfg,
        )

        # 4. Assemble final 9:16 MP4 (word_roll mode by default, or keyframes / 2d_animation / stock_broll)
        output_mp4 = cfg.output_dir / f"short_{run_id}.mp4"
        visual_mode = cfg.visual_mode
        enable_sd = bool(plugins_cfg.get("sound_designer", {}).get("enabled", True))
        if visual_mode == "word_roll":
            logger.info("Generating 2D main-word images & stitching 2D Shorts roll...")
            build_word_roll_video(
                scenes=script.scenes,
                scene_timings=tts_result.scene_timings,
                words=tts_result.words,
                voiceover_path=tts_result.audio_path,
                subtitles_ass=ass_path,
                output_mp4=output_mp4,
                temp_dir=run_temp,
                music_dir=cfg.music_dir,
                project_root=cfg.project_root,
                gemini_api_key=cfg.gemini_api_key,
                gemini_model=cfg.gemini_model,
                pixabay_api_key=cfg.pixabay_api_key,
                video_cfg=video_cfg,
                enable_sound_designer=enable_sd,
            )
        elif visual_mode == "keyframes":
            logger.info("Compositing character & background keyframes...")
            build_keyframe_video(
                scenes=script.scenes,
                scene_timings=tts_result.scene_timings,
                voiceover_path=tts_result.audio_path,
                subtitles_ass=ass_path,
                output_mp4=output_mp4,
                temp_dir=run_temp,
                music_dir=cfg.music_dir,
                project_root=cfg.project_root,
                video_cfg=video_cfg,
                enable_sound_designer=enable_sd,
            )
        elif visual_mode == "2d_animation":
            logger.info("Rendering 2D vector animation background...")
            build_2d_animated_video(
                scenes=script.scenes,
                scene_timings=tts_result.scene_timings,
                voiceover_path=tts_result.audio_path,
                subtitles_ass=ass_path,
                output_mp4=output_mp4,
                temp_dir=run_temp,
                music_dir=cfg.music_dir,
                video_cfg=video_cfg,
                enable_sound_designer=enable_sd,
            )
        else:
            clip_paths = fetch_scene_clips(
                scenes=script.scenes,
                temp_dir=run_temp,
                pexels_api_key=cfg.pexels_api_key,
                pixabay_api_key=cfg.pixabay_api_key,
                broll_style=cfg.broll_style,
            )
            build_short_video(
                clip_paths=clip_paths,
                scene_timings=tts_result.scene_timings,
                voiceover_path=tts_result.audio_path,
                subtitles_ass=ass_path,
                output_mp4=output_mp4,
                temp_dir=run_temp,
                music_dir=cfg.music_dir,
                video_cfg=video_cfg,
                enable_sound_designer=enable_sd,
                broll_style=cfg.broll_style,
            )
        logger.info("Final video built: %s", output_mp4)

        # 6. Publish to enabled platforms (isolated so missing/failing platform never loses history)
        published: dict[str, str] = {}
        publish_errors: list[str] = []
        if not skip_publish:
            if cfg.enable_youtube:
                if not (cfg.youtube_client_id and cfg.youtube_client_secret and cfg.youtube_refresh_token):
                    logger.warning("ENABLE_YOUTUBE is true, but YouTube OAuth secrets are missing; skipping YouTube.")
                else:
                    try:
                        yt_url = upload_youtube_short(
                            video_path=output_mp4,
                            title=script.title,
                            description=script.youtube_description,
                            client_id=cfg.youtube_client_id,
                            client_secret=cfg.youtube_client_secret,
                            refresh_token=cfg.youtube_refresh_token,
                            privacy_status=cfg.youtube_privacy_status,
                            tags=script.tags or None,
                        )
                        published["youtube"] = yt_url
                    except Exception as exc:
                        logger.error("YouTube upload failed: %s", exc)
                        publish_errors.append(f"YouTube: {exc}")
            else:
                logger.info("YouTube upload skipped (ENABLE_YOUTUBE != true).")

            if cfg.enable_instagram:
                if not (cfg.ig_user_id and cfg.ig_access_token):
                    logger.warning(
                        "ENABLE_INSTAGRAM is true, but IG_USER_ID / IG_ACCESS_TOKEN are not set yet; skipping Instagram."
                    )
                else:
                    try:
                        ig_id = publish_instagram_reel(
                            video_path=output_mp4,
                            caption=script.instagram_caption,
                            ig_user_id=cfg.ig_user_id,
                            access_token=cfg.ig_access_token,
                            temp_upload_provider=cfg.temp_upload_provider,
                        )
                        published["instagram"] = ig_id
                    except Exception as exc:
                        logger.error("Instagram upload failed: %s", exc)
                        publish_errors.append(f"Instagram: {exc}")
            else:
                logger.info("Instagram upload skipped (ENABLE_INSTAGRAM != true).")
        else:
            logger.info("Publishing skipped (--no-publish).")

        # 7. Record topic in history.json so it never repeats
        record_topic(cfg.history_file, script, published)
        _write_step_summary(
            f"### Daily Shorts Autopilot\n"
            f"- **Title:** {script.title}\n"
            f"- **Topic:** {script.topic_key}\n"
            f"- **Published:** {published or 'local only'}\n"
            + (f"- **Errors:** {'; '.join(publish_errors)}\n" if publish_errors else "")
        )
        if publish_errors:
            raise RuntimeError("; ".join(publish_errors))
        return output_mp4
    except Exception as exc:
        _write_step_summary(f"### Daily Shorts Autopilot Failed\n```\n{type(exc).__name__}: {exc}\n```")
        raise
    finally:
        if not keep_temp and run_temp.exists():
            shutil.rmtree(run_temp, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Daily Shorts Autopilot")
    parser.add_argument("--topic", type=str, default="", help="Optional custom topic for this video.")
    parser.add_argument("--no-publish", action="store_true", help="Generate video locally without uploading.")
    parser.add_argument("--keep-temp", action="store_true", help="Keep intermediate audio/clips/subtitles in tmp/.")
    args = parser.parse_args()
    run_pipeline(skip_publish=args.no_publish, keep_temp=args.keep_temp, cli_topic=args.topic)


if __name__ == "__main__":
    main()
